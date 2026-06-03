"""
买卖信号引擎 — 基于三层次筛选 + 类别权重 + 限购约束

复用 screener.screen_fund() 和 suggest.evaluate_by_category() 做基础评估，
在此基础上叠加三层次筛选逻辑和信号生成。
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from config import (
    SCREENING_TIER1,
    SCREENING_TIER2,
    SCREENING_TIER3_INDEX,
    SCREENING_TIER3_SATELLITE,
    CATEGORY_WEIGHT_TARGETS,
    SEVERE_LIMIT_THRESHOLD,
    CONSECUTIVE_FAIL_THRESHOLD,
)
from portfolio.optimizer.portfolio_state import (
    HOLDINGS, HOLDINGS_BY_CODE, DAILY_DCA_BY_CODE,
    HOLDINGS_NASDAQ, HOLDINGS_QDII_SATELLITE, HOLDINGS_CONTRA,
    SEVERE_LIMIT_FUNDS, get_limit_status,
)
from portfolio.optimizer.watchlist import (
    _classify as classify_watchlist,
    get_consecutive_failures,
    get_last_screening,
    NASDAQ_CORE_CODES, SATELLITE_CODES, CONTRA_CODES,
)


@dataclass
class Signal:
    type: str           # BUY / SELL / HOLD / WATCH / CONTRA
    priority: str       # HIGH / MED / LOW
    code: str
    name: str
    category: str
    action: str         # 具体操作描述
    reason: str         # 触发原因


# ── 三层次筛选 ──────────────────────────────────────────────

def run_tier1(fund_info: Dict) -> Tuple[bool, List[str]]:
    """
    第一层: 硬性门槛。
    Returns (passed, failures).
    fund_info 来自 screen_fund() 的输出。
    """
    failures = []
    if fund_info.get("age", 0) < SCREENING_TIER1["min_age_years"]:
        failures.append(f"成立仅 {fund_info['age']} 年 (要求 ≥ {SCREENING_TIER1['min_age_years']})")
    # 基金规模和交易日数 — screener 暂不返回这两个字段, 先跳过
    # 如果数据不足 screener 本身会报 error, 所以到了这里数据就是够的
    return len(failures) == 0, failures


def run_tier2(fund_info: Dict) -> Tuple[bool, int, List[str]]:
    """
    第二层: 业绩筛选 (5 项满足 N 项即可)。
    Returns (passed, passed_count, failures).
    """
    t2 = SCREENING_TIER2
    required = t2["required_count"]

    checks = {
        "5年XIRR ≥ 20%": fund_info.get("xirr_5yr", 0) >= t2["min_5yr_xirr"],
        "夏普 ≥ 1.0": fund_info.get("sharpe", 0) >= t2["min_sharpe"],
        "回撤 ≥ -30%": fund_info.get("max_drawdown", -99) >= t2["max_drawdown"],
        "亏损年占比 < 25%": fund_info.get("losing_ratio", 1) < t2["max_losing_ratio"],
        "Calmar ≥ 0.8": (abs(fund_info.get("xirr_5yr", 0) / fund_info.get("max_drawdown", -1))
                        if fund_info.get("max_drawdown", 0) != 0 else 0) >= t2["min_calmar"],
    }

    passed_count = sum(1 for v in checks.values() if v)
    failures = [k for k, v in checks.items() if not v]
    return passed_count >= required, passed_count, failures


def run_tier3(fund_info: Dict, category: str) -> Tuple[int, List[str]]:
    """
    第三层: 加分项。
    Returns (total_score, bonus_details).
    """
    if category == "nasdaq_core":
        rules = SCREENING_TIER3_INDEX
    else:
        rules = SCREENING_TIER3_SATELLITE

    score = 0
    details = []

    # 不限购或限额 ≥ 2000
    limit = fund_info.get("purchase_limit", 0)
    if rules.get("no_limit_or_ge_2000", 0):
        if limit == 0 or limit >= 2000:
            score += rules["no_limit_or_ge_2000"]
            details.append(f"+{rules['no_limit_or_ge_2000']} 不限购/限额≥2000")

    # 管理费低 (仅纳指)
    if "low_fee_le_08pct" in rules:
        fee = fund_info.get("management_fee", 99)
        if fee <= 0.8:
            score += rules["low_fee_le_08pct"]
            details.append(f"+{rules['low_fee_le_08pct']} 管理费≤0.8%")

    # 5年 XIRR ≥ 25% (仅卫星)
    if rules.get("xirr_ge_25", 0):
        if fund_info.get("xirr_5yr", 0) >= 25:
            score += rules["xirr_ge_25"]
            details.append(f"+{rules['xirr_ge_25']} XIRR≥25%")

    # 夏普 ≥ 1.2
    if rules.get("sharpe_ge_12", 0):
        if fund_info.get("sharpe", 0) >= 1.2:
            score += rules["sharpe_ge_12"]
            details.append(f"+{rules['sharpe_ge_12']} 夏普≥1.2")

    # 基金经理任职 ≥ 3 年
    if rules.get("manager_tenure_ge_3yr", 0):
        tenure = fund_info.get("manager_tenure", 0)
        if tenure >= 3:
            score += rules["manager_tenure_ge_3yr"]
            details.append(f"+{rules['manager_tenure_ge_3yr']} 基金经理任职≥3年")

    # 美股占比 ≥ 60% (仅卫星)
    if rules.get("us_exposure_ge_60pct", 0):
        us_pct = fund_info.get("us_exposure_pct", 0)
        if us_pct >= 60:
            score += rules["us_exposure_ge_60pct"]
            details.append(f"+{rules['us_exposure_ge_60pct']} 美股占比≥60%")

    return score, details


def full_screening(fund_info: Dict, code: str) -> Dict:
    """
    完整三层次筛选, 返回统一结果字典。
    fund_info 来自 screener.screen_fund()。
    """
    cat = classify_watchlist(code)

    # 获取限购信息
    limit = 0
    if code in HOLDINGS_BY_CODE:
        limit = HOLDINGS_BY_CODE[code].get("purchase_limit", 0)

    t1_pass, t1_fails = run_tier1(fund_info)
    t2_pass, t2_count, t2_fails = run_tier2(fund_info)
    t3_score, t3_details = run_tier3({**fund_info, "purchase_limit": limit}, cat)

    # 年轻但优秀的基金: 仅因成立年限不通过 T1, 但 T2 通过 4/5+
    young_strong = False
    if not t1_pass and len(t1_fails) == 1 and "成立仅" in str(t1_fails[0]):
        age = fund_info.get("age", 0)
        if 3 <= age < 5 and t2_count >= 4:
            young_strong = True

    all_pass = (t1_pass or young_strong) and t2_pass

    return {
        "code": code,
        "name": fund_info.get("name", ""),
        "category": cat,
        "tier1_pass": t1_pass or young_strong,
        "tier1_failures": [] if young_strong else t1_fails,
        "young_strong": young_strong,
        "tier2_pass": t2_pass,
        "tier2_count": t2_count,
        "tier2_failures": t2_fails,
        "tier3_score": t3_score,
        "tier3_details": t3_details,
        "passes": all_pass,
        "failures": t1_fails + (t2_fails if not t2_pass else []),
        "xirr_5yr": fund_info.get("xirr_5yr", 0),
        "sharpe": fund_info.get("sharpe", 0),
        "max_drawdown": fund_info.get("max_drawdown", 0),
        "calmar": (abs(fund_info.get("xirr_5yr", 0) / fund_info.get("max_drawdown", -1))
                   if fund_info.get("max_drawdown", 0) != 0 else 0),
        "limit_status": get_limit_status(code) if code in HOLDINGS_BY_CODE else "unknown",
    }


# ── 信号生成 ─────────────────────────────────────────────────

def _compute_category_weights() -> Dict[str, float]:
    """计算当前持仓的类别市值权重"""
    total_val = sum(h["shares_value"] for h in HOLDINGS)
    if total_val == 0:
        return {}

    nasdaq_val = sum(h["shares_value"] for h in HOLDINGS_NASDAQ)
    satellite_val = sum(h["shares_value"] for h in HOLDINGS_QDII_SATELLITE)
    contra_val = sum(h["shares_value"] for h in HOLDINGS_CONTRA)
    a_val = sum(h["shares_value"] for h in HOLDINGS if h["category"].startswith("A股"))
    gold_val = sum(h["shares_value"] for h in HOLDINGS if h["category"] == "黄金")
    defense_val = sum(h["shares_value"] for h in HOLDINGS
                      if "债券" in h["category"] or "混合" in h["category"])

    # 恒生科技反转计入卫星
    satellite_val += contra_val

    return {
        "nasdaq_core": nasdaq_val / total_val * 100,
        "qdii_satellite": satellite_val / total_val * 100,
        "a_share": a_val / total_val * 100,
        "gold": gold_val / total_val * 100,
        "defense": defense_val / total_val * 100,
        "total": total_val,
    }


def _is_underweight(cat: str, weights: Dict) -> bool:
    """检查某类别是否低于目标下限"""
    lo, _ = CATEGORY_WEIGHT_TARGETS.get(cat, (0, 1))
    return weights.get(cat, 0) < lo * 100


def _is_overweight(cat: str, weights: Dict) -> bool:
    """检查某类别是否高于目标上限"""
    _, hi = CATEGORY_WEIGHT_TARGETS.get(cat, (0, 1))
    return weights.get(cat, 0) > hi * 100


def generate_signals(
    screen_results: Dict[str, Dict],
    nasdaq_pe: float = 0,
) -> List[Signal]:
    """
    主入口: 生成所有信号。
    screen_results: {code: full_screening() 的输出}
    """
    signals = []
    weights = _compute_category_weights()

    for h in HOLDINGS:
        code = h["code"]
        sr = screen_results.get(code, {})

        # ── 非 QDII 持仓 (债券/黄金/A股) 不参与 QDII 筛选, 永远 HOLD ──
        if not h["category"].startswith("QDII"):
            signals.append(Signal(
                type="HOLD", priority="LOW", code=code,
                name=h["name"], category=h["category"],
                action="维持不变",
                reason="非 QDII 持仓, 不参与 QDII 筛选 (债券/黄金/A股 定期权重检查即可)",
            ))
            continue

        # ── 恒生科技独立处理 ──
        if code in HOLDINGS_CONTRA or code in CONTRA_CODES:
            signals.append(_signal_contra(h))
            continue

        # ── 限购保护 ──
        if code in SEVERE_LIMIT_FUNDS:
            if not sr.get("passes", True):
                fails = sr.get("failures", [])
                signals.append(Signal(
                    type="HOLD", priority="MED", code=code,
                    name=h["name"], category=h["category"],
                    action="维持定投不变",
                    reason=f"限购保护 (≤{SEVERE_LIMIT_THRESHOLD}元/天), 不通过项: {'; '.join(fails)}",
                ))
            else:
                signals.append(Signal(
                    type="HOLD", priority="LOW", code=code,
                    name=h["name"], category=h["category"],
                    action="维持定投不变",
                    reason="通过筛选, 限购保护中",
                ))
            continue

        # ── 通过筛选 → BUY (如果类别欠配) 或 HOLD ──
        if sr.get("passes", False):
            cat = sr.get("category", "qdii_satellite")
            if _is_underweight(cat, weights):
                signals.append(Signal(
                    type="BUY", priority="HIGH", code=code,
                    name=h["name"], category=h["category"],
                    action=f"增加定投 (当前 ¥{h['daily_dca']}/天, 类别 {cat} 权重偏低)",
                    reason=f"通过三层次筛选 (T3得分: {sr.get('tier3_score', 0)}), {cat} 当前 {weights.get(cat, 0):.1f}% < 目标下限",
                ))
            else:
                signals.append(Signal(
                    type="HOLD", priority="LOW", code=code,
                    name=h["name"], category=h["category"],
                    action="维持定投不变",
                    reason=f"通过筛选, T3得分: {sr.get('tier3_score', 0)}",
                ))
            continue

        # ── 未通过 → 检查连续失败次数 ──
        consecutive = get_consecutive_failures(code)

        if consecutive >= CONSECUTIVE_FAIL_THRESHOLD:
            # 查找替代品
            replacement = _find_replacement(code, screen_results)
            if replacement:
                signals.append(Signal(
                    type="SELL", priority="HIGH", code=code,
                    name=h["name"], category=h["category"],
                    action=f"停止定投, 赎回 → 换入 {replacement[0]} {replacement[1]}",
                    reason=f"连续 {consecutive} 月未通过筛选, 替代: {replacement[0]} (XIRR {replacement[2]:.1f}%)",
                ))
            else:
                signals.append(Signal(
                    type="SELL", priority="MED", code=code,
                    name=h["name"], category=h["category"],
                    action="停止定投, 赎回 (无可替代品)",
                    reason=f"连续 {consecutive} 月未通过筛选, 无合格替代",
                ))
        else:
            failures_str = "; ".join(sr.get("failures", []))
            signals.append(Signal(
                type="HOLD", priority="MED", code=code,
                name=h["name"], category=h["category"],
                action="维持定投, 继续观察",
                reason=f"未通过 {consecutive}/{CONSECUTIVE_FAIL_THRESHOLD} 月: {failures_str}",
            ))

    # ── WATCH: 备选池中通过筛选但不在持仓中的基金 ──
    holding_codes = {h["code"] for h in HOLDINGS}
    for code, sr in screen_results.items():
        if code in holding_codes:
            continue
        if sr.get("passes", False):
            signals.append(Signal(
                type="WATCH", priority="MED", code=code,
                name=sr.get("name", ""), category=sr.get("category", ""),
                action="观察 3 个月后确认",
                reason=f"通过三层次筛选, T3得分: {sr.get('tier3_score', 0)}, XIRR: {sr.get('xirr_5yr', 0):.1f}%",
            ))

    # ── 按优先级排序 ──
    priority_order = {"HIGH": 0, "MED": 1, "LOW": 2}
    type_order = {"BUY": 0, "SELL": 1, "HOLD": 2, "WATCH": 3, "CONTRA": 4}
    signals.sort(key=lambda s: (type_order.get(s.type, 9), priority_order.get(s.priority, 9)))

    return signals


def _find_replacement(failing_code: str, screen_results: Dict) -> Optional[Tuple[str, str, float]]:
    """
    为未通过筛选的持仓基金查找替代品。
    同类别内找通过筛选的备选基金。
    Returns (code, name, xirr) or None.
    """
    holding = HOLDINGS_BY_CODE.get(failing_code)
    if not holding:
        return None
    target_cat = classify_watchlist(failing_code)

    candidates = []
    for code, sr in screen_results.items():
        if code == failing_code:
            continue
        if code in {h["code"] for h in HOLDINGS}:
            continue  # 只找备选池中不在持仓的
        if not sr.get("passes"):
            continue
        if sr.get("category") != target_cat:
            continue
        if get_limit_status(code) == "severe":
            continue
        candidates.append((code, sr.get("name", ""), sr.get("xirr_5yr", 0)))

    if not candidates:
        return None
    # 返回 XIRR 最高的
    return max(candidates, key=lambda c: c[2])


def _signal_contra(holding: Dict) -> Signal:
    """生成恒生科技反转信号"""
    code = holding["code"]
    value = holding.get("shares_value", 0)
    return_pct = holding.get("return_pct", 0)
    target = holding.get("target_dca_after_20k", 100)
    dca = holding.get("daily_dca", 0)

    if value < 20000:
        gap = 20000 - value
        return Signal(
            type="CONTRA", priority="HIGH", code=code,
            name=holding["name"], category=holding["category"],
            action=f"距目标 ¥20,000 还差 ¥{gap:,.0f}, 维持 ¥{dca}/天定投",
            reason=f"反转策略, 当前 ¥{value:,.0f} (收益率 {return_pct:+.2f}%)",
        )
    else:
        return Signal(
            type="CONTRA", priority="LOW", code=code,
            name=holding["name"], category=holding["category"],
            action=f"已达目标, 维持 ¥{target}/天定投",
            reason=f"反转策略, 当前 ¥{value:,.0f} (收益率 {return_pct:+.2f}%)",
        )


# ── 分类辅助 ─────────────────────────────────────────────────

def classify_holding_for_screening(holding: Dict) -> str:
    """将持仓映射到三层次筛选分类"""
    code = holding["code"]
    cat = holding.get("category", "")
    if "纳指" in cat:
        return "nasdaq_core"
    if "恒生科技" in cat:
        return "contra"
    if "QDII" in cat:
        return "qdii_satellite"
    return "other"


def get_category_targets_summary() -> Dict:
    """返回类别权重的可读摘要"""
    weights = _compute_category_weights()
    summary = {}
    for cat, (lo, hi) in CATEGORY_WEIGHT_TARGETS.items():
        current = weights.get(cat, 0)
        if current < lo * 100:
            status = "偏低"
        elif current > hi * 100:
            status = "偏高"
        else:
            status = "正常"
        summary[cat] = {
            "current": round(current, 1),
            "target": f"{lo*100:.0f}-{hi*100:.0f}%",
            "status": status,
        }
    return summary
