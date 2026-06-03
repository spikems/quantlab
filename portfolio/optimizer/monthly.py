"""
月度组合监控与调仓 — 编排入口

运行: python -m portfolio.optimizer.monthly

流程:
  1. 加载持仓 + 备选池
  2. 批量获取基金数据 (缓存 + 延迟)
  3. 三层次筛选
  4. 组合评估
  5. 纳指 PE + DCA 系数
  6. 生成信号 + 打印报告 + 保存 JSON
"""

import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from config import (
    QDII_CANDIDATE_POOL,
    MONTHLY_REQUEST_DELAY,
    MONTHLY_RESULTS_DIR,
    CATEGORY_WEIGHT_TARGETS,
)
from lib import data_fetcher
from portfolio.optimizer.portfolio_state import (
    HOLDINGS, HOLDINGS_BY_CODE, DAILY_DCA_BY_CODE,
    HOLDINGS_NASDAQ, HOLDINGS_QDII_SATELLITE, HOLDINGS_CONTRA,
    TOTAL_VALUE, CATEGORY_BREAKDOWN, get_limit_status,
)
from portfolio.optimizer.screener import screen_fund
from portfolio.optimizer.suggest import classify_fund, evaluate_by_category
from portfolio.optimizer.watchlist import (
    all_codes, update_history, get_consecutive_failures, get_last_screening,
)
from portfolio.optimizer.signal_generator import (
    full_screening, generate_signals, get_category_targets_summary,
    Signal,
)
from portfolio.evaluator import evaluate_portfolio


# ── 纳指 PE 估算 ────────────────────────────────────────────

def _get_nasdaq_pe() -> float:
    """
    估算纳指 PE。复用 nasdaq_current_pe.py 的逻辑。
    基于历史 PE 基准 + 当前价格比例。
    """
    HISTORICAL_PE = {
        2010: 18.5, 2011: 17.2, 2012: 16.8, 2013: 19.3, 2014: 20.5,
        2015: 22.0, 2016: 23.0, 2017: 25.0, 2018: 23.0, 2019: 24.5,
        2020: 36.5, 2021: 33.0, 2022: 25.0, 2023: 30.0, 2024: 38.5,
        2025: 35.2,  # 2025 年均值
    }
    try:
        import akshare as ak
        df = ak.index_us_stock_sina(symbol=".NDX")
        if df is not None and len(df) > 0:
            df["日期"] = pd.to_datetime(df["日期"])
            df = df.sort_values("日期")
            latest = df.iloc[-1]
            latest_price = float(latest["收盘"])
            current_year = datetime.now().year
            current_month = datetime.now().month

            # 找到最近日历年
            year = current_year if current_month >= 6 else current_year - 1
            base_pe = HISTORICAL_PE.get(min(year, 2025), 35.2)

            # 年内均价
            yr_start = f"{current_year}-01-01"
            df_yr = df[df["日期"] >= yr_start]
            if len(df_yr) > 0:
                avg_price = float(df_yr["收盘"].mean())
                ratio = latest_price / avg_price if avg_price > 0 else 1.0
                return round(base_pe * ratio, 1)
            return base_pe
    except Exception:
        pass
    return 35.2  # fallback


# ── DCA 系数 ────────────────────────────────────────────────

def _dca_factor(pe: float) -> Tuple[float, str]:
    """根据 PE 计算 DCA 系数"""
    if pe < 28:
        return 1.25, "低估, 建议加码 1.25x"
    elif pe < 32:
        return 1.0, "合理偏低"
    elif pe < 38:
        return 1.0, "合理偏高"
    elif pe < 45:
        return 0.75, "高估, 建议减码 0.75x"
    else:
        return 0.5, "严重高估, 建议减码 0.5x"


# ── 格式化输出 ──────────────────────────────────────────────

def _sep(char: str = "=", width: int = 90) -> str:
    return char * width


def _print_section(title: str):
    print(f"\n{_sep('─')}")
    print(f"  {title}")
    print(f"{_sep('─')}")


def _print_signals(signals: List[Signal]):
    """按类型分组打印信号"""
    emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡", "WATCH": "👁️", "CONTRA": "🔄"}
    labels = {"BUY": "买入/加仓", "SELL": "卖出/减仓", "HOLD": "持有不变",
              "WATCH": "观察候选", "CONTRA": "反转策略"}

    for sig_type in ["BUY", "SELL", "HOLD", "WATCH", "CONTRA"]:
        group = [s for s in signals if s.type == sig_type]
        if not group:
            continue
        print(f"\n  {emoji.get(sig_type, '⚪')} {labels.get(sig_type, sig_type)} ({len(group)}):")
        for s in group:
            p_tag = {"HIGH": "🔥", "MED": "📌", "LOW": "  "}.get(s.priority, "")
            print(f"    {p_tag} [{s.priority}] {s.code} {s.name} [{s.category}]")
            print(f"       → {s.action}")
            print(f"       📋 {s.reason}")


def _print_portfolio_summary(weights: Dict, nasdaq_pe: float):
    """打印组合概览"""
    print(f"\n  {'类别':<16} {'当前':>8} {'目标':>10} {'状态':>6}")
    print(f"  {_sep('-', 46)}")
    labels = {"nasdaq_core": "纳指核心", "qdii_satellite": "QDII卫星",
              "a_share": "A股", "gold": "黄金", "defense": "债券"}
    for cat, info in weights.items():
        cur = info.get("current", 0)
        target_str = info.get("target", "0-0%")
        status = info.get("status", "未知")
        emoji = {"偏低": "🔻", "偏高": "🔺", "正常": "✅"}.get(status, "  ")
        print(f"  {labels.get(cat, cat):<16} {cur:>7.1f}% {target_str:>10} {emoji} {status}")

    print(f"\n  总市值: ¥{TOTAL_VALUE:,}  |  日定投: ¥{sum(DAILY_DCA_BY_CODE.values()):,}")


def _print_screening_results(screen_results: Dict):
    """打印备选池筛选结果 (仅 QDII 基金)"""
    from config import QDII_CANDIDATE_POOL as POOL
    nasdaq_funds = [(c, s) for c, s in screen_results.items()
                    if s.get("category") == "nasdaq_core" and c in POOL]
    satellite_funds = [(c, s) for c, s in screen_results.items()
                       if s.get("category") == "qdii_satellite" and c in POOL]

    print(f"\n  🎯 纳指核心 ({len(nasdaq_funds)} 只):")
    print(f"  {'代码':<8} {'名称':<20} {'T1':>4} {'T2':>4} {'T3':>4} {'XIRR':>8} {'夏普':>6} {'回撤':>8}")
    print(f"  {_sep('-', 66)}")
    for code, sr in sorted(nasdaq_funds, key=lambda x: -x[1].get("tier3_score", 0)):
        t1 = "✅" if sr.get("tier1_pass") else "❌"
        t2 = f"{sr.get('tier2_count', 0)}/5"
        t3 = sr.get("tier3_score", 0)
        print(f"  {code:<8} {sr.get('name', ''):<20} {t1:>4} {t2:>4} +{t3:>3} {sr.get('xirr_5yr', 0):>7.1f}% {sr.get('sharpe', 0):>5.2f} {sr.get('max_drawdown', 0):>7.1f}%")

    print(f"\n  🛰️ QDII 卫星 ({len(satellite_funds)} 只):")
    print(f"  {'代码':<8} {'名称':<20} {'T1':>4} {'T2':>4} {'T3':>4} {'XIRR':>8} {'夏普':>6} {'回撤':>8}")
    print(f"  {_sep('-', 66)}")
    for code, sr in sorted(satellite_funds, key=lambda x: -x[1].get("tier3_score", 0)):
        t1 = "✅" if sr.get("tier1_pass") else "❌"
        t2 = f"{sr.get('tier2_count', 0)}/5"
        t3 = sr.get("tier3_score", 0)
        print(f"  {code:<8} {sr.get('name', ''):<20} {t1:>4} {t2:>4} +{t3:>3} {sr.get('xirr_5yr', 0):>7.1f}% {sr.get('sharpe', 0):>5.2f} {sr.get('max_drawdown', 0):>7.1f}%")


# ── 数据获取 ────────────────────────────────────────────────

def _fetch_all(codes: List[str]) -> Dict[str, Dict]:
    """批量获取基金数据, 带延迟和容错"""
    import pandas as pd
    results = {}
    total = len(codes)
    for i, code in enumerate(codes):
        try:
            df, src = data_fetcher.get_fund_data(code)
            if df is not None and len(df) >= 100:
                results[code] = df
        except Exception as e:
            pass  # skip failed fetches
        if i < total - 1:
            time.sleep(MONTHLY_REQUEST_DELAY)
    return results


# ── 结果保存 ────────────────────────────────────────────────

def _save_results(screen_results: Dict, signals: List[Signal],
                  nasdaq_pe: float, weights: Dict):
    """保存月度结果到 JSON"""
    out_dir = Path(__file__).parent.parent.parent / MONTHLY_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = out_dir / f"{datetime.now().strftime('%Y-%m')}.json"

    output = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "nasdaq_pe": nasdaq_pe,
        "portfolio_value": TOTAL_VALUE,
        "category_weights": weights,
        "screening": {
            code: {
                "name": sr.get("name"),
                "category": sr.get("category"),
                "passes": sr.get("passes"),
                "tier1_pass": sr.get("tier1_pass"),
                "tier2_count": sr.get("tier2_count"),
                "tier3_score": sr.get("tier3_score"),
                "xirr_5yr": sr.get("xirr_5yr"),
                "sharpe": sr.get("sharpe"),
                "max_drawdown": sr.get("max_drawdown"),
            }
            for code, sr in screen_results.items()
        },
        "signals": [
            {"type": s.type, "priority": s.priority, "code": s.code,
             "name": s.name, "action": s.action, "reason": s.reason}
            for s in signals
        ],
    }
    with open(filename, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n  📁 结果已保存: {filename}")


# ── 主入口 ──────────────────────────────────────────────────

def main():
    today = datetime.now()
    print(f"\n{_sep()}")
    print(f"  📊 月度组合监控与调仓报告 — {today.strftime('%Y年%m月')}")
    print(f"  运行时间: {today.strftime('%Y-%m-%d %H:%M')}")
    print(f"{_sep()}")

    # Step 1: 获取纳指 PE
    print(f"\n  📡 获取纳指 PE...", end=" ")
    nasdaq_pe = _get_nasdaq_pe()
    factor, pe_note = _dca_factor(nasdaq_pe)
    print(f"PE = {nasdaq_pe} ({pe_note})")

    # Step 2: 获取数据
    watchlist_codes = [c for c in all_codes() if c not in HOLDINGS_BY_CODE]
    holding_codes = [h["code"] for h in HOLDINGS]
    all_fetch_codes = list(set(watchlist_codes + holding_codes))
    print(f"\n  📡 获取 {len(all_fetch_codes)} 只基金数据...")

    fund_data = _fetch_all(all_fetch_codes)
    print(f"  ✓ 成功获取 {len(fund_data)} 只")

    # Step 3: 三层次筛选
    print(f"\n  🔍 三层次筛选中...")
    screen_results = {}
    for code in all_fetch_codes:
        if code not in fund_data:
            continue
        try:
            sr = screen_fund(code, verbose=False)
            if "error" not in sr:
                full = full_screening(sr, code)
                screen_results[code] = full
                update_history(code, full)
        except Exception as e:
            pass

    print(f"  ✓ 筛选完成: {len(screen_results)} 只")

    # Step 4: 组合评估
    baseline_eval = {}
    try:
        funds_for_eval = [
            {"code": h["code"], "name": h["name"],
             "amount": h["daily_dca"], "category": h["category"]}
            for h in HOLDINGS
        ]
        baseline_eval = evaluate_portfolio(funds_for_eval, label="当前持仓", verbose=False)
    except Exception as e:
        print(f"  ⚠️ 组合评估跳过: {e}")

    # Step 5: 生成信号
    signals = generate_signals(screen_results, nasdaq_pe)
    weights = get_category_targets_summary()

    # Step 6: 打印报告
    _print_section("📈 纳指 PE & DCA 建议")
    print(f"\n  当前纳指 PE: {nasdaq_pe}")
    print(f"  DCA 系数: {factor}x — {pe_note}")

    _print_section("📊 组合权重")
    _print_portfolio_summary(weights, nasdaq_pe)

    _print_section("🔍 QDII 备选池筛选结果")
    _print_screening_results(screen_results)

    _print_section("📋 操作信号")
    _print_signals(signals)

    # 组合指标 (如果有)
    if baseline_eval:
        _print_section("📈 历史回测指标")
        print(f"\n  年化 XIRR: {baseline_eval.get('xirr', 0):.2f}%")
        print(f"  最大回撤: {baseline_eval.get('max_drawdown', 0):.2f}%")
        print(f"  夏普比率: {baseline_eval.get('sharpe', 0):.2f}")
        print(f"  回测区间: {baseline_eval.get('common_period', 'N/A')}")

    # Step 7: 保存
    _save_results(screen_results, signals, nasdaq_pe, weights)

    print(f"\n{_sep()}")
    print(f"  ✅ 月度监控完成。下次运行: python -m portfolio.optimizer.monthly")
    print(f"{_sep()}\n")


if __name__ == "__main__":
    main()
