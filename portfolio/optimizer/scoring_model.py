"""
基金可选度打分模型 — 五维度加权评估

维度:
  1. 收益 (30%): 5年XIRR + 3年滚动最低XIRR
  2. 风险 (20%): 最大回撤 + Calmar
  3. 修复质量 (15%): 最长/平均修复天数 + 当前水下惩罚
  4. 基金经理 (20%): 复合XIRR + 任职年限 + 变更 + 在管数量
  5. 稳定性 (15%): 夏普比率 + 亏损年占比

输出: 0-100 可选度分数 + 等级
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from config import SCORING_MODEL


def _linear_score(value: float, best: float, worst: float, max_score: float) -> float:
    """线性映射: value 在 [worst, best] 之间线性映射到 [0, max_score]"""
    if value >= best:
        return max_score
    if value <= worst:
        return 0.0
    return max_score * (value - worst) / (best - worst)


def _linear_score_reverse(value: float, best: float, worst: float, max_score: float) -> float:
    """反向线性: value 越接近0越好。best=-20, worst=-35: -20→满分, -35→0"""
    if value >= best:  # -19 > -20 → still full
        return max_score
    if value <= worst:
        return 0.0
    return max_score * (value - worst) / (best - worst)


def _linear_score_lower_better(value: float, best: float, worst: float, max_score: float) -> float:
    """value 越小越好。best=下限(满分), worst=上限(0分)。0.0<=0.15→满分, 0.4>=0.30→0分"""
    if value <= best:
        return max_score
    if value >= worst:
        return 0.0
    return max_score * (1.0 - (value - best) / (worst - best))


@dataclass
class DimensionScore:
    name: str
    raw_score: float
    max_score: float
    weighted: float
    detail: str = ""


@dataclass
class ScoreResult:
    score: float          # 0-100
    grade: str            # strong_buy / satellite / watch / exclude
    grade_label: str      # 强烈推荐 / 可选 / 观察 / 排除
    dimensions: List[DimensionScore] = field(default_factory=list)
    fund_code: str = ""
    fund_name: str = ""


def _return_history_discount(age_years: float) -> float:
    """年限越短，收益可信度越低。<5年 85%，5-10年线性过渡，10年+ 100%。"""
    if age_years >= 10:
        return 1.0
    if age_years >= 5:
        return 0.85 + (age_years - 5) * 0.03
    return 0.85


class ScoreModel:
    """五维度基金可选度打分模型"""

    def __init__(self, weights: Dict = None):
        cfg = SCORING_MODEL
        self.weights = weights or cfg["weights"]
        self.cfg = cfg

    # ── 维度1: 收益 (30%) ──────────────────────────────────

    def _score_return(self, info: Dict) -> DimensionScore:
        cfg = self.cfg["return"]
        xirr = info.get("xirr_5yr", 0)
        if xirr is None or (isinstance(xirr, float) and xirr != xirr):
            xirr = 0

        max_s = self.weights["return"] * 100
        score = _linear_score(xirr, cfg["xirr_5yr_full"], cfg["xirr_5yr_min"], max_s)

        detail = f"5年XIRR={xirr:.1f}%"

        # 3年滚动最低XIRR bonus
        xirr_3yr_min = info.get("xirr_3yr_min", 0) or 0
        if xirr_3yr_min >= cfg["xirr_3yr_floor_threshold"]:
            bonus = cfg["xirr_3yr_floor_bonus"]
            score += bonus
            detail += f", 3年滚动最低={xirr_3yr_min:.1f}% (+{bonus})"

        # 年限可信度折扣: 短历史基金收益可信度较低
        age_years = info.get("age", 10) or 10
        discount = _return_history_discount(age_years)
        if discount < 1.0:
            score = score * discount
            detail += f", 年限折扣={discount:.2f}({age_years:.1f}年)"

        return DimensionScore(
            name="收益", raw_score=score, max_score=max_s,
            weighted=score, detail=detail,
        )

    # ── 维度2: 风险 (20%) ──────────────────────────────────

    def _score_risk(self, info: Dict) -> DimensionScore:
        cfg = self.cfg["risk"]
        max_s = self.weights["risk"] * 100

        # 最大回撤
        dd = info.get("max_drawdown", -50)
        dd_score = _linear_score_reverse(dd, cfg["max_dd_best"], cfg["max_dd_worst"], max_s * 0.6)

        # Calmar
        xirr = info.get("xirr_5yr", 0) or 0
        dd_val = abs(dd) if dd and dd != 0 else 1
        calmar = abs(xirr / dd_val) if dd_val != 0 else 0
        calmar_score = _linear_score(calmar, cfg["calmar_best"], cfg["calmar_worst"], max_s * 0.4)

        score = dd_score + calmar_score
        detail = f"回撤={dd:.1f}%, Calmar={calmar:.2f}"

        return DimensionScore(
            name="风险", raw_score=score, max_score=max_s,
            weighted=score, detail=detail,
        )

    # ── 维度3: 修复质量 (15%) ──────────────────────────────

    def _score_recovery(self, info: Dict) -> DimensionScore:
        cfg = self.cfg["recovery"]
        max_s = self.weights["recovery"] * 100

        rd = info.get("recovery_days", {}) or {}
        max_days = rd.get("max_recovery_days", 0)
        avg_days = rd.get("avg_recovery_days", 0)
        current_uw = rd.get("current_underwater_days", 0)
        recovery_count = rd.get("recovery_count", 0)

        if max_days == 0 and recovery_count == 0:
            # 从未回撤过 — 满分
            return DimensionScore(
                name="修复质量", raw_score=max_s, max_score=max_s,
                weighted=max_s, detail="从未回撤",
            )

        # 最长修复天数 分段给分 (占总分60%)
        if max_days <= cfg["max_days_excellent"]:
            max_days_score = max_s * 0.6
        elif max_days <= cfg["max_days_good"]:
            ratio = (cfg["max_days_good"] - max_days) / (cfg["max_days_good"] - cfg["max_days_excellent"])
            max_days_score = max_s * 0.6 * (0.3 + 0.7 * ratio)
        elif max_days <= cfg["max_days_acceptable"]:
            ratio = (cfg["max_days_acceptable"] - max_days) / (cfg["max_days_acceptable"] - cfg["max_days_good"])
            max_days_score = max_s * 0.6 * (0.0 + 0.3 * ratio)
        else:
            max_days_score = 0.0

        # 平均修复天数 bonus (占总分20%)
        if avg_days > 0 and avg_days <= cfg["avg_days_bonus"]:
            avg_score = max_s * 0.2
        else:
            avg_score = 0.0

        # 当前水下惩罚
        underwater_penalty = 0.0
        if current_uw > cfg["current_underwater_penalty_days"]:
            underwater_penalty = -5.0

        score = max(0, max_days_score + avg_score + underwater_penalty)
        detail = f"最长修复={max_days}天, 平均修复={avg_days}天, 当前水下={current_uw}天"

        return DimensionScore(
            name="修复质量", raw_score=score, max_score=max_s,
            weighted=score, detail=detail,
        )

    # ── 维度4: 基金经理 (20%) ─────────────────────────────

    def _score_manager(self, info: Dict) -> DimensionScore:
        cfg = self.cfg["manager"]
        max_s = self.weights["manager"] * 100

        # 被动指数/ETF基金不评价经理（纯跟踪指数，无主动管理）
        fund_type = info.get("fund_type", "") or ""
        is_passive = any(k in fund_type for k in ["指数型", "ETF联接", "QDII-指数"])
        if is_passive:
            return DimensionScore(
                name="基金经理", raw_score=max_s, max_score=max_s,
                weighted=max_s, detail="被动指数基金，不评价经理",
            )

        mi = info.get("manager_info", {}) or {}
        mgr_xirr = mi.get("avg_xirr") or mi.get("best_xirr") or 0
        tenure = mi.get("tenure_years", 0)
        recent_change = mi.get("recent_change", False)
        manager_count = mi.get("manager_count", 1)
        fund_count = mi.get("total_funds_managed", 1)

        # 经理复合XIRR (占总分60%)
        xirr_score = _linear_score(mgr_xirr, cfg["xirr_full"], cfg["xirr_min"], max_s * 0.6)

        # 任职年限 (占总分20%)
        tenure_score = _linear_score(tenure, cfg["tenure_best"], cfg["tenure_min"], max_s * 0.2)

        # 基础分
        score = xirr_score + tenure_score

        detail = f"经理复合XIRR={mgr_xirr:.1f}%, 任职={tenure:.1f}年"

        # 惩罚项
        if recent_change:
            score += cfg["change_penalty"]
            detail += f", 近2年换过经理({cfg['change_penalty']})"
        if manager_count > 1:
            score += cfg["multi_manager_penalty"]
            detail += f", 多人共管({cfg['multi_manager_penalty']})"
        if fund_count > cfg["too_many_funds_threshold"]:
            score += cfg["too_many_funds_penalty"]
            detail += f", 在管{fund_count}只({cfg['too_many_funds_penalty']})"

        score = max(0, min(score, max_s))

        return DimensionScore(
            name="基金经理", raw_score=score, max_score=max_s,
            weighted=score, detail=detail,
        )

    # ── 维度5: 稳定性 (15%) ───────────────────────────────

    def _score_stability(self, info: Dict) -> DimensionScore:
        cfg = self.cfg["stability"]
        max_s = self.weights["stability"] * 100

        sharpe = info.get("sharpe", 0)
        if sharpe is None or (isinstance(sharpe, float) and sharpe != sharpe):
            sharpe = 0
        lose_ratio = info.get("losing_ratio")
        if lose_ratio is None:
            lose_ratio = 1.0

        sharpe_score = _linear_score(sharpe, cfg["sharpe_best"], cfg["sharpe_worst"], max_s * 0.5)
        lose_score = _linear_score_lower_better(
            lose_ratio, cfg["lose_ratio_best"], cfg["lose_ratio_worst"], max_s * 0.5
        )

        score = sharpe_score + lose_score
        detail = f"夏普={sharpe:.2f}, 亏损年占比={lose_ratio:.0%}"

        return DimensionScore(
            name="稳定性", raw_score=score, max_score=max_s,
            weighted=score, detail=detail,
        )

    # ── 主入口 ────────────────────────────────────────────

    def evaluate(self, fund_info: Dict) -> ScoreResult:
        """
        对单只基金做五维度打分。

        Args:
            fund_info: screener.screen_fund() 的输出，附加:
                       - recovery_days: dict (from calculate_recovery_days)
                       - manager_info: dict (from manager_index)

        Returns:
            ScoreResult
        """
        dims = [
            self._score_return(fund_info),
            self._score_risk(fund_info),
            self._score_recovery(fund_info),
            self._score_manager(fund_info),
            self._score_stability(fund_info),
        ]

        total = sum(d.weighted for d in dims)
        total = round(max(0, min(100, total)), 1)

        grades = self.cfg["grades"]
        if total >= grades["strong_buy"]:
            grade, label = "strong_buy", "强烈推荐"
        elif total >= grades["satellite"]:
            grade, label = "satellite", "可选(卫星)"
        elif total >= grades["watch"]:
            grade, label = "watch", "观察"
        else:
            grade, label = "exclude", "排除"

        return ScoreResult(
            score=total,
            grade=grade,
            grade_label=label,
            dimensions=dims,
            fund_code=fund_info.get("code", ""),
            fund_name=fund_info.get("name", ""),
        )

    def evaluate_all(self, fund_infos: List[Dict]) -> List[ScoreResult]:
        """批量打分，按总分降序"""
        results = [self.evaluate(info) for info in fund_infos]
        results.sort(key=lambda r: r.score, reverse=True)
        return results


# ── 全局索引缓存 ─────────────────────────────────────────────

_manager_index_cache: Optional[Dict] = None


def _get_manager_index() -> Dict:
    global _manager_index_cache
    if _manager_index_cache is None:
        from portfolio.optimizer.manager_index import _load_index, build_manager_index
        _manager_index_cache = _load_index()
        if not _manager_index_cache:
            from config import QDII_CANDIDATE_POOL
            fund_codes = set(QDII_CANDIDATE_POOL.keys())
            _manager_index_cache = build_manager_index(fund_filter=fund_codes)
    return _manager_index_cache


def evaluate_fund(fund_code: str, index: Dict = None, verbose: bool = True) -> ScoreResult:
    """
    便捷入口: 输入基金代码，输出五维度打分。

    自动完成: screen_fund → manager_index → ScoreModel.evaluate

    Args:
        fund_code: 6位基金代码
        index: 经理索引 (可选，不传则读缓存)
        verbose: 打印报告

    Returns:
        ScoreResult
    """
    from portfolio.optimizer.screener import screen_fund
    from portfolio.optimizer.manager_index import get_fund_manager_stats

    if index is None:
        index = _get_manager_index()

    # Step 1: 筛选获取基础指标
    info = screen_fund(fund_code, verbose=False)
    if "error" in info:
        return ScoreResult(
            score=0, grade="exclude", grade_label="数据不足",
            fund_code=fund_code, fund_name=info.get("error", ""),
        )

    # Step 2: 附加经理信息 (get_fund_manager_stats 自动补算缺失XIRR)
    mgr_stats = get_fund_manager_stats(fund_code, index, fund_xirr=info.get("xirr_5yr"))

    info["manager_info"] = {
        **mgr_stats,
        "tenure_years": info.get("age", 0),
        "recent_change": False,
        "total_funds_managed": len(index.get(
            (mgr_stats.get("managers") or [""])[0], {}
        ).get("funds", [])),
    }

    # Step 3: 打分
    model = ScoreModel()
    result = model.evaluate(info)

    if verbose:
        print_score_report([result])

    return result


def rank_funds(fund_codes: List[str] = None, index: Dict = None) -> List[ScoreResult]:
    """
    对一批基金打分排名。

    Args:
        fund_codes: 基金代码列表，默认=QDII_CANDIDATE_POOL
        index: 经理索引

    Returns:
        List[ScoreResult] 按总分降序
    """
    if fund_codes is None:
        from config import QDII_CANDIDATE_POOL
        fund_codes = list(QDII_CANDIDATE_POOL.keys())

    if index is None:
        index = _get_manager_index()

    infos = []
    for code in fund_codes:
        from portfolio.optimizer.screener import screen_fund
        from portfolio.optimizer.manager_index import get_fund_manager_stats

        info = screen_fund(code, verbose=False)
        if "error" in info:
            continue

        mgr_stats = get_fund_manager_stats(code, index, fund_xirr=info.get("xirr_5yr"))
        # find manager name for fund_count
        manager_name = (mgr_stats.get("managers") or [""])[0]
        info["manager_info"] = {
            **mgr_stats,
            "tenure_years": info.get("age", 0),
            "recent_change": False,
            "total_funds_managed": len(index.get(manager_name, {}).get("funds", [])),
        }
        infos.append(info)

    model = ScoreModel()
    return model.evaluate_all(infos)


def print_score_report(results: List[ScoreResult]):
    """打印打分报告"""
    sep = "=" * 100
    print(f"\n{sep}")
    print(f"  🎯 基金可选度打分排名")
    print(f"{sep}")

    header = f"  {'排名':<4} {'代码':<8} {'名称':<24} {'总分':>5} {'等级':<8} {'收益':>6} {'风险':>6} {'修复':>6} {'经理':>6} {'稳定':>6}"
    print(f"\n{header}")
    print(f"  {'-' * 90}")

    for i, r in enumerate(results):
        dims = {d.name: f'{d.weighted:.1f}' for d in r.dimensions}
        print(f"  {i+1:<4} {r.fund_code:<8} {r.fund_name:<24} {r.score:>5.1f} {r.grade_label:<8} "
              f"{dims.get('收益','-'):>6} {dims.get('风险','-'):>6} {dims.get('修复质量','-'):>6} "
              f"{dims.get('基金经理','-'):>6} {dims.get('稳定性','-'):>6}")

    print(f"\n{sep}")

    # 分类统计
    count = {
        "强烈推荐": sum(1 for r in results if r.grade == "strong_buy"),
        "可选(卫星)": sum(1 for r in results if r.grade == "satellite"),
        "观察": sum(1 for r in results if r.grade == "watch"),
        "排除": sum(1 for r in results if r.grade == "exclude"),
    }
    print(f"  统计: ", end="")
    for label, n in count.items():
        if n > 0:
            print(f"{label}={n} ", end="")
    print(f"\n{sep}\n")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        code = sys.argv[1].strip()
        evaluate_fund(code)
    else:
        # 默认评估 006373
        evaluate_fund("006373")
