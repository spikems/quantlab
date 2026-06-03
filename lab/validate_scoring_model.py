"""
打分模型验证: 2025年2月/3月选基 → 持有1年效果回测

核心问题: 打分模型选出的基金, 持有1年后的实际表现如何?

方法:
  1. 以 2025-02-01 为截止日, 对 QDII 候选池逐只打分
  2. 计算每只基金从 2025-02-01 到 2026-02-01 的实际持有收益
  3. 对比: 高分段基金 vs 低分段基金的 1年实际收益
  4. 对 2025-03-01 重复同样操作
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from config import QDII_CANDIDATE_POOL, MONTHLY_REQUEST_DELAY
from lib import data_fetcher
from portfolio.optimizer.screener import screen_fund
from portfolio.optimizer.scoring_model import ScoreModel, ScoreResult
from portfolio.optimizer.manager_index import build_manager_index, get_fund_manager_stats


@dataclass
class ValidationResult:
    code: str
    name: str
    score: float
    grade: str
    xirr_5yr: float
    max_dd: float
    sharpe: float
    forward_return_1yr: Optional[float]  # 持有一年实际收益
    forward_dates: str = ""  # 持有区间


def get_forward_return(fund_code: str, buy_date: str, hold_months: int = 12) -> Optional[Tuple[float, str]]:
    """
    计算从 buy_date 买入, 持有 hold_months 个月的实际收益。

    使用基金净值变化: 买入日净值 → 卖出日净值。
    如果买入日非交易日, 取最近交易日。

    Returns:
        (return_pct, "buy_date → sell_date") or None
    """
    df, _ = data_fetcher.get_fund_data(fund_code)
    if df is None:
        return None

    df = df.sort_values("日期").reset_index(drop=True)
    df["日期"] = pd.to_datetime(df["日期"])

    buy_dt = pd.Timestamp(buy_date)
    sell_dt = buy_dt + pd.DateOffset(months=hold_months)

    # 买入日最近交易日的净值
    df_before = df[df["日期"] <= buy_dt]
    if len(df_before) == 0:
        return None
    buy_price = float(df_before.iloc[-1]["收盘"])
    buy_actual_date = df_before.iloc[-1]["日期"]

    # 卖出日最近交易日的净值
    df_after = df[df["日期"] <= sell_dt]
    if len(df_after) == 0 or df_after.iloc[-1]["日期"] <= buy_actual_date:
        return None
    sell_price = float(df_after.iloc[-1]["收盘"])
    sell_actual_date = df_after.iloc[-1]["日期"]

    if buy_price <= 0:
        return None

    ret = (sell_price / buy_price - 1) * 100
    date_range = f"{buy_actual_date.strftime('%Y-%m-%d')}→{sell_actual_date.strftime('%Y-%m-%d')}"
    return ret, date_range


def run_validation(cutoff_date: str, top_n: int = 20) -> List[ValidationResult]:
    """
    以 cutoff_date 为截止日打分, 计算持有1年前瞻收益。
    """
    print(f"\n{'='*80}")
    print(f"  🔬 验证: 截止 {cutoff_date} 打分 → 持有1年效果")
    print(f"{'='*80}")

    # 构建经理索引 (仅计算候选池内基金, 大幅加速)
    print("构建经理索引(仅候选池)...")
    pool_codes = set(QDII_CANDIDATE_POOL.keys())
    index = build_manager_index(fund_filter=pool_codes)

    # 逐只基金打分
    results = []
    codes = list(QDII_CANDIDATE_POOL.keys())

    for i, code in enumerate(codes):
        print(f"\r  [{i+1}/{len(codes)}] {code} {QDII_CANDIDATE_POOL[code]}...", end="", flush=True)

        # 以 cutoff_date 为截止日做筛选
        info = screen_fund(code, cutoff_date=cutoff_date, verbose=False)
        if "error" in info:
            continue

        # 补充经理信息
        manager_stats = get_fund_manager_stats(code, index)
        info["manager_info"] = {
            **manager_stats,
            "tenure_years": min(info.get("age", 0), 5),  # 近似: 基金年龄为最大任职年限
            "recent_change": False,
            "total_funds_managed": 1,
        }
        # 更精确的 tenure: 从 index 中找经理在管的其他基金
        for mgr_name in manager_stats.get("managers", []):
            entry = index.get(mgr_name, {})
            fund_count = len(entry.get("funds", []))
            info["manager_info"]["total_funds_managed"] = max(
                info["manager_info"]["total_funds_managed"], fund_count
            )

        # 打分
        model = ScoreModel()
        score_result = model.evaluate(info)

        # 计算前瞻1年收益
        fwd = get_forward_return(code, cutoff_date, hold_months=12)

        results.append(ValidationResult(
            code=code,
            name=QDII_CANDIDATE_POOL.get(code, info.get("name", "")),
            score=score_result.score,
            grade=score_result.grade_label,
            xirr_5yr=info.get("xirr_5yr", 0),
            max_dd=info.get("max_drawdown", 0),
            sharpe=info.get("sharpe", 0),
            forward_return_1yr=fwd[0] if fwd else None,
            forward_dates=fwd[1] if fwd else "",
        ))

        time.sleep(MONTHLY_REQUEST_DELAY * 0.5)

    print()  # newline

    # 按总分降序
    results.sort(key=lambda r: r.score, reverse=True)

    return results


def print_validation_report(results: List[ValidationResult], cutoff_date: str):
    """打印验证报告"""

    sep = "=" * 110
    print(f"\n{sep}")
    print(f"  📊 验证报告: 截止 {cutoff_date} 打分 → 持有1年实际收益")
    print(f"{sep}")

    # 表头
    print(f"\n  {'排名':<4} {'代码':<8} {'名称':<22} {'得分':>5} {'等级':<8} "
          f"{'5Y XIRR':>8} {'回撤':>7} {'夏普':>5} {'持有1年':>9} {'持有区间'}")
    print(f"  {'-' * 106}")

    valid_results = [r for r in results if r.forward_return_1yr is not None]
    n = min(30, len(valid_results))

    for i, r in enumerate(valid_results[:n]):
        fwd_str = f"{r.forward_return_1yr:+.2f}%" if r.forward_return_1yr else "N/A"
        print(f"  {i+1:<4} {r.code:<8} {r.name:<22} {r.score:>5.1f} {r.grade:<8} "
              f"{r.xirr_5yr:>7.2f}% {r.max_dd:>6.2f}% {r.sharpe:>5.2f} "
              f"{fwd_str:>9}  {r.forward_dates}")

    # ── 分组统计 ──
    print(f"\n{'─' * 80}")
    print("  📈 分组统计: 得分 vs 实际持有收益")

    strong = [r for r in valid_results if r.grade == "强烈推荐"]
    satellite = [r for r in valid_results if r.grade == "可选(卫星)"]
    watch = [r for r in valid_results if r.grade == "观察"]
    excluded = [r for r in valid_results if r.grade == "排除"]

    for label, group in [("强烈推荐(≥70)", strong), ("可选(50-69)", satellite),
                          ("观察(35-49)", watch), ("排除(<35)", excluded)]:
        if group:
            returns = [r.forward_return_1yr for r in group if r.forward_return_1yr is not None]
            scores = [r.score for r in group]
            if returns:
                print(f"  {label:<14}: {len(group)}只, 平均得分={np.mean(scores):.1f}, "
                      f"持有1年: 均值={np.mean(returns):+.2f}%, "
                      f"中位={np.median(returns):+.2f}%, "
                      f"胜率={sum(1 for r in returns if r>0)/len(returns)*100:.0f}%")

    # ── 相关性 ──
    scores_arr = np.array([r.score for r in valid_results])
    returns_arr = np.array([r.forward_return_1yr for r in valid_results
                           if r.forward_return_1yr is not None])
    # 对齐
    min_len = min(len(scores_arr), len(returns_arr))
    if min_len > 3:
        corr = np.corrcoef(scores_arr[:min_len], returns_arr[:min_len])[0, 1]
        print(f"\n  📊 得分-收益 相关系数: {corr:.3f} "
              f"({'正相关 ✓' if corr > 0.2 else '弱相关' if corr > 0 else '负相关 ✗'})")

    # ── Top5 vs Bottom5 ──
    if len(valid_results) >= 10:
        top5 = valid_results[:5]
        bot5 = valid_results[-5:]
        top5_ret = np.mean([r.forward_return_1yr for r in top5 if r.forward_return_1yr])
        bot5_ret = np.mean([r.forward_return_1yr for r in bot5 if r.forward_return_1yr])
        print(f"  Top-5 平均持有收益: {top5_ret:+.2f}%")
        print(f"  Bottom-5 平均持有收益: {bot5_ret:+.2f}%")
        spread = top5_ret - bot5_ret
        print(f"  多空收益差: {spread:+.2f}% {'✓ 有效' if spread > 5 else '  无明显区分'}")

    print(f"\n{sep}\n")

    # ── 返回有前向收益的结果供进一步分析 ──
    return valid_results


def main():
    for cutoff in ["2025-02-01", "2025-03-01"]:
        results = run_validation(cutoff)
        print_validation_report(results, cutoff)

    print("\n✅ 验证完成")


if __name__ == "__main__":
    main()
