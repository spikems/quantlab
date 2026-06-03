"""
基金筛选器 — 基于多维度指标过滤基金

筛选标准（可自定义）:
  - min_age:          基金最低成立年限（默认 5 年）
  - min_5yr_xirr:     近五年年化 XIRR 最低要求（默认 20%）
  - min_sharpe:       夏普比率最低要求（默认 1.0）
  - max_drawdown:     最大回撤上限（默认 -30%）
  - max_losing_ratio: 亏损年度占比上限（默认 0.25，即 < 1/4）
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from lib import data_fetcher
from lib.indicators import calculate_recovery_days
from portfolio.daily_backtest import simulate_daily_investment


# ── 数据补全（前向填充价格） ────────────────────────────────

def _safe_simulate(df: pd.DataFrame, daily_amount: float = 100,
                   start_date: Optional[str] = None,
                   end_date: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """带 fallback 的回测"""
    df = df[df["收盘"].notna() & (df["收盘"] > 0)]
    if len(df) < 50:
        return None
    return simulate_daily_investment(df, daily_amount, start_date, end_date)


# ── 年度收益计算 ───────────────────────────────────────────

def _calc_yearly_stats(df: pd.DataFrame) -> Tuple[Dict[int, float], int, float]:
    """
    计算基金各年度收益。

    Returns: (yearly_returns, losing_years, max_drawdown)
    """
    df = df.sort_values("日期").reset_index(drop=True)
    df["年份"] = df["日期"].dt.year
    yearly_returns = {}

    for year, group in df.groupby("年份"):
        if len(group) < 50:
            continue
        # 模拟该年每日定投
        r = _safe_simulate(group, 100)
        if r and r["total_invested"] > 0:
            yearly_returns[year] = r["total_return"]

    # 计算简单版 max drawdown（从价格序列）
    prices = df["收盘"].values
    peak = prices[0]
    max_dd = 0.0
    for p in prices:
        peak = max(peak, p)
        dd = (p - peak) / peak * 100
        max_dd = min(max_dd, dd)

    losing_years = sum(1 for v in yearly_returns.values() if v < 0)

    return yearly_returns, losing_years, max_dd


# ── 筛选条件 ───────────────────────────────────────────────

DEFAULT_CRITERIA = {
    "min_age": 5,           # 最低成立年限
    "min_5yr_xirr": 20,     # 近五年年化 XIRR >= 20%
    "min_sharpe": 1.0,      # 夏普比率 >= 1
    "max_drawdown": -30,    # 最大回撤 >= -30%（即不超过 30%）
    "max_losing_ratio": 0.25,  # 亏损年数占比 < 25%
}


# ── 单基金评估 ─────────────────────────────────────────────

def screen_fund(fund_code: str, criteria: Optional[Dict] = None,
                verbose: bool = False, cutoff_date: str = None) -> Dict[str, Any]:
    """
    对单只基金按标准打分。

    Args:
        fund_code: 基金代码
        criteria: 筛选标准
        verbose: 是否打印日志
        cutoff_date: 截止日期 (如 '2025-02-01')，仅使用此日期之前的数据

    Returns:
        dict with keys: code, name, age, xirr_5yr, sharpe, max_dd, losing_years,
                        losing_ratio, passes, failures, recovery_days, xirr_3yr_min
    """
    if criteria is None:
        criteria = DEFAULT_CRITERIA

    # 获取数据
    df, src = data_fetcher.get_fund_data(fund_code)
    if df is None:
        return {"code": fund_code, "error": "数据获取失败"}

    df = df.sort_values("日期").reset_index(drop=True)
    df["日期"] = pd.to_datetime(df["日期"])
    df["收盘"] = pd.to_numeric(df["收盘"], errors="coerce")
    df = df.dropna(subset=["收盘"])

    # 截止日期裁剪
    if cutoff_date:
        cutoff = pd.Timestamp(cutoff_date)
        df = df[df["日期"] <= cutoff].copy()
        if len(df) < 100:
            return {"code": fund_code, "error": f"截止{cutoff_date}后数据不足 ({len(df)} 条)"}
    else:
        cutoff = pd.Timestamp.now()

    if len(df) < 100:
        return {"code": fund_code, "error": f"数据不足 ({len(df)} 条)"}

    # 基本信息
    fund_start = df.iloc[0]["日期"]
    fund_end = df.iloc[-1]["日期"]
    age_years = (fund_end - fund_start).days / 365.25

    # 获取基金名称
    fund_type = ""
    try:
        import akshare as ak
        all_funds = ak.fund_name_em()
        match = all_funds[all_funds["基金代码"] == fund_code]
        fund_name = match.iloc[0]["基金简称"] if len(match) > 0 else ""
        fund_type = match.iloc[0]["基金类型"] if len(match) > 0 else ""
    except Exception:
        fund_name = ""

    # 近五年回测
    five_yr_ago = fund_end - pd.DateOffset(years=5)
    df_5yr = df[df["日期"] >= five_yr_ago].copy()
    r_5yr = _safe_simulate(df_5yr, 100) if len(df_5yr) >= 200 else None

    # 全程回测
    r_full = _safe_simulate(df, 100)

    # 年度统计
    yearly_returns, losing_years, max_dd = _calc_yearly_stats(df)
    total_years = len(yearly_returns)
    losing_ratio = losing_years / total_years if total_years > 0 else 1.0

    # Sharpe（近五年）
    sharpe = r_5yr["sharpe_ratio"] if r_5yr else 0

    # XIRR
    xirr_5yr = r_5yr["annual_return_xirr"] if r_5yr else 0
    xirr_full = r_full["annual_return_xirr"] if r_full else 0

    # 修复天数 (基于基金净值本身，而非定投组合市值)
    recovery_days = calculate_recovery_days(df["收盘"].values)

    # 3年滚动最低XIRR (步进1年)
    xirr_3yr_min = None
    if len(df) >= 3 * 252:
        three_yr = pd.DateOffset(years=3)
        step = pd.DateOffset(years=1)
        window_start = fund_start
        xirr_3yr_list = []
        while window_start + three_yr <= fund_end:
            window_end = window_start + three_yr
            df_window = df[(df["日期"] >= window_start) & (df["日期"] <= window_end)]
            if len(df_window) >= 400:
                r_window = _safe_simulate(df_window, 100)
                if r_window:
                    x = r_window.get("annual_return_xirr", np.nan)
                    if not np.isnan(x):
                        xirr_3yr_list.append(x)
            window_start += step
        if xirr_3yr_list:
            xirr_3yr_min = round(min(xirr_3yr_list), 2)

    # 逐项检查
    failures = []
    checks = {
        "成立年限 >= 5 年": age_years >= criteria["min_age"],
        "近五年 XIRR >= 20%": xirr_5yr >= criteria["min_5yr_xirr"] and not np.isnan(xirr_5yr),
        "夏普比率 >= 1": sharpe >= criteria["min_sharpe"] and not np.isnan(sharpe),
        "最大回撤 >= -30%": max_dd >= criteria["max_drawdown"],
        f"亏损年占比 < 25%": losing_ratio < criteria["max_losing_ratio"],
    }
    for label, passed in checks.items():
        if not passed:
            failures.append(label)

    result = {
        "code": fund_code,
        "name": fund_name,
        "fund_type": fund_type,
        "source": src,
        "age": round(age_years, 1),
        "data_range": f"{fund_start.strftime('%Y-%m-%d')} → {fund_end.strftime('%Y-%m-%d')}",
        "total_days": len(df),
        "xirr_5yr": round(xirr_5yr, 2),
        "xirr_full": round(xirr_full, 2),
        "xirr_3yr_min": xirr_3yr_min,
        "sharpe": round(sharpe, 2),
        "max_drawdown": round(max_dd, 2),
        "losing_years": losing_years,
        "total_years": total_years,
        "losing_ratio": round(losing_ratio, 2),
        "yearly_returns": yearly_returns,
        "recovery_days": recovery_days,
        "passes": len(failures) == 0,
        "failures": failures,
        "checks": {k: v for k, v in checks.items()},
    }

    return result


def screen_funds(fund_codes: List[str], criteria: Optional[Dict] = None,
                 verbose: bool = True) -> List[Dict[str, Any]]:
    """批量筛选基金"""
    results = []
    for code in fund_codes:
        r = screen_fund(code, criteria, verbose=False)
        if "error" not in r:
            results.append(r)
        elif verbose:
            print(f"  ⚠️ {code}: {r['error']}")

    results.sort(key=lambda r: r["xirr_5yr"], reverse=True)
    return results


# ── 筛选报告 ───────────────────────────────────────────────

def print_screen_report(results: List[Dict[str, Any]], criteria: Dict = None):
    """打印筛选报告"""
    if criteria is None:
        criteria = DEFAULT_CRITERIA

    passing = [r for r in results if r["passes"]]
    failing = [r for r in results if not r["passes"]]

    sep = "=" * 110
    print(f"\n{sep}")
    print(f"  🔍 基金筛选报告")
    print(f"  标准: 成立>=5年 | 近5年XIRR>=20% | 夏普>=1 | 回撤>=-30% | 亏损年<25%")
    print(f"{sep}")

    # ── 通过的基金 ──
    print(f"\n  ✅ 通过筛选 ({len(passing)}/{len(results)} 只):")
    if passing:
        print(f"  {'代码':<8} {'名称':<24} {'年限':>5} {'5年XIRR':>8} {'夏普':>6} {'回撤':>8} {'亏损年':>6}")
        print(f"  {'-' * 85}")
        for r in passing:
            print(f"  {r['code']:<8} {r['name']:<24} {r['age']:>4.1f}年 {r['xirr_5yr']:>7.2f}% {r['sharpe']:>5.2f} {r['max_drawdown']:>7.2f}% {r['losing_years']}/{r['total_years']}")
    else:
        print("  (无)")

    # ── 未通过的基金 ──
    print(f"\n  ❌ 未通过筛选 ({len(failing)}/{len(results)} 只):")
    if failing:
        print(f"  {'代码':<8} {'名称':<24} {'5年XIRR':>8} {'夏普':>6} {'回撤':>8} {'亏损年':>6}  {'未通过原因'}")
        print(f"  {'-' * 105}")
        for r in failing:
            reasons = ", ".join(r["failures"])
            print(f"  {r['code']:<8} {r['name']:<24} {r['xirr_5yr']:>7.2f}% {r['sharpe']:>5.2f} {r['max_drawdown']:>7.2f}% {r['losing_years']}/{r['total_years']}   🔴 {reasons}")

    print(f"\n{sep}")


# ── 对比当前持仓 ───────────────────────────────────────────

def audit_portfolio(fund_codes: List[str], fund_amounts: Dict[str, float] = None):
    """
    审查当前组合，标出不符合标准的基金，给出替换建议。
    """
    criteria = DEFAULT_CRITERIA
    results = screen_funds(fund_codes, criteria)

    print_screen_report(results, criteria)

    # 优化建议
    failing = [r for r in results if not r["passes"]]
    if not failing:
        print("\n  🎉 所有基金均通过筛选标准！")
        return results

    print(f"\n  💡 优化建议:")
    for r in failing:
        suggestions = []
        if f"成立年限 >= 5 年" in r["failures"]:
            suggestions.append(f"成立仅 {r['age']} 年，建议等满 5 年或换成同类老基金")
        if f"近五年 XIRR >= 20%" in r["failures"]:
            suggestions.append(f"5年XIRR仅 {r['xirr_5yr']}%，考虑换成同方向更强的基金")
        if f"夏普比率 >= 1" in r["failures"]:
            suggestions.append("夏普过低，风险调整后收益不足")
        if f"最大回撤 >= -30%" in r["failures"]:
            suggestions.append(f"最大回撤 {r['max_drawdown']}% 超过 -30%，波动过大")
        if f"亏损年占比 < 25%" in r["failures"]:
            suggestions.append(f"{r['total_years']} 年中有 {r['losing_years']} 年亏损，比例过高")

        print(f"\n  🔴 {r['code']} {r['name']}:")
        for s in suggestions:
            print(f"     → {s}")

    return results


# ── CLI ──────────────────────────────────────────────────────

def main():
    from portfolio.evaluator import BASELINE

    codes = [f["code"] for f in BASELINE]
    amounts = {f["code"]: f["amount"] for f in BASELINE}
    audit_portfolio(codes, amounts)


if __name__ == "__main__":
    main()
