"""
年度 Top-5 五维打分轮动回测

每年末用五维度打分模型评估候选池，选 Top-5 等权持有 1 年，
次年换仓。对比等权基准和纳指基准。

用法:
    python strategies/top5_annual_backtest.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from config import QDII_CANDIDATE_POOL
from portfolio.optimizer.screener import screen_fund, _safe_simulate
from portfolio.optimizer.scoring_model import ScoreModel
from portfolio.optimizer.manager_index import (
    build_manager_index, get_fund_manager_stats, _load_index,
)
from lib import data_fetcher

# ── 回测参数 ──────────────────────────────────────────────────

START_YEAR = 2019
END_YEAR = 2025
INVEST_PER_YEAR = 100000
PURCHASE_FEE = 0.0015
REDEMPTION_FEE = 0.005


@dataclass
class AnnualResult:
    year: int
    top5: List[Tuple[str, str, float]]
    portfolio_return: float
    benchmark_return: float
    nasdaq_return: float


# ── 数据预缓存 ──────────────────────────────────────────────────

def _prefetch_all_data(codes: List[str], verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """预取所有基金的完整净值数据，避免重复 API 调用"""
    cache = {}
    for i, code in enumerate(codes):
        df, src = data_fetcher.get_fund_data(code)
        if df is not None:
            df = df.sort_values("日期").reset_index(drop=True)
            df["日期"] = pd.to_datetime(df["日期"])
            df["收盘"] = pd.to_numeric(df["收盘"], errors="coerce")
            df = df.dropna(subset=["收盘"])
            cache[code] = df
        if verbose and (i + 1) % 10 == 0:
            print(f"  预缓存: {i+1}/{len(codes)}")
        if src:
            time.sleep(0.3)  # API 友好
    if verbose:
        print(f"  预缓存完成: {len(cache)}/{len(codes)} 只基金")
    return cache


def _get_df_slice(nav_cache: Dict, code: str, cutoff: str = None,
                  start: str = None, end: str = None) -> Optional[pd.DataFrame]:
    """从缓存中按日期切片"""
    df = nav_cache.get(code)
    if df is None:
        return None
    df = df.copy()
    if cutoff:
        cutoff_dt = pd.Timestamp(cutoff)
        df = df[df["日期"] <= cutoff_dt]
    if start:
        df = df[df["日期"] >= pd.Timestamp(start)]
    if end:
        df = df[df["日期"] <= pd.Timestamp(end)]
    return df if len(df) > 0 else None


# ── 替代 screen_fund 的离线版本 ──────────────────────────────────

def _screen_fund_cached(code: str, nav_cache: Dict, cutoff_date: str = None) -> Dict:
    """用预缓存数据替代 screen_fund，避免 API 调用"""
    df = _get_df_slice(nav_cache, code, cutoff=cutoff_date)
    if df is None or len(df) < 100:
        return {"code": code, "error": "数据不足"}

    fund_start = df.iloc[0]["日期"]
    fund_end = df.iloc[-1]["日期"]
    age_years = (fund_end - fund_start).days / 365.25

    fund_name = nav_cache.get(f"_name_" + code, "")

    # 五年窗口
    five_yr_ago = fund_end - pd.DateOffset(years=5)
    df_5yr = df[df["日期"] >= five_yr_ago]
    r_5yr = _safe_simulate(df_5yr, 100) if len(df_5yr) >= 200 else None
    r_full = _safe_simulate(df, 100)

    # 年度统计
    from portfolio.optimizer.screener import _calc_yearly_stats
    yearly_returns, losing_years, max_dd = _calc_yearly_stats(df)
    total_years = len(yearly_returns)
    losing_ratio = losing_years / total_years if total_years > 0 else 1.0

    sharpe = r_5yr["sharpe_ratio"] if r_5yr else 0
    xirr_5yr = r_5yr["annual_return_xirr"] if r_5yr else 0
    xirr_full = r_full["annual_return_xirr"] if r_full else 0

    # 修复天数
    from lib.indicators import calculate_recovery_days
    recovery_days = {}
    if r_full and "daily_values" in r_full:
        recovery_days = calculate_recovery_days(r_full["daily_values"])

    # 3年滚动最低XIRR
    xirr_3yr_min = None
    if len(df) >= 3 * 252:
        three_yr = pd.DateOffset(years=3)
        step = pd.DateOffset(years=1)
        ws = fund_start
        vals = []
        while ws + three_yr <= fund_end:
            we = ws + three_yr
            dw = df[(df["日期"] >= ws) & (df["日期"] <= we)]
            if len(dw) >= 400:
                rw = _safe_simulate(dw, 100)
                if rw:
                    x = rw.get("annual_return_xirr", np.nan)
                    if not np.isnan(x):
                        vals.append(x)
            ws += step
        if vals:
            xirr_3yr_min = round(min(vals), 2)

    return {
        "code": code, "name": fund_name,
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
    }


def _compute_return_cached(code: str, nav_cache: Dict, start: str, end: str) -> Optional[float]:
    """用缓存数据计算区间定投收益"""
    df = _get_df_slice(nav_cache, code, start=start, end=end)
    if df is None or len(df) < 50:
        return None
    daily_amt = INVEST_PER_YEAR / 250
    r = _safe_simulate(df, daily_amt, start, end)
    if r and r.get("total_invested", 0) > 0:
        return r["total_return"] / 100.0  # _safe_simulate 返回百分数, 转小数
    return None


# ── 主回测 ──────────────────────────────────────────────────────

def run_annual_top5_backtest(
    candidate_pool: Dict[str, str] = None,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    verbose: bool = True,
) -> List[AnnualResult]:
    if candidate_pool is None:
        candidate_pool = QDII_CANDIDATE_POOL

    codes = list(candidate_pool.keys())

    # Phase 1: 预缓存所有净值数据
    if verbose:
        print(f"Phase 1: 预缓存 {len(codes)} 只基金净值数据...")
    nav_cache = _prefetch_all_data(codes)
    # 附上基金名称
    for code, name in candidate_pool.items():
        nav_cache["_name_" + code] = name

    # Phase 2: 构建经理索引
    if verbose:
        print("Phase 2: 构建经理索引...")
    index = _load_index()
    if not index:
        index = build_manager_index(fund_filter=set(codes))

    model = ScoreModel()
    results = []

    for year in range(start_year, end_year + 1):
        cutoff = f"{year}-12-31"
        hold_start = f"{year+1}-01-01"
        hold_end = f"{year+1}-12-31"

        if verbose:
            print(f"\n{'='*60}")
            print(f"  {year} 末评估 → {year+1} 年持有")
            print(f"{'='*60}")

        # Step 1: 评估所有候选基金
        scored = []
        for code, name in candidate_pool.items():
            info = _screen_fund_cached(code, nav_cache, cutoff_date=cutoff)
            if "error" in info:
                continue
            if info.get("age", 0) < 3:
                continue

            mgr_stats = get_fund_manager_stats(code, index, fund_xirr=info.get("xirr_5yr"))
            manager_name = (mgr_stats.get("managers") or [""])[0]
            info["manager_info"] = {
                **mgr_stats,
                "tenure_years": info.get("age", 0),
                "recent_change": False,
                "total_funds_managed": len(index.get(manager_name, {}).get("funds", [])),
            }

            result = model.evaluate(info)
            scored.append((code, name, info, result))

        scored.sort(key=lambda x: x[3].score, reverse=True)
        top5 = scored[:5]

        if verbose:
            print(f"\n  Top-5 持仓:")
            for i, (code, name, info, result) in enumerate(top5):
                print(f"  {i+1}. {code} {name:<32} {result.score:.1f}分 [{result.grade_label}]")
                print(f"      XIRR={info['xirr_5yr']:.1f}%  DD={info['max_drawdown']:.1f}%  "
                      f"Sharpe={info['sharpe']:.2f}  修复={info['recovery_days'].get('max_recovery_days',0)}天")

        # Step 2: 计算来年收益
        fund_returns = []
        if verbose:
            print(f"\n  {year+1}年实际收益:")
        for code, name, info, _ in top5:
            ret = _compute_return_cached(code, nav_cache, hold_start, hold_end)
            if ret is not None:
                fund_returns.append(ret)
                if verbose:
                    print(f"    {code} {name:<32} {ret*100:+.1f}%")
            elif verbose:
                print(f"    {code} {name:<32} 数据不足")

        portfolio_ret = np.mean(fund_returns) if fund_returns else 0.0

        # 基准
        bench_returns = []
        for code in codes:
            ret = _compute_return_cached(code, nav_cache, hold_start, hold_end)
            if ret is not None:
                bench_returns.append(ret)
        benchmark_ret = np.mean(bench_returns) if bench_returns else 0.0
        nasdaq_ret = _compute_return_cached("000834", nav_cache, hold_start, hold_end) or 0.0

        results.append(AnnualResult(
            year=year,
            top5=[(c, n, r.score) for c, n, _, r in top5],
            portfolio_return=portfolio_ret * (1 - PURCHASE_FEE - REDEMPTION_FEE),
            benchmark_return=benchmark_ret,
            nasdaq_return=nasdaq_ret,
        ))

        if verbose:
            print(f"\n  {year+1}年小结: Top5={portfolio_ret*100:+.1f}%  "
                  f"基准={benchmark_ret*100:+.1f}%  纳指={nasdaq_ret*100:+.1f}%")

    # ── 汇总 ──
    if verbose and results:
        print(f"\n{'='*80}")
        print(f"  回测汇总 ({start_year}末-{end_year+1}年, {len(results)}轮)")
        print(f"{'='*80}")

        portfolio_rets = [r.portfolio_return for r in results]
        benchmark_rets = [r.benchmark_return for r in results]
        nasdaq_rets = [r.nasdaq_return for r in results]

        port_cum = np.prod([1 + r for r in portfolio_rets])
        bench_cum = np.prod([1 + r for r in benchmark_rets])
        nas_cum = np.prod([1 + r for r in nasdaq_rets])

        n_years = len(results)
        port_ann = port_cum ** (1 / n_years) - 1
        bench_ann = bench_cum ** (1 / n_years) - 1
        nas_ann = nas_cum ** (1 / n_years) - 1

        wins_vs_bench = sum(1 for p, b in zip(portfolio_rets, benchmark_rets) if p > b)
        wins_vs_nasdaq = sum(1 for p, n in zip(portfolio_rets, nasdaq_rets) if p > n)

        # Max DD of the strategy
        cum_ret = 1.0
        peak = 1.0
        max_dd = 0.0
        for r in portfolio_rets:
            cum_ret *= (1 + r)
            peak = max(peak, cum_ret)
            dd = (cum_ret - peak) / peak
            max_dd = min(max_dd, dd)

        print(f"\n  {'指标':<20} {'Top-5组合':>12} {'等权基准':>12} {'纳指基准':>12}")
        print(f"  {'-'*56}")
        print(f"  {'累计收益':<20} {port_cum-1:>11.1%} {bench_cum-1:>11.1%} {nas_cum-1:>11.1%}")
        print(f"  {'年化收益':<20} {port_ann:>11.1%} {bench_ann:>11.1%} {nas_ann:>11.1%}")
        print(f"  {'最大回撤':<20} {max_dd:>11.1%}")
        print(f"  {'胜率 vs 等权基准':<20} {wins_vs_bench}/{n_years} ({wins_vs_bench/n_years:.0%})")
        print(f"  {'胜率 vs 纳指基准':<20} {wins_vs_nasdaq}/{n_years} ({wins_vs_nasdaq/n_years:.0%})")

        print(f"\n  {'持有年':<6} {'Top-5组合':>10} {'等权基准':>10} {'纳指基准':>10} {'超额(vs基准)':>12} {'Top-5选基'}")
        print(f"  {'-'*80}")
        for r in results:
            excess = r.portfolio_return - r.benchmark_return
            picks = ", ".join([c for c, n, _ in r.top5])
            print(f"  {r.year+1:<6} {r.portfolio_return:>9.1%} {r.benchmark_return:>9.1%} "
                  f"{r.nasdaq_return:>9.1%} {excess:>+11.1%}   {picks}")

    return results


if __name__ == "__main__":
    run_annual_top5_backtest()
