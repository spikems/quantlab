"""
组合持仓视图 — 合并多个基金的定投回测结果
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Any, Optional
import pandas as pd
from lib import data_fetcher
from lib.indicators import calculate_sharpe_ratio, calculate_max_drawdown
from portfolio.daily_backtest import (
    simulate_daily_investment,
    _xirr_annual_return,
)
import numpy as np


def _compute_xirr_combined(
    daily_total: float, n_days: int, final_value: float, dates: np.ndarray,
) -> float:
    """组合 XIRR：每日总投入 -total，期末 +final_value"""
    cf = np.full(n_days + 1, -daily_total, dtype=np.float64)
    cf[-1] = final_value
    all_dates = np.append(dates, dates[-1])
    return _xirr_annual_return(cf, all_dates)


def portfolio_view(
    funds: List[Dict[str, Any]],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):
    """
    展示组合持仓视图。

    funds = [
        {"code": "006373", "name": "新兴消费", "amount": 100},
        {"code": "000834", "name": "混合基金", "amount": 500},
    ]
    """
    sep = "=" * 110
    sub = "-" * 110

    results = []
    daily_total = sum(f["amount"] for f in funds)

    print(f"{sep}")
    print(f"📊 组合持仓回测")
    print(f"{sep}")

    # 获取每个基金的数据
    for f in funds:
        code = f["code"]
        name = f.get("name", "")
        amount = f["amount"]

        print(f"📡 获取 {code} {name}...", end=" ")
        df, source = data_fetcher.get_fund_data(code)
        if df is None:
            print("❌ 失败")
            continue
        print(f"✓ {source}, {len(df)} 条")

        result = simulate_daily_investment(df, amount, start_date, end_date)
        if result:
            result["fund_code"] = code
            result["fund_name"] = name
            result["source"] = source
            results.append(result)

    if not results:
        print("❌ 无有效数据")
        return

    # ── 打印各基金明细 ──
    print(f"\n{sub}")
    print(f"{'基金':<12} {'名称':<12} {'每日':>8} {'投入':>12} {'市值':>14} {'收益':>12} {'XIRR':>8} {'回撤':>8}")
    print(sub)

    total_invested = 0
    total_value = 0

    for r in results:
        print(
            f"{r['fund_code']:<12} "
            f"{r.get('fund_name', ''):<12} "
            f"¥{r['daily_amount']:>6,.0f}  "
            f"¥{r['total_invested']:>10,.0f}  "
            f"¥{r['final_value']:>12,.0f}  "
            f"{r['total_return']:>7.1f}%  "
            f"{r['annual_return_xirr']:>7.2f}% "
            f"{r['max_drawdown']:>7.2f}%"
        )
        total_invested += r["total_invested"]
        total_value += r["final_value"]

    # ── 组合汇总 ──
    total_profit = total_value - total_invested
    total_return = (total_profit / total_invested * 100) if total_invested > 0 else 0

    # 组合 XIRR：对齐两个基金的时间轴，构建每日总现金流
    # 获取各基金的日数据
    fund_dfs = {}
    all_dates = set()
    for f in funds:
        df, _ = data_fetcher.get_fund_data(f["code"])
        if df is not None:
            df = df.sort_values("日期").set_index("日期")
            fund_dfs[f["code"]] = df
            all_dates.update(df.index)

    all_dates = sorted(all_dates)
    cf_daily_total = []
    cf_dates_arr = []

    for d in all_dates:
        day_total = 0.0
        for f in funds:
            code = f["code"]
            if code in fund_dfs and d in fund_dfs[code].index:
                day_total += f["amount"]
        if day_total > 0:
            cf_daily_total.append(-day_total)
            cf_dates_arr.append(np.datetime64(d))

    if cf_daily_total:
        cf_daily_total.append(total_value)
        cf_dates_arr.append(np.datetime64(all_dates[-1]))
        combo_xirr = _xirr_annual_return(
            np.array(cf_daily_total, dtype=np.float64),
            np.array(cf_dates_arr),
        )
    else:
        combo_xirr = float("nan")

    # 市值加权 XIRR（更直观的参考值）
    weighted_xirr = sum(
        r["annual_return_xirr"] * r["final_value"] for r in results
    ) / total_value if total_value > 0 else 0

    # 组合回撤（各基金回撤的加权平均，近似）
    weighted_dd = sum(
        r["max_drawdown"] * r["total_invested"] for r in results
    ) / total_invested if total_invested > 0 else 0

    print(f"\n{sep}")
    print(f"📊 组合汇总")
    print(f"{sep}")
    print(f"  每日总投入:    ¥{daily_total:,.0f}")
    print(f"  累计总投入:    ¥{total_invested:,.0f}")
    print(f"  期末总市值:    ¥{total_value:,.0f}")
    print(f"  累计总收益:    ¥{total_profit:,.0f}")
    print(f"  总收益率:      {total_return:.2f}%")
    print(f"  组合 XIRR (现金流):  {combo_xirr:.2f}%")
    print(f"  组合 XIRR (市值加权): {weighted_xirr:.2f}%")
    print(f"  加权平均回撤:  {weighted_dd:.2f}%")

    # ── 资产配置比例 ──
    print(f"\n  当前市值占比:")
    for r in results:
        pct = r["final_value"] / total_value * 100 if total_value > 0 else 0
        print(
            f"    {r['fund_code']} {r.get('fund_name', ''):<12} "
            f"¥{r['final_value']:>12,.0f}  ({pct:.1f}%)"
        )

    # ── 各基金周期 ──
    print(f"\n  回测周期:")
    for r in results:
        print(f"    {r['fund_code']}: {r['start_date']} → {r['end_date']} ({r['trading_days']} 天)")

    print(sep)

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="组合持仓回测")
    parser.add_argument("--start", type=str, default=None, help="开始日期")
    parser.add_argument("--end", type=str, default=None, help="结束日期")
    args = parser.parse_args()

    funds = [
        {"code": "006373", "name": "国富全球科技互联", "amount": 100},
        {"code": "000834", "name": "大成纳斯达克100", "amount": 500},
        {"code": "007721", "name": "天弘标普500", "amount": 100},
        {"code": "012733", "name": "易方达人工智能主题", "amount": 100},
        {"code": "005698", "name": "华夏全球科技先锋", "amount": 200},
        {"code": "017730", "name": "嘉实全球产业升级", "amount": 100},
        {"code": "000218", "name": "国泰黄金ETF联接", "amount": 50},
        {"code": "270023", "name": "广发全球精选股票", "amount": 100},
        {"code": "008072", "name": "景顺创业板综指增强", "amount": 100},
        {"code": "003949", "name": "兴全稳泰债券A", "amount": 100},
        {"code": "012920", "name": "易方达全球成长精选", "amount": 100},
        {"code": "013402", "name": "华夏恒生科技ETF", "amount": 100},
        {"code": "010011", "name": "景顺景颐招利债券A", "amount": 100},
        {"code": "014678", "name": "永赢添添悦混合A", "amount": 100},
    ]

    portfolio_view(funds, args.start, args.end)


if __name__ == "__main__":
    main()
