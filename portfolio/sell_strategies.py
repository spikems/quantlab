"""
定投卖出策略回测 — 对比不同止盈方法的效果

支持策略：
  - buy_and_hold: 只买不卖（基准）
  - profit_target: 总收益达 X% 全部卖出，重新开始
  - trailing_stop: 从最高点回撤 X% 卖出
  - ma_cross: 跌破 N 日均线卖出
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from lib import data_fetcher
from lib.indicators import calculate_sharpe_ratio, calculate_max_drawdown


# ── XIRR ───────────────────────────────────────────────────────


def _xirr_npv(rate: float, cashflows: np.ndarray, years: np.ndarray) -> float:
    return np.sum(cashflows / (1 + rate) ** years)


def _calc_xirr(cashflows: np.ndarray, dates: np.ndarray) -> float:
    """二分查找 XIRR"""
    if len(cashflows) < 2:
        return 0.0
    days = (dates - dates[0]).astype("timedelta64[D]").astype(np.float64)
    years = days / 365.0
    lo, hi = -0.99, 10.0
    if _xirr_npv(lo, cashflows, years) * _xirr_npv(hi, cashflows, years) > 0:
        return float(np.nan)
    for _ in range(200):
        mid = (lo + hi) / 2
        if abs(_xirr_npv(mid, cashflows, years)) < 0.01:
            return float(mid * 100)
        if _xirr_npv(mid, cashflows, years) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-8:
            return float(mid * 100)
    return float(mid * 100)


# ── 策略实现 ──────────────────────────────────────────────────


def backtest_buy_and_hold(
    df: pd.DataFrame, daily_amount: float = 100,
) -> Dict[str, Any]:
    """基准策略：只买不卖"""
    shares = 0.0
    invested = 0.0
    daily_values: List[float] = []
    cf_list: List[float] = []
    cf_dates: List[np.datetime64] = []

    for _, row in df.iterrows():
        price = float(row["收盘"])
        shares += daily_amount / price
        invested += daily_amount
        daily_values.append(shares * price)
        cf_list.append(-daily_amount)
        cf_dates.append(np.datetime64(row["日期"]))

    final_value = shares * float(df.iloc[-1]["收盘"])
    cf_list.append(final_value)
    cf_dates.append(np.datetime64(df.iloc[-1]["日期"]))

    return _build_result(
        df, daily_amount, invested, final_value, daily_values,
        np.array(cf_list), np.array(cf_dates), sells=0
    )


def backtest_profit_target(
    df: pd.DataFrame,
    daily_amount: float = 100,
    target_return: float = 0.30,
) -> Dict[str, Any]:
    """
    固定止盈策略：
    当累计收益达 target_return (如 30%) 时，全部卖出。
    卖出后资金回到现金池，用现金池继续每日定投。
    """
    shares = 0.0
    invested_since_sell = 0.0  # 本轮已投入的外部资金
    total_invested = 0.0        # 总外部投入
    cash = 0.0                  # 卖出后持有的现金（本金+利润）
    sell_count = 0
    daily_values: List[float] = []
    cf_list: List[float] = []
    cf_dates: List[np.datetime64] = []

    for _, row in df.iterrows():
        price = float(row["收盘"])
        date = row["日期"]

        # 每日从外部投入 daily_amount，优先用现金支付
        # 简化：每日外部投入 daily_amount 是固定的，现金池仅来自卖出
        shares += daily_amount / price
        invested_since_sell += daily_amount
        total_invested += daily_amount
        cf_list.append(-daily_amount)
        cf_dates.append(np.datetime64(date))

        current_value = shares * price
        daily_values.append(current_value + cash)

        # 检查止盈
        if invested_since_sell > 0:
            profit_rate = (current_value - invested_since_sell) / invested_since_sell
            if profit_rate >= target_return:
                # 卖出全部，资金进入现金池
                cash += current_value
                cf_list.append(current_value)
                cf_dates.append(np.datetime64(date))
                shares = 0.0
                invested_since_sell = 0.0
                sell_count += 1

    # 期末市值 = 持仓 + 现金
    final_value = shares * float(df.iloc[-1]["收盘"]) + cash
    cf_list.append(final_value)
    cf_dates.append(np.datetime64(df.iloc[-1]["日期"]))

    xirr = _compute_xirr_from_external(
        daily_amount, len(df), final_value,
        df["日期"].to_numpy(dtype="datetime64[D]"),
    )
    return _build_result(
        df, daily_amount, total_invested, final_value, daily_values,
        np.array(cf_list), np.array(cf_dates), sells=sell_count,
        xirr_override=xirr,
    )


def backtest_trailing_stop(
    df: pd.DataFrame,
    daily_amount: float = 100,
    drawdown_threshold: float = 0.15,
) -> Dict[str, Any]:
    """
    移动止盈/回撤止盈：
    从持仓最高市值回撤 drawdown_threshold (如 15%) 时全部卖出。
    卖出后资金回到现金池，继续每日定投。
    """
    shares = 0.0
    invested_since_sell = 0.0
    total_invested = 0.0
    cash = 0.0                  # 卖出后持有的现金
    peak_value = 0.0            # 本轮持仓最高市值
    sell_count = 0
    daily_values: List[float] = []
    cf_list: List[float] = []
    cf_dates: List[np.datetime64] = []

    for _, row in df.iterrows():
        price = float(row["收盘"])
        date = row["日期"]

        shares += daily_amount / price
        invested_since_sell += daily_amount
        total_invested += daily_amount
        cf_list.append(-daily_amount)
        cf_dates.append(np.datetime64(date))

        current_value = shares * price
        peak_value = max(peak_value, current_value)
        daily_values.append(current_value + cash)

        # 从最高点回撤超过阈值 → 卖出
        if peak_value > 0 and shares > 0:
            dd = (current_value - peak_value) / peak_value
            if dd <= -drawdown_threshold:
                cash += current_value
                cf_list.append(current_value)
                cf_dates.append(np.datetime64(date))
                shares = 0.0
                invested_since_sell = 0.0
                peak_value = 0.0
                sell_count += 1

    final_value = shares * float(df.iloc[-1]["收盘"]) + cash
    cf_list.append(final_value)
    cf_dates.append(np.datetime64(df.iloc[-1]["日期"]))

    xirr = _compute_xirr_from_external(
        daily_amount, len(df), final_value,
        df["日期"].to_numpy(dtype="datetime64[D]"),
    )
    return _build_result(
        df, daily_amount, total_invested, final_value, daily_values,
        np.array(cf_list), np.array(cf_dates), sells=sell_count,
        xirr_override=xirr,
    )


def backtest_ma_cross(
    df: pd.DataFrame,
    daily_amount: float = 100,
    ma_period: int = 60,
) -> Dict[str, Any]:
    """
    均线止盈：当日收盘价跌破 N 日均线时卖出，站回均线时恢复买入。
    空仓期间每日定投金额积累为现金，站回均线时一次性买入。
    """
    df = df.copy()
    df["MA"] = df["收盘"].rolling(window=ma_period).mean()

    shares = 0.0
    in_market = True
    daily_values: List[float] = []
    cf_list: List[float] = []
    cf_dates: List[np.datetime64] = []
    cash = 0.0
    external_invested = 0.0  # 实际外部投入
    sell_count = 0

    for _, row in df.iterrows():
        price = float(row["收盘"])
        date = row["日期"]
        ma = row["MA"]

        # 每日固定从外部投入
        external_invested += daily_amount

        if pd.isna(ma):
            shares += daily_amount / price
            cf_list.append(-daily_amount)
            cf_dates.append(np.datetime64(date))
        elif in_market:
            if price < ma:
                # 跌破均线 → 卖出
                cash += shares * price
                cf_list.append(shares * price)
                cf_dates.append(np.datetime64(date))
                shares = 0.0
                in_market = False
                sell_count += 1
                # 今日定投积累为现金
                cash += daily_amount
            else:
                shares += daily_amount / price
                cf_list.append(-daily_amount)
                cf_dates.append(np.datetime64(date))
        else:
            # 空仓中
            cash += daily_amount  # 每日定投积累为现金
            cf_list.append(-daily_amount)
            cf_dates.append(np.datetime64(date))
            if price >= ma:
                # 站回均线 → 用全部现金买回
                shares += cash / price
                cash = 0.0
                in_market = True

        daily_values.append(shares * price + cash)

    final_value = shares * float(df.iloc[-1]["收盘"]) + cash
    cf_list.append(final_value)
    cf_dates.append(np.datetime64(df.iloc[-1]["日期"]))

    xirr = _compute_xirr_from_external(
        daily_amount, len(df), final_value,
        df["日期"].to_numpy(dtype="datetime64[D]"),
    )
    return _build_result(
        df, daily_amount, external_invested, final_value, daily_values,
        np.array(cf_list), np.array(cf_dates), sells=sell_count,
        xirr_override=xirr,
    )


def _compute_xirr_from_external(
    daily_amount: float, n_days: int, final_value: float, dates: np.ndarray,
) -> float:
    """只用外部现金流计算 XIRR：每日 -amount，期末 +final_value"""
    cf = np.full(n_days + 1, -daily_amount, dtype=np.float64)
    cf[-1] = final_value
    all_dates = np.append(dates, dates[-1])
    return _calc_xirr(cf, all_dates)


def _build_result(
    df, daily_amount, total_invested, final_value,
    daily_values, cf_array, cf_dates, sells=0, xirr_override=None,
) -> Dict[str, Any]:
    df_res = df.copy()
    df_res["日收益率"] = df_res["收盘"].pct_change()
    years = len(df_res) / 252
    total_profit = final_value - total_invested
    total_return = (total_profit / total_invested * 100) if total_invested > 0 else 0
    if xirr_override is not None:
        xirr = xirr_override
    else:
        xirr = _calc_xirr(cf_array, cf_dates)
    sharpe = calculate_sharpe_ratio(df_res["日收益率"].dropna())
    max_dd = calculate_max_drawdown(daily_values)

    return {
        "trading_days": len(df_res),
        "investment_years": round(years, 2),
        "daily_amount": daily_amount,
        "total_invested": round(total_invested, 2),
        "final_value": round(final_value, 2),
        "total_profit": round(total_profit, 2),
        "total_return": round(total_return, 2),
        "xirr": round(xirr, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown": round(max_dd, 2),
        "sell_count": sells,
        "start_date": df_res.iloc[0]["日期"].strftime("%Y-%m-%d"),
        "end_date": df_res.iloc[-1]["日期"].strftime("%Y-%m-%d"),
        "final_price": round(float(df_res.iloc[-1]["收盘"]), 4),
    }


# ── 对比入口 ──────────────────────────────────────────────────


def compare_strategies(
    fund_code: str,
    daily_amount: float = 100,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):
    """运行所有卖出策略并对比"""
    print(f"📡 获取基金 {fund_code} 数据...")
    df, source = data_fetcher.get_fund_data(fund_code)
    if df is None:
        print("❌ 无法获取数据")
        return

    if start_date:
        df = df[df["日期"] >= start_date]
    if end_date:
        df = df[df["日期"] <= end_date]
    df = df.sort_values("日期").reset_index(drop=True)

    print(f"   ✓ {source}, {len(df)} 条, {df.iloc[0]['日期'].strftime('%Y-%m-%d')} → {df.iloc[-1]['日期'].strftime('%Y-%m-%d')}\n")

    strategies = {
        "Buy & Hold（基准）": backtest_buy_and_hold(df, daily_amount),
        f"止盈 30% 卖出": backtest_profit_target(df, daily_amount, 0.30),
        f"止盈 20% 卖出": backtest_profit_target(df, daily_amount, 0.20),
        f"止盈 50% 卖出": backtest_profit_target(df, daily_amount, 0.50),
        f"回撤 15% 止损": backtest_trailing_stop(df, daily_amount, 0.15),
        f"回撤 10% 止损": backtest_trailing_stop(df, daily_amount, 0.10),
        f"跌破 60 日均线卖出": backtest_ma_cross(df, daily_amount, 60),
    }

    # 打印对比表
    sep = "=" * 110
    print(sep)
    print(f"{'策略':<24} {'投入':>12} {'市值':>12} {'收益':>10} {'XIRR':>8} {'最大回撤':>8} {'卖出':>6}")
    print("-" * 110)

    for name, r in strategies.items():
        print(
            f"{name:<24} ¥{r['total_invested']:>10,.0f}  "
            f"¥{r['final_value']:>10,.0f}  "
            f"{r['total_return']:>7.1f}%  "
            f"{r['xirr']:>7.2f}% "
            f"{r['max_drawdown']:>7.2f}% "
            f"{r['sell_count']:>5}"
        )

    print("-" * 110)
    print(f"💡 回测周期: {strategies['Buy & Hold（基准）']['start_date']} → {strategies['Buy & Hold（基准）']['end_date']}")
    print(f"   每日投入 ¥{daily_amount:,.0f}，共 {strategies['Buy & Hold（基准）']['trading_days']} 个交易日")
    print(sep)

    return strategies


def main():
    import argparse

    parser = argparse.ArgumentParser(description="卖出策略对比回测")
    parser.add_argument("fund_code", nargs="?", default="006373", help="基金代码")
    parser.add_argument("-a", "--amount", type=float, default=100, help="每日投入金额")
    parser.add_argument("-s", "--start", type=str, default=None, help="开始日期")
    parser.add_argument("-e", "--end", type=str, default=None, help="结束日期")
    args = parser.parse_args()

    compare_strategies(args.fund_code, args.amount, args.start, args.end)


if __name__ == "__main__":
    main()
