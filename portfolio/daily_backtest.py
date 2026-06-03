"""
每日定投回测引擎 — 模拟每个交易日固定金额买入基金的收益

区别于 lib/backtest_engine.py 的月定投，本模块专注于：
  - 每日固定金额投资（如支付宝每日定投 100 元）
  - 按实际交易日逐日模拟
  - XIRR 计算年化收益（考虑资金实际占用时间）
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Optional, Dict, Any, List
import numpy as np
import pandas as pd
from lib import data_fetcher
from lib.indicators import calculate_sharpe_ratio, calculate_max_drawdown

# ── XIRR 计算（二分查找，稳健） ──────────────────────────────────


def _xirr_npv(rate: float, cashflows: np.ndarray, years: np.ndarray) -> float:
    """计算给定 rate 下的 NPV"""
    return np.sum(cashflows / (1 + rate) ** years)


def _xirr_annual_return(
    cashflows: np.ndarray, dates: np.ndarray,
) -> float:
    """
    用二分查找计算 XIRR 年化收益率。

    将所有现金流折现到 earliest date，求解 NPV=0 的折现率。
    """
    if len(cashflows) < 2:
        return 0.0

    # 日期转为年分数（以最早日期为基准，保证 years >= 0）
    days = (dates - dates[0]).astype("timedelta64[D]").astype(np.float64)
    years = days / 365.0

    # 二分查找: rate 范围 [-0.99, 10.0] 即 [-99%, 1000%]
    lo, hi = -0.99, 10.0
    npv_lo = _xirr_npv(lo, cashflows, years)
    npv_hi = _xirr_npv(hi, cashflows, years)

    # 如果两端同号，无法求解（通常 NPV 单调递减，lo 处 >0, hi 处 <0）
    if npv_lo * npv_hi > 0:
        return float(np.nan)

    for _ in range(200):
        mid = (lo + hi) / 2
        npv_mid = _xirr_npv(mid, cashflows, years)
        if abs(npv_mid) < 0.01:
            return float(mid * 100)
        if npv_mid > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-8:
            return float(mid * 100)

    return float(mid * 100)


# ── 每日定投模拟 ──────────────────────────────────────────────


def simulate_daily_investment(
    df: pd.DataFrame,
    daily_amount: float = 100,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    模拟每个交易日买入固定金额的定投。

    Args:
        df: 包含 '日期' 和 '收盘' 列的数据框
        daily_amount: 每个交易日投入金额
        start_date / end_date: 筛选日期范围

    Returns:
        dict 包含所有回测指标，或 None
    """
    df = df.copy()
    df = df.sort_values("日期").reset_index(drop=True)

    if start_date:
        df = df[df["日期"] >= start_date]
    if end_date:
        df = df[df["日期"] <= end_date]

    if len(df) < 20:
        return None

    total_shares = 0.0
    total_invested = 0.0
    daily_values: List[float] = []
    cashflows: List[float] = []
    cf_dates: List[np.datetime64] = []

    for _, row in df.iterrows():
        price = float(row["收盘"])
        date = row["日期"]

        # 买入
        shares = daily_amount / price
        total_shares += shares
        total_invested += daily_amount

        # 现金流记录（用于 XIRR）
        cashflows.append(-daily_amount)
        cf_dates.append(np.datetime64(date))

        # 当日市值
        current_value = total_shares * price
        daily_values.append(current_value)

    if total_invested <= 0:
        return None

    # 最后一天加入期末市值作为正现金流（XIRR 需要）
    final_price = float(df.iloc[-1]["收盘"])
    final_value = total_shares * final_price
    cashflows.append(final_value)
    cf_dates.append(np.datetime64(df.iloc[-1]["日期"]))

    total_profit = final_value - total_invested
    total_return = (total_profit / total_invested) * 100

    # 年化收益（两种算法）
    years = len(df) / 252  # 交易日折算年
    simple_annual = ((final_value / total_invested) ** (1 / years) - 1) * 100 if years > 0 else 0
    xirr_annual = _xirr_annual_return(np.array(cashflows), np.array(cf_dates))

    # 风险指标
    df["日收益率"] = df["收盘"].pct_change()
    sharpe = calculate_sharpe_ratio(df["日收益率"].dropna())
    max_dd = calculate_max_drawdown(daily_values)

    return {
        "fund_code": None,  # 外部填入
        "fund_name": None,
        "daily_amount": daily_amount,
        "start_date": df.iloc[0]["日期"].strftime("%Y-%m-%d"),
        "end_date": df.iloc[-1]["日期"].strftime("%Y-%m-%d"),
        "trading_days": len(df),
        "investment_years": round(years, 2),
        "total_invested": round(total_invested, 2),
        "final_price": round(final_price, 4),
        "final_value": round(final_value, 2),
        "total_profit": round(total_profit, 2),
        "total_return": round(total_return, 2),
        "annual_return_cagr": round(simple_annual, 2),
        "annual_return_xirr": round(xirr_annual, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown": round(max_dd, 2),
        "daily_values": daily_values,
    }


# ── 完整回测入口 ──────────────────────────────────────────────


def backtest_daily(
    fund_code: str,
    fund_name: str = "",
    daily_amount: float = 100,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    获取基金数据 → 执行每日定投回测。

    Args:
        fund_code: 基金代码（如 '006363'）
        fund_name: 基金名称（可选，展示用）
        daily_amount: 每日投入金额
        start_date / end_date: 回测区间
    """
    print(f"📡 获取基金 {fund_code} 数据...")

    df, source = data_fetcher.get_fund_data(fund_code)
    if df is None:
        print(f"❌ 无法获取基金 {fund_code} 的数据")
        return None

    print(f"   ✓ 数据来源: {source}, 共 {len(df)} 条记录")

    result = simulate_daily_investment(df, daily_amount, start_date, end_date)
    if result is None:
        print("❌ 回测失败")
        return None

    result["fund_code"] = fund_code
    result["fund_name"] = fund_name
    result["source"] = source

    return result


# ── CLI ───────────────────────────────────────────────────────


def print_report(result: Dict[str, Any]):
    """打印回测报告"""
    sep = "=" * 60
    sub = "-" * 40

    print(f"\n{sep}")
    name_line = f"{result['fund_code']}"
    if result.get("fund_name"):
        name_line += f" {result['fund_name']}"
    print(f"📊 {name_line} — 每日定投回测报告")
    print(sep)

    print(f"\n📅 回测周期")
    print(f"   {result['start_date']} → {result['end_date']}")
    print(f"   交易日: {result['trading_days']} 天")
    print(f"   投资年数: {result['investment_years']} 年")

    print(f"\n💰 投资概要")
    print(f"   每日投入: ¥{result['daily_amount']:,.0f}")
    print(f"   累计投入: ¥{result['total_invested']:,.0f}")
    print(f"   期末净值: {result['final_price']}")
    print(f"   期末市值: ¥{result['final_value']:,.0f}")
    print(f"   累计收益: ¥{result['total_profit']:,.0f}")
    print(f"   总收益率: {result['total_return']}%")

    print(f"\n📈 年化收益率")
    print(f"   简易 CAGR: {result['annual_return_cagr']}%")
    print(f"   XIRR  (考虑资金占用时间): {result['annual_return_xirr']}%")

    print(f"\n⚠️  风险指标")
    print(f"   夏普比率: {result['sharpe_ratio']}")
    print(f"   最大回撤: {result['max_drawdown']}%")

    print(f"\n{sub}")
    print("💡 说明:")
    print("   - CAGR = (期末市值/累计投入)^(1/年数) - 1")
    print("   - XIRR = 考虑每笔资金实际占用时间的内部收益率")
    print("   - 每日定投: 每个交易日买入固定金额，份额四舍五入保留 4 位")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="每日定投回测")
    parser.add_argument("fund_code", nargs="?", default="006363", help="基金代码")
    parser.add_argument("-a", "--amount", type=float, default=100, help="每日投入金额")
    parser.add_argument("-s", "--start", type=str, default=None, help="开始日期 YYYY-MM-DD")
    parser.add_argument("-e", "--end", type=str, default=None, help="结束日期 YYYY-MM-DD")
    args = parser.parse_args()

    result = backtest_daily(
        fund_code=args.fund_code,
        daily_amount=args.amount,
        start_date=args.start,
        end_date=args.end,
    )

    if result:
        print_report(result)


if __name__ == "__main__":
    main()
