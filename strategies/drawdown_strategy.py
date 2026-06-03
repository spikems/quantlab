"""
回撤动态定投策略 - 基于市场回撤的定投加码

策略说明：
  - 正常时期：每月投入30000元
  - 回撤触发（10%）：加码至40000元/月
  - 恢复期（回撤 < 5%）：恢复至30000元/月
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, Tuple, Optional, Any, List
import pandas as pd
from lib import data_fetcher, backtest_engine, utils, indicators
from config import MONTHLY_AMOUNT, BACKTEST_START_DATE, BACKTEST_END_DATE


def calculate_drawdown_at_date(df: pd.DataFrame, current_idx: int) -> float:
    """
    计算到指定日期为止的从高点回撤率

    Args:
        df: 价格数据框
        current_idx: 当前行索引

    Returns:
        float: 回撤率 (%)
    """
    if current_idx == 0:
        return 0.0

    window = df.iloc[:current_idx + 1]
    max_price = window['收盘'].max()
    current_price = df.iloc[current_idx]['收盘']

    if max_price > 0:
        return (current_price - max_price) / max_price * 100
    return 0.0


def run_backtest(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    base_amount: Optional[float] = None,
    enhance_amount: float = 40000.0,
    drawdown_threshold: float = -0.10,
    recovery_threshold: float = -0.05
) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame]]:
    """
    运行回撤动态定投回测

    Args:
        start_date: 回测开始日期 (默认从config读取)
        end_date: 回测结束日期 (默认从config读取)
        base_amount: 基础月投资金额 (默认从config读取)
        enhance_amount: 加码后的投资金额
        drawdown_threshold: 触发加码的回撤阈值 (默认-10%)
        recovery_threshold: 恢复正常的回撤阈值 (默认-5%)

    Returns:
        Tuple[Optional[Dict], Optional[pd.DataFrame]]:
            (汇总数据字典, 详细记录数据框) 或 (None, None) 如果失败
    """
    if start_date is None:
        start_date = BACKTEST_START_DATE
    if end_date is None:
        end_date = BACKTEST_END_DATE
    if base_amount is None:
        base_amount = MONTHLY_AMOUNT

    # 获取纳斯达克指数数据
    nasdaq_df = data_fetcher.get_nasdaq_index()
    if nasdaq_df is None:
        print("❌ 无法获取纳斯达克指数数据")
        return None, None

    # 筛选时间范围
    nasdaq_df = data_fetcher.filter_data_by_date(nasdaq_df, start_date, end_date)
    if len(nasdaq_df) < 50:
        print(f"❌ 数据不足 ({len(nasdaq_df)} 条)")
        return None, None

    nasdaq_df = nasdaq_df.sort_values('日期').reset_index(drop=True)
    nasdaq_df = utils.add_monthly_info(nasdaq_df)

    # 计算每个交易日的回撤率
    nasdaq_df['回撤率'] = nasdaq_df.index.map(
        lambda i: calculate_drawdown_at_date(nasdaq_df, i)
    )

    monthly_groups = nasdaq_df.groupby('月份')

    total_shares = 0.0
    total_invested = 0.0
    investment_records: List[Dict[str, Any]] = []
    is_enhanced = False

    # 逐月定投（带动态加码）
    for month, group in monthly_groups:
        if len(group) == 0:
            continue

        price = float(group.iloc[0]['收盘'])
        if price <= 0:
            continue

        # 判断是否需要加码
        month_avg_drawdown = group['回撤率'].mean()
        if month_avg_drawdown <= drawdown_threshold:
            monthly_amount = enhance_amount
            is_enhanced = True
        elif is_enhanced and month_avg_drawdown > recovery_threshold:
            monthly_amount = base_amount
            is_enhanced = False
        else:
            monthly_amount = enhance_amount if is_enhanced else base_amount

        shares = monthly_amount / price
        total_shares += shares
        total_invested += monthly_amount

        current_value = total_shares * price
        profit = current_value - total_invested
        profit_rate = (profit / total_invested * 100) if total_invested > 0 else 0

        investment_records.append({
            '月份': str(month),
            '价格': round(price, 2),
            '投入': monthly_amount,
            '购入份额': round(shares, 4),
            '累计份额': round(total_shares, 4),
            '累计投入': round(total_invested, 0),
            '当前市值': round(current_value, 0),
            '收益': round(profit, 0),
            '收益率': round(profit_rate, 2),
            '回撤率': round(month_avg_drawdown * 100, 2),
            '加码': '✓' if monthly_amount == enhance_amount else '✗'
        })

    if len(investment_records) == 0:
        print("❌ 无有效投资记录")
        return None, None

    # 最终统计
    final_price = float(nasdaq_df.iloc[-1]['收盘'])
    final_value = total_shares * final_price
    total_profit = final_value - total_invested
    total_return = (total_profit / total_invested * 100) if total_invested > 0 else 0

    years = len(monthly_groups) / 12
    annual_return = (final_value / total_invested) ** (1 / years) - 1 * 100 if years > 0 else 0

    nasdaq_df['日收益率'] = nasdaq_df['收盘'].pct_change()
    from lib import indicators
    daily_returns = nasdaq_df['日收益率'].dropna()
    sharpe_ratio = indicators.calculate_sharpe_ratio(daily_returns)
    max_drawdown = indicators.calculate_max_drawdown(nasdaq_df['收盘'].values)

    result = {
        'start_date': nasdaq_df['日期'].min().strftime('%Y-%m-%d'),
        'end_date': nasdaq_df['日期'].max().strftime('%Y-%m-%d'),
        'investment_months': len(monthly_groups),
        'investment_years': years,
        'base_monthly_amount': base_amount,
        'total_invested': total_invested,
        'final_price': final_price,
        'final_value': final_value,
        'total_profit': total_profit,
        'total_return': total_return,
        'annual_return': annual_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'records': investment_records
    }

    records_df = pd.DataFrame(investment_records)
    return result, records_df


def main():
    """命令行入口"""
    print("=" * 80)
    print("纳斯达克100指数 - 回撤动态定投策略")
    print("=" * 80)

    summary, records = run_backtest()

    if summary is None:
        print("回测失败")
        return

    print(f"\n【回测周期】")
    print(f"  开始日期: {summary['start_date']}")
    print(f"  结束日期: {summary['end_date']}")
    print(f"  投资月数: {summary['investment_months']}")
    print(f"  投资年数: {summary['investment_years']:.2f}")

    print(f"\n【投资成果】")
    print(f"  基础月投入: ¥{summary['base_monthly_amount']:,.0f}")
    print(f"  累计投入: ¥{summary['total_invested']:,.0f}")
    print(f"  期末市值: ¥{summary['final_value']:,.0f}")
    print(f"  累计收益: ¥{summary['total_profit']:,.0f}")
    print(f"  总收益率: {summary['total_return']:.2f}%")

    print(f"\n【风险指标】")
    print(f"  年化收益率: {summary['annual_return']:.2f}%")
    print(f"  夏普比率: {summary['sharpe_ratio']:.2f}")
    print(f"  最大回撤: {summary['max_drawdown']:.2f}%")

    print(f"\n【月度定投记录】(前10条)")
    print(records.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
