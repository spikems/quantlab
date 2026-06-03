"""
固定定投策略 - 简单稳健的每月固定金额定投

策略说明：
  - 每月固定投入30000元
  - 不考虑市场波动，坚持定投
  - 适合长期资金、懒人投资者
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, Tuple, Optional, Any
import pandas as pd
from lib import data_fetcher, backtest_engine
from config import MONTHLY_AMOUNT, BACKTEST_START_DATE, BACKTEST_END_DATE


def run_backtest(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    monthly_amount: Optional[float] = None
) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame]]:
    """
    运行固定定投回测

    Args:
        start_date: 回测开始日期 (默认从config读取)
        end_date: 回测结束日期 (默认从config读取)
        monthly_amount: 月投资金额 (默认从config读取)

    Returns:
        Tuple[Optional[Dict], Optional[pd.DataFrame]]:
            (汇总数据字典, 详细记录数据框) 或 (None, None) 如果失败
    """
    if start_date is None:
        start_date = BACKTEST_START_DATE
    if end_date is None:
        end_date = BACKTEST_END_DATE
    if monthly_amount is None:
        monthly_amount = MONTHLY_AMOUNT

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

    # 执行回测
    result = backtest_engine.simulate_monthly_investment(
        nasdaq_df, monthly_amount, start_date, end_date
    )

    if result is None:
        print("❌ 回测失败")
        return None, None

    records_df = pd.DataFrame(result['records'])
    return result, records_df


def main():
    """命令行入口"""
    print("=" * 80)
    print("纳斯达克100指数 - 固定定投策略")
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
    print(f"  每月投入: ¥{summary['monthly_amount']:,.0f}")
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
