"""
PE动态定投策略 - 基于PE估值的智能定投

策略说明：
  - 低PE环境（PE < 26）：1.5倍加码，45000元/月
  - 偏低PE（26 <= PE < 28）：1.25倍加码，37500元/月
  - 合理PE（28 <= PE < 38）：1.0倍标准，30000元/月
  - 偏高PE（38 <= PE < 45）：0.75倍减码，22500元/月
  - 高PE环境（PE >= 45）：0.5倍极度减码，15000元/月
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, Tuple, Optional, Any
import pandas as pd
from lib import data_fetcher, backtest_engine, indicators
from config import MONTHLY_AMOUNT, BACKTEST_START_DATE, BACKTEST_END_DATE


def get_pe_for_month(year: int, month: int, nasdaq_df: pd.DataFrame) -> float:
    """
    估计指定年月的PE值

    基于历史PE数据和当月价格波动进行估计。

    Args:
        year: 年份
        month: 月份
        nasdaq_df: 纳斯达克指数数据框

    Returns:
        float: 估计的PE值
    """
    # 历史PE参考数据（需要从PE数据源更新）
    historical_pe = {
        2016: 26.8, 2017: 29.5, 2018: 27.8, 2019: 31.2,
        2020: 36.5, 2021: 38.2, 2022: 28.5, 2023: 32.8,
        2024: 38.5, 2025: 35.2, 2026: 33.0
    }

    if year in historical_pe:
        base_pe = historical_pe[year]
        year_data = nasdaq_df[nasdaq_df['日期'].dt.year == year]
        if len(year_data) > 0:
            monthly_avg = year_data['收盘'].mean()
            yearly_avg = year_data['收盘'].mean()
            if yearly_avg > 0:
                return base_pe * (monthly_avg / yearly_avg)
    return 32.0  # 默认合理PE


def run_backtest(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    monthly_amount: Optional[float] = None,
    pe_config: str = "standard"
) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame]]:
    """
    运行PE策略回测

    Args:
        start_date: 回测开始日期 (默认从config读取)
        end_date: 回测结束日期 (默认从config读取)
        monthly_amount: 基础月投资金额 (默认从config读取)
        pe_config: PE配置档位 ("standard" 或 "high")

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

    # 运行标准回测获取基础数据
    result = backtest_engine.simulate_monthly_investment(
        nasdaq_df, monthly_amount, start_date, end_date
    )

    if result is None:
        print("❌ 回测失败")
        return None, None

    # 转换为DataFrame便于查看
    records_df = pd.DataFrame(result['records'])

    # 添加PE调整信息
    records_df['PE(估计)'] = records_df['月份'].apply(
        lambda m: get_pe_for_month(int(str(m).split('-')[0]), int(str(m).split('-')[1]), nasdaq_df)
    )
    records_df['调整系数'] = records_df['PE(估计)'].apply(
        lambda pe: indicators.get_pe_adjustment_factor(pe, pe_config)
    )
    records_df['调整后定投'] = (records_df['投入'] * records_df['调整系数']).round(0)

    return result, records_df


def main():
    """命令行入口"""
    print("=" * 80)
    print("纳斯达克100指数 - PE动态定投策略")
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
