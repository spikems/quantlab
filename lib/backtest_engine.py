"""
回测引擎 - 通用的定投模拟计算引擎，支持多种投资策略
"""
from typing import Optional, Dict, List, Any, Tuple
import logging
import pandas as pd
from . import indicators
from . import utils
from config import (
    MONTHLY_AMOUNT,
    MIN_YEARS,
    BACKTEST_START_DATE,
    BACKTEST_END_DATE
)

logger = logging.getLogger(__name__)


def simulate_monthly_investment(
    df: pd.DataFrame,
    monthly_amount: Optional[float] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    模拟月定投过程

    逐月购入指定金额的份额，计算累计收益、风险指标等。

    Args:
        df: 包含'日期'和'收盘'列的数据框
        monthly_amount: 每月投入金额 (默认使用config中的MONTHLY_AMOUNT)
        start_date: 回测开始日期 (默认使用config中的BACKTEST_START_DATE)
        end_date: 回测结束日期 (默认使用config中的BACKTEST_END_DATE)

    Returns:
        Optional[Dict[str, Any]]:
            成功时返回包含以下字段的字典：
            - start_date: 回测起始日期
            - end_date: 回测终止日期
            - investment_months: 投资月数
            - investment_years: 投资年数
            - monthly_amount: 月投入金额
            - total_invested: 总投入金额
            - final_price: 期末价格
            - final_value: 期末市值
            - total_profit: 总收益金额
            - total_return: 总收益率 (%)
            - annual_return: 年化收益率 (%)
            - sharpe_ratio: 夏普比率
            - max_drawdown: 最大回撤率 (%)
            - records: 逐月投资记录列表

            失败时返回None
    """
    if monthly_amount is None:
        monthly_amount = MONTHLY_AMOUNT
    if start_date is None:
        start_date = BACKTEST_START_DATE
    if end_date is None:
        end_date = BACKTEST_END_DATE

    # 筛选时间范围
    df = df[(df['日期'] >= start_date) & (df['日期'] < end_date)].copy()
    if len(df) < 50:
        logger.warning(f"数据不足 ({len(df)} 条)，无法进行回测")
        return None

    df = df.sort_values('日期').reset_index(drop=True)
    df['日收益率'] = df['收盘'].pct_change()
    df = utils.add_monthly_info(df)

    monthly_groups = df.groupby('月份')

    total_shares = 0.0
    total_invested = 0.0
    investment_records: List[Dict[str, Any]] = []

    # 逐月定投
    for month, group in monthly_groups:
        if len(group) == 0:
            continue

        price = float(group.iloc[0]['收盘'])
        if price <= 0:
            logger.debug(f"月份 {month} 的价格无效: {price}，跳过")
            continue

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
            '收益率': round(profit_rate, 2)
        })

    if len(investment_records) == 0:
        logger.warning("无有效的投资记录")
        return None

    # 最终统计
    final_price = float(df.iloc[-1]['收盘'])
    final_value = total_shares * final_price
    total_profit = final_value - total_invested
    total_return = (total_profit / total_invested * 100) if total_invested > 0 else 0

    # 计算年化收益率
    years = len(monthly_groups) / 12
    annual_return = indicators.calculate_annual_return(final_value, total_invested, years)

    # 计算夏普率
    daily_returns = df['日收益率'].dropna()
    sharpe_ratio = indicators.calculate_sharpe_ratio(daily_returns)

    # 计算最大回撤（修复bug：正确计算投资后的市值曲线）
    current_values: List[float] = []
    for idx, row in df.iterrows():
        # 计算到该日期为止的累计市值
        # 根据投资月份数计算已投入的累计份额
        price_on_date = float(row['收盘'])

        # 找到该日期所在的月份的投资记录
        month_key = str(row['月份']) if '月份' in row else None
        if month_key and month_key in [str(r['月份']) for r in investment_records]:
            # 计算该日期时点的累计市值
            cumulative_value = next(
                (r['累计份额'] * price_on_date for r in reversed(investment_records)
                 if r['月份'] <= month_key),
                price_on_date
            )
            current_values.append(cumulative_value)
        else:
            current_values.append(price_on_date)

    if len(current_values) > 0:
        max_drawdown = indicators.calculate_max_drawdown(current_values)
    else:
        max_drawdown = 0.0

    logger.info(f"回测完成: {len(investment_records)} 个月，总收益率 {total_return:.2f}%")

    return {
        'start_date': df['日期'].min().strftime('%Y-%m-%d'),
        'end_date': df['日期'].max().strftime('%Y-%m-%d'),
        'investment_months': len(monthly_groups),
        'investment_years': years,
        'monthly_amount': monthly_amount,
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


def backtest_fund(
    fund_code: str,
    fund_name: str = "",
    data_df: Optional[pd.DataFrame] = None,
    source: Optional[str] = None,
    monthly_amount: Optional[float] = None,
    min_years: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    """
    完整的基金/ETF回测流程

    包括数据获取、验证、特殊处理、回测计算等步骤。

    Args:
        fund_code: 基金/ETF代码
        fund_name: 基金/ETF名称 (可选)
        data_df: 已获取的数据框 (可选，不提供则自动获取)
        source: 数据源名称 (可选)
        monthly_amount: 月投入金额 (默认使用config中的MONTHLY_AMOUNT)
        min_years: 最小数据年限 (默认使用config中的MIN_YEARS)

    Returns:
        Optional[Dict[str, Any]]:
            成功时返回回测结果字典（包含 'code', 'name', 'source' 字段）
            失败时返回None
    """
    if monthly_amount is None:
        monthly_amount = MONTHLY_AMOUNT
    if min_years is None:
        min_years = MIN_YEARS

    # 导入数据获取模块 (避免循环导入)
    from . import data_fetcher

    if data_df is None:
        data_df, source = data_fetcher.get_fund_data(fund_code)

    if data_df is None or len(data_df) < 100:
        logger.warning(f"基金 {fund_code} 的数据不足 (共 {len(data_df) if data_df is not None else 0} 条)")
        return None

    # 检查数据完整性
    valid, msg = utils.check_data_completeness(data_df, min_years)
    if not valid:
        logger.warning(f"基金 {fund_code} 数据验证失败: {msg}")
        return None

    # 特殊处理513100 (处理2022年1月的份额拆分)
    if fund_code == "513100" and source == "sina_etf":
        data_df = utils.fix_fund_split(data_df)

    # 执行回测
    result = simulate_monthly_investment(data_df, monthly_amount)

    if result:
        result['code'] = fund_code
        result['name'] = fund_name
        result['source'] = source

    return result
