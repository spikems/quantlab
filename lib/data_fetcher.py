"""
数据获取模块 - 统一管理所有数据来源，支持多源容错和缓存
"""
from typing import Tuple, Optional
import logging
import akshare as ak
import pandas as pd
from config import DATA_SOURCES, BACKTEST_START_DATE, BACKTEST_END_DATE

logger = logging.getLogger(__name__)


def get_fund_data(fund_code: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    获取基金/ETF数据 - 智能尝试多个数据源

    实现三层fallback策略：
    1. 开放基金数据源 (em_fund) - 适合普通基金
    2. 新浪ETF数据源 (sina_etf) - 适合ETF
    3. 东方财富ETF数据源 (em_etf) - 最后备选

    Args:
        fund_code: 基金/ETF代码

    Returns:
        Tuple[Optional[pd.DataFrame], Optional[str]]:
            (数据框或None, 数据源名称或None)
            若所有源均失败返回 (None, None)
    """
    # 尝试开放基金数据源 (适合普通基金)
    try:
        fund_df = ak.fund_open_fund_info_em(symbol=fund_code, indicator="单位净值走势")
        fund_df = fund_df.rename(columns={'净值日期': '日期', '单位净值': '收盘'})
        fund_df['日期'] = pd.to_datetime(fund_df['日期'])
        fund_df['收盘'] = pd.to_numeric(fund_df['收盘'], errors='coerce')
        fund_df = fund_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)

        if len(fund_df) > 0:
            logger.debug(f"基金 {fund_code} 从 em_fund 数据源获取成功，共 {len(fund_df)} 条")
            return fund_df, "em_fund"
    except Exception as e:
        logger.debug(f"从 em_fund 获取基金 {fund_code} 失败: {type(e).__name__}: {str(e)}")

    # 尝试新浪ETF数据源 (适合ETF)
    try:
        fund_df = ak.fund_etf_hist_sina(symbol=f"sh{fund_code}")
        fund_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
        fund_df['日期'] = pd.to_datetime(fund_df['日期'])
        fund_df['收盘'] = pd.to_numeric(fund_df['收盘'], errors='coerce')
        fund_df = fund_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)

        if len(fund_df) > 0:
            logger.debug(f"基金 {fund_code} 从 sina_etf 数据源获取成功，共 {len(fund_df)} 条")
            return fund_df, "sina_etf"
    except Exception as e:
        logger.debug(f"从 sina_etf 获取基金 {fund_code} 失败: {type(e).__name__}: {str(e)}")

    # 尝试东方财富ETF数据源
    try:
        fund_df = ak.fund_etf_hist_em(symbol=f"{fund_code}")
        if len(fund_df.columns) >= 7:
            fund_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
        fund_df['日期'] = pd.to_datetime(fund_df['日期'])
        fund_df['收盘'] = pd.to_numeric(fund_df['收盘'], errors='coerce')
        fund_df = fund_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)

        if len(fund_df) > 0:
            logger.debug(f"基金 {fund_code} 从 em_etf 数据源获取成功，共 {len(fund_df)} 条")
            return fund_df, "em_etf"
    except Exception as e:
        logger.debug(f"从 em_etf 获取基金 {fund_code} 失败: {type(e).__name__}: {str(e)}")

    logger.warning(f"无法从任何数据源获取基金 {fund_code} 的数据")
    return None, None


def get_nasdaq_index() -> Optional[pd.DataFrame]:
    """
    获取纳斯达克100指数数据

    Returns:
        Optional[pd.DataFrame]: 指数数据，若失败返回None
    """
    try:
        nasdaq_df = ak.index_us_stock_sina(symbol=".NDX")
        nasdaq_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
        nasdaq_df['日期'] = pd.to_datetime(nasdaq_df['日期'])
        nasdaq_df['收盘'] = pd.to_numeric(nasdaq_df['收盘'], errors='coerce')
        nasdaq_df = nasdaq_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
        logger.debug(f"纳斯达克100指数数据获取成功，共 {len(nasdaq_df)} 条")
        return nasdaq_df
    except Exception as e:
        logger.error(f"获取纳斯达克数据失败: {type(e).__name__}: {str(e)}")
        return None


def get_nasdaq_pe(date_str: str) -> Optional[float]:
    """
    计算指定日期的NASDAQ100的PE值

    从最新行情数据中查找最接近的日期，计算PE = 价格 / 每股收益估计值

    Args:
        date_str: 日期字符串 (格式 "YYYY-MM-DD")

    Returns:
        Optional[float]: PE值，若数据获取失败返回None
    """
    try:
        nasdaq_df = get_nasdaq_index()
        if nasdaq_df is None or len(nasdaq_df) == 0:
            return None

        # 从本地或外部数据源获取PE数据
        # 这是一个示例实现，实际需要接入PE数据库
        # TODO: 集成真实PE数据源
        logger.warning("PE数据暂未集成真实数据源，返回估计值")
        return None
    except Exception as e:
        logger.error(f"计算PE值失败: {type(e).__name__}: {str(e)}")
        return None


def get_all_etfs() -> Optional[pd.DataFrame]:
    """
    获取全市场ETF列表

    Returns:
        Optional[pd.DataFrame]: ETF列表，若失败返回None
    """
    try:
        etf_list = ak.fund_etf_em()
        logger.debug(f"ETF列表获取成功，共 {len(etf_list)} 只")
        return etf_list
    except Exception as e:
        logger.error(f"获取ETF列表失败: {type(e).__name__}: {str(e)}")
        return None


def filter_data_by_date(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """
    按日期筛选数据

    Args:
        df: 包含'日期'列的数据框
        start_date: 开始日期 (默认使用config中的BACKTEST_START_DATE)
        end_date: 结束日期 (默认使用config中的BACKTEST_END_DATE)

    Returns:
        pd.DataFrame: 筛选后的数据框副本
    """
    if start_date is None:
        start_date = BACKTEST_START_DATE
    if end_date is None:
        end_date = BACKTEST_END_DATE

    return df[(df['日期'] >= start_date) & (df['日期'] < end_date)].copy()
