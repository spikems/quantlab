"""
工具函数模块 - 数据预处理、验证和格式化
"""
from typing import Tuple, Optional
import pandas as pd
import numpy as np


def fix_fund_split(df: pd.DataFrame) -> pd.DataFrame:
    """
    修复基金份额拆分/折算问题

    当基金进行份额拆分时，会出现单日大幅跳跃的价格。
    本函数通过检测单日跌幅超过50%来识别拆分点，然后调整历史价格。
    应用场景：513100在2022年1月进行了份额拆分。

    Args:
        df: 包含'收盘'列的数据框

    Returns:
        pd.DataFrame: 修复后的数据框副本
    """
    df = df.copy()
    df['日涨跌幅'] = df['收盘'].pct_change() * 100

    # 识别异常日期 (单日跌幅超过50%)
    split_days = df[df['日涨跌幅'] < -50]

    if len(split_days) > 0:
        for idx, row in split_days.iterrows():
            if idx > 0 and idx < len(df) - 1:
                pre_price = float(df.iloc[idx - 1]['收盘'])
                post_price = float(row['收盘'])

                if pre_price > 0:
                    ratio = post_price / pre_price

                    # 修复：将拆分前所有数据乘以调整系数
                    mask = df.index < idx
                    df.loc[mask, '收盘'] = df.loc[mask, '收盘'] * ratio

                    # 修复拆分当日：使用前后均价
                    df.loc[idx, '收盘'] = (df.iloc[idx - 1]['收盘'] + df.iloc[idx + 1]['收盘']) / 2

    df = df.drop('日涨跌幅', axis=1)
    return df


def add_monthly_info(df: pd.DataFrame) -> pd.DataFrame:
    """
    为数据框添加月份信息列

    Args:
        df: 包含'日期'列的数据框

    Returns:
        pd.DataFrame: 添加了'月份'列的数据框副本
    """
    df = df.copy()
    df['月份'] = df['日期'].dt.to_period('M')
    return df


def get_monthly_first_price(df: pd.DataFrame) -> pd.DataFrame:
    """
    获取每月第一个交易日的价格

    常用于月定投策略中获取定投价格。

    Args:
        df: 包含'日期'和'收盘'列的数据框

    Returns:
        pd.DataFrame: 每月第一个交易日数据
    """
    if '月份' not in df.columns:
        df = add_monthly_info(df)

    monthly_data = df.groupby('月份').first().reset_index()
    return monthly_data


def check_data_completeness(df: Optional[pd.DataFrame], min_years: int = 5) -> Tuple[bool, str]:
    """
    检查数据完整性和有效期

    Args:
        df: 包含'日期'列的数据框（可以为None）
        min_years: 所需的最小数据年限

    Returns:
        Tuple[bool, str]:
            (是否通过检查, 说明信息)
            - 若数据不足100条或为None，返回 (False, "数据不足")
            - 若时间跨度不足min_years年，返回 (False, "数据年限不足...")
            - 否则返回 (True, "数据年限...年，通过验证")
    """
    if df is None or len(df) < 100:
        return False, "数据不足"

    start_date = df['日期'].min()
    end_date = df['日期'].max()
    years_of_data = (end_date - start_date).days / 365.25

    if years_of_data < min_years:
        return False, f"数据年限不足{min_years}年，仅{years_of_data:.1f}年"

    return True, f"数据年限{years_of_data:.1f}年，通过验证"


def format_currency(value: float) -> str:
    """
    格式化为货币字符串（人民币）

    Args:
        value: 数值

    Returns:
        str: 格式化后的字符串，如 "¥1,234.56"
    """
    return f"¥{value:,.2f}"


def format_percentage(value: float, decimal_places: int = 2) -> str:
    """
    格式化为百分比字符串

    Args:
        value: 百分比数值 (如 12.34 表示 12.34%)
        decimal_places: 小数位数（默认2）

    Returns:
        str: 格式化后的字符串，如 "12.34%"
    """
    return f"{value:.{decimal_places}f}%"
