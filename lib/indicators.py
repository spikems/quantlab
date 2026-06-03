"""
技术指标计算模块 - 包含收益率、风险指标和PE策略计算
"""
from typing import Optional, Union, List, Dict
import numpy as np
import pandas as pd
from config import RISK_FREE_RATE


def calculate_sharpe_ratio(
    daily_returns: Union[pd.Series, np.ndarray, List[float]],
    risk_free_rate: Optional[float] = None,
    periods: int = 252
) -> float:
    """
    计算夏普比率 (Sharpe Ratio)

    Args:
        daily_returns: 日收益率序列
        risk_free_rate: 无风险利率 (默认使用config中的RISK_FREE_RATE)
        periods: 年交易天数 (默认252)

    Returns:
        float: 夏普比率，若数据不足则返回0
    """
    if risk_free_rate is None:
        risk_free_rate = RISK_FREE_RATE

    if daily_returns is None or len(daily_returns) < 3:
        return 0.0

    daily_rf = risk_free_rate / periods
    excess_returns = daily_returns - daily_rf

    std = excess_returns.std()
    if std == 0:
        return 0.0

    sharpe = np.sqrt(periods) * excess_returns.mean() / std
    return float(sharpe)


def calculate_max_drawdown(prices: Union[List[float], pd.Series, np.ndarray]) -> float:
    """
    计算最大回撤率 (Maximum Drawdown)

    Args:
        prices: 价格序列或市值序列

    Returns:
        float: 最大回撤率 (%)，范围 [-100, 0]
    """
    max_drawdown = 0.0
    max_price = 0.0

    for price in prices:
        max_price = max(max_price, price)
        if max_price > 0:
            drawdown = (price - max_price) / max_price * 100
            max_drawdown = min(max_drawdown, drawdown)

    return max_drawdown


def calculate_annual_return(
    final_value: float,
    initial_invested: float,
    years: float
) -> float:
    """
    计算年化收益率 (CAGR - Compound Annual Growth Rate)

    Args:
        final_value: 期末资产净值
        initial_invested: 初始总投入
        years: 投资年数

    Returns:
        float: 年化收益率 (%)，若参数无效则返回0
    """
    if initial_invested <= 0 or years <= 0:
        return 0.0

    annual_return = ((final_value / initial_invested) ** (1 / years) - 1) * 100
    return float(annual_return)


def calculate_total_return(final_value: float, total_invested: float) -> float:
    """
    计算总收益率

    Args:
        final_value: 期末资产净值
        total_invested: 总投入金额

    Returns:
        float: 总收益率 (%)，若总投入为0则返回0
    """
    if total_invested <= 0:
        return 0.0
    return (final_value - total_invested) / total_invested * 100


def get_pe_adjustment_factor(
    pe: float,
    config_profile: str = "standard"
) -> float:
    """
    根据PE值返回定投调整系数

    支持两种PE配置档位：
    - "standard": 标准档（适用大多数投资者）
    - "high": 高档（更激进的回调策略）

    Args:
        pe: PE估值
        config_profile: 配置档位 ("standard" 或 "high")

    Returns:
        float: 定投调整系数，范围 [0.5, 1.5]

    Examples:
        >>> get_pe_adjustment_factor(25)  # 返回 1.5 (标准档)
        >>> get_pe_adjustment_factor(50, "high")  # 返回 0.5 (高档)
    """
    if config_profile == "high":
        # 高档配置：PE阈值更高
        if pe < 38:
            return 1.5
        elif pe < 42:
            return 1.25
        elif pe < 48:
            return 1.0
        elif pe < 52:
            return 0.75
        else:
            return 0.5
    else:
        # 标准档配置（默认）
        if pe < 26:
            return 1.5
        elif pe < 28:
            return 1.25
        elif pe < 38:
            return 1.0
        elif pe < 45:
            return 0.75
        else:
            return 0.5


def get_monthly_investment_amount(
    pe: float,
    base_amount: float,
    config_profile: str = "standard"
) -> float:
    """
    根据PE值计算月定投金额

    Args:
        pe: 当月PE估值
        base_amount: 基础定投金额（通常是30000元）
        config_profile: 配置档位 ("standard" 或 "high")

    Returns:
        float: 调整后的月定投金额

    Examples:
        >>> get_monthly_investment_amount(25, 30000)  # 返回 45000
        >>> get_monthly_investment_amount(50, 30000)  # 返回 15000
    """
    factor = get_pe_adjustment_factor(pe, config_profile)
    return base_amount * factor


# ── 技术指标（用于 ETF 打分） ─────────────────────────────

def _ema(series: pd.Series, period: int) -> pd.Series:
    """指数移动平均"""
    return series.ewm(span=period, adjust=False).mean()


def calculate_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9
) -> Dict[str, Optional[float]]:
    """
    计算 MACD 最新值。

    Returns:
        {"macd": float|None, "signal": float|None, "histogram": float|None}
    """
    if len(df) < slow + signal_period:
        return {"macd": None, "signal": None, "histogram": None}
    close = df['收盘']
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal_period)
    last = len(df) - 1
    return {
        "macd": float(macd_line.iloc[last]),
        "signal": float(signal_line.iloc[last]),
        "histogram": float(macd_line.iloc[last] - signal_line.iloc[last]),
    }


def calculate_atr(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    """
    计算 ATR (Average True Range) 最新值。
    优先使用 OHLC 数据，否则用 (high-low) 近似。
    """
    if len(df) < period + 1:
        return None

    if '最高' in df.columns and '最低' in df.columns:
        high, low, close = df['最高'], df['最低'], df['收盘']
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)
    else:
        tr = (df['收盘'] - df['收盘'].shift(1)).abs()

    atr = tr.tail(period).mean()
    return float(atr) if not pd.isna(atr) else None


def volume_ratio(df: pd.DataFrame, period: int = 20) -> Optional[float]:
    if '成交量' not in df.columns or len(df) < period + 1:
        return None
    vol = df['成交量'].tail(period)
    avg_vol = vol.iloc[:-1].mean()
    if avg_vol == 0:
        return 1.0
    return float(vol.iloc[-1] / avg_vol)


def calculate_rsi(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    """RSI 最新值 (0-100)"""
    if len(df) < period + 1:
        return None
    close = df['收盘']
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.tail(period).mean()
    avg_loss = loss.tail(period).mean()
    if avg_loss == 0:
        return 100.0
    return float(100 - 100 / (1 + avg_gain / avg_loss))


def sma(series: pd.Series, period: int) -> pd.Series:
    """简单移动平均"""
    return series.rolling(window=period).mean()


def calculate_recovery_days(prices) -> dict:
    """
    计算回撤修复天数统计。

    遍历价格序列，追踪每次从峰值回撤到收复的天数。

    Args:
        prices: 价格或市值序列 (list/ndarray/Series)

    Returns:
        dict: {
            max_recovery_days: 最长修复天数 (int, 0表示从未回撤),
            avg_recovery_days: 平均修复天数 (float),
            current_underwater_days: 当前水下天数 (int, 0表示已收复或从未回撤),
            recovery_count: 回撤修复次数 (int),
            total_drawdown_events: 总回撤事件数 (含未修复的),
        }
    """
    if len(prices) < 2:
        return {
            "max_recovery_days": 0, "avg_recovery_days": 0.0,
            "current_underwater_days": 0, "recovery_count": 0,
            "total_drawdown_events": 0,
        }

    peak = prices[0]
    underwater_start = None
    recovery_days_list = []

    for i, price in enumerate(prices):
        if price >= peak:
            if underwater_start is not None:
                recovery_days_list.append(i - underwater_start)
                underwater_start = None
            peak = price
        else:
            if underwater_start is None:
                underwater_start = i

    current_underwater = 0
    total_events = len(recovery_days_list)
    if underwater_start is not None:
        current_underwater = len(prices) - underwater_start
        total_events += 1

    max_recovery = max(recovery_days_list) if recovery_days_list else 0
    avg_recovery = sum(recovery_days_list) / len(recovery_days_list) if recovery_days_list else 0.0

    return {
        "max_recovery_days": max_recovery,
        "avg_recovery_days": round(avg_recovery, 1),
        "current_underwater_days": current_underwater,
        "recovery_count": len(recovery_days_list),
        "total_drawdown_events": total_events,
        "recovery_days_list": recovery_days_list,
    }
