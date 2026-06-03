"""
ETF 打分引擎 — 多种排名方法

类型:
  per_etf:  逐只 ETF 独立打分，简单快速
  cross:    横截面打分，需要同时看所有 ETF 做排名标准化
  wrapped:  包装方法，先过滤再打分（如大盘择时+反转）
"""
from typing import Optional, Dict, Callable
import pandas as pd
import numpy as np

from lib.indicators import volume_ratio

EST_TRADING_DAYS = 245


# ── 辅助函数 ───────────────────────────────────────────

def _min_trading_days(df: pd.DataFrame, as_of_date: pd.Timestamp, min_days: int = 15) -> bool:
    sliced = df[df['日期'] <= as_of_date]
    return len(sliced) >= min_days


def _last_price(df: pd.DataFrame, as_of_date: pd.Timestamp) -> Optional[float]:
    sliced = df[df['日期'] <= as_of_date]
    if len(sliced) == 0:
        return None
    return float(sliced.iloc[-1]['收盘'])


def _price_n_days_ago(df: pd.DataFrame, as_of_date: pd.Timestamp, n: int) -> Optional[float]:
    sliced = df[df['日期'] <= as_of_date]
    if len(sliced) < n:
        return None
    return float(sliced.iloc[-n]['收盘'])


# ═══════════════════════════════════════════════════════
#  per_etf 方法 — 逐只 ETF 独立打分
# ═══════════════════════════════════════════════════════

def momentum_1m(df: pd.DataFrame, as_of_date: pd.Timestamp) -> Optional[float]:
    if not _min_trading_days(df, as_of_date, 21):
        return None
    p0 = _price_n_days_ago(df, as_of_date, 21)
    p1 = _last_price(df, as_of_date)
    if p0 is None or p1 is None or p0 <= 0:
        return None
    return (p1 / p0 - 1)


def momentum_3m(df: pd.DataFrame, as_of_date: pd.Timestamp) -> Optional[float]:
    if not _min_trading_days(df, as_of_date, 63):
        return None
    p0 = _price_n_days_ago(df, as_of_date, 63)
    p1 = _last_price(df, as_of_date)
    if p0 is None or p1 is None or p0 <= 0:
        return None
    return (p1 / p0 - 1)


def momentum_6m(df: pd.DataFrame, as_of_date: pd.Timestamp) -> Optional[float]:
    if not _min_trading_days(df, as_of_date, 126):
        return None
    p0 = _price_n_days_ago(df, as_of_date, 126)
    p1 = _last_price(df, as_of_date)
    if p0 is None or p1 is None or p0 <= 0:
        return None
    return (p1 / p0 - 1)


def sharpe_3m(df: pd.DataFrame, as_of_date: pd.Timestamp,
               risk_free: float = 0.03) -> Optional[float]:
    if not _min_trading_days(df, as_of_date, 63):
        return None
    sliced = df[df['日期'] <= as_of_date].tail(63)
    if len(sliced) < 30:
        return None
    rets = sliced['收盘'].pct_change().dropna()
    if len(rets) < 2 or rets.std() == 0:
        return None
    excess = rets - risk_free / 252
    return float(np.sqrt(252) * excess.mean() / rets.std())


def reversal_3m(df: pd.DataFrame, as_of_date: pd.Timestamp) -> Optional[float]:
    """选近 3 月跌最多的（均值回归）"""
    mom = momentum_3m(df, as_of_date)
    if mom is None:
        return None
    return -mom


def reversal_multi_tf(df: pd.DataFrame, as_of_date: pd.Timestamp) -> Optional[float]:
    """
    多周期加权反转：
      - 1月反转 50%（短线超跌反弹）
      - 3月反转 30%（季度周期）
      - 6月反转 20%（长周期价值）
    三个周期都跌（r1<0 且 r3<0 且 r6<0）= 结构性下跌，不接飞刀，返回 None
    """
    m1 = momentum_1m(df, as_of_date)
    m3 = momentum_3m(df, as_of_date)
    m6 = momentum_6m(df, as_of_date)
    if m1 is None or m3 is None or m6 is None:
        return None
    r1, r3, r6 = -m1, -m3, -m6
    if r1 < 0 and r3 < 0 and r6 < 0:
        return None
    return 0.5 * r1 + 0.3 * r3 + 0.2 * r6


def reversal_volume_confirm(df: pd.DataFrame, as_of_date: pd.Timestamp) -> Optional[float]:
    """
    成交量确认反转：
      - 基础分 = reversal_3m
      - 成交量 < 均量 70%：卖压枯竭，×1.3
      - 成交量 > 均量 150%：恐慌抛售，×0.5
    """
    base = reversal_3m(df, as_of_date)
    if base is None:
        return None
    vr = volume_ratio(df, 20)
    if vr is None:
        return base
    sliced = df[df['日期'] <= as_of_date]
    if len(sliced) < 21:
        return base
    # 用切片后的数据算 volume_ratio
    vr2 = volume_ratio(sliced, 20)
    if vr2 is None:
        vr2 = vr
    if vr2 < 0.7:
        return base * 1.3
    elif vr2 > 1.5:
        return base * 0.5
    return base


def reversal_rsi_oversold(df: pd.DataFrame, as_of_date: pd.Timestamp,
                          rsi_threshold: float = 35.0) -> Optional[float]:
    """
    RSI 超卖反转：只有 RSI(14) < threshold 才打分，避免假超跌。
    """
    if not _min_trading_days(df, as_of_date, 63):
        return None
    sliced = df[df['日期'] <= as_of_date].tail(63)
    rsi = _calc_rsi(sliced, 14)
    if rsi is None or rsi >= rsi_threshold:
        return None
    mom = momentum_3m(df, as_of_date)
    if mom is None:
        return None
    return -mom


def low_volatility(df: pd.DataFrame, as_of_date: pd.Timestamp) -> Optional[float]:
    """选近 3 月波动率最低的（防御型）"""
    if not _min_trading_days(df, as_of_date, 63):
        return None
    sliced = df[df['日期'] <= as_of_date].tail(63)
    if len(sliced) < 30:
        return None
    rets = sliced['收盘'].pct_change().dropna()
    if len(rets) < 2:
        return None
    return -float(rets.std())  # 负号：波动越低分数越高


# ═══════════════════════════════════════════════════════
#  cross 方法 — 横截面标准化后打分
# ═══════════════════════════════════════════════════════

def _zscore(series: pd.Series) -> pd.Series:
    """z-score 标准化，处理全相同值的边界"""
    s = series.astype(float).dropna()
    if len(s) < 2 or s.std() == 0:
        return pd.Series(0.0, index=series.index)
    return (series - s.mean()) / s.std()


def cross_composite(etf_data: Dict[str, pd.DataFrame],
                    as_of_date: pd.Timestamp) -> Dict[str, float]:
    """
    横截面多因子综合打分：
      - 动量 (3m return)   40%  — 追趋势
      - 低波动 (-std)      30%  — 避风险
      - 趋势强度 (p/ma60)  20%  — 顺势
      - RSI 反转 (1-rsi)   10%  — 不过热

    每个因子横截面 z-score 标准化后加权求和。
    """
    codes = []
    raw_mom, raw_vol, raw_trend, raw_rsi = [], [], [], []

    for code, df in etf_data.items():
        if not _min_trading_days(df, as_of_date, 126):
            continue
        sliced = df[df['日期'] <= as_of_date].tail(126)
        if len(sliced) < 63:
            continue

        # 动量
        p_63 = sliced.iloc[-63]['收盘'] if len(sliced) >= 63 else sliced.iloc[0]['收盘']
        mom = sliced.iloc[-1]['收盘'] / p_63 - 1

        # 波动率
        rets = sliced['收盘'].pct_change().dropna()
        vol = rets.std() if len(rets) > 10 else np.nan

        # 趋势
        ma60 = sliced['收盘'].tail(60).mean()
        trend = sliced.iloc[-1]['收盘'] / ma60 - 1 if ma60 > 0 else 0

        # RSI (14日)
        rsi = _calc_rsi(sliced, 14)

        if pd.isna(vol) or pd.isna(rsi):
            continue

        codes.append(code)
        raw_mom.append(mom)
        raw_vol.append(vol)
        raw_trend.append(trend)
        raw_rsi.append(rsi)

    if len(codes) < 3:
        return {}

    # z-score 标准化
    z_mom = _zscore(pd.Series(raw_mom, index=codes))
    z_vol = _zscore(pd.Series(raw_vol, index=codes))  # 高波动 = 高 z
    z_trend = _zscore(pd.Series(raw_trend, index=codes))
    z_rsi = _zscore(pd.Series(raw_rsi, index=codes))

    scores = {}
    for code in codes:
        scores[code] = float(
            0.4 * z_mom[code]     # 动量越高越好
            - 0.3 * z_vol[code]    # 波动越低越好
            + 0.2 * z_trend[code]  # 趋势越强越好
            - 0.1 * z_rsi[code]    # RSI 越低越好（别买过热的）
        )
    return scores


def _calc_rsi(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    """计算 RSI"""
    delta = df['收盘'].diff()
    gain = delta.clip(lower=0).tail(period).mean()
    loss = -delta.clip(upper=0).tail(period).mean()
    if loss == 0:
        return 100.0 if gain > 0 else 50.0
    rs = gain / loss
    return float(100 - 100 / (1 + rs))


# ═══════════════════════════════════════════════════════
#  wrapped 方法 — 包装器（先过滤再打分）
# ═══════════════════════════════════════════════════════

def _market_timing_signal(etf_data: Dict[str, pd.DataFrame],
                          as_of_date: pd.Timestamp) -> str:
    """
    大盘择时三态信号：
      - "bull":  沪深300 > MA60，且 MA60 趋势向上 → 正常做多
      - "bear":  沪深300 < MA60，且 MA60 趋势向下 → 空仓持币
      - "mixed": 价格和均线方向不一致 → 谨慎（低波动防御）
    """
    if "510300" not in etf_data:
        return "bull"
    df = etf_data["510300"]
    if not _min_trading_days(df, as_of_date, 120):
        return "bull"
    sliced = df[df['日期'] <= as_of_date].tail(120)
    if len(sliced) < 80:
        return "bull"
    ma60 = float(sliced['收盘'].tail(60).mean())
    current = float(sliced.iloc[-1]['收盘'])
    # MA60 趋势：20 天前的 MA60 vs 现在的 MA60
    ma60_20d_ago = float(sliced.iloc[-80:-20]['收盘'].mean())
    ma_rising = ma60 > ma60_20d_ago

    above_ma = current > ma60
    if above_ma and ma_rising:
        return "bull"
    elif not above_ma and not ma_rising:
        return "bear"
    else:
        return "mixed"


def reversal_with_timing(etf_data: Dict[str, pd.DataFrame],
                         as_of_date: pd.Timestamp) -> Dict[str, float]:
    """
    反转 + 大盘择时：
      - 沪深300 > MA60：正常反转选跌最多的
      - 沪深300 < MA60：低波动防御
    """
    above_ma = _simple_ma_filter(etf_data, as_of_date)
    if above_ma:
        return _per_etf_to_cross(etf_data, as_of_date, reversal_3m)
    else:
        return _per_etf_to_cross(etf_data, as_of_date, low_volatility)


def _simple_ma_filter(etf_data: Dict[str, pd.DataFrame],
                      as_of_date: pd.Timestamp) -> bool:
    """简单的 MA60 过滤：价格在均线上方 = True"""
    if "510300" not in etf_data:
        return True
    df = etf_data["510300"]
    if not _min_trading_days(df, as_of_date, 120):
        return True
    sliced = df[df['日期'] <= as_of_date].tail(120)
    if len(sliced) < 60:
        return True
    ma60 = float(sliced['收盘'].tail(60).mean())
    current = float(sliced.iloc[-1]['收盘'])
    return current > ma60


def reversal_enhanced(etf_data: Dict[str, pd.DataFrame],
                      as_of_date: pd.Timestamp) -> Dict[str, float]:
    """
    反转增强：
      - 大盘 bull：反转选跌最多的，但只选 MA60 上方的 ETF（不接飞刀）
      - 大盘非 bull：低波动防御
    """
    signal = _market_timing_signal(etf_data, as_of_date)
    if signal == "bull":
        scores = {}
        for code, df in etf_data.items():
            if not _min_trading_days(df, as_of_date, 126):
                continue
            sliced = df[df['日期'] <= as_of_date].tail(120)
            if len(sliced) < 60:
                continue
            ma60 = float(sliced['收盘'].tail(60).mean())
            if sliced.iloc[-1]['收盘'] < ma60:
                continue  # 排除弱势 ETF
            s = reversal_3m(df, as_of_date)
            if s is not None and not np.isnan(s) and not np.isinf(s):
                scores[code] = float(s)
        return scores
    else:
        return _per_etf_to_cross(etf_data, as_of_date, low_volatility)


def regime_adaptive(etf_data: Dict[str, pd.DataFrame],
                    as_of_date: pd.Timestamp) -> Dict[str, float]:
    """
    市场状态自适应：根据沪深300判断趋势/震荡/下跌，自动切换策略。

    状态判断（510300 沪深300）：
      - 趋势上涨：价格 > MA60、MA60 上升、>60% ETF 在 MA60 上方 → 动量追涨
      - 趋势下跌：价格 < MA60、MA60 下降、<40% ETF 在 MA60 上方 → 空仓避险
      - 震荡市：其余情况 → 反转抄底

    这解决了反转策略在单边牛市中跑输的问题（如 2023 年纳指 +50%，反转 -10.6%）。
    """
    if "510300" not in etf_data:
        return _per_etf_to_cross(etf_data, as_of_date, reversal_3m)

    df300 = etf_data["510300"]
    if not _min_trading_days(df300, as_of_date, 120):
        return _per_etf_to_cross(etf_data, as_of_date, reversal_3m)

    sliced = df300[df300['日期'] <= as_of_date].tail(120)
    if len(sliced) < 80:
        return _per_etf_to_cross(etf_data, as_of_date, reversal_3m)

    ma60 = float(sliced['收盘'].tail(60).mean())
    current = float(sliced.iloc[-1]['收盘'])
    ma60_20d_ago = float(sliced.iloc[-80:-20]['收盘'].mean())
    ma_rising = ma60 > ma60_20d_ago

    # 计算广度：多少比例的 ETF 在 MA60 上方
    etfs_above = 0
    etfs_checked = 0
    for code, df in etf_data.items():
        if not _min_trading_days(df, as_of_date, 60):
            continue
        s = df[df['日期'] <= as_of_date].tail(60)
        if len(s) < 30:
            continue
        m = float(s['收盘'].mean())
        p = float(s.iloc[-1]['收盘'])
        if p > m:
            etfs_above += 1
        etfs_checked += 1

    breadth = etfs_above / max(etfs_checked, 1)

    above_ma = current > ma60

    if above_ma and ma_rising and breadth > 0.6:
        # 趋势上涨 → 动量追涨
        return _per_etf_to_cross(etf_data, as_of_date, momentum_3m)
    elif not above_ma and not ma_rising and breadth < 0.4:
        # 趋势下跌 → 空仓
        return {}
    else:
        # 震荡 → 反转抄底
        return _per_etf_to_cross(etf_data, as_of_date, reversal_3m)


def cash_managed_reversal(etf_data: Dict[str, pd.DataFrame],
                          as_of_date: pd.Timestamp) -> Dict[str, float]:
    """
    现金管理反转：根据市场广度动态调整持仓数量。
      - 广度 > 50%：选 3 只，满仓
      - 广度 30-50%：选 2 只，67% 仓位
      - 广度 < 30%：选 1 只，33% 仓位

    返回 dict 的 key 数量控制持仓大小，其余资金视为现金。
    广度 = ETF 在 MA60 上方的占比。
    """
    # 计算市场广度
    etfs_above = 0
    etfs_checked = 0
    for code, df in etf_data.items():
        if not _min_trading_days(df, as_of_date, 60):
            continue
        s = df[df['日期'] <= as_of_date].tail(60)
        if len(s) < 30:
            continue
        m = float(s['收盘'].mean())
        p = float(s.iloc[-1]['收盘'])
        if p > m:
            etfs_above += 1
        etfs_checked += 1

    breadth = etfs_above / max(etfs_checked, 1)

    if breadth > 0.5:
        top_n_effective = 3
    elif breadth > 0.3:
        top_n_effective = 2
    else:
        top_n_effective = 1

    # 用反转打分，但只返回前 top_n_effective 只
    all_scores = _per_etf_to_cross(etf_data, as_of_date, reversal_3m)
    ranked = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    return {code: score for code, score in ranked[:top_n_effective]}


def _per_etf_to_cross(etf_data: Dict[str, pd.DataFrame],
                      as_of_date: pd.Timestamp,
                      fn: Callable) -> Dict[str, float]:
    """将 per_etf 函数转为 cross 格式"""
    scores = {}
    for code, df in etf_data.items():
        try:
            s = fn(df, as_of_date)
            if s is not None and not np.isnan(s) and not np.isinf(s):
                scores[code] = float(s)
        except Exception:
            pass
    return scores


# ═══════════════════════════════════════════════════════
#  方法注册表
# ═══════════════════════════════════════════════════════

# 格式: {显示名: (key, type, callable)}
# type: "per_etf" | "cross" | "wrapped"
METHODS = {
    # per_etf 方法
    "1月动量":           ("mom1",     "per_etf", momentum_1m),
    "3月动量":           ("mom3",     "per_etf", momentum_3m),
    "6月动量":           ("mom6",     "per_etf", momentum_6m),
    "风险调整(3月夏普)":   ("sharpe3",  "per_etf", sharpe_3m),
    "反转(均值回归)":     ("rev3",     "per_etf", reversal_3m),
    "反转(多周期加权)":     ("rev_multi_tf", "per_etf", reversal_multi_tf),
    "反转(缩量确认)":      ("rev_vol",  "per_etf", reversal_volume_confirm),
    "反转(RSI超卖)":       ("rev_rsi",  "per_etf", reversal_rsi_oversold),
    "低波动防御":         ("lowvol",   "per_etf", low_volatility),
    # cross 方法
    "多因子综合(横截面)":  ("combo2",   "cross",   cross_composite),
    # wrapped 方法
    "反转+大盘择时":      ("rev_timing", "wrapped", reversal_with_timing),
    "反转增强(排除弱趋势)":  ("rev_enhanced", "wrapped", reversal_enhanced),
    "自适应(趋势+反转)":     ("regime_ad", "wrapped", regime_adaptive),
    "现金管理反转":          ("cash_rev", "wrapped", cash_managed_reversal),
}
