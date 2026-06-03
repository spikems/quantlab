"""
ETF 特征工程

对给定 as_of 日期，从 OHLCV 历史数据中计算 ~40 维特征。
特征分两类：
  - per_etf: 单只 ETF 独立计算
  - cross_sectional: 横截面 z-score，依赖全池 ETF

所有特征只用 as_of 及之前的数据，无 forward-looking bias。
"""
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from lib.indicators import (
    calculate_rsi,
    calculate_macd,
    calculate_atr,
    volume_ratio,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    sma,
)

# 缓存 CSI300 数据
_CSI300_CACHE: Optional[pd.DataFrame] = None


def _load_csi300() -> pd.DataFrame:
    global _CSI300_CACHE
    if _CSI300_CACHE is None:
        path = Path(__file__).parent.parent / "data" / "cache" / "csi300_daily.csv"
        if path.exists():
            _CSI300_CACHE = pd.read_csv(path, parse_dates=["date"])
            _CSI300_CACHE = _CSI300_CACHE.sort_values("date").reset_index(drop=True)
        else:
            _CSI300_CACHE = pd.DataFrame()
    return _CSI300_CACHE


# ── Per-ETF 特征 ──────────────────────────────────────────

def _sliced(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """截取 as_of 及之前的数据"""
    return df[df["日期"] <= as_of].copy()


def _price_n_days_ago(df: pd.DataFrame, as_of: pd.Timestamp, n: int) -> Optional[float]:
    """n 天前的收盘价"""
    s = _sliced(df, as_of)
    if len(s) < n:
        return None
    val = s.iloc[-n]["收盘"]
    return float(val) if pd.notna(val) and val > 0 else None


def _momentum(df: pd.DataFrame, as_of: pd.Timestamp, days: int) -> Optional[float]:
    """N 日动量 (百分比)"""
    p0 = _price_n_days_ago(df, as_of, days)
    p1 = _price_n_days_ago(df, as_of, 1)
    if p0 is None or p1 is None or p0 <= 0:
        return None
    return (p1 / p0 - 1.0)


def _volatility(df: pd.DataFrame, as_of: pd.Timestamp, days: int) -> Optional[float]:
    """N 日年化波动率"""
    s = _sliced(df, as_of)
    if len(s) < max(days, 21):
        return None
    rets = s["收盘"].pct_change().dropna().tail(days)
    if len(rets) < 10:
        return None
    return float(rets.std() * np.sqrt(252))


def _max_dd(df: pd.DataFrame, as_of: pd.Timestamp, days: int) -> Optional[float]:
    """N 日最大回撤"""
    s = _sliced(df, as_of)
    if len(s) < max(days, 21):
        return None
    prices = s["收盘"].tail(days)
    return calculate_max_drawdown(prices.tolist())


def _price_vs_ma(df: pd.DataFrame, as_of: pd.Timestamp, window: int) -> Optional[float]:
    """当前价格相对均线的偏离"""
    s = _sliced(df, as_of)
    if len(s) < window:
        return None
    close = s["收盘"]
    ma_series = sma(close, window)
    if ma_series is None or len(ma_series.dropna()) == 0:
        return None
    ma_val = float(ma_series.iloc[-1])
    if pd.isna(ma_val) or ma_val == 0:
        return None
    return float(close.iloc[-1] / ma_val - 1.0)


def _sharpe(df: pd.DataFrame, as_of: pd.Timestamp, days: int) -> Optional[float]:
    """N 日滚动夏普"""
    s = _sliced(df, as_of)
    if len(s) < max(days, 21):
        return None
    rets = s["收盘"].pct_change().dropna().tail(days)
    return calculate_sharpe_ratio(rets)


def _calmar(df: pd.DataFrame, as_of: pd.Timestamp, days_ret: int, days_dd: int) -> Optional[float]:
    """Calmar = 收益率 / |最大回撤|"""
    mom = _momentum(df, as_of, days_ret)
    dd = _max_dd(df, as_of, days_dd)
    if mom is None or dd is None or abs(dd) < 0.001:
        return None
    return mom / abs(dd)


def _rsi(df: pd.DataFrame, as_of: pd.Timestamp, period: int = 14) -> Optional[float]:
    """RSI(14)"""
    s = _sliced(df, as_of)
    if len(s) < period + 1:
        return None
    return calculate_rsi(s, period)


def _macd_hist(df: pd.DataFrame, as_of: pd.Timestamp) -> Optional[float]:
    """MACD histogram 最新值"""
    s = _sliced(df, as_of)
    if len(s) < 35:
        return None
    macd_result = calculate_macd(s)
    if macd_result is None:
        return None
    hist = macd_result.get("histogram")
    if hist is None:
        return None
    return float(hist)


def _atr_pct(df: pd.DataFrame, as_of: pd.Timestamp, period: int = 14) -> Optional[float]:
    """ATR(14) / 收盘价"""
    s = _sliced(df, as_of)
    if len(s) < period + 1:
        return None
    atr_val = calculate_atr(s, period)
    close = s["收盘"].iloc[-1]
    if atr_val is None or close <= 0:
        return None
    return float(atr_val / close)


def _vol_ratio(df: pd.DataFrame, as_of: pd.Timestamp, period: int = 20) -> Optional[float]:
    """量比: 最新成交量 / N日均量"""
    s = _sliced(df, as_of)
    if len(s) < period + 1:
        return None
    return volume_ratio(s, period)


def _positive_month_ratio(df: pd.DataFrame, as_of: pd.Timestamp, months: int) -> Optional[float]:
    """近 N 个月月度正收益比例"""
    s = _sliced(df, as_of)
    if len(s) < months * 21:
        return None
    s = s.copy()
    s["month"] = s["日期"].dt.to_period("M")
    monthly = s.groupby("month").agg({"收盘": ["first", "last"]})
    monthly.columns = ["first", "last"]
    monthly["ret"] = monthly["last"] / monthly["first"] - 1
    recent = monthly.tail(months)
    return float((recent["ret"] > 0).mean())


# ── R7 新增：成交量-价格互动 ─────────────────────────────

def _up_vol_ratio(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 21) -> Optional[float]:
    """上涨日平均成交量 / 下跌日平均成交量"""
    s = _sliced(df, as_of)
    if len(s) < days + 1:
        return None
    recent = s.tail(days).copy()
    rets = recent["收盘"].pct_change().dropna()
    if "成交量" not in recent.columns or len(rets) < 5:
        return None
    up_mask = rets > 0
    dn_mask = rets < 0
    up_vol = recent["成交量"].iloc[1:][up_mask.values].mean()
    dn_vol = recent["成交量"].iloc[1:][dn_mask.values].mean()
    if pd.isna(up_vol) or pd.isna(dn_vol) or dn_vol == 0:
        return None
    return float(up_vol / dn_vol)


def _vol_price_corr(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 21) -> Optional[float]:
    """日收益与日成交量的 Pearson 相关"""
    s = _sliced(df, as_of)
    if len(s) < days + 1 or "成交量" not in s.columns:
        return None
    recent = s.tail(days + 1)
    rets = recent["收盘"].pct_change().dropna()
    vols = recent["成交量"].iloc[1:]
    if len(rets) < 10:
        return None
    corr = rets.corr(vols)
    return float(corr) if pd.notna(corr) else None


def _vol_trend(df: pd.DataFrame, as_of: pd.Timestamp, short: int = 5, long: int = 21) -> Optional[float]:
    """短均量 / 长均量 — 量能加速/衰竭"""
    s = _sliced(df, as_of)
    if len(s) < long + 1 or "成交量" not in s.columns:
        return None
    short_ma = s["成交量"].tail(short).mean()
    long_ma = s["成交量"].tail(long).mean()
    if long_ma == 0:
        return None
    return float(short_ma / long_ma)


# ── R7 新增：基准相对强度 ─────────────────────────────────

def _excess_return(df: pd.DataFrame, as_of: pd.Timestamp, days: int) -> Optional[float]:
    """相对 CSI300 的超额收益"""
    mom = _momentum(df, as_of, days)
    csi = _load_csi300()
    if mom is None or csi.empty:
        return None
    idx = csi[csi["date"] <= as_of]
    if len(idx) < days:
        return None
    csi_ret = float(idx["close"].iloc[-1] / idx["close"].iloc[-days] - 1)
    return mom - csi_ret


def _beta_alpha(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 63):
    """CAPM β 和 Jensen's alpha 对 CSI300，返回 (beta, alpha)"""
    s = _sliced(df, as_of)
    csi = _load_csi300()
    if len(s) < days + 1 or csi.empty:
        return None, None
    idx = csi[csi["date"] <= as_of].tail(days + 1)
    if len(idx) < days:
        return None, None
    etf_rets = s["收盘"].pct_change().dropna().tail(days)
    csi_rets = idx["close"].pct_change().dropna()
    common_len = min(len(etf_rets), len(csi_rets))
    if common_len < 20:
        return None, None
    etf_rets = etf_rets.iloc[-common_len:]
    csi_rets = csi_rets.iloc[-common_len:]
    # Use numpy for covariance (pandas aligns by index which won't match)
    etf_arr = etf_rets.values
    csi_arr = csi_rets.values
    cov = float(np.cov(etf_arr, csi_arr)[0, 1])
    var = float(np.var(csi_arr))
    if var == 0:
        return None, None
    beta = cov / var
    alpha = float(np.mean(etf_arr)) - beta * float(np.mean(csi_arr))
    return beta, alpha


# ── R7 新增：趋势质量 ─────────────────────────────────────

def _ma_alignment(df: pd.DataFrame, as_of: pd.Timestamp) -> Optional[float]:
    """均线排列评分: (MA20>MA60) + (MA60>MA120) → 0-2"""
    s = _sliced(df, as_of)
    if len(s) < 120:
        return None
    close = s["收盘"]
    ma20 = float(close.tail(20).mean())
    ma60 = float(close.tail(60).mean())
    ma120 = float(close.tail(120).mean())
    score = (1 if ma20 > ma60 else 0) + (1 if ma60 > ma120 else 0)
    return float(score)


def _trend_strength(df: pd.DataFrame, as_of: pd.Timestamp, window: int = 21) -> Optional[float]:
    """趋势强度: abs(price/MA20-1) × sign(ret_1m)"""
    s = _sliced(df, as_of)
    if len(s) < max(window, 21):
        return None
    close = s["收盘"]
    ma = float(close.tail(window).mean())
    if ma == 0:
        return None
    dev = float(close.iloc[-1] / ma - 1)
    ret_1m = _momentum(df, as_of, 21)
    sign = 1 if (ret_1m or 0) >= 0 else -1
    return abs(dev) * sign


def _price_vs_high(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 21) -> Optional[float]:
    """当前价 / N日最高价"""
    s = _sliced(df, as_of)
    if len(s) < days:
        return None
    high = float(s["收盘"].tail(days).max())
    close = float(s["收盘"].iloc[-1])
    if high == 0:
        return None
    return close / high


# ── R7 新增：尾部风险 ─────────────────────────────────────

def _max_daily_ret(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 21) -> Optional[float]:
    """N日内最大单日涨幅（MAX效应，负向预测）"""
    s = _sliced(df, as_of)
    if len(s) < days + 1:
        return None
    rets = s["收盘"].pct_change().dropna().tail(days)
    if len(rets) < 5:
        return None
    return float(rets.max())


def _skewness(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 21) -> Optional[float]:
    """N日日收益偏度"""
    s = _sliced(df, as_of)
    if len(s) < days + 1:
        return None
    rets = s["收盘"].pct_change().dropna().tail(days)
    if len(rets) < 10:
        return None
    return float(rets.skew())


def _downside_vol(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 21) -> Optional[float]:
    """仅负收益日的 std"""
    s = _sliced(df, as_of)
    if len(s) < days + 1:
        return None
    rets = s["收盘"].pct_change().dropna().tail(days)
    neg = rets[rets < 0]
    if len(neg) < 3:
        return None
    return float(neg.std() * np.sqrt(252))


def _drawdown_depth(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 252) -> Optional[float]:
    """当前距 N 日高点的回撤深度"""
    s = _sliced(df, as_of)
    if len(s) < days:
        return None
    high = float(s["收盘"].tail(days).max())
    close = float(s["收盘"].iloc[-1])
    if high == 0:
        return None
    return close / high - 1


# ── R7 新增：波动率结构 ───────────────────────────────────

def _vol_ratio_short_long(df: pd.DataFrame, as_of: pd.Timestamp, short: int = 21, long: int = 63) -> Optional[float]:
    """短期波动 / 长期波动（波动率扩张/收缩）"""
    vol_s = _volatility(df, as_of, short)
    vol_l = _volatility(df, as_of, long)
    if vol_s is None or vol_l is None or vol_l == 0:
        return None
    return vol_s / vol_l


def _ret_vol_ratio(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 21) -> Optional[float]:
    """收益-风险效率: ret / vol"""
    ret = _momentum(df, as_of, days)
    vol = _volatility(df, as_of, days)
    if ret is None or vol is None or vol == 0:
        return None
    return ret / vol


def _turnover_accel(df: pd.DataFrame, as_of: pd.Timestamp, short: int = 5, long: int = 20) -> Optional[float]:
    """换手率加速: 短期均量 / 长期均量"""
    s = _sliced(df, as_of)
    if "成交量" not in s.columns or len(s) < long + 1:
        return None
    short_avg = s["成交量"].tail(short).mean()
    long_avg = s["成交量"].tail(long).mean()
    if long_avg == 0:
        return None
    return float(short_avg / long_avg)


# ── 市场环境特征 ───────────────────────────────────────────

def _market_features(as_of: pd.Timestamp) -> Dict[str, Optional[float]]:
    """计算市场环境特征"""
    csi = _load_csi300()
    if csi.empty:
        return {
            "csi300_vs_ma120": None, "csi300_vs_ma200": None,
            "market_breadth": None, "csi300_ret_1m": None, "csi300_ret_3m": None,
        }

    idx = csi[csi["date"] <= as_of].copy()
    if len(idx) < 200:
        return {
            "csi300_vs_ma120": None, "csi300_vs_ma200": None,
            "market_breadth": None, "csi300_ret_1m": None, "csi300_ret_3m": None,
        }

    close = idx["close"]
    ma120_series = sma(close, 120)
    ma200_series = sma(close, 200)
    latest = float(close.iloc[-1])
    ma120_val = float(ma120_series.iloc[-1]) if len(ma120_series.dropna()) > 0 else None
    ma200_val = float(ma200_series.iloc[-1]) if len(ma200_series.dropna()) > 0 else None

    features = {
        "csi300_vs_ma120": float(latest / ma120_val - 1) if ma120_val and ma120_val > 0 else None,
        "csi300_vs_ma200": float(latest / ma200_val - 1) if ma200_val and ma200_val > 0 else None,
        "csi300_ret_1m": float(close.iloc[-1] / close.iloc[-min(21, len(close))] - 1),
        "csi300_ret_3m": float(close.iloc[-1] / close.iloc[-min(63, len(close))] - 1),
    }
    return features


def _market_breadth(etf_data: Dict[str, pd.DataFrame], as_of: pd.Timestamp) -> Optional[float]:
    """计算市场广度: % ETF 价格 > MA60"""
    count = 0
    total = 0
    for df in etf_data.values():
        pv = _price_vs_ma(df, as_of, 60)
        if pv is not None:
            total += 1
            if pv > 0:
                count += 1
    if total == 0:
        return None
    return count / total


# ── 主函数 ────────────────────────────────────────────────


def compute_features(
    etf_data: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    sector_map: Optional[Dict[str, str]] = None,
    name_map: Optional[Dict[str, str]] = None,
    etf_meta: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    计算所有 ETF 在 as_of 时刻的特征矩阵。

    Args:
        etf_data: {code: DataFrame(日期, 开盘, 最高, 最低, 收盘, 成交量, 成交额)}
        as_of: 特征截止日期（仅用此日期及之前的数据）
        sector_map: {code: sector}
        name_map: {code: name}
        etf_meta: 包含 代码, 市值估算, 类型 等元数据

    Returns:
        DataFrame: index=code, columns=features (~40 维)
    """
    if sector_map is None:
        sector_map = {}
    if name_map is None:
        name_map = {}

    rows = []
    codes_list = []

    for code, df in etf_data.items():
        s = _sliced(df, as_of)
        if len(s) < 252:  # 至少 1 年历史
            continue

        codes_list.append(code)
        feats: Dict[str, Optional[float]] = {}

        # 短期动量
        feats["ret_1w"] = _momentum(df, as_of, 5)
        feats["ret_2w"] = _momentum(df, as_of, 10)
        feats["ret_1m"] = _momentum(df, as_of, 21)
        feats["ret_3m"] = _momentum(df, as_of, 63)

        # 中期动量
        feats["ret_6m"] = _momentum(df, as_of, 126)
        feats["ret_12m"] = _momentum(df, as_of, 252)

        # 技术指标
        feats["rsi_14"] = _rsi(df, as_of)
        feats["macd_hist"] = _macd_hist(df, as_of)
        feats["price_vs_ma20"] = _price_vs_ma(df, as_of, 20)
        feats["price_vs_ma60"] = _price_vs_ma(df, as_of, 60)
        feats["price_vs_ma120"] = _price_vs_ma(df, as_of, 120)
        feats["atr_14_pct"] = _atr_pct(df, as_of)
        feats["vol_ratio_20"] = _vol_ratio(df, as_of)

        # 风险
        feats["vol_1m"] = _volatility(df, as_of, 21)
        feats["vol_3m"] = _volatility(df, as_of, 63)
        feats["max_dd_1m"] = _max_dd(df, as_of, 21)
        feats["max_dd_3m"] = _max_dd(df, as_of, 63)
        feats["max_dd_6m"] = _max_dd(df, as_of, 126)

        # 风险调整
        feats["sharpe_3m"] = _sharpe(df, as_of, 63)
        feats["calmar_3m"] = _calmar(df, as_of, 63, 63)

        # 稳定性
        feats["positive_months_12m"] = _positive_month_ratio(df, as_of, 12)

        # ETF 元数据
        feats["sector"] = sector_map.get(code, "其他")
        feats["name"] = name_map.get(code, "")

        # 成立年限：从历史数据最早日期推算（唯一保留的 ETF 属性特征；
        # log_size 已删除，因为 etf_meta 是构建时的当前快照，对历史样本存在未来信息泄露）
        first_date = s["日期"].min()
        feats["age_years"] = (as_of - first_date).days / 365.25

        # 跨境标记
        name = name_map.get(code, "")
        feats["is_cross_border"] = 1 if any(
            kw in name for kw in ["QDII", "纳斯达克", "纳指", "标普", "恒生",
                                   "港股", "中概", "日经", "德国", "印度", "海外"]
        ) else 0

        # 基线反转信号
        from lib.scoring import reversal_3m, reversal_multi_tf
        feats["reversal_3m"] = reversal_3m(df, as_of)
        feats["reversal_multi_tf"] = reversal_multi_tf(df, as_of)

        # R7 新增：成交量-价格互动
        feats["up_vol_ratio_1m"] = _up_vol_ratio(df, as_of, 21)
        feats["vol_price_corr_1m"] = _vol_price_corr(df, as_of, 21)
        feats["vol_trend_1m"] = _vol_trend(df, as_of, 5, 21)
        feats["amount_ratio_20"] = _vol_ratio(df, as_of, 20)

        # R7 新增：基准相对强度
        feats["excess_ret_1m"] = _excess_return(df, as_of, 21)
        feats["excess_ret_3m"] = _excess_return(df, as_of, 63)
        beta_val, alpha_val = _beta_alpha(df, as_of, 63)
        feats["beta_3m"] = beta_val
        feats["alpha_3m"] = alpha_val

        # R7 新增：趋势质量
        feats["ma_alignment"] = _ma_alignment(df, as_of)
        feats["trend_strength_1m"] = _trend_strength(df, as_of, 21)
        feats["price_vs_high_1m"] = _price_vs_high(df, as_of, 21)

        # R7 新增：尾部风险
        feats["max_daily_ret_1m"] = _max_daily_ret(df, as_of, 21)
        feats["skew_1m"] = _skewness(df, as_of, 21)
        feats["downside_vol_1m"] = _downside_vol(df, as_of, 21)
        feats["drawdown_depth"] = _drawdown_depth(df, as_of, 252)

        # R7 新增：波动率结构
        feats["vol_ratio_1m_3m"] = _vol_ratio_short_long(df, as_of, 21, 63)
        feats["ret_vol_ratio_1m"] = _ret_vol_ratio(df, as_of, 21)
        feats["turnover_accel"] = _turnover_accel(df, as_of, 5, 20)

        rows.append(feats)

    if not rows:
        return pd.DataFrame()

    X = pd.DataFrame(rows)
    X = X.set_index("name", drop=False)  # 保留 name 列用于后续

    # ── Cross-sectional z-scores ──
    for col in ["ret_1w", "ret_1m", "ret_3m", "ret_6m", "ret_12m",
                "sharpe_3m", "vol_1m", "rsi_14",
                "excess_ret_1m", "excess_ret_3m", "alpha_3m", "downside_vol_1m"]:
        if col in X.columns:
            vals = X[col].dropna()
            if len(vals) > 5:
                mean, std = vals.mean(), vals.std()
                if std > 0:
                    X[f"z_{col}"] = X[col].apply(
                        lambda x: (x - mean) / std if pd.notna(x) else None
                    )
                else:
                    X[f"z_{col}"] = None
            else:
                X[f"z_{col}"] = None

    # ── Sector relative rank ──
    if "ret_1m" in X.columns:
        X["sector_rank_1m"] = X.groupby("sector")["ret_1m"].rank(pct=True)

    # ── Market breadth ──
    X["market_breadth"] = _market_breadth(etf_data, as_of)

    # ── Market regime features (same for all ETFs) ──
    mkt = _market_features(as_of)
    for k, v in mkt.items():
        X[k] = v

    # ── Sector one-hot ──
    all_sectors = ["宽基", "科技", "新能源", "消费", "医药", "金融",
                   "军工", "周期", "传媒游戏", "红利价值", "跨境QDII", "黄金商品", "其他"]
    for sec in all_sectors:
        col_name = f"sector_{sec}"
        X[col_name] = (X["sector"] == sec).astype(int)

    # ── Final feature set ──
    feature_cols = [
        # Momentum
        "ret_1w", "ret_2w", "ret_1m", "ret_3m", "ret_6m", "ret_12m",
        # Technical
        "rsi_14", "macd_hist", "price_vs_ma20", "price_vs_ma60", "price_vs_ma120",
        "atr_14_pct", "vol_ratio_20",
        # Risk
        "vol_1m", "vol_3m", "max_dd_1m", "max_dd_3m", "max_dd_6m",
        # Risk-adjusted
        "sharpe_3m", "calmar_3m",
        # Stability
        "positive_months_12m",
        # Cross-sectional
        "z_ret_1w", "z_ret_1m", "z_ret_3m", "z_ret_6m", "z_ret_12m",
        "z_sharpe_3m", "z_vol_1m", "z_rsi_14",
        "sector_rank_1m",
        # Market environment
        "csi300_vs_ma120", "csi300_vs_ma200", "market_breadth",
        "csi300_ret_1m", "csi300_ret_3m",
        # ETF attributes
        "age_years", "is_cross_border",
        # Sector dummies
        "sector_宽基", "sector_科技", "sector_新能源", "sector_消费",
        "sector_医药", "sector_金融", "sector_军工", "sector_周期",
        "sector_传媒游戏", "sector_红利价值", "sector_跨境QDII", "sector_黄金商品", "sector_其他",
        # Baseline signals
        "reversal_3m", "reversal_multi_tf",
        # R7: Volume-price interaction
        "up_vol_ratio_1m", "vol_price_corr_1m", "vol_trend_1m", "amount_ratio_20",
        # R7: Benchmark relative
        "excess_ret_1m", "excess_ret_3m", "beta_3m", "alpha_3m",
        "z_excess_ret_1m", "z_excess_ret_3m", "z_alpha_3m",
        # R7: Trend quality
        "ma_alignment", "trend_strength_1m", "price_vs_high_1m",
        # R7: Tail risk
        "max_daily_ret_1m", "skew_1m", "downside_vol_1m", "drawdown_depth",
        "z_downside_vol_1m",
        # R7: Volatility structure
        "vol_ratio_1m_3m", "ret_vol_ratio_1m", "turnover_accel",
    ]

    # Keep only columns that exist
    available = [c for c in feature_cols if c in X.columns]
    result = X[available].copy()

    # Set proper index
    result.index = codes_list  # ETF codes
    result.index.name = "code"

    return result
