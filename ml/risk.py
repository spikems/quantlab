"""
风控层 (wrapped scorer)

包装 Alpha 模型，添加：
  1. 市场环境判断：CSI300 趋势恶化时切防御选股
  2. 行业分散：Top-5 最多 2 只同赛道
  3. 低波动过滤：波动异常时降仓

注意：组合级 DD 断路器 + 胜率守卫需要在回测引擎层面实现
（见 ml/backtest.py），此处仅做市场信号层面的风控。
"""
from pathlib import Path
from typing import Dict, List, Optional, Callable

import numpy as np
import pandas as pd

CSI300_PATH = Path(__file__).parent.parent / "data" / "cache" / "csi300_daily.csv"


def _load_csi300() -> pd.DataFrame:
    if CSI300_PATH.exists():
        df = pd.read_csv(CSI300_PATH, parse_dates=["date"])
        return df.sort_values("date").reset_index(drop=True)
    return pd.DataFrame()


def _market_regime(as_of: pd.Timestamp) -> str:
    """
    判断市场状态: "bull" | "transition" | "bear"

    bear: CSI300 < MA120 → 防御
    transition: MA120 < CSI300 < MA200 → 中性
    bull: CSI300 > MA200 → 进攻
    """
    idx = _load_csi300()
    if idx.empty:
        return "bull"

    s = idx[idx["date"] <= as_of]
    if len(s) < 200:
        return "bull"

    from lib.indicators import sma
    close = s["close"]
    ma120 = sma(close, 120)
    ma200 = sma(close, 200)

    if ma120 is None or ma200 is None:
        return "bull"

    latest = close.iloc[-1]
    if latest < ma120:
        return "bear"
    elif latest < ma200:
        return "transition"
    return "bull"


class RiskManagedScorer:
    """
    带市场风控的 wrapped scorer。

    根据 CSI300 市场状态自动切换：
      - bull: ML Alpha 正常选股 + 行业分散
      - transition: ML Alpha + 行业分散 + 低波动过滤
      - bear: 纯防御（高夏普 + 低波动）

    Usage:
        from ml.model import ETFMLScorer
        from ml.risk import RiskManagedScorer
        from ml.universe import get_sector_map

        ml = ETFMLScorer("ml/models/lgb_weekly_topn.txt")
        scorer = RiskManagedScorer(ml, get_sector_map(), top_n=5)
    """

    def __init__(
        self,
        alpha_scorer: Callable,
        sector_map: Optional[Dict[str, str]] = None,
        top_n: int = 5,
        max_per_sector: int = 2,
    ):
        self.alpha = alpha_scorer
        self.sector_map = sector_map or {}
        self.top_n = top_n
        self.max_per_sector = max_per_sector

    def __call__(
        self,
        etf_data: Dict[str, pd.DataFrame],
        as_of: pd.Timestamp,
    ) -> Dict[str, float]:
        """
        wrapped scoring function。
        """
        regime = _market_regime(as_of)

        if regime == "bear":
            scores = self._defensive_score(etf_data, as_of)
        else:
            # bull / transition: ML Alpha
            try:
                scores = self.alpha(etf_data, as_of)
            except Exception:
                scores = self._defensive_score(etf_data, as_of)

        # 行业分散
        scores = self._sector_diversify(scores)

        # transition 额外加低波动过滤
        if regime == "transition":
            scores = self._lowvol_filter(scores, etf_data, as_of)

        return scores

    def _defensive_score(
        self,
        etf_data: Dict[str, pd.DataFrame],
        as_of: pd.Timestamp,
    ) -> Dict[str, float]:
        """防御打分：高夏普 + 低波动"""
        from ml.features import compute_features

        try:
            X = compute_features(etf_data, as_of)
        except Exception:
            return self._simple_defensive(etf_data, as_of)

        if X.empty:
            return {}

        scores = {}
        for code in X.index:
            sharpe = X.loc[code, "sharpe_3m"] if "sharpe_3m" in X.columns else None
            vol = X.loc[code, "vol_1m"] if "vol_1m" in X.columns else None

            s = 0.0
            if sharpe is not None and not np.isnan(sharpe):
                s += sharpe * 0.7
            if vol is not None and not np.isnan(vol) and vol > 0:
                s -= vol * 0.3
            scores[code] = s

        return {c: s for c, s in scores.items() if not np.isnan(s)}

    def _simple_defensive(
        self,
        etf_data: Dict[str, pd.DataFrame],
        as_of: pd.Timestamp,
    ) -> Dict[str, float]:
        """极简防御：选近期波动最低的 ETF"""
        scores = {}
        for code, df in etf_data.items():
            s = df[df["日期"] <= as_of]
            if len(s) < 63:
                continue
            rets = s["收盘"].pct_change().dropna().tail(63)
            if len(rets) < 20:
                continue
            scores[code] = -float(rets.std())
        return scores

    def _sector_diversify(self, scores: Dict[str, float]) -> Dict[str, float]:
        """行业分散：超过上限的 ETF 降权"""
        if not self.sector_map:
            return scores

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        sector_counts: Dict[str, int] = {}
        adjusted: Dict[str, float] = {}

        for code, score in ranked:
            sec = self.sector_map.get(code, "其他")
            count = sector_counts.get(sec, 0)
            if count >= self.max_per_sector:
                adjusted[code] = score - (count - self.max_per_sector + 1) * 0.5
            else:
                adjusted[code] = score
                sector_counts[sec] = count + 1

        return adjusted

    def _lowvol_filter(
        self,
        scores: Dict[str, float],
        etf_data: Dict[str, pd.DataFrame],
        as_of: pd.Timestamp,
    ) -> Dict[str, float]:
        """降低高波动 ETF 得分"""
        from ml.features import _volatility
        filtered = {}
        for code, score in scores.items():
            df = etf_data.get(code)
            if df is None:
                continue
            vol = _volatility(df, as_of, 63)
            if vol is not None and vol > 0.5:  # 年化波动 > 50% 惩罚
                filtered[code] = score - 1.0
            else:
                filtered[code] = score
        return filtered
