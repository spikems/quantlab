"""Index period returns service — computes 1W/1M/YTD/1Y/3Y/5Y for NDX, SPX, CSI300."""
import sys
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import numpy as np

from web.cache_manager import get_cache

CACHE_KEY = "index_returns"
CACHE_TTL = 6 * 3600


def _compute_return(df, df_all, days_ago):
    """Compute return from days_ago to latest close. df_all has full history."""
    if df_all is None or len(df_all) < 2:
        return None
    cutoff = datetime.now() - timedelta(days=days_ago)
    past = df_all[df_all['date'] <= cutoff]
    if len(past) == 0:
        return None
    past_close = past.iloc[-1]['close']
    latest_close = df_all.iloc[-1]['close']
    if past_close <= 0:
        return None
    return (latest_close / past_close - 1) * 100


def _compute_returns_for_index(df):
    """Compute all period returns for one index DataFrame."""
    if df is None or len(df) < 2:
        return {}

    latest = df.iloc[-1]
    latest_close = latest['close']

    def pct_change(days):
        cutoff = datetime.now() - timedelta(days=days)
        past = df[df['date'] <= cutoff]
        if len(past) == 0:
            return None
        past_close = past.iloc[-1]['close']
        if past_close <= 0:
            return None
        return round((latest_close / past_close - 1) * 100, 2)

    # YTD
    current_year = datetime.now().year
    year_start = df[df['date'].dt.year == current_year]
    ytd = None
    if len(year_start) > 0:
        ytd = round((latest_close / year_start.iloc[0]['close'] - 1) * 100, 2)

    return {
        "1w": pct_change(7),
        "1m": pct_change(30),
        "ytd": ytd,
        "1y": pct_change(365),
        "3y": pct_change(365 * 3),
        "5y": pct_change(365 * 5),
    }


def _compute_all():
    import akshare as ak

    results = {}

    # NDX
    try:
        ndx = ak.index_us_stock_sina(symbol=".NDX")
        ndx.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']
        ndx['date'] = pd.to_datetime(ndx['date'])
        ndx['close'] = pd.to_numeric(ndx['close'], errors='coerce')
        ndx = ndx.dropna(subset=['close', 'date']).sort_values('date').reset_index(drop=True)
        results["ndx"] = _compute_returns_for_index(ndx)
        results["ndx"]["name"] = "纳斯达克100"
    except Exception as e:
        results["ndx"] = {"name": "纳斯达克100", "error": str(e)}

    # SPX
    try:
        spx = ak.index_us_stock_sina(symbol=".INX")
        spx.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']
        spx['date'] = pd.to_datetime(spx['date'])
        spx['close'] = pd.to_numeric(spx['close'], errors='coerce')
        spx = spx.dropna(subset=['close', 'date']).sort_values('date').reset_index(drop=True)
        results["spx"] = _compute_returns_for_index(spx)
        results["spx"]["name"] = "标普500"
    except Exception as e:
        results["spx"] = {"name": "标普500", "error": str(e)}

    # SSE Composite
    try:
        sse = ak.stock_zh_index_daily(symbol="sh000001")
        sse['date'] = pd.to_datetime(sse['date'])
        sse = sse.dropna(subset=['close', 'date']).sort_values('date').reset_index(drop=True)
        results["sse"] = _compute_returns_for_index(sse)
        results["sse"]["name"] = "上证指数"
    except Exception as e:
        results["sse"] = {"name": "上证指数", "error": str(e)}

    results["as_of"] = datetime.now().strftime("%Y-%m-%d")
    return results


def get_index_returns():
    cache = get_cache()
    return cache.get(CACHE_KEY, CACHE_TTL, _compute_all)
