"""SSE Composite (上证指数) PE data service — uses akshare (legulegu source)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import akshare as ak

from web.cache_manager import get_cache

PE_VERY_LOW = 12     # ≈P10 since 1999
PE_LOW = 14          # ≈P25
PE_FAIR = 17         # ≈P50
PE_VERY_HIGH = 30    # ≈P75

CACHE_KEY = "sse_pe_data"
CACHE_TTL = 6 * 3600


def _compute_pe_data():
    df = ak.stock_market_pe_lg(symbol="上证")
    get_cache().set("sse_pe_df", df, CACHE_TTL)

    pe = df["平均市盈率"].dropna()
    current_pe = float(pe.iloc[-1])
    percentile = (pe < current_pe).sum() / len(pe) * 100

    if current_pe < PE_VERY_LOW:
        zone, zone_label, zone_color = "green", "极度低估", "#22c55e"
    elif current_pe < PE_LOW:
        zone, zone_label, zone_color = "green", "低估", "#22c55e"
    elif current_pe < PE_FAIR:
        zone, zone_label, zone_color = "yellow", "合理偏低", "#eab308"
    elif current_pe < PE_VERY_HIGH:
        zone, zone_label, zone_color = "orange", "合理偏高", "#f97316"
    else:
        zone, zone_label, zone_color = "red", "极度高估", "#ef4444"

    if current_pe < PE_VERY_LOW:
        suggestion = "极度低估，建议大幅加仓"
    elif current_pe < PE_LOW:
        suggestion = "低估区间，建议适度加仓"
    elif current_pe < PE_FAIR:
        suggestion = "合理偏低，正常定投"
    elif current_pe < PE_VERY_HIGH:
        suggestion = "合理偏高，保持定投，等 PE 回落再加仓"
    else:
        suggestion = "极度高估，谨慎定投"

    return {
        "current_pe": round(current_pe, 1),
        "percentile": round(percentile, 0),
        "zone": zone,
        "zone_label": zone_label,
        "zone_color": zone_color,
        "suggestion": suggestion,
        "thresholds": {
            "very_low": PE_VERY_LOW,
            "low": PE_LOW,
            "fair": PE_FAIR,
            "very_high": PE_VERY_HIGH,
        },
    }


def get_sse_pe():
    cache = get_cache()
    return cache.get(CACHE_KEY, CACHE_TTL, _compute_pe_data)
