"""PE dashboard data service."""
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tools.nasdaq_current_pe import (
    load_nasdaq_data, estimate_pe, get_pe_for_month,
    HISTORICAL_PE, PE_FAIR, PE_LOW, PE_VERY_LOW, PE_VERY_HIGH, MONTHLY_BASE,
)
from web.cache_manager import get_cache

PE_CACHE_KEY = "nasdaq_pe_data"
PE_CACHE_TTL = 6 * 3600  # 6 hours


def _compute_pe_data() -> dict:
    df = load_nasdaq_data()
    get_cache().set("nasdaq_df", df, PE_CACHE_TTL)
    today = datetime.now()
    current_year = today.year
    year_base_pe = HISTORICAL_PE.get(current_year, HISTORICAL_PE[2025])
    current_pe, latest_price, avg_price = estimate_pe(df, year_base_pe, current_year)

    # Compute historical percentile
    all_pe = []
    for year in HISTORICAL_PE:
        for month in range(1, 13):
            pe = get_pe_for_month(df, year, month)
            if pe:
                all_pe.append(pe)
    all_pe.sort()
    percentile = sum(1 for p in all_pe if p < current_pe) / max(len(all_pe), 1) * 100

    # Zone determination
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
        suggestion = "极度低估区间，建议大幅加仓"
    elif current_pe < PE_LOW:
        suggestion = "低估区间，建议适度加仓"
    elif current_pe < PE_FAIR:
        suggestion = "合理偏低，正常定投"
    elif current_pe < PE_VERY_HIGH:
        suggestion = "合理偏高，保持定投，等 PE 回落再加仓"
    else:
        suggestion = "极度高估，谨慎定投，不建议大额加仓"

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


def get_pe_data() -> dict:
    cache = get_cache()
    return cache.get(PE_CACHE_KEY, PE_CACHE_TTL, _compute_pe_data)
