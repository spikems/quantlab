"""S&P 500 PE data service."""
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import akshare as ak
import pandas as pd

from web.cache_manager import get_cache

PE_FAIR = 24
PE_LOW = 20
PE_VERY_LOW = 18
PE_VERY_HIGH = 32

HISTORICAL_PE = {
    2016: 23.0, 2017: 24.5, 2018: 20.5, 2019: 23.5, 2020: 30.0,
    2021: 28.5, 2022: 20.0, 2023: 24.0, 2024: 27.0, 2025: 26.0,
}

CACHE_KEY = "sp500_pe_data"
CACHE_TTL = 6 * 3600


def load_sp500_data():
    df = ak.index_us_stock_sina(symbol=".INX")
    df.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']
    df['date'] = pd.to_datetime(df['date'])
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df = df.dropna(subset=['close', 'date'])
    return df.sort_values('date').reset_index(drop=True)


def estimate_pe(df, year_base_pe, current_year):
    year_data = df[df['date'].dt.year == current_year]
    latest_price = df.iloc[-1]['close']
    avg_price = year_data['close'].mean() if len(year_data) > 0 else latest_price
    pe = year_base_pe * (latest_price / avg_price) if avg_price > 0 else year_base_pe
    return max(15, min(40, pe)), latest_price, avg_price


def get_pe_for_month(df, year, month):
    if year in HISTORICAL_PE:
        base_pe = HISTORICAL_PE[year]
        year_data = df[df['date'].dt.year == year]
        if len(year_data) > 0:
            avg_price = year_data['close'].mean()
            month_data = year_data[year_data['date'].dt.month == month]
            if len(month_data) > 0:
                month_avg = month_data['close'].mean()
                if avg_price > 0:
                    return max(15, min(40, base_pe * month_avg / avg_price))
        return base_pe
    return PE_FAIR


def _compute_pe_data():
    df = load_sp500_data()
    get_cache().set("sp500_df", df, CACHE_TTL)
    today = datetime.now()
    current_year = today.year
    year_base_pe = HISTORICAL_PE.get(current_year, HISTORICAL_PE[2025])
    current_pe, latest_price, avg_price = estimate_pe(df, year_base_pe, current_year)

    all_pe = []
    for year in HISTORICAL_PE:
        for month in range(1, 13):
            pe = get_pe_for_month(df, year, month)
            if pe:
                all_pe.append(pe)
    all_pe.sort()
    percentile = sum(1 for p in all_pe if p < current_pe) / max(len(all_pe), 1) * 100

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
        suggestion = f"极度低估，建议大幅加仓"
    elif current_pe < PE_LOW:
        suggestion = f"低估区间，建议适度加仓"
    elif current_pe < PE_FAIR:
        suggestion = f"合理偏低，正常定投"
    elif current_pe < PE_VERY_HIGH:
        suggestion = f"合理偏高，保持定投，等 PE 回落再加仓"
    else:
        suggestion = f"极度高估，谨慎定投"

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
        "latest_price": round(latest_price, 2),
        "year_base_pe": year_base_pe,
    }


def get_sp500_pe():
    cache = get_cache()
    return cache.get(CACHE_KEY, CACHE_TTL, _compute_pe_data)
