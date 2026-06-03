"""Top-5 recommendations service."""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd

from config import FUND_ROTATION
from lib.fund_universe import build_eligible_universe, get_fund_name_map
from lib.fund_scoring import (
    score_inflection_reversion, detect_hot_themes, classify_fund_sector,
)
from lib.fund_rotation_engine import _is_nasdaq_fund, _enforce_sector_diversity
from tools.quarterly_signals import load_nav_cache, apply_dd_filter

from web.cache_manager import get_cache

TOP5_CACHE_KEY = "top5_result"
TOP5_CACHE_TTL = 24 * 3600


def _classify_sectors(name_map: dict) -> dict:
    return {code: classify_fund_sector(name_map.get(code, "")) for code in name_map}


def _compute_top5() -> dict:
    as_of = pd.Timestamp(date.today())
    top_n = FUND_ROTATION.get("top_n", 5)
    nasdaq_slots = FUND_ROTATION.get("nasdaq_core_slots", 1)

    eligible_codes = build_eligible_universe()
    nav_cache = load_nav_cache(eligible_codes)
    dd_filtered = apply_dd_filter(nav_cache, as_of=as_of)

    codes = list(dd_filtered.keys())
    name_map = get_fund_name_map(codes)

    scores = score_inflection_reversion(
        dd_filtered, as_of,
        name_map=name_map,
        short_w6=FUND_ROTATION.get("inflection_short_weight_6m", 0.5),
        short_w12=FUND_ROTATION.get("inflection_short_weight_12m", 0.3),
        reversion_w24=FUND_ROTATION.get("inflection_reversion_weight_24m", 0.2),
        reversion_w36=FUND_ROTATION.get("inflection_reversion_weight_36m", 0.3),
        vol_w=FUND_ROTATION.get("inflection_volatility_weight", 0.0),
        dd_w=FUND_ROTATION.get("inflection_dd_recovery_weight", 0.0),
        hot_themes=FUND_ROTATION.get("inflection_hot_themes", []),
        use_theme_bonus=FUND_ROTATION.get("inflection_use_theme_bonus", True),
        dynamic_theme_detection=FUND_ROTATION.get("inflection_dynamic_themes", True),
        theme_top_n=FUND_ROTATION.get("inflection_theme_top_n", 3),
        theme_bonus=FUND_ROTATION.get("inflection_theme_bonus", 0.05),
        min_history_months=FUND_ROTATION.get("min_history_months", 48),
    )

    hot_themes = detect_hot_themes(
        dd_filtered, name_map, as_of, top_n=3,
        lookback_months=6, min_funds_per_sector=3,
    )

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    sector_map = _classify_sectors(name_map)

    selected = _enforce_sector_diversity(
        ranked, top_n,
        sector_map=sector_map,
        nasdaq_core_slots=nasdaq_slots,
        name_map=name_map,
    )

    top5 = []
    for i, (code, score) in enumerate(selected):
        name = name_map.get(code, "?")
        sector = sector_map.get(code, "其他")
        tags = []
        if _is_nasdaq_fund(code, name_map):
            tags.append("纳指核心")
        if any(kw in name for kw in hot_themes):
            tags.append("热点赛道")
        top5.append({
            "rank": i + 1,
            "code": code,
            "name": name,
            "score": round(score, 4),
            "sector": sector,
            "tags": tags,
        })

    return {
        "as_of": str(as_of.date()),
        "top5": top5,
        "hot_themes": hot_themes,
        "stats": {
            "eligible_count": len(eligible_codes),
            "nav_available": len(nav_cache),
            "dd_passed": len(dd_filtered),
            "scored": len(scores),
        },
    }


def get_top5_recommendations() -> dict:
    cache = get_cache()
    return cache.get(TOP5_CACHE_KEY, TOP5_CACHE_TTL, _compute_top5)
