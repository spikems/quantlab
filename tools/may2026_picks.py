"""2026年5月 V4 策略 Top-5 基金推荐"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

from config import FUND_ROTATION
from lib.fund_universe import build_eligible_universe, get_fund_type_map, get_fund_name_map
from lib.fund_scoring import score_inflection_reversion, detect_hot_themes, compute_fund_max_dd, SECTOR_KEYWORD_MAP, _sliced_monthly, _momentum
from lib.fund_rotation_engine import _is_nasdaq_fund

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache" / "fund_nav"

print("=" * 70)
print("  2026年5月21日 V4 策略 Top-5 基金推荐")
print("=" * 70)

# Step 1-3
eligible_codes = build_eligible_universe()
nav_cache = {}
for code in eligible_codes:
    cache_file = CACHE_DIR / f"{code}.csv"
    if cache_file.exists():
        try:
            df = pd.read_csv(cache_file)
            if len(df) >= 48:
                nav_cache[code] = df
        except Exception:
            pass
print(f"合格池: {len(eligible_codes)} → 净值可用: {len(nav_cache)}")

type_map = get_fund_type_map(list(nav_cache.keys()))
name_map = get_fund_name_map(list(nav_cache.keys()))

# Step 4: DD filter (uses same compute_fund_max_dd as backtest engine — monthly NAV, 60-month minimum)
min_dd = FUND_ROTATION.get("min_fund_max_dd", -0.40)
dd_lookup_months = FUND_ROTATION.get("min_fund_max_dd_lookup_months", 60)

dd_filtered = {}
dd_excluded = 0
for code, df in nav_cache.items():
    dd = compute_fund_max_dd(df, min_months=dd_lookup_months)
    if dd is not None and dd >= min_dd:
        dd_filtered[code] = df
    else:
        dd_excluded += 1
print(f"DD≥{min_dd*100:.0f}% (月频, ≥{dd_lookup_months}月历史): {len(dd_filtered)} (排除 {dd_excluded})")

# Step 5: Score for May 2026
as_of = pd.Timestamp("2026-05-21")
print(f"\n评分截止: {as_of.date()}")

scores = score_inflection_reversion(
    dd_filtered, as_of,
    name_map=name_map,
    short_w6=FUND_ROTATION.get("inflection_short_weight_6m", 0.5),
    short_w12=FUND_ROTATION.get("inflection_short_weight_12m", 0.3),
    reversion_w24=FUND_ROTATION.get("inflection_reversion_weight_24m", 0.2),
    reversion_w36=FUND_ROTATION.get("inflection_reversion_weight_36m", 0.3),
    hot_themes=FUND_ROTATION.get("inflection_hot_themes", []),
    use_theme_bonus=FUND_ROTATION.get("inflection_use_theme_bonus", True),
    dynamic_theme_detection=FUND_ROTATION.get("inflection_dynamic_themes", True),
    theme_top_n=FUND_ROTATION.get("inflection_theme_top_n", 3),
    theme_bonus=FUND_ROTATION.get("inflection_theme_bonus", 0.05),
    min_history_months=FUND_ROTATION.get("min_history_months", 48),
)

# Hot themes
hot_themes_2026 = detect_hot_themes(dd_filtered, name_map, as_of, top_n=3, lookback_months=6, min_funds_per_sector=3)

# Sector average returns
fund_rets = {}
for code, df in dd_filtered.items():
    monthly = _sliced_monthly(df, as_of)
    ret = _momentum(monthly, 6)
    if ret is not None:
        fund_rets[code] = ret

sector_avgs = {}
for sector, keywords in SECTOR_KEYWORD_MAP.items():
    s_rets = []
    for code, ret in fund_rets.items():
        name = name_map.get(code, "")
        if any(kw in name for kw in keywords):
            s_rets.append(ret)
    if len(s_rets) >= 3:
        sector_avgs[sector] = (np.mean(s_rets), len(s_rets))

top3_sectors = [s for s,_ in sorted(sector_avgs.items(), key=lambda x: x[1][0], reverse=True)[:3]]
print(f"\n2026年5月 热门赛道 (近6月 Top-3):")
for sector, (avg_ret, count) in sorted(sector_avgs.items(), key=lambda x: x[1][0], reverse=True)[:8]:
    marker = "🔥" if sector in top3_sectors else "  "
    print(f"  {marker} {sector:<16}: {avg_ret*100:+.1f}% ({count} 只)")

# Step 6: Nasdaq core
ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

def is_good_nasdaq(code, name_map):
    if not _is_nasdaq_fund(code, name_map):
        return False
    name = name_map.get(code, "")
    if "美元" in name or "C人民币" in name or "C类" in name:
        return False
    return True

nasdaq_ranked = [(c, s) for c, s in ranked if is_good_nasdaq(c, name_map)]
non_nasdaq_ranked = [(c, s) for c, s in ranked if not _is_nasdaq_fund(c, name_map)]

nasdaq_slots = FUND_ROTATION.get("nasdaq_core_slots", 1)
forced_nasdaq = nasdaq_ranked[:nasdaq_slots]
final_ranked = forced_nasdaq + non_nasdaq_ranked

print(f"\n纳指核心 (A类人民币):")
for c, s in nasdaq_ranked[:3]:
    print(f"  {c} {name_map.get(c,'?'):35} score={s:+.4f}")

# Final Top 5
print(f"\n{'='*70}")
print(f"  🏆 2026年5月 推荐 Top-5 基金")
print(f"{'='*70}")
print(f"  {'排名':<6} {'代码':<8} {'名称':<35} {'得分':>8} {'类型':<14}")
print(f"  {'─'*6} {'─'*8} {'─'*35} {'─'*8} {'─'*14}")

for i, (code, score) in enumerate(final_ranked[:5]):
    name = name_map.get(code, "?")
    ftype = type_map.get(code, "?")
    tag = "⭐纳指核心" if is_good_nasdaq(code, name_map) else ""
    print(f"  {i+1:<6} {code:<8} {name:<35} {score:>+.4f}  {ftype:<14} {tag}")

# Score decomposition
print(f"\n{'─'*70}")
print(f"  Top-5 得分拆解")
print(f"{'─'*70}")

for i, (code, score) in enumerate(final_ranked[:5]):
    name = name_map.get(code, "?")
    df = dd_filtered.get(code)
    if df is None:
        continue
    monthly = _sliced_monthly(df, as_of)
    ret6 = _momentum(monthly, 6)
    ret12 = _momentum(monthly, 12)
    ret24 = _momentum(monthly, 24)
    ret36 = _momentum(monthly, 36)

    w6, w12 = 0.5, 0.3
    w24, w36 = 0.2, 0.3

    comp_6m = (ret6 or 0) * w6
    comp_12m = (ret12 or 0) * w12
    comp_24m = -(ret24 or 0) * w24
    comp_36m = -(ret36 or 0) * w36

    theme_kw_match = any(kw in name for kw in hot_themes_2026)
    theme_add = 0.05 if (FUND_ROTATION.get("inflection_use_theme_bonus", True) and theme_kw_match) else 0

    print(f"  {i+1}. {code} {name}")
    print(f"     6m={ret6*100 if ret6 else 'N/A':>8.1f}% ×{w6} = {comp_6m:+.4f}")
    print(f"     12m={ret12*100 if ret12 else 'N/A':>7.1f}% ×{w12} = {comp_12m:+.4f}")
    print(f"     -24m={-(ret24*100) if ret24 else 'N/A':>7.1f}% ×{w24} = {comp_24m:+.4f}")
    print(f"     -36m={-(ret36*100) if ret36 else 'N/A':>7.1f}% ×{w36} = {comp_36m:+.4f}")
    if theme_add > 0:
        print(f"     主题加分: +{theme_add:.2f}")
    print(f"     → 总分: {score:+.4f}")

# Compare with January
print(f"\n{'─'*70}")
print(f"  与 2026年1月 对比")
print(f"{'─'*70}")
print(f"  {'排名':<6} {'1月':<40} {'5月':<40}")
print(f"  {'─'*6} {'─'*40} {'─'*40}")

as_of_jan = pd.Timestamp("2026-01-01")
scores_jan = score_inflection_reversion(
    dd_filtered, as_of_jan,
    name_map=name_map,
    short_w6=FUND_ROTATION.get("inflection_short_weight_6m", 0.5),
    short_w12=FUND_ROTATION.get("inflection_short_weight_12m", 0.3),
    reversion_w24=FUND_ROTATION.get("inflection_reversion_weight_24m", 0.2),
    reversion_w36=FUND_ROTATION.get("inflection_reversion_weight_36m", 0.3),
    hot_themes=FUND_ROTATION.get("inflection_hot_themes", []),
    use_theme_bonus=FUND_ROTATION.get("inflection_use_theme_bonus", True),
    dynamic_theme_detection=FUND_ROTATION.get("inflection_dynamic_themes", True),
    theme_top_n=FUND_ROTATION.get("inflection_theme_top_n", 3),
    theme_bonus=FUND_ROTATION.get("inflection_theme_bonus", 0.05),
    min_history_months=FUND_ROTATION.get("min_history_months", 48),
)
ranked_jan = sorted(scores_jan.items(), key=lambda x: x[1], reverse=True)
nasdaq_jan = [(c, s) for c, s in ranked_jan if is_good_nasdaq(c, name_map)]
non_nasdaq_jan = [(c, s) for c, s in ranked_jan if not _is_nasdaq_fund(c, name_map)]
final_jan = nasdaq_jan[:1] + non_nasdaq_jan

for i in range(5):
    c_jan, s_jan = final_jan[i]
    c_may, s_may = final_ranked[i]
    n_jan = name_map.get(c_jan, "?")
    n_may = name_map.get(c_may, "?")
    changed = "⚠️ 变更" if c_jan != c_may else "  不变"
    print(f"  {i+1:<6} {c_jan} {n_jan:<30} {changed} {c_may} {n_may:<30}")

# Non-Nasdaq top 10 for May
print(f"\n{'─'*70}")
print(f"  拐点反转 Top-10 (非纳指, 2026-05)")
print(f"{'─'*70}")
for i, (code, score) in enumerate(non_nasdaq_ranked[:10]):
    name = name_map.get(code, "?")
    ftype = type_map.get(code, "?")
    theme_match = any(kw in name for kw in hot_themes_2026)
    tag = "🎯" if theme_match else ""
    print(f"  {i+1:>2}. {code} {name:<35} {score:>+.4f} [{ftype}] {tag}")
