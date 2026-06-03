"""V4 拐点反转策略参数网格搜索

预计算所有期间的因子值，参数搜索时直接调用 run_fund_rotation 引擎，
但用预计算因子构造的快速 scoring_fn 替代原始打分。

用法:
    python tools/optimize_params.py                    # 快速模式 (~5分钟)
    python tools/optimize_params.py --mode full        # 完整大网格 (~15分钟)
    python tools/optimize_params.py --top 20           # 输出 Top-20 结果

目标: 最大化 Calmar = IRR / |MaxDD|，同时 IRR ≥ 12%，MaxDD ≥ -25%
"""
import sys
import json
import time
import itertools
import argparse
from pathlib import Path
from datetime import timedelta, datetime
from functools import partial

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

from config import FUND_ROTATION, MONTHLY_AMOUNT
from lib.fund_universe import build_eligible_universe, get_fund_type_map, get_fund_name_map
from lib.fund_scoring import classify_all_funds, _sliced_monthly, _momentum, _volatility, _dd_recovery, compute_fund_max_dd
from lib.fund_rotation_engine import (
    _get_rebalance_dates, _get_nav_on_or_after, _get_nav_before_or_on, _is_nasdaq_fund,
    run_fund_rotation,
)

ROOT = Path(__file__).parent.parent
CACHE_DIR = ROOT / "data" / "cache" / "fund_nav"
RESULTS_DIR = ROOT / "data" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ROTATION_START = "2016-01-01"
ROTATION_END = "2026-05-01"
REBALANCE_FREQ = "quarterly"

MIN_IRR = 12.0
MAX_DD_FLOOR = -25.0


def load_nav_cache(eligible_codes):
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
    return nav_cache


def precompute_factors(nav_cache, name_map, sector_map, start_date, end_date, freq, min_dd=None):
    """Precompute ret6/12/24/36 and DD for all funds per period.

    Returns:
        dates: list of rebalance dates
        factor_map: {as_of_str: {code: {ret6, ret12, ret24, ret36, dd}}}
        eligible_map: {as_of_str: set_of_eligible_codes} — funds passing DD + history check
        min_dd: DD threshold used during precomputation
    """
    if min_dd is None:
        min_dd = -0.50  # Most permissive for grid search
    dates = _get_rebalance_dates(nav_cache, start_date, end_date, frequency=freq)
    if len(dates) < 2:
        raise ValueError(f"不足 2 个调仓期 ({len(dates)} 个)")

    n_periods = len(dates) - 1
    min_dd = FUND_ROTATION.get("min_fund_max_dd", -0.40)
    min_hist = FUND_ROTATION.get("min_history_months", 48)

    factor_map = {}
    eligible_map = {}
    t0 = time.time()

    for i in range(n_periods):
        buy_date = dates[i]
        as_of = buy_date - timedelta(days=1)
        as_of_str = as_of.strftime("%Y-%m-%d")

        factors = {}
        eligible_codes = set()
        for code, df in nav_cache.items():
            monthly = _sliced_monthly(df, as_of)
            if len(monthly) < min_hist:
                continue

            dd = compute_fund_max_dd(df, min_months=60, as_of=as_of)
            if dd is not None and dd < min_dd:
                continue

            eligible_codes.add(code)

            r6 = _momentum(monthly, 6)
            r12 = _momentum(monthly, 12)
            if r6 is None or r12 is None:
                continue
            r24 = _momentum(monthly, 24)
            r36 = _momentum(monthly, 36)

            vol = _volatility(monthly, months=12)
            dd_rec = _dd_recovery(monthly)
            factors[code] = {
                "ret6": r6, "ret12": r12,
                "ret24": r24 if r24 is not None else 0.0,
                "ret36": r36 if r36 is not None else 0.0,
                "dd": dd if dd is not None else 0.0,
                "vol": vol if vol is not None else 0.0,
                "dd_recovery": dd_rec if dd_rec is not None else 0.0,
            }

        factor_map[as_of_str] = factors
        eligible_map[as_of_str] = eligible_codes

        if (i + 1) % 10 == 0 or i == n_periods - 1:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{n_periods}] {len(factors)} 只基金  "
                  f"(用时 {elapsed:.0f}s, 剩余 ~{elapsed/(i+1)*(n_periods-i-1):.0f}s)")

    print(f"\n  因子预计算完成: {time.time()-t0:.0f}s")
    return dates, factor_map, eligible_map, min_dd


def make_scoring_fn(factor_map, name_map, w6, w12, w24, w36,
                    theme_bonus=0.0, use_theme=False, sector_map=None,
                    vol_w=0.0, dd_w=0.0):
    """Create a scoring_fn compatible with run_fund_rotation.

    The scoring_fn(eligible, as_of) returns {code: score} using precomputed factors.
    """
    def scoring_fn(eligible, as_of):
        as_of_str = as_of.strftime("%Y-%m-%d")
        factors = factor_map.get(as_of_str, {})

        if not factors:
            # Fallback: compute from scratch (shouldn't happen)
            from lib.fund_scoring import score_inflection_reversion
            return score_inflection_reversion(
                eligible, as_of, name_map=name_map,
                short_w6=w6, short_w12=w12,
                reversion_w24=w24, reversion_w36=w36,
                hot_themes=[], use_theme_bonus=False,
                dynamic_theme_detection=False,
                min_history_months=FUND_ROTATION.get("min_history_months", 48),
            )

        # Theme bonus: only consider funds in the engine's eligible set
        eligible_codes = set(eligible.keys())
        if use_theme and theme_bonus > 0 and sector_map:
            sector_rets = {}
            for code in eligible_codes:
                f = factors.get(code)
                if f and f["dd"] >= FUND_ROTATION.get("min_fund_max_dd", -0.40):
                    sec = sector_map.get(code, "其他")
                    sector_rets.setdefault(sec, []).append(f["ret6"])
            sector_avg = {s: np.mean(rs) for s, rs in sector_rets.items() if len(rs) >= 3}
            top_sectors = set(sorted(sector_avg, key=lambda s: sector_avg[s], reverse=True)[:3])
        else:
            top_sectors = set()

        scores = {}
        for code in eligible_codes:
            f = factors.get(code)
            if f is None:
                continue
            score = f["ret6"] * w6 + f["ret12"] * w12 - f["ret24"] * w24 - f["ret36"] * w36
            if vol_w > 0:
                score -= f.get("vol", 0.0) * vol_w
            if dd_w > 0:
                score += f.get("dd_recovery", 0.0) * dd_w
            if use_theme and theme_bonus > 0 and sector_map:
                if sector_map.get(code, "其他") in top_sectors:
                    score += theme_bonus
            scores[code] = float(score)

        return scores

    return scoring_fn


def make_real_scoring_fn(w6, w12, w24, w36, vol_w=0.0, dd_w=0.0,
                          theme_bonus=0.0, use_theme=False, sector_map=None,
                          name_map=None):
    """Create a scoring_fn that calls the REAL score_inflection_reversion engine.

    No precomputed factors — eliminates factor discrepancy. Still benefits from
    precomputed_eligible for DD filtering speed.
    """
    from lib.fund_scoring import score_inflection_reversion

    def scoring_fn(eligible, as_of):
        return score_inflection_reversion(
            eligible, as_of,
            name_map=name_map if name_map else {},
            short_w6=w6, short_w12=w12,
            reversion_w24=w24, reversion_w36=w36,
            vol_w=vol_w, dd_w=dd_w,
            hot_themes=[],
            use_theme_bonus=use_theme,
            dynamic_theme_detection=False,
            theme_bonus=theme_bonus,
            min_history_months=FUND_ROTATION.get("min_history_months", 48),
        )

    return scoring_fn


def grid_search(nav_cache, type_map, name_map, sector_map, factor_map, eligible_map, param_grid, label):
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))
    total = len(combos)

    print(f"\n{'='*70}")
    print(f"  {label} — {total} 个参数组合")
    print(f"{'='*70}")

    results = []
    t0 = time.time()

    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        w6 = params.get("inflection_short_weight_6m", 0.5)
        w12 = params.get("inflection_short_weight_12m", 0.3)
        w24 = params.get("inflection_reversion_weight_24m", 0.2)
        w36 = params.get("inflection_reversion_weight_36m", 0.3)
        vol_w = params.get("inflection_volatility_weight", 0.0)
        dd_w = params.get("inflection_dd_recovery_weight", 0.0)
        theme_bonus = params.get("inflection_theme_bonus", 0.0)
        dd_threshold = params.get("min_fund_max_dd", -0.40)
        sell_pct = params.get("sell_min_score_percentile", 0.20)

        use_theme = theme_bonus > 0
        # Use the real scoring engine to eliminate factor discrepancy
        scoring_fn = make_real_scoring_fn(
            w6, w12, w24, w36,
            theme_bonus=theme_bonus, use_theme=use_theme,
            sector_map=sector_map, name_map=name_map,
            vol_w=vol_w, dd_w=dd_w,
        )

        # Build precomputed eligible sets filtered by this combo's DD threshold
        combo_eligible = {}
        for as_of_str, codes in eligible_map.items():
            combo_eligible[as_of_str] = {
                code for code in codes
                if code in factor_map.get(as_of_str, {}) and
                   factor_map[as_of_str][code]["dd"] >= dd_threshold
            }

        # Override FUND_ROTATION params that affect the engine (not scoring)
        orig_dd = FUND_ROTATION.get("min_fund_max_dd")
        orig_sell = FUND_ROTATION.get("sell_min_score_percentile")
        orig_theme = FUND_ROTATION.get("inflection_use_theme_bonus")
        orig_dynamic = FUND_ROTATION.get("inflection_dynamic_themes")
        orig_bonus = FUND_ROTATION.get("inflection_theme_bonus")
        orig_vol_w = FUND_ROTATION.get("inflection_volatility_weight")
        orig_dd_w = FUND_ROTATION.get("inflection_dd_recovery_weight")

        FUND_ROTATION["min_fund_max_dd"] = dd_threshold
        FUND_ROTATION["sell_min_score_percentile"] = sell_pct
        FUND_ROTATION["inflection_use_theme_bonus"] = use_theme
        FUND_ROTATION["inflection_dynamic_themes"] = False
        FUND_ROTATION["inflection_theme_bonus"] = theme_bonus
        FUND_ROTATION["inflection_volatility_weight"] = vol_w
        FUND_ROTATION["inflection_dd_recovery_weight"] = dd_w

        try:
            result = run_fund_rotation(
                nav_cache, scoring_fn,
                ROTATION_START, ROTATION_END,
                top_n=None, type_map=type_map, name_map=name_map,
                sector_map=sector_map, verbose=False,
                precomputed_eligible=combo_eligible,
            )
        finally:
            FUND_ROTATION["min_fund_max_dd"] = orig_dd
            FUND_ROTATION["sell_min_score_percentile"] = orig_sell
            FUND_ROTATION["inflection_use_theme_bonus"] = orig_theme
            FUND_ROTATION["inflection_dynamic_themes"] = orig_dynamic
            FUND_ROTATION["inflection_theme_bonus"] = orig_bonus
            FUND_ROTATION["inflection_volatility_weight"] = orig_vol_w
            FUND_ROTATION["inflection_dd_recovery_weight"] = orig_dd_w

        if "error" in result:
            continue

        s = result["summary"]
        irr = s["annual_return_pct"]
        mdd = s["max_drawdown_pct"]
        calmar = s["calmar_ratio"]
        sharpe = s["sharpe_ratio"]
        feasible = (irr >= MIN_IRR) and (mdd >= MAX_DD_FLOOR)
        flag = "✓" if feasible else " "

        results.append({**params, "irr": irr, "max_dd": mdd, "calmar": calmar,
                        "sharpe": sharpe, "hit_rate": s["hit_rate_pct"],
                        "feasible": feasible})

        if (i + 1) % 20 == 0 or i == total - 1:
            elapsed = time.time() - t0
            remaining = elapsed / (i + 1) * (total - i - 1)
            print(f"  [{i+1:>5}/{total}] {flag} IRR={irr:+.1f}% DD={mdd:.1f}% Calmar={calmar:.3f}  "
                  f"{_label(params)}  (剩余 ~{remaining:.0f}s)")

    results.sort(key=lambda r: r.get("calmar", 0), reverse=True)
    return results


def _label(p):
    parts = []
    if "inflection_short_weight_6m" in p:
        parts.append(f"w6={p['inflection_short_weight_6m']:.1f}")
    if "inflection_short_weight_12m" in p:
        parts.append(f"w12={p['inflection_short_weight_12m']:.1f}")
    if "inflection_reversion_weight_24m" in p:
        parts.append(f"w24={p['inflection_reversion_weight_24m']:.1f}")
    if "inflection_reversion_weight_36m" in p:
        parts.append(f"w36={p['inflection_reversion_weight_36m']:.1f}")
    if "min_fund_max_dd" in p:
        parts.append(f"dd≥{p['min_fund_max_dd']*100:.0f}%")
    if "sell_min_score_percentile" in p:
        parts.append(f"sell<{p['sell_min_score_percentile']*100:.0f}%")
    if "inflection_theme_bonus" in p:
        parts.append(f"bonus={p['inflection_theme_bonus']:.2f}")
    if "inflection_volatility_weight" in p:
        if p["inflection_volatility_weight"] > 0:
            parts.append(f"vol={p['inflection_volatility_weight']:.2f}")
    if "inflection_dd_recovery_weight" in p:
        if p["inflection_dd_recovery_weight"] > 0:
            parts.append(f"dd_rec={p['inflection_dd_recovery_weight']:.2f}")
    return " | ".join(parts)


def print_top(results, n=10, title="Top 结果"):
    feasible = [r for r in results if r.get("feasible")]
    sorted_r = sorted(results, key=lambda r: r.get("calmar", 0), reverse=True)

    print(f"\n{'='*100}")
    print(f"  {title} (共 {len(results)} 组, 满足约束 {len(feasible)} 组)")
    print(f"  约束: IRR ≥ {MIN_IRR}%, MaxDD ≥ {MAX_DD_FLOOR}%")
    print(f"{'='*100}")
    print(f"  {'排名':<5} {'IRR':>7} {'MaxDD':>8} {'Calmar':>8} {'Sharpe':>7} {'胜率':>6}  参数")
    print(f"  {'─'*5} {'─'*7} {'─'*8} {'─'*8} {'─'*7} {'─'*6}  {'─'*50}")

    for i, r in enumerate(sorted_r[:n]):
        flag = "✓" if r.get("feasible") else " "
        print(f"  {i+1:<4} {flag} {r['irr']:>+6.1f}% {r['max_dd']:>7.1f}% {r['calmar']:>8.3f} "
              f"{r['sharpe']:>7.3f} {r['hit_rate']:>5.1f}%  {_label(r)}")

    if feasible:
        best = feasible[0]
        print(f"\n  ★ 最优 (满足约束): Calmar={best['calmar']:.3f}, IRR={best['irr']:+.1f}%, MaxDD={best['max_dd']:.1f}%")
        print(f"     参数: {_label(best)}")
    return sorted_r[:n]


def save_results(results, filename):
    out = RESULTS_DIR / filename
    clean = [{k: v for k, v in r.items() if isinstance(v, (int, float, str, bool))} for r in results]
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"timestamp": datetime.now().isoformat(), "results": clean}, f, ensure_ascii=False, indent=2)
    print(f"\n  结果已保存: {out}")


QUICK_GRID = {
    "inflection_short_weight_6m":       [0.3, 0.5, 0.7],
    "inflection_short_weight_12m":      [0.2, 0.3],
    "inflection_reversion_weight_24m":  [0.1, 0.2],
    "inflection_reversion_weight_36m":  [0.2, 0.3],
    "inflection_theme_bonus":           [0.0, 0.05],
    "min_fund_max_dd":                  [-0.40, -0.45],
    "sell_min_score_percentile":        [0.10, 0.20],
    "inflection_volatility_weight":     [0.0],
}  # 192 (vol=0 作为基线, 单独 VOL_GRID 测试波动率)

VOL_GRID = {
    "inflection_short_weight_6m":       [0.5, 0.7],
    "inflection_short_weight_12m":      [0.2, 0.3],
    "inflection_reversion_weight_24m":  [0.1, 0.2],
    "inflection_reversion_weight_36m":  [0.2, 0.3],
    "inflection_theme_bonus":           [0.0],
    "min_fund_max_dd":                  [-0.40],
    "sell_min_score_percentile":        [0.20],
    "inflection_volatility_weight":     [0.0, 0.05, 0.10, 0.20, 0.30],
    "inflection_dd_recovery_weight":    [0.0],
}  # 80 (测试波动率惩罚的最优权重)

DD_RECOVERY_GRID = {
    "inflection_short_weight_6m":       [0.5, 0.7],
    "inflection_short_weight_12m":      [0.2, 0.3],
    "inflection_reversion_weight_24m":  [0.0, 0.1],
    "inflection_reversion_weight_36m":  [0.0, 0.1],
    "inflection_theme_bonus":           [0.0],
    "min_fund_max_dd":                  [-0.40, -0.55],
    "sell_min_score_percentile":        [0.20],
    "inflection_volatility_weight":     [0.0],
    "inflection_dd_recovery_weight":    [0.0, 0.05, 0.10, 0.20, 0.30],
}  # 160 (DD恢复奖励 + 放宽DD过滤测试)

FULL_GRID = {
    "inflection_short_weight_6m":       [0.2, 0.3, 0.5, 0.7],
    "inflection_short_weight_12m":      [0.1, 0.2, 0.3, 0.4],
    "inflection_reversion_weight_24m":  [0.1, 0.2, 0.3],
    "inflection_reversion_weight_36m":  [0.1, 0.2, 0.3, 0.4],
    "inflection_theme_bonus":           [0.0, 0.05, 0.10],
    "min_fund_max_dd":                  [-0.35, -0.40, -0.45, -0.50],
    "sell_min_score_percentile":        [0.05, 0.10, 0.15, 0.20, 0.30],
}  # 11,520


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "full", "vol", "dd"], default="quick")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    print(f"\n{'='*70}")
    print(f"  V4 拐点反转策略 — 参数网格搜索")
    print(f"  模式: {args.mode}  |  回测区间: {ROTATION_START} → {ROTATION_END}")
    print(f"{'='*70}")

    print("\n[Setup] 构建合格基金池...")
    eligible = build_eligible_universe()
    print(f"  合格池: {len(eligible)} 只")

    print("[Setup] 加载净值缓存...")
    nav_cache = load_nav_cache(eligible)
    print(f"  净值可用: {len(nav_cache)} 只")

    type_map = get_fund_type_map(list(nav_cache.keys()))
    name_map = get_fund_name_map(list(nav_cache.keys()))
    sector_map = classify_all_funds(name_map) if name_map else {}
    print(f"  赛道分类: {len(set(sector_map.values()))} 个赛道")

    # Precompute factors
    print(f"\n{'='*60}")
    print(f"  预计算因子值 (ret6/12/24/36, DD)  @ DD≥-50%")
    print(f"{'='*60}")
    dates, factor_map, eligible_map, baseline_dd = precompute_factors(
        nav_cache, name_map, sector_map, ROTATION_START, ROTATION_END, REBALANCE_FREQ,
        min_dd=-0.50,
    )
    print(f"  预计算合格池: 各期平均 {sum(len(v) for v in eligible_map.values()) // len(eligible_map)} 只基金")

    # Baseline check using full engine with precomputed scoring + eligible sets
    orig = dict(FUND_ROTATION)
    FUND_ROTATION["inflection_use_theme_bonus"] = False
    FUND_ROTATION["inflection_dynamic_themes"] = False
    FUND_ROTATION["inflection_theme_bonus"] = 0.0

    scoring_fn = make_real_scoring_fn(0.5, 0.3, 0.2, 0.3,
                                      theme_bonus=0.0, use_theme=False,
                                      name_map=name_map)
    result = run_fund_rotation(
        nav_cache, scoring_fn, ROTATION_START, ROTATION_END,
        top_n=None, type_map=type_map, name_map=name_map,
        sector_map=sector_map, verbose=False,
        precomputed_eligible=eligible_map,
    )
    s = result["summary"]
    print(f"\n  Baseline (引擎+预计算): IRR={s['annual_return_pct']:+.1f}%, "
          f"MaxDD={s['max_drawdown_pct']:.1f}%, Calmar={s['calmar_ratio']:.3f}")

    for k, v in orig.items():
        FUND_ROTATION[k] = v

    # Grid search
    if args.mode == "quick":
        results = grid_search(nav_cache, type_map, name_map, sector_map,
                              factor_map, eligible_map, QUICK_GRID, "快速网格搜索 (192 组合)")
        print_top(results, args.top, "快速搜索 Top 结果")
        save_results(results, "optimize_quick.json")
    elif args.mode == "vol":
        results = grid_search(nav_cache, type_map, name_map, sector_map,
                              factor_map, eligible_map, VOL_GRID, "波动率惩罚网格搜索 (80 组合)")
        print_top(results, args.top, "波动率惩罚 Top 结果")
        save_results(results, "optimize_vol.json")
    elif args.mode == "dd":
        results = grid_search(nav_cache, type_map, name_map, sector_map,
                              factor_map, eligible_map, DD_RECOVERY_GRID, "DD恢复奖励网格搜索 (160 组合)")
        print_top(results, args.top, "DD恢复奖励 Top 结果")
        save_results(results, "optimize_dd.json")
    else:
        results = grid_search(nav_cache, type_map, name_map, sector_map,
                              factor_map, eligible_map, FULL_GRID, "完整网格搜索 (11,520 组合)")
        print_top(results, args.top, "完整搜索 Top 结果")
        save_results(results, "optimize_full.json")

    print(f"\n{'='*70}")
    print(f"  搜索完成。")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
