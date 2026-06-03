"""季度调仓信号生成器 — V4 拐点反转策略

用法:
    python tools/quarterly_signals.py                           # 使用最近保存的持仓
    python tools/quarterly_signals.py --date 2026-07-01         # 指定调仓日期
    python tools/quarterly_signals.py --holdings 000834,017730  # 手动指定当前持仓
    python tools/quarterly_signals.py --save                    # 保存本期结果作为下期持仓
    python tools/quarterly_signals.py --amount 60000            # 自定义投入金额 (默认 90000)

输出:
    - 当前持仓评估 (含卖出信号)
    - 新 Top-5 推荐
    - 调仓指令 (BUY/SELL/HOLD)
    - 资金分配方案
"""
import sys
import json
import argparse
from pathlib import Path
from datetime import date, datetime
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

from config import FUND_ROTATION
from lib.fund_universe import build_eligible_universe, get_fund_type_map, get_fund_name_map, get_purchase_status
from lib.fund_scoring import (
    score_inflection_reversion, detect_hot_themes, compute_fund_max_dd,
    SECTOR_KEYWORD_MAP, classify_fund_sector, _sliced_monthly, _momentum,
)
from lib.fund_rotation_engine import _is_nasdaq_fund, _enforce_sector_diversity

ROOT = Path(__file__).parent.parent
CACHE_DIR = ROOT / "data" / "cache" / "fund_nav"
STATE_FILE = ROOT / "data" / "rotation_state.json"

SEP = "=" * 70
SUB = "-" * 70


def load_nav_cache(eligible_codes: list) -> dict:
    """加载净值缓存，过滤不足 48 个月的基金。"""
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


def apply_dd_filter(nav_cache: dict, as_of: Optional[pd.Timestamp] = None) -> dict:
    """DD 过滤：只保留历史最大回撤 >= -40% 的基金。

    as_of: 截止日期，历史模拟时必须传入以避免前视偏差；实时使用时传入今日日期。
    """
    min_dd = FUND_ROTATION.get("min_fund_max_dd", -0.40)
    dd_months = FUND_ROTATION.get("min_fund_max_dd_lookup_months", 60)
    filtered = {}
    for code, df in nav_cache.items():
        dd = compute_fund_max_dd(df, min_months=dd_months, as_of=as_of)
        if dd is not None and dd >= min_dd:
            filtered[code] = df
    return filtered


def load_state() -> dict:
    """加载保存的持仓状态。"""
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {}


def save_state(holdings: dict, as_of: str):
    """保存本期持仓状态。"""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "last_run": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "as_of": as_of,
        "holdings": holdings,
    }
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    print(f"\n💾 持仓状态已保存到 {STATE_FILE}")


def classify_sectors(name_map: dict) -> dict:
    """对所有基金进行赛道分类。"""
    return {code: classify_fund_sector(name_map.get(code, "")) for code in name_map}


def determine_sells_for_signals(
    holdings: set,
    selected_codes: list,
    scores: dict,
    name_map: dict,
    nasdaq_core_codes: set,
) -> dict:
    """应用回测引擎的卖出规则，返回 {code: reason}。"""
    sells = {}

    # 豁免: 纳指核心 (不主动卖出)
    exempt = set(nasdaq_core_codes)

    # Rule 1: 不在新选中 → 卖出
    for code in holdings - set(selected_codes):
        if code not in exempt:
            sells[code] = "不在新 Top-5"

    # Rule 2: 得分处于底部 20%
    percentile = FUND_ROTATION.get("sell_min_score_percentile", 0.20)
    score_values = sorted(scores.values())
    n = len(score_values)
    if n >= 3 and percentile > 0:
        cutoff_idx = max(0, int(n * percentile) - 1)
        cutoff = score_values[cutoff_idx]
        for code in (holdings & set(selected_codes)) - set(sells) - exempt:
            if scores.get(code, -999) <= cutoff:
                sells[code] = f"得分处于底部 {percentile*100:.0f}% (cutoff={cutoff:+.4f})"

    return sells


def format_fund(code: str, name_map: dict, type_map: dict) -> str:
    """格式化基金显示。"""
    name = name_map.get(code, "?")
    ftype = type_map.get(code, "?")
    return f"{code} {name:<30} [{ftype}]"


def main():
    parser = argparse.ArgumentParser(description="V4 拐点反转策略 — 季度调仓信号")
    parser.add_argument("--date", type=str, default=None,
                        help="调仓日期 (YYYY-MM-DD), 默认今天")
    parser.add_argument("--holdings", type=str, default=None,
                        help="当前持仓, 逗号分隔基金代码 (如 000834,017730)")
    parser.add_argument("--save", action="store_true",
                        help="保存本期 Top-5 作为下期持仓状态")
    parser.add_argument("--amount", type=int, default=90000,
                        help="本期投入金额 (默认 90000 = 3月×30000)")
    args = parser.parse_args()

    as_of = pd.Timestamp(args.date) if args.date else pd.Timestamp(date.today())
    top_n = FUND_ROTATION.get("top_n", 5)
    nasdaq_slots = FUND_ROTATION.get("nasdaq_core_slots", 1)

    # ── 确定当前持仓 ──
    if args.holdings:
        current_holdings = set(args.holdings.split(","))
        print(f"📋 手动指定持仓: {len(current_holdings)} 只")
    else:
        state = load_state()
        holdings_data = state.get("holdings", {})
        current_holdings = set(holdings_data.keys())
        if current_holdings:
            last_run = state.get("last_run", "?")
            print(f"📋 从状态文件加载持仓 (上次运行: {last_run}): {len(current_holdings)} 只")
        else:
            print("📋 无历史持仓 (首次运行或状态文件为空)")

    # ── Step 1-3: 构建合格池 ──
    print(f"\n{SEP}")
    print(f"  V4 拐点反转策略 — 季度调仓信号")
    print(f"  调仓日期: {as_of.date()}  |  持有数: {top_n}  |  投入: ¥{args.amount:,}")
    print(f"{SEP}")

    print("\n🔍 Step 1: 构建全市场合格基金池...")
    eligible_codes = build_eligible_universe()
    nav_cache = load_nav_cache(eligible_codes)
    print(f"  合格池: {len(eligible_codes)} → 净值可用: {len(nav_cache)}")

    # ── Step 4: DD 过滤 ──
    print("\n🔍 Step 2: 历史回撤过滤...")
    dd_filtered = apply_dd_filter(nav_cache, as_of=as_of)
    min_dd = FUND_ROTATION.get("min_fund_max_dd", -0.40)
    print(f"  DD ≥ {min_dd*100:.0f}%: {len(dd_filtered)} (排除 {len(nav_cache) - len(dd_filtered)})")

    type_map = get_fund_type_map(list(dd_filtered.keys()))
    name_map = get_fund_name_map(list(dd_filtered.keys()))

    # ── Step 5: 打分 ──
    print("\n🔍 Step 3: 拐点反转打分...")
    scores = score_inflection_reversion(
        dd_filtered, as_of,
        name_map=name_map,
        short_w6=FUND_ROTATION.get("inflection_short_weight_6m", 0.5),
        short_w12=FUND_ROTATION.get("inflection_short_weight_12m", 0.3),
        reversion_w24=FUND_ROTATION.get("inflection_reversion_weight_24m", 0.2),
        reversion_w36=FUND_ROTATION.get("inflection_reversion_weight_36m", 0.2),
        vol_w=FUND_ROTATION.get("inflection_volatility_weight", 0.0),
        dd_w=FUND_ROTATION.get("inflection_dd_recovery_weight", 0.0),
        hot_themes=FUND_ROTATION.get("inflection_hot_themes", []),
        use_theme_bonus=FUND_ROTATION.get("inflection_use_theme_bonus", False),
        dynamic_theme_detection=FUND_ROTATION.get("inflection_dynamic_themes", False),
        theme_top_n=FUND_ROTATION.get("inflection_theme_top_n", 3),
        theme_bonus=FUND_ROTATION.get("inflection_theme_bonus", 0.05),
        min_history_months=FUND_ROTATION.get("min_history_months", 48),
    )
    print(f"  有效评分: {len(scores)} 只")

    # ── 热门赛道 ──
    hot_themes = detect_hot_themes(dd_filtered, name_map, as_of, top_n=3, lookback_months=6, min_funds_per_sector=3)
    print(f"  热门赛道: {', '.join(hot_themes)}")

    # ── Step 6: 排名 + 纳指核心 + 赛道分散 ──
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    nasdaq_ranked = [(c, s) for c, s in ranked if _is_nasdaq_fund(c, name_map)]
    non_nasdaq = [(c, s) for c, s in ranked if not _is_nasdaq_fund(c, name_map)]

    # 赛道分类
    sector_map = classify_sectors(name_map)

    # 应用赛道分散约束
    selected = _enforce_sector_diversity(
        ranked, top_n,
        sector_map=sector_map,
        nasdaq_core_slots=nasdaq_slots,
        name_map=name_map,
    )
    selected_codes = [c for c, _ in selected]

    # ── 卖出决策 ──
    nasdaq_core_codes = {c for c in selected_codes if _is_nasdaq_fund(c, name_map)}
    sells = {}
    if current_holdings:
        sells = determine_sells_for_signals(
            current_holdings, selected_codes, scores, name_map, nasdaq_core_codes,
        )

    # ════════════════════════════════════════════════════════════
    # 输出
    # ════════════════════════════════════════════════════════════

    # ── 当前持仓评估 ──
    if current_holdings:
        print(f"\n{SEP}")
        print(f"  📋 当前持仓评估")
        print(f"{SEP}")
        for code in sorted(current_holdings):
            name = name_map.get(code, "?")
            score = scores.get(code)
            score_str = f"{score:+.4f}" if score is not None else "无评分"
            in_new = "✅" if code in selected_codes else "❌"
            is_nasdaq = "⭐纳指核心" if _is_nasdaq_fund(code, name_map) else ""
            sell_reason = sells.get(code, "")
            status = f"🔴 卖出 ({sell_reason})" if sell_reason else ("⚪ 持有" if in_new == "✅" else "⚪ 持有(锁定期)")
            print(f"  {in_new} {code} {name:<30} {score_str}  {status}  {is_nasdaq}")

    # ── 新 Top-5 ──
    print(f"\n{SEP}")
    print(f"  🏆 V4 策略 Top-{top_n} 推荐 ({as_of.date()})")
    print(f"{SEP}")
    print(f"  {'排名':<6} {'代码':<8} {'名称':<35} {'得分':>8} {'赛道':<12} {'标签'}")
    print(f"  {'─'*6} {'─'*8} {'─'*35} {'─'*8} {'─'*12} {'─'*20}")

    for i, (code, score) in enumerate(selected):
        name = name_map.get(code, "?")
        sector = sector_map.get(code, "其他")
        tags = []
        if _is_nasdaq_fund(code, name_map):
            tags.append("⭐纳指核心")
        # hot_themes is now sector names, expand to keywords for matching
        theme_kws = set()
        for s in hot_themes:
            theme_kws.update(SECTOR_KEYWORD_MAP.get(s, []))
        if theme_kws and any(kw in name for kw in theme_kws):
            tags.append("🎯热点赛道")
        if code in current_holdings:
            tags.append("📌已持有")
        print(f"  {i+1:<6} {code:<8} {name:<35} {score:>+.4f}  {sector:<12} {' '.join(tags)}")

    # ── 调仓指令 ──
    print(f"\n{SEP}")
    print(f"  🔄 调仓指令")
    print(f"{SEP}")

    buys = [c for c in selected_codes if c not in current_holdings]
    holds = [c for c in selected_codes if c in current_holdings and c not in sells]

    if buys:
        print(f"\n  🟢 买入 ({len(buys)} 只):")
        for code in buys:
            print(f"     {format_fund(code, name_map, type_map)}")
            print(f"     → score={scores.get(code, 0):+.4f}  |  sector={sector_map.get(code, '其他')}")

    if sells:
        print(f"\n  🔴 卖出 ({len(sells)} 只):")
        for code, reason in sells.items():
            print(f"     {format_fund(code, name_map, type_map)}")
            print(f"     → 原因: {reason}")

    if holds:
        print(f"\n  ⚪ 继续持有 ({len(holds)} 只):")
        for code in holds:
            print(f"     {format_fund(code, name_map, type_map)}")

    if not buys and not sells:
        print("\n  ✅ 无需调仓，所有持仓不变")

    # ── 资金分配 ──
    if buys or sells:
        print(f"\n{SEP}")
        print(f"  💰 资金分配方案")
        print(f"{SEP}")

        n_buy = len(buys) if buys else len(selected_codes)
        per_buy = args.amount / n_buy if n_buy > 0 else 0
        sub_fee_rate = FUND_ROTATION.get("subscription_fee", 0.0015)
        sub_fee = args.amount * sub_fee_rate

        print(f"  本期投入: ¥{args.amount:,}")
        print(f"  买入数量: {n_buy} 只")
        print(f"  每只金额: ¥{per_buy:,.0f}")
        print(f"  预估申购费: ¥{sub_fee:,.0f} ({sub_fee_rate*100:.2f}%)")

        if sells:
            redeem_fee_rate = FUND_ROTATION.get("redemption_fee", 0.005)
            print(f"  卖出后需在券商端手动操作赎回")
            print(f"  预估赎回费: 持仓市值 × {redeem_fee_rate*100:.2f}% (持有≥30天)")

    # ── 申购限额提醒 ──
    try:
        df_purchase = get_purchase_status()
        limit_lookup = {}
        for _, row in df_purchase.iterrows():
            limit_lookup[row["基金代码"]] = {
                "state": row.get("申购状态", ""),
                "limit": row.get("日累计限定金额", 0),
            }

        warnings = []
        for code in selected_codes:
            ps = limit_lookup.get(code, {})
            daily = ps.get("limit", 0)
            if daily > 0 and daily < per_buy if buys or sells else args.amount / top_n:
                days_needed = int(per_buy / daily) + 1 if (buys or sells) else 0
                warnings.append((code, daily, days_needed))

        if warnings:
            print(f"\n{SUB}")
            print(f"  ⚠️  申购限额提醒 (需分批买入)")
            print(f"{SUB}")
            for code, daily, days in warnings:
                name = name_map.get(code, "?")
                note = "纳指核心 — 建议用 017436(¥5,000/日) 替代" if _is_nasdaq_fund(code, name_map) else ""
                print(f"  {code} {name:<30}: 日限 ¥{daily:,} → 需 ~{days} 个交易日  {note}")
    except Exception:
        pass

    # ── 全市场 Top-10 ──
    print(f"\n{SEP}")
    print(f"  📊 拐点反转 Top-10 (全市场, 仅供参考)")
    print(f"{SEP}")
    for i, (code, score) in enumerate(non_nasdaq[:10]):
        name = name_map.get(code, "?")
        sector = sector_map.get(code, "其他")
        theme_kws_set = set()
        for s in hot_themes:
            theme_kws_set.update(SECTOR_KEYWORD_MAP.get(s, []))
        theme_tag = "🎯" if theme_kws_set and any(kw in name for kw in theme_kws_set) else "  "
        print(f"  {i+1:>2}. {code} {name:<35} {score:>+.4f}  {sector:<12} {theme_tag}")

    # ── 风险提示 ──
    print(f"\n{SUB}")
    print(f"  ⚠️  风险提示")
    print(f"{SUB}")
    print(f"  策略参数: DD≥{FUND_ROTATION.get('min_fund_max_dd', -0.40)*100:.0f}% | "
          f"赛道分散 | {nasdaq_slots}只纳指核心 | 季度调仓")
    print(f"  历史回测 (2016-2026): IRR=15.14% | MaxDD=-16.49% | 夏普=0.774")
    print(f"  以上结果仅供研究参考，不构成投资建议。过往业绩不代表未来表现。")

    # ── 保存状态 ──
    if args.save:
        holdings_to_save = {code: scores.get(code, 0) for code in selected_codes}
        save_state(holdings_to_save, str(as_of.date()))
    elif current_holdings and not args.holdings:
        print(f"\n💡 提示: 加 --save 参数可将本期 Top-5 保存为下期持仓状态")


if __name__ == "__main__":
    main()
