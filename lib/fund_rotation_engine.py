"""
全市场基金月度轮动回测引擎

每月从合格候选池中选 Top-N 基金，等权配置，复利滚动。
目标: 年化 15%+ | 最大回撤 ≤ 30% | 月投 ~3 万。

参考 lib/portfolio_engine.py 的 walk-forward 架构，适配开放基金特性：
  - 使用基金净值数据（非 ETF 价格）
  - 复利累计（不取出收益）
  - 回撤断路器（30% 触发防御，20% 恢复）
  - 申赎费建模
"""
from typing import Dict, List, Optional, Callable, Tuple
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    FUND_ROTATION, MONTHLY_AMOUNT, RISK_FREE_RATE,
)
from lib import indicators


# ============================================================================
# 调仓日生成
# ============================================================================

def _get_rebalance_dates(
    nav_cache: Dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
    frequency: str = "monthly",
) -> List[pd.Timestamp]:
    """
    生成调仓日列表（每月/每季首个共同交易日）。

    frequency: "monthly" | "quarterly" | "annual"
    逻辑参考 portfolio_engine._get_rebalance_dates。
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    all_dates: set = set()
    for df in nav_cache.values():
        date_col = "净值日期" if "净值日期" in df.columns else "日期"
        if date_col not in df.columns:
            continue
        dates = pd.to_datetime(df[date_col])
        d = df[(dates >= start_ts) & (dates < end_ts)]
        for dt_val in pd.to_datetime(d[date_col]):
            all_dates.add(dt_val.date())

    dates = sorted(all_dates)
    if len(dates) < 2:
        return []

    # 按频率分组取首日
    groups: Dict[Tuple[int, int], pd.Timestamp] = {}
    for d in dates:
        if frequency == "annual":
            key = (d.year,)
        elif frequency == "quarterly":
            key = (d.year, (d.month - 1) // 3)
        else:
            key = (d.year, d.month)
        if key not in groups:
            groups[key] = pd.Timestamp(d)
    return sorted(groups.values())


# ============================================================================
# 净值查询工具
# ============================================================================

def _ensure_date_col(df: pd.DataFrame) -> Optional[pd.Series]:
    """返回标准化的日期列 (pd.Timestamp)"""
    date_col = "净值日期" if "净值日期" in df.columns else "日期"
    if date_col not in df.columns:
        return None
    return pd.to_datetime(df[date_col])


def _get_nav_on_or_after(df: pd.DataFrame, ts: pd.Timestamp) -> Optional[float]:
    """获取 ts 当日或之后第一个可用净值"""
    price_col = "单位净值" if "单位净值" in df.columns else "收盘"
    date_series = _ensure_date_col(df)
    if date_series is None or price_col not in df.columns:
        return None

    mask = date_series >= ts
    if not mask.any():
        return None
    idx = mask.idxmax() if hasattr(mask, 'idxmax') else mask[mask].index[0]
    val = df.loc[idx, price_col]
    return float(val) if pd.notna(val) and val > 0 else None


def _get_nav_before_or_on(df: pd.DataFrame, ts: pd.Timestamp) -> Optional[float]:
    """获取 ts 当日或之前最后一个净值（用于月末估值）"""
    price_col = "单位净值" if "单位净值" in df.columns else "收盘"
    date_series = _ensure_date_col(df)
    if date_series is None or price_col not in df.columns:
        return None

    mask = date_series <= ts
    if not mask.any():
        return None
    idx = mask[mask].index[-1]
    val = df.loc[idx, price_col]
    return float(val) if pd.notna(val) and val > 0 else None


def _has_data_at(df: pd.DataFrame, ts: pd.Timestamp, lookback_days: int = 250) -> bool:
    """检查基金在 ts 之前是否有足够的历史数据"""
    date_series = _ensure_date_col(df)
    if date_series is None:
        return False
    cutoff = ts - timedelta(days=lookback_days)
    return (date_series <= ts).sum() >= 30  # 至少30个交易日


# ============================================================================
# 类别多样性 & 申购限额
# ============================================================================

def _enforce_category_diversity(
    ranked: List[Tuple[str, float]],
    top_n: int,
    type_map: Dict[str, str],
    min_per_category: Optional[Dict[str, int]] = None,
) -> List[Tuple[str, float]]:
    """
    确保 Top-N 中至少有各类别的代表性基金。

    默认至少保证 股票型/混合型 各 1 只。
    """
    if min_per_category is None:
        min_per_category = {"股票型": 1, "混合型": 1}

    selected: List[Tuple[str, float]] = []
    category_counts: Dict[str, int] = {}

    # 第一轮: 每个类别至少选 min_per_category 只
    for code, score in ranked:
        cat = type_map.get(code, "")
        current = category_counts.get(cat, 0)
        required = min_per_category.get(cat, 0)
        if current < required:
            selected.append((code, score))
            category_counts[cat] = current + 1
        if len(selected) >= top_n:
            break

    # 第二轮: 补齐到 top_n
    if len(selected) < top_n:
        for code, score in ranked:
            if (code, score) not in selected:
                selected.append((code, score))
                cat = type_map.get(code, "")
                category_counts[cat] = category_counts.get(cat, 0) + 1
            if len(selected) >= top_n:
                break

    return selected


# ============================================================================
# 赛道分散约束
# ============================================================================

def _enforce_sector_diversity(
    ranked: List[Tuple[str, float]],
    top_n: int,
    sector_map: Dict[str, str],
    nasdaq_core_slots: int = 0,
    name_map: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, float]]:
    """
    确保轮动仓位中每个赛道最多 1 只基金。

    纳指核心仓位豁免赛道约束 — 它们有独立的配置理由。

    Algorithm:
      1. 先填满纳指核心仓位 (豁免赛道约束)
      2. 再填剩余仓位, 每个赛道最多 1 只
      3. 如果仍不满, 放宽约束补齐
    """
    selected: List[Tuple[str, float]] = []
    sector_counts: Dict[str, int] = {}

    # 分离纳指/非纳指
    if nasdaq_core_slots > 0 and name_map:
        nasdaq_ranked = [(c, s) for c, s in ranked if _is_nasdaq_fund(c, name_map)]
        non_nasdaq_ranked = [(c, s) for c, s in ranked if not _is_nasdaq_fund(c, name_map)]
    else:
        nasdaq_ranked = []
        non_nasdaq_ranked = list(ranked)

    # Step 1: 填充纳指核心 (不占用赛道配额)
    for code, score in nasdaq_ranked[:nasdaq_core_slots]:
        selected.append((code, score))

    # Step 2: 填充轮动仓位 (赛道约束: 每赛道最多 1)
    remaining = top_n - len(selected)
    for code, score in non_nasdaq_ranked:
        if len(selected) >= top_n:
            break
        sec = sector_map.get(code, "其他")
        if sector_counts.get(sec, 0) < 1:
            selected.append((code, score))
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # Step 3: 仍不满则放宽约束
    if len(selected) < top_n:
        for code, score in non_nasdaq_ranked:
            if (code, score) not in selected:
                selected.append((code, score))
            if len(selected) >= top_n:
                break

    return selected


# ============================================================================
# 月度卖出决策 (基于得分 + 强制淘汰)
# ============================================================================

def _determine_sells(
    holdings: Dict[str, float],
    hold_since: Dict[str, int],
    current_period: int,
    selected_codes: List[str],
    scores: Dict[str, float],
    nasdaq_core_codes: set,
    min_hold_months: int,
    sell_min_score_percentile: float,
    force_eliminate_count: int,
    force_eliminate_exempt: List[str],
) -> List[str]:
    """
    决定本期卖出的基金。

    规则 (按优先级):
      1. 不在新选中 → 直接卖出 (除非受最小持有期保护)
      2. 得分处于 eligible pool 底部 X% → 卖出
      3. 强制淘汰: 即使全部及格, 也卖出得分最低的 N 只

    豁免:
      - 纳指核心仓位 (由 force_eliminate_exempt 控制)
      - 未满 min_hold_months 的持仓
    """
    sell_codes: List[str] = []
    hold_set = set(holdings.keys())

    # 豁免集合
    exempt: set = set()
    if "nasdaq_core" in force_eliminate_exempt:
        exempt |= nasdaq_core_codes

    for code in hold_set:
        if code in hold_since:
            if current_period - hold_since[code] < min_hold_months:
                exempt.add(code)

    # Rule 1: 不在新选中
    for code in hold_set - set(selected_codes):
        if code not in exempt:
            sell_codes.append(code)

    # Rule 2: 得分处于底部 (仅针对仍在选中的持仓)
    if scores and sell_min_score_percentile > 0:
        score_values = sorted(scores.values())
        n = len(score_values)
        if n >= 3:
            cutoff_idx = max(0, int(n * sell_min_score_percentile))
            cutoff_score = score_values[cutoff_idx]
        else:
            cutoff_score = float('-inf')

        for code in hold_set & set(selected_codes):
            if code in exempt or code in sell_codes:
                continue
            if scores.get(code, float('-inf')) < cutoff_score:
                sell_codes.append(code)

    # Rule 3: 强制淘汰
    if force_eliminate_count > 0:
        sellable = [
            (c, scores.get(c, float('-inf')))
            for c in hold_set
            if c not in exempt and c not in sell_codes
        ]
        sellable.sort(key=lambda x: x[1])
        for code, _ in sellable[:force_eliminate_count]:
            sell_codes.append(code)

    return list(dict.fromkeys(sell_codes))


# ============================================================================
# 组合价值计算 (复利)
# ============================================================================

def _compute_portfolio_value(
    holdings: Dict[str, float],   # {code: shares_held}
    month_end_prices: Dict[str, float],
) -> float:
    """按月末净值计算持仓总市值"""
    total = 0.0
    for code, shares in holdings.items():
        px = month_end_prices.get(code)
        if px is not None and px > 0:
            total += shares * px
    return total


# ============================================================================
# 市场状态判断
# ============================================================================

def _check_market_regime(
    market_index_df: Optional[pd.DataFrame],
    as_of: pd.Timestamp,
) -> Tuple[bool, float]:
    """
    判断当前市场状态，返回 (is_bullish, equity_allocation_pct)。

    使用沪深300的MA120和MA200位置:
      - close > MA200:          100% 权益 (bull)
      - close > MA120 但 < MA200: 50% 权益 (transition)
      - close < MA120:           0% 权益 (bear, 全部防御)

    如果 market_index_df 为空，默认返回 (True, 1.0) —— 不做择时。
    """
    if market_index_df is None or len(market_index_df) == 0:
        return True, 1.0

    idx_df = market_index_df.copy()
    idx_df["date"] = pd.to_datetime(idx_df["date"])
    idx_df = idx_df[idx_df["date"] <= as_of].sort_values("date")

    if len(idx_df) < 200:
        return True, 1.0  # 数据不足，默认满仓

    idx_df["ma120"] = idx_df["close"].rolling(120).mean()
    idx_df["ma200"] = idx_df["close"].rolling(200).mean()

    latest = idx_df.iloc[-1]
    close = latest["close"]
    ma120 = latest.get("ma120")
    ma200 = latest.get("ma200")

    if pd.isna(ma120) or pd.isna(ma200):
        return True, 1.0

    if close > ma200:
        return True, 1.0       # bull: 满仓权益
    elif close > ma120:
        return True, 0.5        # transition: 半仓
    else:
        return False, 0.0       # bear: 全仓防御


# ============================================================================
# 海外基金识别
# ============================================================================

def _is_nasdaq_fund(code: str, name_map: Dict[str, str]) -> bool:
    """判断基金是否为纳指100相关基金（包含纳斯达克/纳指关键词）"""
    name = name_map.get(code, "")
    nasdaq_patterns = ["纳斯达克", "纳指", "Nasdaq", "NASDAQ"]
    return any(p in name for p in nasdaq_patterns)


def _is_overseas_fund(code: str, type_map: Dict[str, str]) -> bool:
    """判断基金是否为海外/QDII 类型，这些基金不受 A 股熊市择时影响。"""
    cat = type_map.get(code, "")
    if not cat:
        return False
    cat_lower = cat.lower()
    overseas_patterns = ["qdii", "海外", "全球", "纳斯达克", "标普", "恒生",
                         "印度", "新兴市场", "亚太", "德国", "日经", "中概"]
    return any(p in cat_lower for p in overseas_patterns)


# ============================================================================
# 主引擎
# ============================================================================

def run_fund_rotation(
    nav_cache: Dict[str, pd.DataFrame],
    scoring_fn: Optional[Callable] = None,
    start_date: str = "2021-01-01",
    end_date: str = "2026-01-01",
    top_n: Optional[int] = None,
    monthly_amount: Optional[float] = None,
    min_history_months: Optional[int] = None,
    max_drawdown_limit: Optional[float] = None,
    dd_recover_threshold: Optional[float] = None,
    defense_fund_code: Optional[str] = None,
    subscription_fee: Optional[float] = None,
    redemption_fee: Optional[float] = None,
    rotation_threshold: Optional[float] = None,
    type_map: Optional[Dict[str, str]] = None,
    name_map: Optional[Dict[str, str]] = None,
    sector_map: Optional[Dict[str, str]] = None,
    market_index_df: Optional[pd.DataFrame] = None,
    verbose: bool = True,
    precomputed_eligible: Optional[Dict[str, set]] = None,
) -> Dict:
    """
    全市场基金月度轮动回测。

    Args:
        nav_cache: {code: DataFrame(净值日期/日期, 单位净值/收盘)}  所有合格基金净值
        scoring_fn: 打分函数 (nav_cache, as_of, ...) → {code: score}
        start_date / end_date: 回测区间
        top_n: 每月持有基金数
        monthly_amount: 月投入金额
        min_history_months: 基金最少历史月数
        max_drawdown_limit: 回撤断路器触发阈值
        dd_recover_threshold: 防御模式恢复阈值
        defense_fund_code: 防御基金代码
        subscription_fee: 申购费率
        redemption_fee: 赎回费率
        type_map: {code: 基金类型} 用于类别多样性

    Returns:
        {summary, monthly_records, value_curve, monthly_returns}
    """
    # —— 参数默认值 ——
    if top_n is None:
        top_n = FUND_ROTATION.get("top_n", 10)
    if monthly_amount is None:
        monthly_amount = MONTHLY_AMOUNT
    if min_history_months is None:
        min_history_months = FUND_ROTATION.get("min_history_months", 12)
    if max_drawdown_limit is None:
        max_drawdown_limit = FUND_ROTATION.get("max_drawdown_limit", 0.30)
    if dd_recover_threshold is None:
        dd_recover_threshold = FUND_ROTATION.get("dd_recover_threshold", 0.20)
    if defense_fund_code is None:
        defense_fund_code = FUND_ROTATION.get("defense_fund_code", "003949")
    if subscription_fee is None:
        subscription_fee = FUND_ROTATION.get("subscription_fee", 0.0015)
    if redemption_fee is None:
        redemption_fee = FUND_ROTATION.get("redemption_fee", 0.005)
    if rotation_threshold is None:
        rotation_threshold = FUND_ROTATION.get("rotation_threshold", 0.0)
    enable_market_regime = FUND_ROTATION.get("enable_market_regime", False)
    min_overseas_slots = FUND_ROTATION.get("min_overseas_slots", 0)
    min_hold_months = FUND_ROTATION.get("min_hold_months", 0)
    sector_diversify = FUND_ROTATION.get("sector_diversify", False)
    nasdaq_core_slots = FUND_ROTATION.get("nasdaq_core_slots", 0)
    sell_min_pct = FUND_ROTATION.get("sell_min_score_percentile", 0.30)
    force_eliminate_count = FUND_ROTATION.get("force_eliminate_count", 1)
    force_eliminate_exempt = FUND_ROTATION.get("force_eliminate_exempt", ["nasdaq_core"])
    rebalance_frequency = FUND_ROTATION.get("rebalance_frequency", "monthly")
    if rebalance_frequency == "annual":
        period_multiplier = 12
    elif rebalance_frequency == "quarterly":
        period_multiplier = 3
    else:
        period_multiplier = 1
    monthly_amount = monthly_amount * period_multiplier  # 季度调仓 = 3x 月投入

    if market_index_df is None:
        csi_path = Path(__file__).parent.parent / "data" / "cache" / "csi300_daily.csv"
        if csi_path.exists():
            market_index_df = pd.read_csv(csi_path)
    # 确保防御基金在 nav_cache 中（它可能被类型过滤排除）
    if defense_fund_code and defense_fund_code not in nav_cache:
        def_nav_path = Path(__file__).parent.parent / "data" / "cache" / "fund_nav" / f"{defense_fund_code}.csv"
        if def_nav_path.exists():
            nav_cache[defense_fund_code] = pd.read_csv(def_nav_path)
        else:
            try:
                import akshare as ak
                df_def = ak.fund_open_fund_info_em(symbol=defense_fund_code, indicator="单位净值走势")
                if df_def is not None and len(df_def) >= 30:
                    nav_cache[defense_fund_code] = df_def
            except Exception:
                if verbose:
                    print(f"[rotation_engine] 无法获取防御基金 {defense_fund_code} 数据, 防御将持有现金")
    if scoring_fn is None:
        scoring_mode = FUND_ROTATION.get("scoring_mode", "cross_sectional")
        if scoring_mode == "inflection_reversion":
            from lib.fund_scoring import score_inflection_reversion
            from functools import partial
            use_theme = FUND_ROTATION.get("inflection_use_theme_bonus", False)
            use_dynamic = FUND_ROTATION.get("inflection_dynamic_themes", False)
            themes = FUND_ROTATION.get("inflection_hot_themes", [])
            scoring_fn = partial(
                score_inflection_reversion,
                name_map=name_map if name_map else {},
                short_w6=FUND_ROTATION.get("inflection_short_weight_6m", 0.5),
                short_w12=FUND_ROTATION.get("inflection_short_weight_12m", 0.3),
                reversion_w24=FUND_ROTATION.get("inflection_reversion_weight_24m", 0.2),
                reversion_w36=FUND_ROTATION.get("inflection_reversion_weight_36m", 0.3),
                vol_w=FUND_ROTATION.get("inflection_volatility_weight", 0.0),
                dd_w=FUND_ROTATION.get("inflection_dd_recovery_weight", 0.0),
                hot_themes=themes,
                use_theme_bonus=use_theme,
                dynamic_theme_detection=use_dynamic,
                theme_top_n=FUND_ROTATION.get("inflection_theme_top_n", 3),
                theme_bonus=FUND_ROTATION.get("inflection_theme_bonus", 0.05),
                min_history_months=FUND_ROTATION.get("min_history_months", 48),
            )
        elif scoring_mode == "trend_following":
            from lib.fund_scoring import score_trend_following
            from functools import partial
            ma_m = FUND_ROTATION.get("trend_ma_months", 10)
            min_hist = FUND_ROTATION.get("min_history_months", 12)
            scoring_fn = partial(score_trend_following, ma_months=ma_m, min_history_months=min_hist)
        else:
            from lib.fund_scoring import score_funds_monthly
            scoring_fn = score_funds_monthly
    if type_map is None:
        type_map = {}
    if name_map is None:
        name_map = {}

    # —— 生成调仓日 ——
    rebalance_dates = _get_rebalance_dates(nav_cache, start_date, end_date, frequency=rebalance_frequency)
    if len(rebalance_dates) < 2:
        return {"error": f"不足 2 个调仓期 (共 {len(rebalance_dates)} 个)"}

    if verbose:
        freq_label = {"monthly": "个月", "quarterly": "个季度", "annual": "年"}[rebalance_frequency]
        print(f"[rotation_engine] 回测 {start_date} → {end_date}")
        print(f"[rotation_engine] 调仓期: {len(rebalance_dates) - 1} {freq_label}")
        print(f"[rotation_engine] 候选基金: {len(nav_cache)} 只")
        print(f"[rotation_engine] Top-N: {top_n} | 每期投入: ¥{monthly_amount:,.0f}")

    # —— DD filter params (applied per-period inside loop to prevent look-ahead bias) ——
    _scoring_mode = FUND_ROTATION.get("scoring_mode", "")
    _min_fund_dd = None
    _dd_lookup_months = 60
    if _scoring_mode in ("inflection_reversion",) and not FUND_ROTATION.get("qdii_only_mode", False):
        _min_fund_dd = FUND_ROTATION.get("min_fund_max_dd", -0.40)
        _dd_lookup_months = FUND_ROTATION.get("min_fund_max_dd_lookup_months", 60)

    # —— 状态初始化 ——
    holdings: Dict[str, float] = {}        # {code: shares}
    hold_since: Dict[str, int] = {}        # {code: month_index_when_bought}
    cash = 0.0                               # 闲置现金（申购限额截留）
    total_invested = 0.0                     # 累计投入本金
    peak_value = 0.0                         # 历史最高市值
    in_defense = False                       # 是否在防御模式

    monthly_records = []
    value_curve = []       # 绝对市值曲线
    return_index = []       # 累计收益指数 (起始=1, 用于计算回撤)
    monthly_rets = []
    prev_codes: set = set()
    drawdown_breach_events = 0

    for i in range(len(rebalance_dates) - 1):
        buy_date = rebalance_dates[i]
        sell_date = rebalance_dates[i + 1]
        month_label = buy_date.strftime("%Y-%m")

        # —— Scoring date = 调仓日前一天 ——
        as_of = buy_date - timedelta(days=1)

        # —— 防御模式检查 ——
        if in_defense:
            # 检查是否可以恢复: 回撤修复 + 市场转牛
            can_recover = False

            # 条件1: 回撤修复
            if holdings:
                def_px = _get_nav_before_or_on(
                    nav_cache.get(defense_fund_code, pd.DataFrame()), sell_date
                )
                current_value = _compute_portfolio_value(holdings, {defense_fund_code: def_px}) if def_px else peak_value * 0.8
            else:
                current_value = cash

            dd_recovered = False
            if return_index:
                ri_peak = max(return_index)
                dd = (return_index[-1] / ri_peak - 1) if ri_peak > 0 else 0.0
                if dd > -dd_recover_threshold:
                    dd_recovered = True
            elif peak_value > 0:
                # 兜底: return_index 为空时用绝对市值 (理论上不会触发)
                dd = (current_value / peak_value) - 1
                if dd > -dd_recover_threshold:
                    dd_recovered = True

            # 条件2: 市场状态
            is_bull, equity_alloc = _check_market_regime(market_index_df, as_of)
            market_ok = is_bull and equity_alloc > 0

            # 两者满足其一 + 市场不差即可恢复
            if dd_recovered and market_ok:
                can_recover = True
            elif dd_recovered and equity_alloc > 0:
                can_recover = True  # 回撤修复了，即使市场一般也恢复（半仓）

            if can_recover:
                if verbose:
                    print(f"  {month_label} 恢复进攻 (DD修复={dd_recovered}, 市场={market_ok})")
                in_defense = False
                # 卖出防御基金
                if defense_fund_code in holdings:
                    def_px_sell = _get_nav_on_or_after(
                        nav_cache.get(defense_fund_code, pd.DataFrame()), buy_date
                    )
                    if def_px_sell:
                        cash += holdings[defense_fund_code] * def_px_sell
                        cash -= holdings[defense_fund_code] * def_px_sell * redemption_fee
                holdings = {}

            if in_defense:
                # 仍在防御中：将本月投入也加入现金池，全部买入防御基金
                cash += monthly_amount
                total_invested += monthly_amount
                def_px = _get_nav_on_or_after(
                    nav_cache.get(defense_fund_code, pd.DataFrame()), buy_date
                )
                if def_px and def_px > 0:
                    buy_amount = cash * (1 - subscription_fee)
                    new_shares = buy_amount / def_px
                    holdings[defense_fund_code] = holdings.get(defense_fund_code, 0) + new_shares
                    cash = 0
                else:
                    # 防御基金也买不到，持有现金
                    pass

                # 月末估值
                def_px_end = _get_nav_before_or_on(
                    nav_cache.get(defense_fund_code, pd.DataFrame()), sell_date
                )
                port_value = _compute_portfolio_value(holdings, {defense_fund_code: def_px_end}) + cash if def_px_end else cash
                peak_value = max(peak_value, port_value)
                m_ret = (port_value - peak_value) / peak_value if peak_value > 0 else 0

                monthly_records.append({
                    "month": month_label,
                    "in_defense": True,
                    "selected": [],
                    "portfolio_value": round(port_value, 2),
                    "total_invested": round(total_invested, 2),
                    "monthly_return": round(m_ret, 4),
                    "turnover": 0,
                    "commission": 0,
                })
                value_curve.append(port_value)
                return_index.append(return_index[-1] * (1 + m_ret) if return_index else (1 + m_ret))
                monthly_rets.append(m_ret)
                continue

        # —— 市场状态判断 ——
        if enable_market_regime:
            is_bull, equity_alloc = _check_market_regime(market_index_df, as_of)
        else:
            is_bull, equity_alloc = True, 1.0
        effective_monthly = monthly_amount
        defense_monthly = 0.0

        # —— 筛选当月合格基金 ——
        if precomputed_eligible is not None:
            as_of_key = as_of.strftime("%Y-%m-%d")
            pre_codes = precomputed_eligible.get(as_of_key, set())
            eligible = {code: nav_cache[code] for code in pre_codes if code in nav_cache}
        else:
            eligible: Dict[str, pd.DataFrame] = {}
            for code, df in nav_cache.items():
                if not _has_data_at(df, as_of, min_history_months * 21):
                    continue
                # Per-period DD filter (prevents look-ahead bias: only uses data ≤ as_of)
                if _min_fund_dd is not None:
                    from lib.fund_scoring import compute_fund_max_dd
                    dd = compute_fund_max_dd(df, min_months=_dd_lookup_months, as_of=as_of)
                    if dd is not None and dd < _min_fund_dd:
                        continue
                eligible[code] = df

        if enable_market_regime and equity_alloc == 0 and not in_defense:
            # 熊市信号 (CSI300<MA120): 清仓 A 股，全配 QDII 海外基金
            domestic_held = {c: s for c, s in holdings.items()
                            if not _is_overseas_fund(c, type_map)}
            for code in domestic_held:
                sell_px = _get_nav_on_or_after(nav_cache.get(code, pd.DataFrame()), buy_date)
                if sell_px and sell_px > 0:
                    cash += domestic_held[code] * sell_px * (1 - redemption_fee)
                if code in holdings:
                    del holdings[code]

            # 仅从海外基金中选 top_n
            overseas_eligible = {c: df for c, df in eligible.items()
                                if _is_overseas_fund(c, type_map)}

            if len(overseas_eligible) >= top_n and scoring_fn:
                scores = scoring_fn(overseas_eligible, as_of)
                ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

                # 换仓阈值
                if rotation_threshold > 0 and prev_codes:
                    boosted = []
                    for code, score in ranked:
                        if code in prev_codes:
                            boosted.append((code, score * (1 + rotation_threshold)))
                        else:
                            boosted.append((code, score))
                    boosted.sort(key=lambda x: x[1], reverse=True)
                    ranked = boosted

                selected_overseas = [c for c, _ in ranked[:top_n]]

                # 卖出不在新名单的海外持仓
                for code in list(holdings.keys()):
                    if code not in selected_overseas:
                        sell_px = _get_nav_on_or_after(nav_cache.get(code, pd.DataFrame()), buy_date)
                        if sell_px and sell_px > 0:
                            cash += holdings[code] * sell_px * (1 - redemption_fee)
                        del holdings[code]

                # 等权买入
                per_fund = monthly_amount / len(selected_overseas)
                cash += monthly_amount
                total_invested += monthly_amount
                for code in selected_overseas:
                    buy_px = _get_nav_on_or_after(nav_cache.get(code, pd.DataFrame()), buy_date)
                    if buy_px and buy_px > 0:
                        shares = (per_fund * (1 - subscription_fee)) / buy_px
                        holdings[code] = holdings.get(code, 0) + shares
                        cash -= per_fund * (1 - subscription_fee)
                selected_str = selected_overseas
                turnover = len(set(selected_overseas) - prev_codes) / max(top_n, 1)
            else:
                selected_str = []
                turnover = 0
                cash += monthly_amount
                total_invested += monthly_amount

            # 月末估值
            month_end_prices = {}
            for code in list(holdings.keys()):
                px = _get_nav_before_or_on(nav_cache.get(code, pd.DataFrame()), sell_date)
                if px:
                    month_end_prices[code] = px
            port_value = _compute_portfolio_value(holdings, month_end_prices) + cash
            peak_value = max(peak_value, port_value)
            prev_port = value_curve[-1] if value_curve else 0
            m_ret = (port_value - prev_port - monthly_amount) / (prev_port + 0.5 * monthly_amount) if prev_port > 0 else (port_value - monthly_amount) / monthly_amount

            monthly_records.append({
                "month": month_label, "in_defense": True,
                "selected": [{"code": c, "score": 0} for c in selected_str],
                "portfolio_value": round(port_value, 2), "total_invested": round(total_invested, 2),
                "monthly_return": round(m_ret, 4), "turnover": round(turnover, 4),
                "drawdown": round(port_value / peak_value - 1, 4) if peak_value > 0 else 0,
                "n_eligible": len(overseas_eligible), "equity_alloc": 1.0,
            })
            value_curve.append(port_value)
            return_index.append(return_index[-1] * (1 + m_ret) if return_index else (1 + m_ret))
            monthly_rets.append(m_ret)
            prev_codes = set(selected_str)
            if verbose:
                print(f"  {month_label} 熊市QDII (CSI300<MA120), top={len(selected_str)}, 市值={port_value:,.0f}")
            continue

        # 正常/过渡模式: 全市场选股，满仓投入
        effective_top_n = top_n

        if effective_top_n == 0 or len(eligible) < effective_top_n:
            if verbose:
                print(f"  {month_label} 合格基金不足 ({len(eligible)}/{effective_top_n}), 跳过")
            monthly_records.append({
                "month": month_label,
                "in_defense": False,
                "selected": [],
                "portfolio_value": round(_compute_portfolio_value(holdings, {}) + cash, 2),
                "total_invested": round(total_invested, 2),
                "monthly_return": 0.0,
                "turnover": 0,
                "commission": 0,
            })
            continue

        # —— 打分 ——
        scores = scoring_fn(eligible, as_of)
        # —— 处理基金不足的情况 ——
        # 趋势跟踪模式下有信号就部署，只有完全没信号才防御
        if len(scores) == 0:
            # 完全没信号 → 防御
            if verbose:
                print(f"  {month_label} 无趋势信号, 防御")
            for code in list(holdings.keys()):
                sell_px = _get_nav_on_or_after(nav_cache.get(code, pd.DataFrame()), buy_date)
                if sell_px and sell_px > 0:
                    cash += holdings[code] * sell_px * (1 - redemption_fee)
                del holdings[code]
                hold_since.pop(code, None)
            cash += monthly_amount
            total_invested += monthly_amount
            def_px = _get_nav_on_or_after(nav_cache.get(defense_fund_code, pd.DataFrame()), buy_date) if defense_fund_code in nav_cache else None
            if def_px and def_px > 0:
                def_shares = (cash * (1 - subscription_fee)) / def_px
                holdings[defense_fund_code] = def_shares
                hold_since[defense_fund_code] = i
                cash = 0
            def_px_end = _get_nav_before_or_on(nav_cache.get(defense_fund_code, pd.DataFrame()), sell_date) if defense_fund_code in nav_cache else None
            port_value = _compute_portfolio_value(holdings, {defense_fund_code: def_px_end}) + cash if def_px_end else cash
            peak_value = max(peak_value, port_value)
            prev_port = value_curve[-1] if value_curve else 0
            m_ret = (port_value - prev_port - monthly_amount) / (prev_port + 0.5 * monthly_amount) if prev_port > 0 else 0
            monthly_records.append({
                "month": month_label, "in_defense": True, "selected": [],
                "portfolio_value": round(port_value, 2), "total_invested": round(total_invested, 2),
                "monthly_return": round(m_ret, 4), "turnover": 0,
                "n_eligible": len(scores), "equity_alloc": 0.0,
            })
            value_curve.append(port_value)
            return_index.append(return_index[-1] * (1 + m_ret) if return_index else (1 + m_ret))
            monthly_rets.append(m_ret)
            prev_codes = set()
            continue
        elif len(scores) < effective_top_n:
            effective_top_n = len(scores)
            if verbose:
                print(f"  {month_label} 部分填充 ({effective_top_n}/{top_n})")

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # —— 换仓阈值: 旧持仓享受 "保留分" ——
        if rotation_threshold > 0 and prev_codes:
            prev_scores = {c: scores.get(c, -99) for c in prev_codes}
            boosted_ranked = []
            for code, score in ranked:
                if code in prev_codes:
                    boosted_ranked.append((code, score * (1 + rotation_threshold)))
                else:
                    boosted_ranked.append((code, score))
            boosted_ranked.sort(key=lambda x: x[1], reverse=True)
            ranked = boosted_ranked

        # —— 纳指核心仓位: 识别纳指基金 (用于后续豁免) ——
        nasdaq_core_codes_set: set = set()
        if nasdaq_core_slots > 0 and name_map:
            nasdaq_ranked = [(c, s) for c, s in ranked if _is_nasdaq_fund(c, name_map)]
            nasdaq_core_codes_set = set(c for c, _ in nasdaq_ranked[:nasdaq_core_slots])

        # —— 选 Top-N: 赛道分散 > 类别多样性 > 纯排名 ——
        if sector_diversify and sector_map:
            selected = _enforce_sector_diversity(
                ranked, effective_top_n, sector_map,
                nasdaq_core_slots=nasdaq_core_slots,
                name_map=name_map,
            )
        elif type_map:
            selected = _enforce_category_diversity(ranked, effective_top_n, type_map)
        else:
            selected = ranked[:effective_top_n]

        # —— 海外基金最低配置: 确保至少 min_overseas_slots 只 QDII ——
        if min_overseas_slots > 0 and type_map:
            selected_codes_temp = [c for c, _ in selected]
            n_overseas = sum(1 for c in selected_codes_temp if _is_overseas_fund(c, type_map))
            if n_overseas < min_overseas_slots:
                # 分离海外和国内排名
                overseas_ranked = [(c, s) for c, s in ranked if _is_overseas_fund(c, type_map)]
                domestic_ranked = [(c, s) for c, s in ranked if not _is_overseas_fund(c, type_map)]
                # 取 min_overseas_slots 只海外 + 剩余国内
                selected_overseas = overseas_ranked[:min_overseas_slots]
                remaining_slots = effective_top_n - len(selected_overseas)
                selected_domestic = domestic_ranked[:remaining_slots]
                selected = selected_overseas + selected_domestic

        selected_codes = [c for c, _ in selected]
        selected_scores = {c: s for c, s in selected if c in scores}
        # 恢复原始得分用于记录
        for c in selected_codes:
            if c not in selected_scores and c in scores:
                selected_scores[c] = scores[c]

        # —— 最小持有期保护: 未满 min_hold_months 的持仓强制保留 ——
        if min_hold_months > 0:
            for code in list(holdings.keys()):
                if code not in selected_codes and code in hold_since:
                    months_held = i - hold_since[code]
                    if months_held < min_hold_months:
                        selected_codes.append(code)  # 强制保留
                        selected.append((code, scores.get(code, 0)))

        # —— 执行交易 ——
        # 1) 卖出: 基于得分 + 强制淘汰逻辑
        codes_to_sell = _determine_sells(
            holdings=holdings,
            hold_since=hold_since,
            current_period=i,
            selected_codes=selected_codes,
            scores=scores,
            nasdaq_core_codes=nasdaq_core_codes_set,
            min_hold_months=min_hold_months,
            sell_min_score_percentile=sell_min_pct,
            force_eliminate_count=force_eliminate_count,
            force_eliminate_exempt=force_eliminate_exempt,
        )

        sell_proceeds = 0.0
        for code in codes_to_sell:
            if code in holdings:
                sell_px = _get_nav_on_or_after(nav_cache.get(code, pd.DataFrame()), buy_date)
                if sell_px and sell_px > 0:
                    sell_value = holdings[code] * sell_px
                    sell_value_after_fee = sell_value * (1 - redemption_fee)
                    sell_proceeds += sell_value_after_fee
                del holdings[code]
                hold_since.pop(code, None)

        cash += sell_proceeds

        # 2) 计算换手率和交易成本
        curr_codes = set(selected_codes)
        sold_count = len(prev_codes - curr_codes) if prev_codes else 0
        bought_count = len(curr_codes - prev_codes) if prev_codes else len(selected_codes)
        turnover = (sold_count + bought_count) / max(len(prev_codes | curr_codes), 1)
        commission_est = (sold_count * redemption_fee + bought_count * subscription_fee) * (effective_monthly / max(len(selected), 1))

        # 3) 买入新基金（等权）— 部署全部可用现金（含卖出回款 + 新投入）
        cash += monthly_amount
        per_fund_amount = cash / len(selected) if len(selected) > 0 else 0
        total_invested += monthly_amount

        # 如果有防御分配额, 也投入防御基金
        if defense_monthly > 0 and defense_fund_code in nav_cache:
            def_px = _get_nav_on_or_after(nav_cache[defense_fund_code], buy_date)
            if def_px and def_px > 0:
                def_buy = defense_monthly * (1 - subscription_fee)
                def_shares = def_buy / def_px
                holdings[defense_fund_code] = holdings.get(defense_fund_code, 0) + def_shares
                cash -= def_buy

        for code, score in selected:
            buy_px = _get_nav_on_or_after(nav_cache.get(code, pd.DataFrame()), buy_date)
            if buy_px is None or buy_px <= 0:
                continue

            target_amount = per_fund_amount
            # 申购费扣除
            buy_amount = target_amount * (1 - subscription_fee)
            if buy_amount > cash:
                buy_amount = cash
            if buy_amount <= 0:
                continue

            new_shares = buy_amount / buy_px
            was_new = code not in holdings
            holdings[code] = holdings.get(code, 0) + new_shares
            if was_new:
                hold_since[code] = i
            cash -= buy_amount

        # 4) 月末估值 (sell_date 前最后净值)
        month_end_prices: Dict[str, float] = {}
        for code in selected_codes:
            px = _get_nav_before_or_on(nav_cache.get(code, pd.DataFrame()), sell_date)
            if px:
                month_end_prices[code] = px

        port_value = _compute_portfolio_value(holdings, month_end_prices) + cash
        peak_value = max(peak_value, port_value)

        # 5) 月度收益率
        if value_curve:
            # Modified Dietz: 假设新增现金在月中流入
            prev_port = value_curve[-1]
            m_ret = (port_value - prev_port - monthly_amount) / (prev_port + 0.5 * monthly_amount) if prev_port > 0 else 0
        else:
            # 首月: 简单收益率
            m_ret = (port_value - monthly_amount) / monthly_amount if monthly_amount > 0 else 0

        # 6) 回撤检查 (基于收益指数, 剥离现金流影响)
        if return_index:
            ri_peak = max(return_index)
            current_dd = (return_index[-1] / ri_peak - 1) if ri_peak > 0 else 0
        else:
            current_dd = 0
        if current_dd <= -max_drawdown_limit:
            if verbose:
                print(f"  {month_label} 回撤触发! DD={current_dd*100:.1f}% | 转入防御")
            in_defense = True
            drawdown_breach_events += 1
            # 清仓转入防御（下月执行）
            for code in list(holdings.keys()):
                sell_px = _get_nav_on_or_after(nav_cache.get(code, pd.DataFrame()), buy_date)
                if sell_px and sell_px > 0:
                    cash += holdings[code] * sell_px * (1 - redemption_fee)
                del holdings[code]

        # 7) 记录
        monthly_records.append({
            "month": month_label,
            "in_defense": False,
            "selected": [{"code": c, "score": round(selected_scores.get(c, 0), 4)} for c in selected_codes],
            "portfolio_value": round(port_value, 2),
            "total_invested": round(total_invested, 2),
            "monthly_return": round(m_ret, 4),
            "turnover": round(turnover, 4),
            "commission_est": round(commission_est, 2),
            "drawdown": round(current_dd, 4),
            "n_eligible": len(eligible),
        })
        value_curve.append(port_value)
        return_index.append(return_index[-1] * (1 + m_ret) if return_index else (1 + m_ret))
        monthly_rets.append(m_ret)
        prev_codes = curr_codes

    # —— 汇总统计 ——
    if len(value_curve) < 2:
        return {"error": "回测记录不足"}

    n_periods = len(monthly_rets)
    if rebalance_frequency == "annual":
        n_years = n_periods * 1.0
        period_amount = monthly_amount  # already multiplied by 12 upstream
    elif rebalance_frequency == "quarterly":
        n_years = n_periods / 4.0
        period_amount = monthly_amount  # already multiplied by 3 upstream
    else:
        n_years = n_periods / 12.0
        period_amount = monthly_amount

    # 总收益
    cumulative = value_curve[-1] / total_invested if total_invested > 0 else 1.0
    total_return = cumulative - 1

    # 年化收益 = IRR (内部收益率), 正确考虑现金流时间分布
    if n_periods > 1 and total_invested > 0:
        cf = [-period_amount] * n_periods + [value_curve[-1]]
        try:
            # 二分法求解 IRR
            lo, hi = -0.99, 5.0
            for _ in range(200):
                mid = (lo + hi) / 2
                npv = sum(cf[i] / (1 + mid) ** i for i in range(len(cf)))
                if abs(npv) < 0.01:
                    break
                if npv > 0:
                    lo = mid
                else:
                    hi = mid
            period_irr = (lo + hi) / 2
            if rebalance_frequency == "annual":
                annual_return = period_irr
            elif rebalance_frequency == "quarterly":
                annual_return = (1 + period_irr) ** 4 - 1
            else:
                annual_return = (1 + period_irr) ** 12 - 1
        except Exception:
            annual_return = 0.0
    else:
        annual_return = 0.0

    # 夏普比率 (按调仓频率适配年化系数)
    ret_series = pd.Series(monthly_rets)
    if rebalance_frequency == "annual":
        sharpe_periods = 1
        sortino_periods = 1
    elif rebalance_frequency == "quarterly":
        sharpe_periods = 4
        sortino_periods = 4
    else:
        sharpe_periods = 12
        sortino_periods = 12
    sharpe = indicators.calculate_sharpe_ratio(ret_series, risk_free_rate=RISK_FREE_RATE, periods=sharpe_periods)

    # 索提诺
    downside = ret_series[ret_series < 0]
    if len(downside) > 0 and downside.std() > 0:
        if rebalance_frequency == "annual":
            rf_period = RISK_FREE_RATE
        elif rebalance_frequency == "quarterly":
            rf_period = RISK_FREE_RATE / 4
        else:
            rf_period = RISK_FREE_RATE / 12
        sortino = (ret_series.mean() - rf_period) / downside.std() * np.sqrt(sortino_periods)
    else:
        sortino = 0.0

    # 用累计收益指数计算回撤 (剥离现金流入影响)
    max_dd = indicators.calculate_max_drawdown(pd.Series(return_index)) if return_index else 0.0
    calmar = annual_return / abs(max_dd / 100) if max_dd != 0 else 0.0

    # 胜率
    wins = ret_series[ret_series > 0]
    losses = ret_series[ret_series < 0]
    hit_rate = len(wins) / n_periods if n_periods > 0 else 0
    win_avg = float(wins.mean()) if len(wins) > 0 else 0.0
    loss_avg = float(losses.mean()) if len(losses) > 0 else 0.0
    win_loss_ratio = abs(win_avg / loss_avg) if loss_avg != 0 else 0.0

    # 连续亏损
    max_consecutive_losses = 0
    streak = 0
    for r in monthly_rets:
        if r <= 0:
            streak += 1
            max_consecutive_losses = max(max_consecutive_losses, streak)
        else:
            streak = 0

    # 逐年收益
    annual_returns_dict: Dict[int, float] = {}
    for rec in monthly_records:
        year = int(rec["month"][:4])
        annual_returns_dict.setdefault(year, 1.0)
        annual_returns_dict[year] *= (1 + rec["monthly_return"])

    # 换手率
    turnovers_list = [r["turnover"] for r in monthly_records if r.get("turnover")]
    avg_turnover = np.mean(turnovers_list) if turnovers_list else 0

    # 总交易成本
    total_commission = sum(r.get("commission_est", 0) for r in monthly_records)

    summary = {
        "total_return_pct": round(total_return * 100, 2),
        "annual_return_pct": round(annual_return * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "hit_rate_pct": round(hit_rate * 100, 1),
        "win_avg_pct": round(win_avg * 100, 2),
        "loss_avg_pct": round(loss_avg * 100, 2),
        "win_loss_ratio": round(win_loss_ratio, 2),
        "max_consecutive_losses": max_consecutive_losses,
        "avg_turnover_pct": round(avg_turnover * 100, 1),
        "total_commission": round(total_commission, 2),
        "drawdown_breach_events": drawdown_breach_events,
        "n_periods": n_periods,
        "n_years": round(n_years, 1),
        "final_value": round(value_curve[-1], 2),
        "total_invested": round(total_invested, 2),
        "annual_returns": {y: round((v - 1) * 100, 1) for y, v in annual_returns_dict.items()},
    }

    return {
        "summary": summary,
        "monthly_records": monthly_records,
        "value_curve": value_curve,
        "return_index": return_index,
        "monthly_returns": monthly_rets,
    }
