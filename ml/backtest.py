"""
ETF 月频量化轮动回测 R7 — 纯 alpha 最大化 + 趋势过滤

- 月频调仓，CSI300 > MA200 满仓 / 震荡半仓 / 熊市空仓
- 无 DD 断路器、无胜率守卫
- 对比基准：等额定投 513300（纳斯达克 100）
- 事后监控：回撤修复时间 < 6 个月
"""
import json
import sys
from pathlib import Path
from datetime import timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

CSI300_CACHE = Path(__file__).parent.parent / "data" / "cache" / "csi300_daily.csv"


def _load_csi300() -> pd.DataFrame:
    if CSI300_CACHE.exists():
        df = pd.read_csv(CSI300_CACHE, parse_dates=["date"])
        return df.sort_values("date").reset_index(drop=True)
    return pd.DataFrame()


def _market_regime(as_of: pd.Timestamp) -> str:
    """
    判断 A 股市场状态：'bull' | 'transition' | 'bear'
    基于 CSI300 与 MA200 的关系。
    """
    csi = _load_csi300()
    if csi.empty:
        return "bull"

    idx = csi[csi["date"] <= as_of]
    if len(idx) < 200:
        return "bull"

    close = idx["close"]
    ma200 = float(close.tail(200).mean())
    latest = float(close.iloc[-1])

    ratio = latest / ma200
    if ratio > 1.0:
        return "bull"
    elif ratio > 0.95:
        return "transition"
    else:
        return "bear"


def _us_market_regime(etf_data: Dict[str, pd.DataFrame], as_of: pd.Timestamp) -> str:
    """
    判断美股市场状态：'bull' | 'transition' | 'bear'
    基于 513300（纳斯达克 100 ETF）与 MA200 的关系。
    """
    us_proxies = ["513300", "159941", "513100"]
    df = None
    for code in us_proxies:
        if code in etf_data:
            df = etf_data[code]
            break
    if df is None:
        return "bull"

    s = df[df["日期"] <= as_of]
    if len(s) < 200:
        return "bull"

    close = s["收盘"]
    ma200 = float(close.tail(200).mean())
    latest = float(close.iloc[-1])

    ratio = latest / ma200
    if ratio > 1.0:
        return "bull"
    elif ratio > 0.95:
        return "transition"
    else:
        return "bear"


def _filter_qdii_only(eligible: Dict, sector_map: Dict) -> Dict:
    """只保留跨境 QDII ETF"""
    if not sector_map:
        return eligible
    return {c: d for c, d in eligible.items() if sector_map.get(c, "") == "跨境QDII"}


def _filter_exclude_qdii(eligible: Dict, sector_map: Dict) -> Dict:
    """排除跨境 QDII ETF"""
    if not sector_map:
        return eligible
    return {c: d for c, d in eligible.items() if sector_map.get(c, "") != "跨境QDII"}


def _momentum_score_qdii(
    eligible: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
) -> Dict[str, float]:
    """
    QDII only 模式的简单动量打分。
    score = ret_3m * 0.4 + ret_6m * 0.6
    美股趋势性强，简单动量排名通常有效。
    """
    scores = {}
    for code, df in eligible.items():
        s = df[df["日期"] <= as_of]
        if len(s) < 252:  # 至少 1 年数据
            continue
        close = s["收盘"]
        ret_3m = float(close.iloc[-1] / close.iloc[-min(63, len(close))] - 1)
        ret_6m = float(close.iloc[-1] / close.iloc[-min(126, len(close))] - 1)
        scores[code] = ret_3m * 0.4 + ret_6m * 0.6
    return scores


def _qdii_nasdaq_codes(
    eligible: Dict[str, pd.DataFrame],
    sector_map: Dict[str, str],
    name_map: Dict[str, str],
) -> List[str]:
    """从合格池中提取纳指 ETF 代码"""
    nasdaq_keywords = ["纳指", "纳斯达克", "Nasdaq"]
    codes = []
    for code in eligible:
        if sector_map.get(code, "") != "跨境QDII":
            continue
        name = name_map.get(code, "")
        if any(kw in name for kw in nasdaq_keywords):
            codes.append(code)
    return codes


def _get_monthly_rebalance_dates(
    etf_data: Dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
) -> List[pd.Timestamp]:
    """生成每月调仓日（每月首个共同交易日）"""
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    all_dates: set = set()
    for df in etf_data.values():
        d = df[(df["日期"] >= start_ts) & (df["日期"] < end_ts)]
        all_dates.update(d["日期"].dt.date)

    dates = sorted(all_dates)
    if len(dates) < 2:
        return []

    months: dict = {}
    for d in dates:
        key = (d.year, d.month)
        if key not in months:
            months[key] = pd.Timestamp(d)
    return sorted(months.values())


def _get_price_on_or_after(df, ts: pd.Timestamp, max_gap: int = 5) -> Optional[float]:
    """获取 ts 当日或之后的价格，但如果 gap > max_gap 天则返回 None（防 look-ahead）"""
    if df is None:
        return None
    mask = df["日期"] >= ts
    if not mask.any():
        return None
    first_date = df.loc[mask.idxmax(), "日期"]
    if (first_date - ts).days > max_gap:
        return None
    return float(df.loc[mask.idxmax(), "收盘"])


def _get_price_before_or_on(df, ts: pd.Timestamp) -> Optional[float]:
    if df is None:
        return None
    mask = df["日期"] <= ts
    if not mask.any():
        return None
    return float(df.loc[mask[mask].index[-1], "收盘"])


def _portfolio_value(holdings: Dict[str, float], prices: Dict[str, float]) -> float:
    total = 0.0
    for code, shares in holdings.items():
        px = prices.get(code)
        if px and px > 0:
            total += shares * px
    return total


def _max_dd_from_curve(curve: List[float]) -> float:
    if not curve:
        return 0.0
    peak = curve[0]
    max_dd = 0.0
    for v in curve:
        peak = max(peak, v)
        dd = (v / peak - 1) if peak > 0 else 0
        max_dd = min(max_dd, dd)
    return max_dd


def _recovery_time(curve: List[float]) -> int:
    """
    计算最差回撤修复时间（交易日）。
    从 unit curve 中检测所有 peak→trough→recovery 周期，取最长修复天数。
    """
    if len(curve) < 2:
        return 0

    peak_idx = 0
    max_recovery = 0

    for i in range(1, len(curve)):
        if curve[i] >= curve[peak_idx]:
            peak_idx = i
        else:
            # 在回撤中，检查何时修复
            for j in range(i, len(curve)):
                if curve[j] >= curve[peak_idx]:
                    recovery = j - peak_idx
                    max_recovery = max(max_recovery, recovery)
                    peak_idx = j
                    i = j
                    break
            else:
                # 从未修复到周期结束
                max_recovery = max(max_recovery, len(curve) - peak_idx)

    return max_recovery


def _sector_diversify(
    scores: Dict[str, float],
    sector_map: Dict[str, str],
    max_per_sector: int = 2,
) -> Dict[str, float]:
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    counts: Dict[str, int] = {}
    adjusted = {}
    for code, score in ranked:
        sec = sector_map.get(code, "其他")
        cnt = counts.get(sec, 0)
        if cnt >= max_per_sector:
            adjusted[code] = score - (cnt - max_per_sector + 1) * 0.5
        else:
            adjusted[code] = score
            counts[sec] = cnt + 1
    return adjusted


def _etf_trend_filter(
    etf_data: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
) -> set:
    """过滤：只保留 price > MA60 且近 1 月跌幅 < 15% 的 ETF"""
    ok = set()
    for code, df in etf_data.items():
        s = df[df["日期"] <= as_of]
        if len(s) < 252:
            continue
        close = s["收盘"]
        if len(close) < 60:
            continue
        ma60 = float(close.tail(60).mean())
        latest = float(close.iloc[-1])
        if ma60 <= 0:
            continue
        if latest <= ma60:
            continue
        # 近 1 月跌幅
        if len(close) >= 21:
            ret_1m = float(close.iloc[-1] / close.iloc[-21] - 1)
            if ret_1m < -0.15:
                continue
        ok.add(code)
    return ok


# ── DCA 基准 ──────────────────────────────────────────────

def _dca_benchmark(
    etf_data: Dict[str, pd.DataFrame],
    rebalance_dates: List[pd.Timestamp],
    monthly_amount: float,
    commission_pct: float,
    benchmark_etf: str = "513300",
) -> Dict:
    """
    每月等额定投 benchmark_etf，返回与回测相同格式的结果。
    """
    if benchmark_etf not in etf_data:
        return {"error": f"基准 ETF {benchmark_etf} 不在数据中"}

    df = etf_data[benchmark_etf]
    shares = 0.0
    cash = 0.0
    total_invested = 0.0
    unit_value = 1.0
    unit_curve = [1.0]
    value_curve = []

    for i in range(len(rebalance_dates) - 1):
        buy_date = rebalance_dates[i]
        sell_date = rebalance_dates[i + 1]

        # ETF 尚未上市则跳过交易，只累积现金
        if df["日期"].min() > buy_date:
            cash += monthly_amount
            total_invested += monthly_amount
            unit_curve.append(unit_value)
            value_curve.append(cash)
            continue

        # 买入
        buy_px = _get_price_on_or_after(df, buy_date)
        if buy_px and buy_px > 0:
            buy_amount = monthly_amount * (1 - commission_pct)
            shares += buy_amount / buy_px
            cash -= monthly_amount
        cash += monthly_amount
        total_invested += monthly_amount

        # 估值
        sell_px = _get_price_before_or_on(df, sell_date)
        port_value = (shares * sell_px + cash) if sell_px else cash

        prev_value = value_curve[-1] if value_curve else 0
        if prev_value > 0:
            month_ret = (port_value - prev_value - monthly_amount) / prev_value
        elif monthly_amount > 0:
            month_ret = (port_value - monthly_amount) / monthly_amount
        else:
            month_ret = 0.0

        unit_value *= (1 + month_ret)
        unit_curve.append(unit_value)
        value_curve.append(port_value)

    # 统计
    n = len(value_curve)
    years = (rebalance_dates[-1] - rebalance_dates[0]).days / 365.25
    total_return = unit_value - 1
    annual_return = (unit_value ** (1 / years) - 1) if years > 0 and unit_value > 0 else 0
    final_dd = _max_dd_from_curve(unit_curve)
    recovery = _recovery_time(unit_curve)

    weekly_returns = []
    for j in range(1, len(unit_curve)):
        prev = unit_curve[j - 1]
        curr = unit_curve[j]
        weekly_returns.append(curr / prev - 1 if prev > 0 else 0)

    rets = pd.Series(weekly_returns)
    sharpe = float(rets.mean() / rets.std() * np.sqrt(12)) if rets.std() > 0 else 0
    calmar = annual_return / abs(final_dd) if abs(final_dd) > 0 else 0
    sortino_std = rets[rets < 0].std()
    sortino = float(rets.mean() / sortino_std * np.sqrt(12)) if len(rets[rets < 0]) > 0 and sortino_std > 0 else 0
    win_rate = float((rets > 0).mean())

    return {
        "summary": {
            "type": "DCA基准",
            "benchmark_etf": benchmark_etf,
            "start": rebalance_dates[0].strftime("%Y-%m-%d"),
            "end": rebalance_dates[-1].strftime("%Y-%m-%d"),
            "years": round(years, 2),
            "n_months": n,
            "total_invested": round(total_invested, 2),
            "final_value": round(value_curve[-1], 2) if value_curve else 0,
            "total_return": round(total_return, 4),
            "annual_return": round(annual_return, 4),
            "monthly_win_rate": round(win_rate, 4),
            "max_drawdown": round(final_dd, 4),
            "sharpe": round(sharpe, 4),
            "calmar": round(calmar, 4),
            "sortino": round(sortino, 4),
            "recovery_days": recovery,
            "recovery_months": round(recovery / 21, 1),
        },
        "unit_curve": unit_curve,
        "value_curve": value_curve,
    }


# ── 主回测 ────────────────────────────────────────────────

def constrained_backtest(
    etf_data: Dict[str, pd.DataFrame],
    etf_names: Dict[str, str],
    scoring_fn,
    sector_map: Optional[Dict[str, str]] = None,
    name_map: Optional[Dict[str, str]] = None,
    start_date: str = "2022-01-01",
    end_date: str = "2026-05-20",
    top_n: int = 5,
    monthly_amount: float = 40000.0,
    commission_pct: float = 0.0003,
    trend_filter: bool = True,
    etf_trend_filter_enabled: bool = True,
    qdii_boost: float = 0.0,
    qdii_min_slots: int = 0,
    us_trend_filter: bool = False,
    verbose: bool = True,
) -> Dict:
    """
    R7.1 月频纯 alpha 回测，支持双市场趋势过滤。

    趋势过滤（单市场）：
      - bull: 满仓 Top-5
      - transition: 半仓 Top-3
      - bear: 空仓（持币）

    双市场趋势过滤（us_trend_filter=True）：
      CSI300 和 513300 独立判断，交叉决定池子：
      - A股bull + 美股bull   → 全池 Top-5
      - A股bull + 美股bear   → A股only Top-5（排除QDII）
      - A股bear + 美股bull   → QDII only Top-5
      - A股bear + 美股bear   → 空仓

    qdii_boost: 对跨境 QDII ETF 的分数加成
    qdii_min_slots: 确保最少 QDII 持仓数

    无 DD 断路器、无胜率守卫。
    """
    rebalance_dates = _get_monthly_rebalance_dates(etf_data, start_date, end_date)
    if len(rebalance_dates) < 2:
        return {"error": "不足 2 个调仓期"}

    holdings: Dict[str, float] = {}
    cash = 0.0
    total_invested = 0.0
    unit_value = 1.0
    unit_curve = [1.0]
    value_curve = []
    monthly_returns: List[float] = []
    monthly_records = []

    if name_map is None:
        name_map = {}

    for i in range(len(rebalance_dates) - 1):
        buy_date = rebalance_dates[i]
        sell_date = rebalance_dates[i + 1]
        as_of = buy_date - timedelta(days=1)

        # ── 1. 市场状态判断 ──
        if trend_filter:
            if us_trend_filter:
                cn_regime = _market_regime(as_of)
                us_regime = _us_market_regime(etf_data, as_of)
            else:
                cn_regime = _market_regime(as_of)
                us_regime = "bull"  # 不区分，全池
        else:
            cn_regime = "bull"
            us_regime = "bull"

        # 决定仓位和池子范围
        pool_scope = "all"  # all / qdii_only / a_only

        if us_trend_filter:
            # 双市场逻辑
            def _effective(r: str) -> str:
                return r  # bull / transition / bear

            cn = _effective(cn_regime)
            us = _effective(us_regime)

            if cn == "bear" and us == "bear":
                n_pick = 0
            elif cn == "bear":
                n_pick = top_n if us == "bull" else max(3, top_n // 2)
                pool_scope = "qdii_only"
            elif us == "bear":
                n_pick = top_n if cn == "bull" else max(3, top_n // 2)
                pool_scope = "a_only"
            else:
                # both bull or transition → full universe
                if cn == "bull" and us == "bull":
                    n_pick = top_n
                else:
                    n_pick = max(3, top_n // 2)
                pool_scope = "all"
        else:
            # 单市场逻辑（CSI300 only）
            if cn_regime == "bull":
                n_pick = top_n
            elif cn_regime == "transition":
                n_pick = max(3, top_n // 2)
            else:
                n_pick = 0

        # ── 2. 估值当前持仓 ──
        if holdings:
            prices = {}
            for code in holdings:
                px = _get_price_before_or_on(etf_data.get(code), sell_date)
                if px:
                    prices[code] = px
            current_value = _portfolio_value(holdings, prices) + cash
        else:
            current_value = cash

        # ── 3. 筛选合格 ETF ──
        eligible: Dict[str, pd.DataFrame] = {}
        for code, df in etf_data.items():
            s = df[df["日期"] <= as_of]
            if len(s) >= 252:
                eligible[code] = df

        # ETF 趋势过滤
        if etf_trend_filter_enabled and n_pick > 0:
            trend_ok = _etf_trend_filter(eligible, as_of)
            eligible = {c: d for c, d in eligible.items() if c in trend_ok}

        # 双市场池子过滤
        if us_trend_filter and n_pick > 0 and sector_map:
            if pool_scope == "qdii_only":
                eligible = _filter_qdii_only(eligible, sector_map)
            elif pool_scope == "a_only":
                eligible = _filter_exclude_qdii(eligible, sector_map)

        if len(eligible) < n_pick:
            n_pick = len(eligible)

        # ── 4. 打分 ──
        if n_pick > 0:
            if us_trend_filter and pool_scope == "qdii_only":
                # QDII only 模式：只选纳指 ETF，简单动量排名
                # 原因：A 股熊 + 美股牛时，纳指是最优标的，
                # 全 QDII 动量排名容易选到日经/恒生等非美股标的
                nasdaq_codes = _qdii_nasdaq_codes(eligible, sector_map, name_map)
                if nasdaq_codes:
                    eligible_nasdaq = {c: eligible[c] for c in nasdaq_codes if c in eligible}
                    scores = _momentum_score_qdii(eligible_nasdaq, as_of)
                else:
                    # 没有纳指 ETF 则回退全 QDII 动量
                    scores = _momentum_score_qdii(eligible, as_of)
            else:
                try:
                    raw = scoring_fn(eligible, as_of)
                    scores = {c: float(v) for c, v in raw.items()
                             if not np.isnan(v) and not np.isinf(v)}
                except Exception:
                    scores = {}
        else:
            scores = {}

        # QDII 加分（仅非 QDII-only 模式）
        is_qdii = {}
        if qdii_boost > 0 and sector_map and not (us_trend_filter and pool_scope == "qdii_only"):
            for code in scores:
                if sector_map.get(code, "") == "跨境QDII":
                    scores[code] = scores[code] + qdii_boost
                    is_qdii[code] = True

        # 行业分散
        if sector_map and scores:
            scores = _sector_diversify(scores, sector_map, max_per_sector=2)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # QDII 最低仓位保证
        if qdii_min_slots > 0 and sector_map:
            qdii_ranked = [(c, s) for c, s in ranked if sector_map.get(c, "") == "跨境QDII"]
            non_qdii = [(c, s) for c, s in ranked if sector_map.get(c, "") != "跨境QDII"]
            selected = []
            # 先取 top QDII
            selected.extend(qdii_ranked[:qdii_min_slots])
            # 再补非 QDII
            remaining = n_pick - len(selected)
            if remaining > 0:
                selected.extend(non_qdii[:remaining])
        else:
            selected = ranked[:n_pick] if len(ranked) >= n_pick else ranked

        # ── 5. 执行交易 ──
        new_codes = {c for c, _ in selected}

        # 卖出不在新名单的持仓
        for code in list(holdings.keys()):
            if code not in new_codes:
                sell_px = _get_price_on_or_after(etf_data.get(code), buy_date)
                if sell_px and sell_px > 0:
                    cash += holdings[code] * sell_px * (1 - commission_pct)
                del holdings[code]

        # 买入
        cash += monthly_amount
        total_invested += monthly_amount
        if selected:
            n_sel = len(selected)
            amt_per = monthly_amount / n_sel if n_sel > 0 else 0
            for code, _ in selected:
                buy_px = _get_price_on_or_after(etf_data.get(code), buy_date)
                if buy_px and buy_px > 0:
                    buy_amount = amt_per * (1 - commission_pct)
                    shares = buy_amount / buy_px
                    holdings[code] = holdings.get(code, 0) + shares
                    cash -= buy_amount

        # ── 6. 计算月收益 ──
        prev_value = value_curve[-1] if value_curve else 0

        prices = {}
        for code in holdings:
            px = _get_price_before_or_on(etf_data.get(code), sell_date)
            if px:
                prices[code] = px
        port_value = _portfolio_value(holdings, prices) + cash

        if prev_value > 0:
            month_ret = (port_value - prev_value - monthly_amount) / prev_value
        elif monthly_amount > 0:
            month_ret = (port_value - monthly_amount) / monthly_amount
        else:
            month_ret = 0.0

        unit_value *= (1 + month_ret)
        unit_curve.append(unit_value)

        monthly_returns.append(month_ret)
        value_curve.append(port_value)

        monthly_records.append({
            "month": buy_date.strftime("%Y-%m-%d"),
            "regime": cn_regime,
            "us_regime": us_regime if us_trend_filter else "N/A",
            "pool_scope": pool_scope,
            "n_pick": n_pick,
            "selected": [{"code": c, "score": round(s, 4)} for c, s in selected],
            "n_eligible": len(eligible),
            "return": round(month_ret, 4),
            "value": round(port_value, 2),
        })

        if verbose and (i + 1) % 12 == 0:
            scope_info = f" scope={pool_scope}" if us_trend_filter else ""
            print(f"  ... {buy_date.date()} cn={cn_regime}"
                  + (f" us={us_regime}" if us_trend_filter else "")
                  + f"{scope_info} n={n_pick} "
                  f"value={port_value:,.0f} ret={month_ret:.2%}")

    # ── 汇总统计 ──
    n_months = len(monthly_returns)
    win_months = sum(1 for r in monthly_returns if r > 0)
    final_win_rate = win_months / n_months if n_months > 0 else 0
    final_dd = _max_dd_from_curve(unit_curve)
    recovery = _recovery_time(unit_curve)

    years = (rebalance_dates[-1] - rebalance_dates[0]).days / 365.25
    total_return = unit_value - 1
    annual_return = (unit_value ** (1 / years) - 1) if years > 0 and unit_value > 0 else 0

    rets = pd.Series(monthly_returns)
    sharpe = float(rets.mean() / rets.std() * np.sqrt(12)) if rets.std() > 0 else 0
    calmar = annual_return / abs(final_dd) if abs(final_dd) > 0 else 0
    downside = rets[rets < 0]
    sortino = float(rets.mean() / downside.std() * np.sqrt(12)) if len(downside) > 0 and downside.std() > 0 else 0

    # 各 regime 统计
    bull_cn = sum(1 for r in monthly_records if r["regime"] == "bull")
    trans_cn = sum(1 for r in monthly_records if r["regime"] == "transition")
    bear_cn = sum(1 for r in monthly_records if r["regime"] == "bear")

    regime_stats = {
        "cn_bull": bull_cn, "cn_transition": trans_cn, "cn_bear": bear_cn,
    }
    if us_trend_filter:
        bull_us = sum(1 for r in monthly_records if r.get("us_regime") == "bull")
        trans_us = sum(1 for r in monthly_records if r.get("us_regime") == "transition")
        bear_us = sum(1 for r in monthly_records if r.get("us_regime") == "bear")
        qdii_only = sum(1 for r in monthly_records if r.get("pool_scope") == "qdii_only")
        a_only = sum(1 for r in monthly_records if r.get("pool_scope") == "a_only")
        all_scope = sum(1 for r in monthly_records if r.get("pool_scope") == "all")
        regime_stats.update({
            "us_bull": bull_us, "us_transition": trans_us, "us_bear": bear_us,
            "qdii_only_months": qdii_only,
            "a_only_months": a_only,
            "all_months": all_scope,
        })

    summary = {
        "start": start_date,
        "end": end_date,
        "years": round(years, 2),
        "n_months": n_months,
        "total_invested": round(total_invested, 2),
        "final_value": round(value_curve[-1], 2) if value_curve else 0,
        "total_return": round(total_return, 4),
        "annual_return": round(annual_return, 4),
        "monthly_win_rate": round(final_win_rate, 4),
        "max_drawdown": round(final_dd, 4),
        "recovery_days": recovery,
        "recovery_months": round(recovery / 21, 1),
        "sharpe": round(sharpe, 4),
        "calmar": round(calmar, 4),
        "sortino": round(sortino, 4),
        "regime_stats": regime_stats,
    }

    return {
        "summary": summary,
        "monthly_records": monthly_records,
        "monthly_returns": monthly_returns,
        "value_curve": value_curve,
        "unit_curve": unit_curve,
    }


# ── 主入口 ────────────────────────────────────────────────

if __name__ == "__main__":
    from ml.data_loader import load_all_etf_data
    from ml.universe import get_sector_map, get_name_map
    from ml.model import ETFMLScorer, YearAwareScorer

    print("=" * 70)
    print("R7 ETF 月频量化轮动回测")
    print("=" * 70)

    print("\n[1/3] 加载 ETF 数据...")
    etf_data = load_all_etf_data(min_days=500)
    etf_names = get_name_map()
    sector_map = get_sector_map()
    print(f"  合格 ETF: {len(etf_data)} 只")

    print("\n[2/3] 加载 ML 模型...")
    fold1 = Path("ml/models/lgb_weekly_topn_fold1.txt")
    cb_fold1 = Path("ml/models/cb_weekly_topn_fold1.cbm")
    if fold1.exists() or cb_fold1.exists():
        print("  Walk-forward fold 模型")
        ml = YearAwareScorer()
    else:
        print("  使用全量模型")
        from ml.model import DEFAULT_MODEL
        try:
            ml = ETFMLScorer(str(DEFAULT_MODEL))
        except FileNotFoundError:
            print("  需要先训练模型: python ml/train.py")
            sys.exit(1)

    print("\n[3/3] 运行回测...")

    rebalance_dates = _get_monthly_rebalance_dates(etf_data, "2022-01-01", "2026-05-20")
    print(f"  调仓月数: {len(rebalance_dates) - 1}")

    # ── 基准：定投纳指 ──
    print("\n--- 基准: 每月定投 513300 ---")
    benchmark = _dca_benchmark(etf_data, rebalance_dates, 40000, 0.0003)
    bs = benchmark.get("summary", {})
    if "error" not in benchmark:
        print(f"  年化: {bs['annual_return']:.2%}  |  最大回撤: {bs['max_drawdown']:.2%}  |  "
              f"月胜率: {bs['monthly_win_rate']:.2%}  |  修复: {bs.get('recovery_months', 'N/A')}月")

    # ── 策略 A: 纯 ML 月频轮动（无趋势过滤） ──
    print("\n--- A: ML 月频轮动 (无趋势过滤) ---")
    result_a = constrained_backtest(
        etf_data, etf_names, ml,
        sector_map=sector_map,
        start_date="2022-01-01", end_date="2026-05-20",
        top_n=5, monthly_amount=40000,
        trend_filter=False,
    )

    # ── 策略 B: ML 月频轮动 + 趋势过滤 ──
    print("\n--- B: ML 月频轮动 + 趋势过滤 (CSI300 > MA200) ---")
    result_b = constrained_backtest(
        etf_data, etf_names, ml,
        sector_map=sector_map,
        start_date="2022-01-01", end_date="2026-05-20",
        top_n=5, monthly_amount=40000,
        trend_filter=True,
    )

    # ── 策略 C: ML 月频 + 趋势过滤 + QDII 偏重 ──
    print("\n--- C: ML 月频 + 趋势过滤 + QDII boost ---")
    result_c = constrained_backtest(
        etf_data, etf_names, ml,
        sector_map=sector_map,
        start_date="2022-01-01", end_date="2026-05-20",
        top_n=5, monthly_amount=40000,
        trend_filter=True,
        qdii_boost=0.1,
        qdii_min_slots=2,
    )

    # ── 策略 D: ML 月频 + 双市场趋势过滤 ──
    print("\n--- D: ML 月频 + 双市场趋势过滤 (CSI300 + 纳指) ---")
    result_d = constrained_backtest(
        etf_data, etf_names, ml,
        sector_map=sector_map,
        name_map=etf_names,
        start_date="2022-01-01", end_date="2026-05-20",
        top_n=5, monthly_amount=40000,
        trend_filter=True,
        us_trend_filter=True,
    )

    # ── 打印对比 ──
    def _print_result(label, s):
        print(f"\n{label}")
        print(f"  最终市值: ¥{s['final_value']:,.0f}  |  年化: {s['annual_return']:.2%}  |  "
              f"月胜率: {s['monthly_win_rate']:.2%}  |  最大回撤: {s['max_drawdown']:.2%}")
        print(f"  夏普: {s['sharpe']:.2f}  |  Calmar: {s['calmar']:.2f}  |  "
              f"Sortino: {s['sortino']:.2f}  |  总投入: ¥{s['total_invested']:,.0f}")
        print(f"  修复时间: {s.get('recovery_months', 'N/A')} 月 ({s.get('recovery_days', 'N/A')} 天)")
        if "regime_stats" in s:
            rs = s["regime_stats"]
            parts = [f"A股: 牛{rs.get('cn_bull', rs.get('bull_months', '?'))}月"]
            if "cn_transition" in rs:
                parts.append(f"震{rs['cn_transition']}月")
            if "cn_bear" in rs:
                parts.append(f"熊{rs['cn_bear']}月")
            if "us_bull" in rs:
                parts.append(f"| 美股: 牛{rs['us_bull']}月/震{rs['us_transition']}月/熊{rs['us_bear']}月")
            if "qdii_only_months" in rs:
                parts.append(f"| QDII独{rs['qdii_only_months']}月 A独{rs['a_only_months']}月 全池{rs['all_months']}月")
            print(f"  市场状态: {' / '.join(parts)}")

    print("\n" + "=" * 70)
    print("回测对比")
    print("=" * 70)

    if "error" not in benchmark:
        _print_result("基准: 定投纳指 (513300)", bs)

    _print_result("策略 A: ML 月频 (无过滤)", result_a["summary"])
    _print_result("策略 B: ML 月频 + CSI300趋势", result_b["summary"])
    _print_result("策略 C: ML + CSI300趋势 + QDII boost", result_c["summary"])
    _print_result("策略 D: ML + 双市场趋势", result_d["summary"])

    # 对比表
    print("\n" + "-" * 80)
    headers = ["指标", "基准", "A:无过滤", "B:CSI300", "C:+QDII", "D:双市场"]
    print(f"{headers[0]:<18} {headers[1]:>10} {headers[2]:>10} {headers[3]:>10} {headers[4]:>10} {headers[5]:>10}")
    print("-" * 80)

    for key, label in [
        ("annual_return", "年化收益"), ("monthly_win_rate", "月胜率"),
        ("max_drawdown", "最大回撤"), ("sharpe", "夏普"),
        ("calmar", "Calmar"), ("sortino", "Sortino"),
    ]:
        bench_val = bs.get(key, 0) if "error" not in benchmark else 0
        a_val = result_a["summary"][key]
        b_val = result_b["summary"][key]
        c_val = result_c["summary"][key]
        d_val = result_d["summary"][key]
        print(f"{label:<18} {bench_val:>10.4f} {a_val:>10.4f} {b_val:>10.4f} {c_val:>10.4f} {d_val:>10.4f}")

    print(f"{'修复时间(月)':<18} "
          f"{bs.get('recovery_months', 0) if 'error' not in benchmark else 0:>10.1f} "
          f"{result_a['summary']['recovery_months']:>10.1f} "
          f"{result_b['summary']['recovery_months']:>10.1f} "
          f"{result_c['summary']['recovery_months']:>10.1f} "
          f"{result_d['summary']['recovery_months']:>10.1f}")

    # 保存结果
    out_path = Path(__file__).parent / "models" / "backtest_result_r7.json"
    with open(out_path, "w") as f:
        json.dump({
            "benchmark_dca_nasdaq": benchmark.get("summary") if "error" not in benchmark else benchmark,
            "strategy_a_no_filter": result_a["summary"],
            "strategy_b_csi300_trend": result_b["summary"],
            "strategy_c_qdii_boost": result_c["summary"],
            "strategy_d_dual_market": result_d["summary"],
        }, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存 → {out_path}")
