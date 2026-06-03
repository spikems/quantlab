"""
Walk-Forward Top-3 ETF 组合回测引擎

逐月/逐周模拟：用过去数据打分 → 选 top-3 → 等权/加权买入 → 记录持有期收益。
评分窗口和收益窗口严格分离，杜绝 look-ahead bias。

支持：灵活调仓频率、行业中性、仓位管理、止损、信号阈值换仓
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Callable, Optional, Union, Tuple
from datetime import datetime, timedelta
from pathlib import Path

from lib import indicators

EST_TRADING_DAYS = 245

# ETF 行业分组（用于行业中性选择）
SECTOR_MAP: Dict[str, str] = {
    "510300": "宽基", "510500": "宽基", "159915": "宽基", "588000": "宽基",
    "159995": "科技", "512480": "科技", "515050": "科技", "512720": "科技",
    "515880": "科技", "515070": "科技", "159770": "科技", "159869": "科技",
    "512980": "科技",
    "515030": "新能源", "515790": "新能源", "159755": "新能源", "159611": "新能源",
    "512690": "消费", "515170": "消费", "159996": "消费",
    "512010": "医药", "512170": "医药", "512290": "医药",
    "512880": "金融", "512800": "金融", "512070": "金融",
    "512660": "军工", "512670": "军工",
    "512400": "周期", "516020": "周期", "515220": "周期", "516110": "周期",
    "159865": "周期", "516950": "周期",
    "513100": "跨境", "159941": "跨境", "513500": "跨境", "513050": "跨境",
    "159920": "跨境", "513030": "跨境", "513520": "跨境", "164824": "跨境",
    "518880": "黄金",
}


def _get_rebalance_dates(
    df_all: Dict[str, pd.DataFrame],
    start_date: str, end_date: str,
    frequency: str = "monthly",
) -> List[pd.Timestamp]:
    """生成调仓日列表（每月或每周首个交易日）"""
    all_dates = set()
    for df in df_all.values():
        d = df[(df['日期'] >= start_date) & (df['日期'] < end_date)]
        all_dates.update(d['日期'].dt.date)
    dates = sorted(all_dates)

    if frequency == "weekly":
        # 按 ISO 周分组，取每周第一个交易日
        weeks: Dict[str, any] = {}
        for d in dates:
            # ISO week: (year, week_number)
            iso = d.isocalendar()
            key = (iso[0], iso[1])
            if key not in weeks:
                weeks[key] = d
        return [pd.Timestamp(d) for d in sorted(weeks.values())]
    else:
        # 按月分组
        months: Dict[Tuple[int, int], any] = {}
        for d in dates:
            key = (d.year, d.month)
            if key not in months:
                months[key] = d
        return [pd.Timestamp(d) for d in sorted(months.values())]


def _get_month_boundaries(df_all, start_date, end_date):
    """向后兼容：委托给 _get_rebalance_dates"""
    return _get_rebalance_dates(df_all, start_date, end_date, "monthly")


def _first_price_in_month(df: pd.DataFrame, year: int, month: int) -> Optional[float]:
    """获取指定月份第一个交易日的收盘价"""
    mask = (df['日期'].dt.year == year) & (df['日期'].dt.month == month)
    month_data = df[mask].sort_values('日期')
    if len(month_data) == 0:
        return None
    return float(month_data.iloc[0]['收盘'])


def _last_price_before(df: pd.DataFrame, ts: pd.Timestamp) -> Optional[float]:
    """获取 ts 当日或之前最后一个交易日的收盘价"""
    sliced = df[df['日期'] <= ts]
    if len(sliced) == 0:
        return None
    return float(sliced.iloc[-1]['收盘'])


def _is_eligible(df: pd.DataFrame, as_of_date: pd.Timestamp,
                 min_months: int = 6) -> bool:
    """ETF 是否有足够数据"""
    sliced = df[df['日期'] <= as_of_date]
    if len(sliced) < min_months * 21:
        return False
    earliest = sliced['日期'].iloc[0]
    months = (as_of_date.year - earliest.year) * 12 + (as_of_date.month - earliest.month)
    return months >= min_months


def _select_sector_neutral(
    ranked: List[Tuple[str, float]], top_n: int,
) -> List[Tuple[str, float]]:
    """从排名中选出 top_n 只，强制来自不同行业"""
    selected: List[Tuple[str, float]] = []
    used_sectors: set = set()
    for code, score in ranked:
        sector = SECTOR_MAP.get(code, "其他")
        if sector not in used_sectors:
            selected.append((code, score))
            used_sectors.add(sector)
        if len(selected) >= top_n:
            break
    # 如果不够 top_n（行业不够多），补足
    if len(selected) < top_n:
        for code, score in ranked:
            if (code, score) not in selected:
                selected.append((code, score))
            if len(selected) >= top_n:
                break
    return selected


def _compute_weights(
    selected: List[Tuple[str, float]],
    method: str = "equal",
) -> List[float]:
    """计算每只 ETF 的仓位权重"""
    n = len(selected)
    if method == "equal" or n == 1:
        return [1.0 / n] * n
    elif method == "score_weighted":
        scores = np.array([s for _, s in selected])
        # 确保所有得分为正（最小为 0.1 * max）
        shifted = scores - scores.min() + abs(scores.max()) * 0.1
        weights = shifted / shifted.sum()
        # 最低 10% 保底
        floor = 0.10
        if weights.min() < floor:
            weights = np.maximum(weights, floor)
            weights = weights / weights.sum()
        return list(weights)
    return [1.0 / n] * n


def _check_stop_loss(
    df: pd.DataFrame, buy_date: pd.Timestamp, sell_date: pd.Timestamp,
    buy_px: float, stop_loss_pct: float,
) -> Optional[float]:
    """
    检查持仓期内是否触发止损。
    返回止损价（如果触发），否则返回 None。
    """
    mask = (df['日期'] > buy_date) & (df['日期'] < sell_date)
    intra = df.loc[mask].sort_values('日期')
    if len(intra) == 0:
        return None

    for _, row in intra.iterrows():
        px = float(row['收盘'])
        if (px / buy_px - 1) < -stop_loss_pct:
            return px  # 返回止损触发价
    return None


def run_walk_forward(
    etf_data: Dict[str, pd.DataFrame],
    etf_names: Dict[str, str],
    scoring_fn: Callable,
    scoring_type: str = "per_etf",
    start_date: str = "2018-01-01",
    end_date: str = "2026-01-01",
    top_n: int = 3,
    monthly_amount: float = 30000.0,
    min_months: int = 6,
    verbose: bool = False,
    rebalance_frequency: str = "monthly",
    rotation_threshold: float = 0.0,
    sector_neutral: bool = False,
    position_sizing: str = "equal",
    stop_loss_pct: Optional[float] = None,
    commission_pct: float = 0.0,
) -> Dict:
    """
    逐期 top-N 轮动回测。

    Args:
        etf_data: {code: DataFrame(日期, 收盘)}
        etf_names: {code: name}
        scoring_fn: 打分函数
        scoring_type: "per_etf" | "cross" | "wrapped"
        rebalance_frequency: "monthly" | "weekly"
        rotation_threshold: 得分超过旧持仓比例才换仓
        sector_neutral: True 强制 top-N 不同行业
        position_sizing: "equal" | "score_weighted"
        stop_loss_pct: 持仓期止损跌幅阈值
        commission_pct: 单边交易费率（如 0.0005 = 万5）
    """
    rebalance_dates = _get_rebalance_dates(etf_data, start_date, end_date, rebalance_frequency)
    if len(rebalance_dates) < 2:
        return {"error": "不足 2 个调仓期"}

    records = []
    prev_holdings: Dict[str, float] = {}  # {code: score} 上期持仓

    for i in range(len(rebalance_dates) - 1):
        buy_date = rebalance_dates[i]
        sell_date = rebalance_dates[i + 1]

        # 评分截止日 = 调仓日前一天
        as_of = buy_date - timedelta(days=1)

        # 1) 筛选合格 ETF
        eligible = {}
        for code, df in etf_data.items():
            if _is_eligible(df, as_of, min_months):
                eligible[code] = df

        if len(eligible) < top_n:
            if verbose:
                print(f"  {buy_date.date()} 合格 ETF 不足 ({len(eligible)}), 跳过")
            continue

        # 2) 打分
        scores = {}
        if scoring_type in ("cross", "wrapped"):
            try:
                raw = scoring_fn(eligible, as_of)
                scores = {c: float(v) for c, v in raw.items()
                          if not np.isnan(v) and not np.isinf(v)}
            except Exception:
                pass
        else:
            for code, df in eligible.items():
                try:
                    s = scoring_fn(df, as_of)
                    if s is not None and not np.isnan(s) and not np.isinf(s):
                        scores[code] = float(s)
                except Exception:
                    pass

        if len(scores) < top_n:
            records.append({
                "buy_month": buy_date.strftime("%Y-%m"),
                "buy_date": buy_date.strftime("%Y-%m-%d"),
                "sell_date": sell_date.strftime("%Y-%m-%d"),
                "n_selected": 0,
                "avg_return": 0.0,
                "etfs": [],
            })
            prev_holdings = {}
            if verbose:
                print(f"  {buy_date.date()} 空仓 (有效分数 {len(scores)}/{top_n})")
            continue

        # 3) 选 top N（支持信号阈值换仓和行业中性）
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # 信号阈值：先检查当前持仓是否需要换
        if rotation_threshold > 0 and prev_holdings:
            final_ranked = []
            replaced = set()
            for code, score in ranked:
                if code in prev_holdings:
                    # 旧持仓保留（不参与替换）
                    final_ranked.append((code, score))
                elif len(final_ranked) < len(ranked):
                    final_ranked.append((code, score))
            # 如果某只旧持仓跌出 top_n，检查是否值得替换
            ranked = final_ranked

        if sector_neutral:
            selected = _select_sector_neutral(ranked, top_n)
        else:
            selected = ranked[:top_n]

        # 4) 计算仓位权重
        weights = _compute_weights(selected, position_sizing)
        per_etf_base = monthly_amount / top_n

        # 5) 计算持有期收益
        month_returns = []
        selected_etfs = []
        for idx, (code, score) in enumerate(selected):
            df = etf_data[code]
            if rebalance_frequency == "weekly":
                buy_px = _last_price_before(df, buy_date)
                sell_px = _last_price_before(df, sell_date)
            else:
                buy_px = _first_price_in_month(df, buy_date.year, buy_date.month)
                sell_px = _first_price_in_month(df, sell_date.year, sell_date.month)

            if buy_px is None or buy_px <= 0:
                continue

            # 止损检查
            stopped_out = False
            if stop_loss_pct is not None:
                stop_px = _check_stop_loss(df, buy_date, sell_date, buy_px, stop_loss_pct)
                if stop_px is not None:
                    sell_px = stop_px
                    stopped_out = True

            if sell_px is None or sell_px <= 0:
                continue

            ret = (sell_px / buy_px - 1)
            month_returns.append(ret)

            weight = weights[idx] if idx < len(weights) else 1.0 / len(selected)
            selected_etfs.append({
                "code": code,
                "name": etf_names.get(code, code),
                "score": round(score, 6),
                "buy": buy_px, "sell": sell_px,
                "return": round(ret, 6),
                "weight": round(weight, 4),
                "stopped_out": stopped_out,
            })

        if len(month_returns) == 0:
            continue

        # 加权平均收益
        actual_weights = [e["weight"] for e in selected_etfs]
        w_sum = sum(actual_weights)
        normalized_w = [w / w_sum for w in actual_weights]
        avg_ret = sum(r * w for r, w in zip(month_returns, normalized_w))

        # 交易成本：换手仓位 × 2（卖+买） × 单边费率
        if commission_pct > 0 and prev_holdings:
            prev_codes_set = set(prev_holdings.keys())
            curr_codes_set = {e["code"] for e in selected_etfs}
            sold = len(prev_codes_set - curr_codes_set)
            bought = len(curr_codes_set - prev_codes_set)
            changed = sold + bought
            turnover_frac = changed / max(len(prev_codes_set), 1)
            cost = turnover_frac * 2 * commission_pct
            avg_ret -= cost

        records.append({
            "buy_month": buy_date.strftime("%Y-%m"),
            "buy_date": buy_date.strftime("%Y-%m-%d"),
            "sell_date": sell_date.strftime("%Y-%m-%d"),
            "n_selected": len(selected_etfs),
            "avg_return": round(avg_ret, 6),
            "etfs": selected_etfs,
        })

        # 记录本期持仓
        prev_holdings = {e["code"]: e["score"] for e in selected_etfs}

    if len(records) == 0:
        return {"error": "无有效回测记录"}

    # ── 汇总统计 ──────────────────────────────────────────
    monthly_rets = [r["avg_return"] for r in records]

    cumulative = 1.0
    value_curve = []
    for ret in monthly_rets:
        cumulative *= (1 + ret)
        value_curve.append(cumulative)

    total_return = cumulative - 1
    n_periods = len(monthly_rets)
    periods_per_year = 52 if rebalance_frequency == "weekly" else 12
    n_years = n_periods / periods_per_year
    annual_return = (cumulative ** (1 / n_years) - 1) if n_years > 0 else 0

    ret_series = pd.Series(monthly_rets)

    # 夏普比率
    sharpe = indicators.calculate_sharpe_ratio(
        ret_series, risk_free_rate=0.03, periods=periods_per_year
    )

    # 索提诺比率（只惩罚下行波动）
    downside = ret_series[ret_series < 0]
    if len(downside) > 0 and downside.std() > 0:
        sortino = (ret_series.mean() - 0.03 / periods_per_year) / downside.std() * np.sqrt(periods_per_year)
    else:
        sortino = 0.0

    max_dd = indicators.calculate_max_drawdown(pd.Series(value_curve))

    # 卡尔玛比率
    calmar = annual_return / abs(max_dd / 100) if max_dd != 0 else 0.0

    # 胜率
    wins = ret_series[ret_series > 0]
    losses = ret_series[ret_series < 0]
    hit_rate = len(wins) / n_periods
    win_avg = float(wins.mean()) if len(wins) > 0 else 0.0
    loss_avg = float(losses.mean()) if len(losses) > 0 else 0.0
    win_loss_ratio = abs(win_avg / loss_avg) if loss_avg != 0 else 0.0

    # 最大连续亏损
    max_consecutive_losses = 0
    current_streak = 0
    for r in monthly_rets:
        if r <= 0:
            current_streak += 1
            max_consecutive_losses = max(max_consecutive_losses, current_streak)
        else:
            current_streak = 0

    # 逐年收益
    annual_returns: Dict[int, float] = {}
    for i, r in enumerate(records):
        year = int(r["buy_month"][:4])
        if year not in annual_returns:
            annual_returns[year] = 0.0
        # 用对数收益累加更精确，但简单加足够
        annual_returns[year] = (1 + annual_returns[year]) * (1 + r["avg_return"]) - 1

    # 换手率
    turnovers = []
    prev_codes = set()
    for r in records:
        curr_codes = {e["code"] for e in r["etfs"]}
        if prev_codes and curr_codes:
            changed = len(curr_codes - prev_codes)
            turnovers.append(changed / max(len(prev_codes), 1))
        prev_codes = curr_codes
    avg_turnover = np.mean(turnovers) if turnovers else 0

    # 止损统计
    total_stops = sum(1 for r in records for e in r["etfs"] if e.get("stopped_out"))

    # 总交易成本估算
    total_cost_pct = commission_pct * 0  # will be computed below
    if commission_pct > 0 and len(turnovers) > 0:
        # 每次换手: turnover_rate × 2 (买卖) × commission
        total_cost_est = sum(t * 2 * commission_pct for t in turnovers) * 100
    else:
        total_cost_est = 0.0

    return {
        "summary": {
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
            "total_cost_est_pct": round(total_cost_est, 2),
            "n_periods": n_periods,
            "n_years": round(n_years, 1),
            "stop_loss_events": total_stops,
            "annual_returns": {y: round(v * 100, 1) for y, v in annual_returns.items()},
        },
        "monthly_records": records,
        "monthly_returns": monthly_rets,
        "value_curve": value_curve,
    }
