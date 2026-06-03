"""
动态交易信号引擎 — 不固定买卖时间

核心思路：
  - 买入：只在反转信号足够强时入场（评分阈值 + RSI + 均线确认）
  - 卖出：不等到月末，止盈/止损/趋势转变任一触发即离场
  - 70/30 资金分配：70% 纳指定投 + 30% 反转策略（无信号时转投纳指）
"""
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from lib.indicators import calculate_rsi, volume_ratio, sma, _ema
from lib.scoring import reversal_3m

EST_TRADING_DAYS = 245

# ── 参数 ──────────────────────────────────────────────
ENTRY_MIN_SCORE = 0.03       # 反转得分最低阈值（3% 跌幅）
ENTRY_MAX_RSI = 50           # RSI 上限（不追涨）
ENTRY_MIN_RSI = 20           # RSI 下限（排除崩盘股）
ENTRY_MAX_VOL_RATIO = 1.5    # 成交量比上限（不放量杀跌）

TAKE_PROFIT_PCT = 0.15       # 止盈 15%
STOP_LOSS_PCT = 0.10         # 止损 10%（A股 ETF 波动大，8% 太紧）
TRAILING_STOP_PCT = 0.08     # 回撤止盈 8%（从持仓最高点回落）
TIME_STOP_DAYS = 60          # 时间止损（交易日，约3个月，给反转足够时间发酵）
TREND_SHIFT_MA = 20          # 趋势转变判断用的均线周期


def _last_price(df: pd.DataFrame, as_of: pd.Timestamp) -> Optional[float]:
    sliced = df[df['日期'] <= as_of]
    if len(sliced) == 0:
        return None
    return float(sliced.iloc[-1]['收盘'])


def _price_before(df: pd.DataFrame, as_of: pd.Timestamp, n: int) -> Optional[float]:
    sliced = df[df['日期'] <= as_of]
    if len(sliced) < n:
        return None
    return float(sliced.iloc[-n]['收盘'])


def _trading_days_between(df: pd.DataFrame, d1: pd.Timestamp, d2: pd.Timestamp) -> int:
    """计算两个日期之间的交易日数"""
    mask = (df['日期'] > d1) & (df['日期'] <= d2)
    return int(mask.sum())


def check_entry(
    df: pd.DataFrame, as_of: pd.Timestamp,
) -> Tuple[bool, Optional[float], str]:
    """
    检查单只 ETF 是否满足入场条件。

    Returns:
        (可以买入, 反转得分, 不满足原因)
    """
    reasons = []

    # 1) 反转得分
    score = reversal_3m(df, as_of)
    if score is None:
        return False, None, "数据不足"
    if score < ENTRY_MIN_SCORE:
        reasons.append(f"得分{score:+.3f}<{ENTRY_MIN_SCORE}")

    # 2) RSI
    rsi = calculate_rsi(df, 14)
    if rsi is None:
        reasons.append("RSI数据不足")
    elif rsi > ENTRY_MAX_RSI:
        reasons.append(f"RSI={rsi:.0f}>{ENTRY_MAX_RSI}")
    elif rsi < ENTRY_MIN_RSI:
        reasons.append(f"RSI={rsi:.0f}<{ENTRY_MIN_RSI}")

    # 3) 价格 vs MA20
    close = _last_price(df, as_of)
    if close is None:
        return False, None, "无价格"
    ma20_series = sma(df['收盘'], 20)
    ma20_val = float(ma20_series[df['日期'] <= as_of].iloc[-1]) if len(df[df['日期'] <= as_of]) >= 20 else None
    if ma20_val is None:
        reasons.append("MA20数据不足")
    elif close >= ma20_val * 1.03:
        reasons.append(f"价格>{ma20_val*1.03:.2f}(MA20上方3%)")

    # 4) 成交量
    vol_r = volume_ratio(df, 20)
    if vol_r is not None and vol_r > ENTRY_MAX_VOL_RATIO:
        reasons.append(f"放量{vol_r:.1f}x>{ENTRY_MAX_VOL_RATIO}")

    if reasons:
        return False, score, "; ".join(reasons)
    return True, score, "OK"


def check_exit(
    df: pd.DataFrame,
    entry_date: pd.Timestamp,
    entry_price: float,
    as_of: pd.Timestamp,
    highest_price: float,
) -> Tuple[bool, str, Optional[float]]:
    """
    检查是否应该卖出。

    Returns:
        (是否卖出, 原因, 卖出价)
    """
    current_px = _last_price(df, as_of)
    if current_px is None:
        return False, "", None

    ret = current_px / entry_price - 1

    # 1) 止盈
    if ret >= TAKE_PROFIT_PCT:
        return True, f"止盈 +{ret*100:.1f}%", current_px

    # 2) 止损
    if ret <= -STOP_LOSS_PCT:
        return True, f"止损 {ret*100:.1f}%", current_px

    # 3) 回撤止盈
    if highest_price > 0 and current_px < highest_price * (1 - TRAILING_STOP_PCT):
        dd_from_high = (current_px / highest_price - 1) * 100
        return True, f"回撤止盈 (高点回落{dd_from_high:.1f}%)", current_px

    # 4) 趋势转变：价格站上 MA20 且反转得分转负
    days_held = _trading_days_between(df, entry_date, as_of)
    ma20_series = sma(df['收盘'], 20)
    ma20_val = float(ma20_series[df['日期'] <= as_of].iloc[-1]) if len(df[df['日期'] <= as_of]) >= 20 else None
    if days_held >= 5 and ma20_val is not None and current_px > ma20_val:
        rev_score = reversal_3m(df, as_of)
        if rev_score is not None and rev_score < 0:
            return True, f"趋势转变 (价格>MA20, 反转得分{rev_score:+.3f})", current_px

    # 5) 时间止盈：持仓超 60 天且小幅盈利
    if days_held >= TIME_STOP_DAYS and ret > 0.02:
        return True, f"时间止盈 ({days_held}天, {ret*100:+.1f}%)", current_px

    # 6) 超时止损：90 天后仍亏损 → 认输
    if days_held >= 90:
        return True, f"超时止损 ({days_held}天, {ret*100:+.1f}%)", current_px

    return False, "", None


def scan_universe(
    etf_data: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    min_months: int = 6,
) -> List[Tuple[str, float]]:
    """
    扫描所有 ETF，返回通过入场条件的候选列表（按得分降序）。
    """
    candidates = []
    for code, df in etf_data.items():
        # 数据足够长
        sliced = df[df['日期'] <= as_of]
        if len(sliced) < min_months * 21:
            continue
        earliest = sliced['日期'].iloc[0]
        months = (as_of.year - earliest.year) * 12 + (as_of.month - earliest.month)
        if months < min_months:
            continue

        ok, score, _ = check_entry(df, as_of)
        if ok and score is not None:
            candidates.append((code, float(score)))

    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates


def generate_daily_signal(
    etf_data: Dict[str, pd.DataFrame],
    etf_names: Dict[str, str],
    positions: Dict[str, dict],   # {code: {entry_date, entry_price, highest_price}}
    as_of: pd.Timestamp,
    cash_reversal: float = 9000,   # 反转策略可用资金
    cash_nasdaq: float = 21000,    # 纳指定投资金
    nasdaq_pe: Optional[float] = None,
) -> dict:
    """
    生成每日交易信号。

    positions: 当前持仓，格式 {code: {"entry_date": ts, "entry_price": float, "highest": float}}

    Returns:
        {
            "as_of": str,
            "sells": [{code, name, reason, exit_price}],
            "buys": [{code, name, score, buy_price, shares, amount}],
            "nasdaq_dca": {amount, pe, shares, buy_price},
            "nasdaq_extra": {amount, reason} or None,
            "cash_idle": float,
            "summary": str,
        }
    """
    signal = {
        "as_of": as_of.strftime("%Y-%m-%d"),
        "sells": [],
        "buys": [],
        "nasdaq_dca": None,
        "nasdaq_extra": None,
        "cash_idle": 0.0,
        "summary": "",
    }

    # ── 1) 检查现有持仓是否需要卖出 ────────────────────
    for code, pos in list(positions.items()):
        df = etf_data[code]
        entry_date = pos["entry_date"]
        entry_price = pos["entry_price"]
        highest = pos.get("highest", entry_price)

        # 更新持仓最高价
        current_px = _last_price(df, as_of)
        if current_px and current_px > highest:
            positions[code]["highest"] = current_px
            highest = current_px

        should_exit, reason, exit_px = check_exit(
            df, entry_date, entry_price, as_of, highest
        )
        if should_exit:
            signal["sells"].append({
                "code": code,
                "name": etf_names.get(code, code),
                "reason": reason,
                "exit_price": exit_px,
                "entry_price": entry_price,
                "return_pct": round((exit_px / entry_price - 1) * 100, 1),
                "days_held": _trading_days_between(df, entry_date, as_of),
            })

    # ── 2) 扫描入场候选 ────────────────────────────────
    candidates = scan_universe(etf_data, as_of)

    # ── 3) 如果空仓且有现金，生成买入信号 ──────────────
    active_positions = len(positions) - len(signal["sells"])
    slots_available = 3 - active_positions

    if slots_available > 0 and candidates and cash_reversal > 0:
        n_buy = min(slots_available, len(candidates))
        per_etf_cash = cash_reversal / n_buy

        for i in range(n_buy):
            code, score = candidates[i]
            df = etf_data[code]
            buy_px = _last_price(df, as_of)
            if buy_px is None or buy_px <= 0:
                continue

            shares = int(per_etf_cash / buy_px / 100) * 100
            amount = shares * buy_px

            signal["buys"].append({
                "code": code,
                "name": etf_names.get(code, code),
                "score": round(score, 4),
                "buy_price": round(buy_px, 3),
                "shares": shares,
                "amount": round(amount, 2),
            })
            per_etf_cash = cash_reversal / n_buy  # reset for next

    # ── 4) 纳指定投信号 ────────────────────────────────
    nasdaq_code = "513100"
    if nasdaq_code in etf_data:
        ndf = etf_data[nasdaq_code]
        nas_px = _last_price(ndf, as_of)
        if nas_px:
            nas_shares = int(cash_nasdaq / nas_px / 100) * 100
            signal["nasdaq_dca"] = {
                "amount": cash_nasdaq,
                "buy_price": round(nas_px, 3),
                "shares": nas_shares,
                "actual_amount": round(nas_shares * nas_px, 2),
                "pe": nasdaq_pe,
            }

    # ── 5) 70/30 规则：反转无信号 → 转投纳指 ────────────
    reversal_used = sum(b["amount"] for b in signal["buys"])
    reversal_idle = cash_reversal - reversal_used

    if reversal_idle > 0 and nasdaq_pe is not None and nasdaq_pe < 27:
        nasdaq_code = "513100"
        if nasdaq_code in etf_data:
            ndf = etf_data[nasdaq_code]
            nas_px = _last_price(ndf, as_of)
            if nas_px:
                extra_shares = int(reversal_idle / nas_px / 100) * 100
                signal["nasdaq_extra"] = {
                    "amount": reversal_idle,
                    "buy_price": round(nas_px, 3),
                    "shares": extra_shares,
                    "actual_amount": round(extra_shares * nas_px, 2),
                    "reason": f"反转无信号 + 纳指PE={nasdaq_pe:.1f}<27 → 转投纳指",
                }
                reversal_idle = 0

    signal["cash_idle"] = round(reversal_idle, 2)

    # ── 6) 摘要 ────────────────────────────────────────
    parts = []
    if signal["sells"]:
        parts.append(f"卖出 {len(signal['sells'])} 只: " + ", ".join(
            f"{s['name']}({s['reason']})" for s in signal["sells"]
        ))
    if signal["buys"]:
        parts.append(f"买入 {len(signal['buys'])} 只: " + ", ".join(
            f"{b['name']}(得分{b['score']:+.3f})" for b in signal["buys"]
        ))
    else:
        parts.append("反转策略: 无合格信号")
    if signal["nasdaq_dca"]:
        parts.append(f"纳指定投 ¥{cash_nasdaq:,}")
    if signal["nasdaq_extra"]:
        parts.append(f"纳指追加 ¥{signal['nasdaq_extra']['actual_amount']:,.0f}")
    if signal["cash_idle"] > 0:
        parts.append(f"闲置现金 ¥{signal['cash_idle']:,.0f}")

    signal["summary"] = " | ".join(parts)
    return signal
