"""
参数优化：寻找 70/30 + 动态买卖的最优配置
目标：最大化 MWR 年化收益
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from lib.signal_engine import scan_universe, check_exit
from lib.portfolio_engine import _get_rebalance_dates
from config import ETF_CANDIDATE_POOL

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache" / "etf_pool"
START = "2019-01-01"
END = "2026-05-01"
CASH_MONTHLY = 30000


@dataclass
class Config:
    name: str
    cash_nasdaq: int       # 纳指定投金额
    cash_rev: int           # 反转策略金额
    trend_shift_exit: bool  # 是否启用趋势转变卖出
    trailing_stop: bool     # 是否启用回撤止盈
    time_stop_days: int     # 时间止盈天数 (0=禁用)
    entry_max_rsi: float    # 入场 RSI 上限
    entry_below_ma: bool    # 是否要求价格<MA20
    entry_min_score: float  # 最低反转得分
    stop_loss_pct: float    # 止损比例
    take_profit_pct: float  # 止盈比例


def load_data():
    etf_data = {}
    etf_names = {}
    for code, name in ETF_CANDIDATE_POOL.items():
        f = CACHE_DIR / f"{code}.csv"
        if f.exists():
            df = pd.read_csv(f, parse_dates=['日期']).sort_values('日期').reset_index(drop=True)
            etf_data[code] = df
            etf_names[code] = name
    return etf_data, etf_names


def custom_entry_check(df, as_of, cfg: Config):
    """根据配置参数自定义入场检查"""
    from lib.indicators import calculate_rsi, volume_ratio, sma
    from lib.scoring import reversal_3m

    score = reversal_3m(df, as_of)
    if score is None or score < cfg.entry_min_score:
        return False, score, "得分不足"

    rsi = calculate_rsi(df, 14)
    if rsi is None:
        return False, score, "RSI无数据"
    if rsi > cfg.entry_max_rsi:
        return False, score, f"RSI={rsi:.0f}>{cfg.entry_max_rsi}"

    if cfg.entry_below_ma:
        close = float(df[df['日期'] <= as_of].iloc[-1]['收盘'])
        ma_series = sma(df['收盘'], 20)
        ma_val = float(ma_series[df['日期'] <= as_of].iloc[-1]) if len(df[df['日期'] <= as_of]) >= 20 else None
        if ma_val and close >= ma_val * 1.03:
            return False, score, "价格高于MA20"

    vol_r = volume_ratio(df, 20)
    if vol_r and vol_r > 1.5:
        return False, score, f"放量{vol_r:.1f}x"

    return True, score, "OK"


def custom_exit_check(df, entry_date, entry_price, as_of, highest_price, cfg: Config):
    """根据配置参数自定义卖出检查"""
    sliced = df[df['日期'] <= as_of]
    if len(sliced) == 0:
        return False, "", None
    current_px = float(sliced.iloc[-1]['收盘'])
    ret = current_px / entry_price - 1

    # 止盈
    if ret >= cfg.take_profit_pct:
        return True, f"止盈+{ret*100:.0f}%", current_px

    # 止损
    if ret <= -cfg.stop_loss_pct:
        return True, f"止损{ret*100:.0f}%", current_px

    # 回撤止盈
    if cfg.trailing_stop and highest_price > 0:
        if current_px < highest_price * 0.92:
            dd = (current_px/highest_price - 1)*100
            return True, f"回撤止盈({dd:.0f}%)", current_px

    # 趋势转变
    if cfg.trend_shift_exit:
        days = int(((df['日期'] > entry_date) & (df['日期'] <= as_of)).sum())
        if days >= 5:
            from lib.indicators import sma
            from lib.scoring import reversal_3m
            ma_series = sma(df['收盘'], 20)
            ma_val = float(ma_series[df['日期'] <= as_of].iloc[-1]) if len(df[df['日期'] <= as_of]) >= 20 else 0
            if ma_val > 0 and current_px > ma_val:
                rev = reversal_3m(df, as_of)
                if rev is not None and rev < 0:
                    return True, f"趋势转变(反转{rev:+.3f})", current_px

    # 时间止盈
    if cfg.time_stop_days > 0:
        days = int(((df['日期'] > entry_date) & (df['日期'] <= as_of)).sum())
        if days >= cfg.time_stop_days and ret > 0.02:
            return True, f"时间止盈({days}d,+{ret*100:.0f}%)", current_px
        if days >= 120 and ret <= 0:
            return True, f"超时止损({days}d)", current_px

    return False, "", None


def custom_scan(etf_data, as_of, cfg: Config):
    """自定义入场扫描"""
    candidates = []
    for code, df in etf_data.items():
        sliced = df[df['日期'] <= as_of]
        if len(sliced) < 126:  # 6 months
            continue
        ok, score, _ = custom_entry_check(df, as_of, cfg)
        if ok and score is not None:
            candidates.append((code, float(score)))
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates


def backtest_config(etf_data, etf_names, cfg: Config, dates, ndf):
    """回测单个参数配置"""
    nasdaq_pe = {2019:28, 2020:32, 2021:35, 2022:24, 2023:30, 2024:36, 2025:33, 2026:28}

    nasdaq_shares = 0.0
    rev_cash = 0.0
    rev_positions = {}
    rev_total_in = 0.0
    nasdaq_total_in = 0.0
    pe_extra_in = 0.0
    trade_log = []

    monthly_snapshots = []

    for i in range(len(dates) - 1):
        ms = dates[i]
        me = dates[i + 1]
        yr = ms.year
        nq_pe = nasdaq_pe.get(yr, 30)

        rev_cash += cfg.cash_rev
        rev_total_in += cfg.cash_rev
        nas_contrib = cfg.cash_nasdaq
        nasdaq_total_in += cfg.cash_nasdaq

        # A) 卖出检查
        for code, pos in list(rev_positions.items()):
            df = etf_data[code]
            mdata = df[(df['日期'] > ms) & (df['日期'] <= me)]
            for _, row in mdata.iterrows():
                cur_px = float(row['收盘'])
                if cur_px > pos.get("highest", 0):
                    pos["highest"] = cur_px
                should_exit, reason, exit_px = custom_exit_check(
                    df, pos["entry_date"], pos["entry_price"],
                    row['日期'], pos.get("highest", pos["entry_price"]), cfg
                )
                if should_exit:
                    rev_cash += pos["shares"] * exit_px
                    trade_log.append({
                        "return_pct": (exit_px/pos["entry_price"]-1)*100,
                        "reason": reason.split("(")[0].strip(),
                    })
                    del rev_positions[code]
                    break

        # B) 入场
        candidates = custom_scan(etf_data, ms, cfg)
        slots = 3 - len(rev_positions)
        if slots > 0 and len(candidates) >= slots and rev_cash >= slots * 1000:
            per_etf = rev_cash / slots
            for j in range(slots):
                code, score = candidates[j]
                df = etf_data[code]
                mdata = df[(df['日期'] >= ms) & (df['日期'] <= me)]
                if len(mdata) == 0:
                    continue
                buy_px = float(mdata.iloc[0]['收盘'])
                shares = int(per_etf / buy_px / 100) * 100
                cost = shares * buy_px
                if cost > 0 and cost <= rev_cash:
                    rev_cash -= cost
                    rev_positions[code] = {
                        "entry_date": mdata.iloc[0]['日期'],
                        "entry_price": buy_px, "highest": buy_px, "shares": shares,
                    }

        # C) PE<27 转投
        if rev_cash > 500 and nq_pe < 27:
            px = float(ndf[(ndf['日期'] >= ms) & (ndf['日期'] <= me)].iloc[0]['收盘'])
            extra_sh = int(rev_cash / px / 100) * 100
            if extra_sh > 0:
                cost = extra_sh * px
                nasdaq_shares += extra_sh
                nas_contrib += cost
                pe_extra_in += cost
                rev_total_in -= cost
                rev_cash -= cost

        # D) 纳指定投
        px = float(ndf[(ndf['日期'] >= ms) & (ndf['日期'] <= me)].iloc[0]['收盘'])
        nas_sh = int(nas_contrib / px / 100) * 100
        nasdaq_shares += nas_sh

        # E) 快照
        rev_mv = rev_cash
        for code, pos in rev_positions.items():
            lp = float(etf_data[code][etf_data[code]['日期'] <= me].iloc[-1]['收盘'])
            rev_mv += pos["shares"] * lp
        nas_mv = nasdaq_shares * float(ndf[ndf['日期'] <= me].iloc[-1]['收盘'])
        monthly_snapshots.append({
            "total_value": nas_mv + rev_mv,
            "rev_positions": len(rev_positions),
        })

    # 汇总
    total_in = rev_total_in + nasdaq_total_in + pe_extra_in
    n_years = (len(dates) - 1) / 12
    last = monthly_snapshots[-1]
    mwr_ret = (last["total_value"] / total_in - 1) * 100
    mwr_ann = ((1 + mwr_ret/100) ** (1/n_years) - 1) * 100

    # TWR
    monthly_rets = []
    for i in range(1, len(monthly_snapshots)):
        pv = monthly_snapshots[i-1]["total_value"]
        cv = monthly_snapshots[i]["total_value"]
        r = (cv - pv - CASH_MONTHLY) / (pv + 0.5*CASH_MONTHLY)
        monthly_rets.append(r)
    cum_twr = 1.0
    for r in monthly_rets:
        cum_twr *= (1+r)
    twr_ann = (cum_twr**(1/n_years)-1)*100

    ret_s = pd.Series(monthly_rets)
    sharpe = (ret_s.mean()-0.03/12)/ret_s.std()*np.sqrt(12) if ret_s.std()>0 else 0

    # 最大回撤
    curve = [1.0]
    for r in monthly_rets:
        curve.append(curve[-1]*(1+r))
    peak=0; max_dd=0
    for v in curve:
        peak=max(peak,v); max_dd=min(max_dd,(v/peak-1)*100)

    # 反转交易统计
    avg_trade = np.mean([t["return_pct"] for t in trade_log]) if trade_log else 0
    win_rate = sum(1 for t in trade_log if t["return_pct"]>0)/len(trade_log)*100 if trade_log else 0

    return {
        "mwr_ann": mwr_ann, "twr_ann": twr_ann, "mwr_ret": mwr_ret,
        "sharpe": sharpe, "max_dd": max_dd,
        "total_value": last["total_value"], "total_in": total_in,
        "n_trades": len(trade_log), "avg_trade": avg_trade, "win_rate": win_rate,
        "rev_cash": rev_cash,
    }


def main():
    etf_data, etf_names = load_data()
    dates = _get_rebalance_dates(etf_data, START, END, "monthly")
    n_years = (len(dates)-1)/12
    ndf = etf_data["513100"]
    print(f"回测: {dates[0].date()} → {dates[-1].date()} ({n_years:.1f}年)\n")

    # ── 基准: 纯纳指定投 ──────────────────────────────
    pure_sh = 0.0
    for i in range(len(dates)-1):
        ms = dates[i]
        px = float(ndf[(ndf['日期']>=ms)&(ndf['日期']<=ms)].iloc[0]['收盘'])
        pure_sh += int(CASH_MONTHLY/px/100)*100
    pure_final = pure_sh * float(ndf[ndf['日期']<=dates[-1]].iloc[-1]['收盘'])
    pure_in = CASH_MONTHLY * (len(dates)-1)
    pure_mwr = (pure_final/pure_in-1)*100
    pure_ann = ((1+pure_mwr/100)**(1/n_years)-1)*100
    print(f"基准: 纯纳指定投 MWR 年化 {pure_ann:+.2f}%")

    # ── 配置扫描 ──────────────────────────────────────
    configs = [
        # (名字, 纳指金额, 反转金额, 趋势转变, 回撤止盈, 时间止盈天数, RSI上限, 价<MA20, 最低分, 止损%, 止盈%)
        Config("1.基准(原始动态)", 21000, 9000, True, True, 60, 50, True, 0.03, 0.10, 0.15),
        Config("2.去趋势转变", 21000, 9000, False, True, 60, 50, True, 0.03, 0.10, 0.15),
        Config("3.去趋势+放宽RSI", 21000, 9000, False, True, 60, 60, True, 0.03, 0.10, 0.15),
        Config("4.去趋势+去MA20", 21000, 9000, False, True, 60, 50, False, 0.03, 0.10, 0.15),
        Config("5.全放宽(无趋势/无MA/RSI60)", 21000, 9000, False, True, 60, 60, False, 0.03, 0.10, 0.15),
        Config("6.全放宽+50/50", 15000, 15000, False, True, 60, 60, False, 0.03, 0.10, 0.15),
        Config("7.全放宽+止损12%", 21000, 9000, False, True, 60, 60, False, 0.03, 0.12, 0.15),
        Config("8.全放宽+止盈20%", 21000, 9000, False, True, 60, 60, False, 0.03, 0.10, 0.20),
        Config("9.全放宽+50/50+止盈20%", 15000, 15000, False, True, 60, 60, False, 0.03, 0.10, 0.20),
        Config("10.激进(无止损+50/50)", 15000, 15000, False, False, 0, 70, False, 0.02, 0.20, 0.25),
        Config("11.只保留止盈(50/50)", 15000, 15000, False, False, 0, 70, False, 0.02, 0.15, 0.15),
        Config("12.超宽入场+50/50+止盈20", 15000, 15000, False, False, 90, 70, False, 0.01, 0.15, 0.20),
        Config("13.固定月度入场+动态出场", 21000, 9000, True, True, 60, 50, True, 0.03, 0.10, 0.15),
    ]

    results = []
    for cfg in configs:
        r = backtest_config(etf_data, etf_names, cfg, dates, ndf)
        results.append((cfg, r))
        print(f"  {cfg.name:<35s} MWR年化{r['mwr_ann']:>+7.2f}%  "
              f"夏普{r['sharpe']:.3f}  回撤{r['max_dd']:.1f}%  "
              f"交易{r['n_trades']}笔  均{r['avg_trade']:+.1f}%")

    # ── 排名 ──────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"按 MWR 年化排名 (目标 >15%)")
    print(f"{'='*80}")
    print(f"{'配置':<35s} {'MWR年化':>8s} {'TWR年化':>8s} {'夏普':>6s} {'回撤':>7s} {'交易':>5s} {'均收益':>7s} {'胜率':>5s}")
    print(f"{'─'*80}")

    ranked = sorted(results, key=lambda x: x[1]['mwr_ann'], reverse=True)
    for i, (cfg, r) in enumerate(ranked):
        prefix = "🥇" if i==0 else "🥈" if i==1 else "🥉" if i==2 else f"{i+1}."
        print(f"{prefix} {cfg.name:<32s} {r['mwr_ann']:>+7.2f}% {r['twr_ann']:>+7.2f}% "
              f"{r['sharpe']:>5.3f} {r['max_dd']:>+6.1f}% {r['n_trades']:>4d}笔 "
              f"{r['avg_trade']:>+6.1f}% {r['win_rate']:>4.0f}%")

    # 最佳 vs 纯纳指
    best_cfg, best_r = ranked[0]
    print(f"\n最佳: {best_cfg.name}")
    print(f"  MWR 年化 {best_r['mwr_ann']:+.2f}% vs 纯纳指 {pure_ann:+.2f}% (差额 {best_r['mwr_ann']-pure_ann:+.2f}%)")
    print(f"  终值 ¥{best_r['total_value']:,.0f} (投入 ¥{best_r['total_in']:,.0f})")


if __name__ == "__main__":
    main()
