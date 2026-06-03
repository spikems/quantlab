"""
70/30 组合回测：70% 纳指定投 + 30% 反转动态买卖
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from collections import defaultdict

from lib.signal_engine import scan_universe, check_exit
from lib.portfolio_engine import _get_rebalance_dates
from config import ETF_CANDIDATE_POOL

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache" / "etf_pool"

START = "2019-01-01"
END = "2026-05-01"
CASH_MONTHLY = 30000
CASH_NASDAQ = 21000
CASH_REV = 9000

nasdaq_annual_pe = {2019: 28, 2020: 32, 2021: 35, 2022: 24, 2023: 30, 2024: 36, 2025: 33, 2026: 28}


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


def run():
    etf_data, etf_names = load_data()
    dates = _get_rebalance_dates(etf_data, START, END, "monthly")
    n_years = (len(dates) - 1) / 12
    print(f"回测: {dates[0].date()} → {dates[-1].date()} ({len(dates)-1}个月, {n_years:.1f}年)")

    ndf = etf_data["513100"]

    nasdaq_shares = 0.0
    rev_cash = 0.0
    rev_positions = {}
    rev_total_in = 0.0
    nasdaq_total_in = 0.0
    pe_extra_in = 0.0
    trade_log = []
    monthly_snapshots = []

    for i in range(len(dates) - 1):
        month_start = dates[i]
        month_end = dates[i + 1]
        year = month_start.year
        nasdaq_pe = nasdaq_annual_pe.get(year, 30)

        rev_cash += CASH_REV
        rev_total_in += CASH_REV
        nas_contrib = CASH_NASDAQ
        nasdaq_total_in += CASH_NASDAQ

        # A) 检查反转卖出
        for code, pos in list(rev_positions.items()):
            df = etf_data[code]
            mdata = df[(df['日期'] > month_start) & (df['日期'] <= month_end)]
            for _, row in mdata.iterrows():
                cur_date = row['日期']
                cur_px = float(row['收盘'])
                if cur_px > pos.get("highest", 0):
                    pos["highest"] = cur_px
                should_exit, reason, exit_px = check_exit(
                    df, pos["entry_date"], pos["entry_price"],
                    cur_date, pos.get("highest", pos["entry_price"])
                )
                if should_exit:
                    rev_cash += pos["shares"] * exit_px
                    trade_log.append({
                        "code": code,
                        "return_pct": (exit_px / pos["entry_price"] - 1) * 100,
                        "reason": reason.split("(")[0].strip(),
                    })
                    del rev_positions[code]
                    break

        # B) 反转入场
        candidates = scan_universe(etf_data, month_start)
        slots = 3 - len(rev_positions)
        if slots > 0 and len(candidates) >= slots and rev_cash >= slots * 1000:
            per_etf = rev_cash / slots
            for j in range(slots):
                code, score = candidates[j]
                df = etf_data[code]
                mdata = df[(df['日期'] >= month_start) & (df['日期'] <= month_end)]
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

        # C) PE<27 转投纳指
        if rev_cash > 500 and nasdaq_pe < 27:
            px = float(ndf[(ndf['日期'] >= month_start) & (ndf['日期'] <= month_end)].iloc[0]['收盘'])
            extra_sh = int(rev_cash / px / 100) * 100
            if extra_sh > 0:
                cost = extra_sh * px
                nasdaq_shares += extra_sh
                nas_contrib += cost
                pe_extra_in += cost
                rev_total_in -= cost
                rev_cash -= cost

        # D) 纳指定投
        px = float(ndf[(ndf['日期'] >= month_start) & (ndf['日期'] <= month_end)].iloc[0]['收盘'])
        nas_sh = int(nas_contrib / px / 100) * 100
        nasdaq_shares += nas_sh

        # E) 快照
        rev_mv = rev_cash
        for code, pos in rev_positions.items():
            df = etf_data[code]
            lp = float(df[df['日期'] <= month_end].iloc[-1]['收盘'])
            rev_mv += pos["shares"] * lp
        nas_px = float(ndf[ndf['日期'] <= month_end].iloc[-1]['收盘'])
        nas_mv = nasdaq_shares * nas_px

        monthly_snapshots.append({
            "month": month_start.strftime("%Y-%m"),
            "total_value": nas_mv + rev_mv,
            "nasdaq_value": nas_mv,
            "rev_value": rev_mv,
            "rev_positions": len(rev_positions),
            "rev_cash": rev_cash,
        })

    # ── 汇总 ──────────────────────────────────────────
    total_in = rev_total_in + nasdaq_total_in + pe_extra_in
    last = monthly_snapshots[-1]
    mwr_ret = (last["total_value"] / total_in - 1) * 100
    mwr_ann = ((1 + mwr_ret / 100) ** (1 / n_years) - 1) * 100

    monthly_rets = []
    for i in range(1, len(monthly_snapshots)):
        prev_v = monthly_snapshots[i - 1]["total_value"]
        cur_v = monthly_snapshots[i]["total_value"]
        r = (cur_v - prev_v - CASH_MONTHLY) / (prev_v + 0.5 * CASH_MONTHLY)
        monthly_rets.append(r)

    cum_twr = 1.0
    for r in monthly_rets:
        cum_twr *= (1 + r)
    twr_ann = (cum_twr ** (1 / n_years) - 1) * 100
    twr_total = (cum_twr - 1) * 100

    ret_s = pd.Series(monthly_rets)
    sharpe = (ret_s.mean() - 0.03 / 12) / ret_s.std() * np.sqrt(12) if ret_s.std() > 0 else 0

    cum_curve = [1.0]
    for r in monthly_rets:
        cum_curve.append(cum_curve[-1] * (1 + r))
    peak = 0
    max_dd = 0
    for v in cum_curve:
        peak = max(peak, v)
        max_dd = min(max_dd, (v / peak - 1) * 100)
    wins = sum(1 for r in monthly_rets if r > 0)

    print(f"\n总投入: ¥{total_in:,.0f}  |  终值: ¥{last['total_value']:,.0f}")
    print(f"MWR 累计: {mwr_ret:+.1f}%  |  MWR 年化: {mwr_ann:+.2f}%")
    print(f"TWR 累计: {twr_total:+.1f}%  |  TWR 年化: {twr_ann:+.2f}%")
    print(f"夏普: {sharpe:.3f}  |  最大回撤: {max_dd:.1f}%  |  月胜率: {wins / len(monthly_rets) * 100:.1f}%")

    # 对比
    pure_shares = 0.0
    pure_in = 0.0
    for i in range(len(dates) - 1):
        ms = dates[i]
        px = float(ndf[(ndf['日期'] >= ms) & (ndf['日期'] <= ms)].iloc[0]['收盘'])
        sh = int(CASH_MONTHLY / px / 100) * 100
        pure_shares += sh
        pure_in += sh * px
    pure_final = pure_shares * float(ndf[ndf['日期'] <= dates[-1]].iloc[-1]['收盘'])
    pure_ret = (pure_final / pure_in - 1) * 100
    pure_ann = ((1 + pure_ret / 100) ** (1 / n_years) - 1) * 100

    print(f"\n纯纳指定投: MWR 年化 {pure_ann:+.2f}%  |  累计 {pure_ret:+.1f}%")
    print(f"70/30 组合: MWR 年化 {mwr_ann:+.2f}%  |  累计 {mwr_ret:+.1f}%")
    print(f"差额: {mwr_ann - pure_ann:+.2f}%")

    # 反转交易
    if trade_log:
        rets = [t["return_pct"] for t in trade_log]
        reasons = defaultdict(int)
        for t in trade_log:
            reasons[t["reason"]] += 1
        print(f"\n反转交易: {len(trade_log)}笔 | 平均 {np.mean(rets):+.1f}% | 胜率 {sum(1 for r in rets if r > 0) / len(rets) * 100:.0f}%")
        for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
            print(f"  {r}: {c}次")

    # 逐年
    print("\n逐年 MWR:")
    prev_dec = None
    for yr in sorted(set(int(r["month"][:4]) for r in monthly_snapshots)):
        dec_recs = [r for r in monthly_snapshots if r["month"] == f"{yr - 1}-12"]
        if not dec_recs and yr == 2019:
            dec_recs = [{"total_value": 0}]
        if dec_recs:
            start_val = dec_recs[0]["total_value"] if yr > 2019 else 0
            end_recs = [r for r in monthly_snapshots if r["month"].startswith(str(yr))]
            end_val = end_recs[-1]["total_value"]
            months_in_yr = len(end_recs)
            inflow = CASH_MONTHLY * months_in_yr
            if start_val > 0:
                yr_ret = (end_val - start_val - inflow) / (start_val + inflow * 0.5) * 100
            else:
                yr_ret = (end_val - inflow) / (inflow * 0.5) * 100
            print(f"  {yr}: {yr_ret:+.1f}%")

    return monthly_snapshots


if __name__ == "__main__":
    run()
