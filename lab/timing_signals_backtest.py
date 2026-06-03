"""
择时信号回测 — 对比 5 种策略是否能突破 Buy & Hold 天花板

策略:
  1. 纯DCA (Baseline) — 每月 ¥30K 定投纳指, 债券闲置
  2. PE 动态仓位 — 按 PE 区间调整权益/债券比例
  3. 均线趋势 — 价格 > 10月均线 → 权益, 否则 → 债券
  4. 回撤加码 — 正常 DCA + 从高点回撤 >20% 时额外加仓
  5. PE+回撤 组合 — PE<26 或 回撤>20% → 加仓; PE>38 → 减仓

运行: python lab/timing_signals_backtest.py
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import akshare as ak

from config import MONTHLY_AMOUNT, RISK_FREE_RATE

# ── 参数 ────────────────────────────────────────────────────

INITIAL_BOND_RESERVE = 500_000
BOND_YIELD = RISK_FREE_RATE
OUTPUT_DIR = Path(__file__).parent.parent / "data/results"

HISTORICAL_PE = {
    2010: 18.5, 2011: 17.2, 2012: 16.8, 2013: 19.3, 2014: 20.5,
    2015: 22.0, 2016: 23.0, 2017: 25.0, 2018: 23.0, 2019: 24.5,
    2020: 36.5, 2021: 33.0, 2022: 25.0, 2023: 30.0, 2024: 38.5,
    2025: 35.2,
}


# ── 数据 ────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    df = ak.index_us_stock_sina(symbol=".NDX")
    df.columns = ["日期", "开盘", "最高", "最低", "收盘", "成交量", "成交额"]
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期")
    df["year"] = df["日期"].dt.year
    ya = df.groupby("year")["收盘"].mean()
    pe_vals = []
    for _, row in df.iterrows():
        yr = row["year"]
        if yr in HISTORICAL_PE:
            a = ya.get(yr)
            pe_vals.append(HISTORICAL_PE[yr] * row["收盘"] / a if a and a > 0 else HISTORICAL_PE[yr])
        else:
            pe_vals.append(None)
    df["est_pe"] = pe_vals
    df = df.dropna(subset=["est_pe"])
    df["month"] = df["日期"].dt.to_period("M")
    return df


# ── 通用模拟器 ──────────────────────────────────────────────

def simulate(df: pd.DataFrame, strategy_fn, label: str) -> Dict:
    """
    strategy_fn(month_index, price, pe, eq_units, bonds, state) -> (new_eq_units, new_bonds)
    state 是策略可读写的 dict
    """
    months = sorted(df["month"].unique())
    eq, bd = 0.0, float(INITIAL_BOND_RESERVE)
    state = {"ath": 0.0, "deploy_log": []}
    monthly = []

    for mi, month in enumerate(months):
        md = df[df["month"] == month]
        price = float(md.iloc[-1]["收盘"])
        pe = float(md.iloc[-1]["est_pe"])

        # Track ATH for drawdown calc
        if price > state["ath"]:
            state["ath"] = price

        # 1) DCA
        eq += MONTHLY_AMOUNT / price

        # 2) Bond yield
        bd *= (1 + BOND_YIELD / 12)

        # 3) Strategy-specific logic
        eq, bd = strategy_fn(mi, price, pe, eq, bd, state)

        monthly.append({
            "month": str(month), "price": round(price, 1), "pe": round(pe, 1),
            "equity": round(eq * price), "bonds": round(bd), "total": round(eq * price + bd),
        })

    final_p = float(df[df["month"] == months[-1]].iloc[-1]["收盘"])
    final_total = eq * final_p + bd
    years = len(months) / 12
    total_inv = INITIAL_BOND_RESERVE + len(months) * MONTHLY_AMOUNT
    cagr = (final_total / total_inv) ** (1 / years) - 1 if total_inv > 0 else 0

    # Max drawdown on monthly totals
    peak = 0.0
    max_dd = 0.0
    for m in monthly:
        v = m["total"]
        if v > peak: peak = v
        dd = (v - peak) / peak
        if dd < max_dd: max_dd = dd

    # Sharpe (annualized from monthly returns)
    monthly_rets = []
    for i in range(1, len(monthly)):
        ret = (monthly[i]["total"] - monthly[i-1]["total"] - MONTHLY_AMOUNT) / monthly[i-1]["total"]
        monthly_rets.append(ret)
    monthly_rets = np.array(monthly_rets)
    sharpe = (np.mean(monthly_rets) * 12 - RISK_FREE_RATE) / (np.std(monthly_rets) * np.sqrt(12)) if len(monthly_rets) > 0 and np.std(monthly_rets) > 0 else 0

    return {
        "label": label, "total": round(final_total), "cagr": cagr, "max_dd": max_dd,
        "sharpe": round(sharpe, 2), "deployments": len(state.get("deploy_log", [])),
        "deploy_log": state.get("deploy_log", []), "monthly": monthly,
    }


# ── 策略 1: 纯 DCA (Baseline) ───────────────────────────────

def strategy_baseline(mi, price, pe, eq, bd, state):
    return eq, bd


# ── 策略 2: PE 动态仓位 ─────────────────────────────────────

def strategy_pe_dynamic(mi, price, pe, eq, bd, state):
    """PE 决定目标权益仓位, 每月再平衡"""
    if pe < 22:
        target_eq_pct = 1.00
    elif pe < 26:
        target_eq_pct = 0.85
    elif pe < 32:
        target_eq_pct = 0.65
    elif pe < 38:
        target_eq_pct = 0.45
    else:
        target_eq_pct = 0.25

    total = eq * price + bd
    target_eq_val = total * target_eq_pct
    diff = target_eq_val - eq * price

    if abs(diff) > 1000:
        if diff > 0 and bd > 1000:
            # Move bonds → equity
            move = min(diff, bd)
            eq += move / price
            bd -= move
            if move > MONTHLY_AMOUNT * 2:
                state["deploy_log"].append({"type": "BUY", "pe": round(pe, 1), "amount": round(move)})
        elif diff < 0 and eq * price > 0:
            # Move equity → bonds
            move = min(-diff, eq * price)
            eq -= move / price
            bd += move

    return eq, bd


# ── 策略 3: 均线趋势 (10-month SMA) ─────────────────────────

def strategy_ma_trend(mi, price, pe, eq, bd, state):
    """价格 > 10月均线 → 权益, 否则 → 全转债券"""
    # We need access to price history - state must carry it
    if "prices" not in state:
        state["prices"] = []
    state["prices"].append(price)
    if len(state["prices"]) > 10:
        state["prices"] = state["prices"][-10:]

    if len(state["prices"]) < 10:
        return eq, bd  # Not enough data yet

    sma10 = np.mean(state["prices"])
    total = eq * price + bd

    if price > sma10:
        # Bullish: 100% equity
        target_eq = total
    else:
        # Bearish: 100% bonds
        target_eq = 0.0

    diff = target_eq - eq * price
    if abs(diff) > 1000:
        if diff > 0 and bd > 1000:
            move = min(diff, bd)
            eq += move / price
            bd -= move
            state["deploy_log"].append({"type": "BUY", "pe": round(pe, 1), "amount": round(move)})
        elif diff < 0 and eq * price > 0:
            move = min(-diff, eq * price)
            eq -= move / price
            bd += move
            state["deploy_log"].append({"type": "SELL", "pe": round(pe, 1), "amount": round(move)})

    return eq, bd


# ── 策略 4: 回撤加码 ────────────────────────────────────────

def strategy_drawdown_buy(mi, price, pe, eq, bd, state):
    """回撤 >20% → 债券30%→权益, >30% → 债券50%→权益 (冷却12月)"""
    dd_pct = (price - state["ath"]) / state["ath"] if state["ath"] > 0 else 0

    if "last_dd_deploy" not in state:
        state["last_dd_deploy"] = -999

    if dd_pct < -0.30 and bd > 1000 and mi - state["last_dd_deploy"] >= 12:
        move = bd * 0.50
        eq += move / price
        bd -= move
        state["last_dd_deploy"] = mi
        state["deploy_log"].append({"type": "DD-30", "pe": round(pe, 1), "amount": round(move), "dd": f"{dd_pct:.1%}"})
    elif dd_pct < -0.20 and bd > 1000 and mi - state["last_dd_deploy"] >= 12:
        move = bd * 0.30
        eq += move / price
        bd -= move
        state["last_dd_deploy"] = mi
        state["deploy_log"].append({"type": "DD-20", "pe": round(pe, 1), "amount": round(move), "dd": f"{dd_pct:.1%}"})

    return eq, bd


# ── 策略 5: PE + 回撤组合 ───────────────────────────────────

def strategy_combined(mi, price, pe, eq, bd, state):
    """
    PE<26 或 回撤>20% → 80% 权益 (进攻模式)
    PE>38 且 回撤<5%  → 30% 权益 (防守模式)
    其他              → 60% 权益 (中性)
    """
    dd_pct = (price - state["ath"]) / state["ath"] if state["ath"] > 0 else 0

    if pe < 26 or dd_pct < -0.20:
        target_pct = 0.85  # Aggressive
    elif pe > 38 and dd_pct > -0.05:
        target_pct = 0.30  # Defensive
    else:
        target_pct = 0.60  # Neutral

    total = eq * price + bd
    target_eq = total * target_pct
    diff = target_eq - eq * price

    if abs(diff) > 1000:
        if diff > 0 and bd > 1000:
            move = min(diff, bd)
            eq += move / price
            bd -= move
        elif diff < 0 and eq * price > 0:
            move = min(-diff, eq * price)
            eq -= move / price
            bd += move

    return eq, bd


# ── 主入口 ──────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  择时信号回测 — 5 种策略对比")
    print(f"  初始债券: ¥{INITIAL_BOND_RESERVE:,}  |  月定投: ¥{MONTHLY_AMOUNT:,}  |  债券年化: {BOND_YIELD:.0%}")
    print("=" * 80)

    print("\n  📡 获取数据...", end=" ")
    global df, months  # strategy_pe_dynamic needs these via closure
    df = load_data()
    months = sorted(df["month"].unique())
    final_pe = float(df[df["month"] == months[-1]].iloc[-1]["est_pe"])
    print(f"✓ {df['日期'].iloc[0].strftime('%Y-%m')} → {df['日期'].iloc[-1].strftime('%Y-%m')} "
          f"({len(months)} 月)  PE={final_pe:.1f}")

    # Run all strategies
    strategies = [
        ("1_baseline",     strategy_baseline,    "纯DCA (Baseline)"),
        ("2_pe_dynamic",   strategy_pe_dynamic,  "PE 动态仓位 (5档)"),
        ("3_ma_trend",     strategy_ma_trend,    "均线趋势 (10月MA)"),
        ("4_dd_buy",       strategy_drawdown_buy,"回撤加码 (-20%/-30%)"),
        ("5_combined",     strategy_combined,    "PE+回撤 组合信号"),
    ]

    results = {}
    for key, fn, label in strategies:
        r = simulate(df, fn, label)
        results[key] = r

    # Print comparison table
    baseline = results["1_baseline"]
    print(f"\n  {'策略':<26} {'最终资产':>13} {'年化':>7} {'回撤':>7} {'夏普':>6} {'操作次数':>6}")
    print("  " + "-" * 67)
    for key, fn, label in strategies:
        r = results[key]
        marker = " ★" if r["cagr"] == max(v["cagr"] for v in results.values()) else "  "
        extra = r["cagr"] - baseline["cagr"]
        sign = "+" if extra > 0 else ""
        print(f"{marker} {label:<24} ¥{r['total']:>12,} {r['cagr']:>6.1%} {r['max_dd']:>6.1%} {r['sharpe']:>5.2f} {r['deployments']:>6}  ({sign}{extra:.1%})")

    # Best strategy detail
    best_key = max(results, key=lambda k: results[k]["cagr"])
    best = results[best_key]
    print(f"\n  ── 最优: {best['label']} ──")
    print(f"  年化: {best['cagr']:.1%}  |  回撤: {best['max_dd']:.1%}  |  夏普: {best['sharpe']}")
    print(f"  相比 Baseline: +¥{best['total'] - baseline['total']:,} (+{(best['total']/baseline['total']-1)*100:.1f}%)")
    print(f"  年化提升: +{best['cagr'] - baseline['cagr']:.1%}")

    # Discuss feasibility
    print(f"\n  ── 收益天花板分析 ──")
    nasdaq_cagr = (float(df[df["month"] == months[-1]].iloc[-1]["收盘"]) /
                   float(df[df["month"] == months[0]].iloc[-1]["收盘"])) ** (1/len(months)*12) - 1
    print(f"  纳指 100 同期年化: {nasdaq_cagr:.1%}  (buy & hold 无 DCA)")
    print(f"  纯 DCA 年化: {baseline['cagr']:.1%}  (DCA 拖累 {nasdaq_cagr - baseline['cagr']:.1%})")
    print(f"  最优择时年化: {best['cagr']:.1%}  (择时提升 {best['cagr'] - baseline['cagr']:.1%})")

    if best["cagr"] < 0.15:
        gap = 0.15 - best["cagr"]
        print(f"\n  ⚠️  离 15% 目标还差 {gap:.1%}")
        print(f"  要达成 15%, 需要:")
        print(f"    - 择时信号能在每次大跌前减仓 (几乎不可能持续做到)")
        print(f"    - 或者: 放大杠杆 (1.3x), 但回撤会相应放大")
        print(f"    - 或者: 选到持续跑赢纳指的主动基金 (概率 ~20%)")

    # Save JSON
    output = {
        "run_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "params": {"monthly_dca": MONTHLY_AMOUNT, "initial_bond": INITIAL_BOND_RESERVE, "bond_yield": BOND_YIELD},
        "baseline_cagr": baseline["cagr"],
        "results": {k: {"label": v["label"], "total": v["total"], "cagr": v["cagr"],
                         "max_dd": v["max_dd"], "sharpe": v["sharpe"]} for k, v in results.items()},
    }
    out_path = OUTPUT_DIR / "timing_signals_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)

    # Chart
    try:
        _plot(results, df)
    except Exception as e:
        print(f"  ⚠️  图表跳过: {e}")

    print(f"\n  📁 JSON → {out_path}")
    print("=" * 80 + "\n")


def _plot(results: Dict, df: pd.DataFrame):
    import matplotlib
    matplotlib.rcParams['font.family'] = ['Songti SC', 'Heiti TC', 'sans-serif']
    matplotlib.rcParams['axes.unicode_minus'] = False
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    colors = ["#888", "#2196F3", "#FF9800", "#4CAF50", "#E91E63"]
    months = sorted(df["month"].unique())

    baseline_val = None
    for i, (key, r) in enumerate(results.items()):
        totals = [m["total"] / 1e6 for m in r["monthly"]]
        dates = [pd.Period(m["month"]).to_timestamp() for m in r["monthly"]]
        ls = "-" if key == "1_baseline" else "--"
        lw = 2.5 if key == "1_baseline" else 1.5
        ax1.plot(dates, totals, color=colors[i], ls=ls, lw=lw, label=r["label"], alpha=0.85)
        if key == "1_baseline":
            baseline_val = totals[-1]

    # Highlight baseline
    if baseline_val:
        ax1.axhline(y=baseline_val, color="#888", ls=":", lw=0.8, alpha=0.5)

    ax1.set_ylabel("Total (¥M)", fontsize=12)
    ax1.set_title("择时信号策略对比 — 净值曲线", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=9, loc="upper left")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"¥{x:.1f}M"))
    ax1.grid(True, alpha=0.3)

    # PE
    pe_series = [float(df[df["month"] == m].iloc[-1]["est_pe"]) for m in months]
    pe_dates = [pd.Period(m).to_timestamp() for m in months]
    ax2.fill_between(pe_dates, pe_series, alpha=0.15, color="#2196F3")
    ax2.plot(pe_dates, pe_series, color="#2196F3", lw=1)
    ax2.axhline(y=26, color="#4CAF50", ls="--", lw=0.8, alpha=0.5, label="PE=26")
    ax2.axhline(y=38, color="#F44336", ls="--", lw=0.8, alpha=0.5, label="PE=38")
    ax2.set_ylabel("Est. PE", fontsize=12)
    ax2.set_xlabel("Date", fontsize=12)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    chart_path = OUTPUT_DIR / "timing_signals_chart.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📈 图表 → {chart_path}")


if __name__ == "__main__":
    main()
