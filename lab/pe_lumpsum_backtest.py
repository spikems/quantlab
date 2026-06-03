"""
PE 阶梯加仓策略回测 — 对比纯 DCA vs DCA + PE 低估大额加仓

核心问题：
  纯 DCA vs DCA + PE 低估时用债券储备加仓，10年后总收益差多少？

运行: python lab/pe_lumpsum_backtest.py
输出: 控制台表格 + data/results/pe_lumpsum_analysis.json + 净值曲线图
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

INITIAL_BOND_RESERVE = 500_000   # 初始债券储备
BOND_YIELD = RISK_FREE_RATE       # 债券年化收益率
OUTPUT_DIR = Path(__file__).parent.parent / "data/results"

# PE 锚点表 (年度均值)
HISTORICAL_PE = {
    2010: 18.5, 2011: 17.2, 2012: 16.8, 2013: 19.3, 2014: 20.5,
    2015: 22.0, 2016: 23.0, 2017: 25.0, 2018: 23.0, 2019: 24.5,
    2020: 36.5, 2021: 33.0, 2022: 25.0, 2023: 30.0, 2024: 38.5,
    2025: 35.2,
}

# 策略变体: (PE阈值, 债券→纳指比例, 冷却月数)
# 规则按 PE阈值 从低到高排列, 触发时只执行最低 PE 那条
STRATEGIES = {
    "1_baseline": {
        "label": "纯DCA (不动债基)",
        "buy_rules": [],
    },
    "2_conservative": {
        "label": "保守: PE<24 → 债转股30%",
        "buy_rules": [(24, 0.30, 12)],
    },
    "3_balanced": {
        "label": "均衡: PE<26转20% PE<22转40%",
        "buy_rules": [(26, 0.20, 6), (22, 0.40, 6)],
    },
    "4_aggressive": {
        "label": "激进: PE<28转20% PE<24转40%",
        "buy_rules": [(28, 0.20, 6), (24, 0.40, 6)],
    },
    "5_aggro_sell": {
        "label": "激进+高位减仓: PE<26加 PE>38减30%",
        "buy_rules": [(26, 0.25, 6), (22, 0.40, 6)],
        "sell_rules": [(38, 0.30)],  # PE > 38: 权益→债券 30%
    },
    "6_big_lump": {
        "label": "大额抄底: PE<22加50% PE<18全仓",
        "buy_rules": [(22, 0.50, 12), (18, 1.00, 24)],
    },
}


# ── 数据获取 ────────────────────────────────────────────────

def get_nasdaq_data() -> pd.DataFrame:
    """获取纳指 100 历史数据 + 估算 PE"""
    df = ak.index_us_stock_sina(symbol=".NDX")
    df.columns = ["日期", "开盘", "最高", "最低", "收盘", "成交量", "成交额"]
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期")

    df["year"] = df["日期"].dt.year
    yearly_avg = df.groupby("year")["收盘"].mean()

    pe_vals = []
    for _, row in df.iterrows():
        yr = row["year"]
        if yr in HISTORICAL_PE:
            yr_avg = yearly_avg.get(yr)
            if yr_avg and yr_avg > 0:
                pe_vals.append(HISTORICAL_PE[yr] * row["收盘"] / yr_avg)
            else:
                pe_vals.append(HISTORICAL_PE[yr])
        else:
            pe_vals.append(None)

    df["est_pe"] = pe_vals
    df = df.dropna(subset=["est_pe"])
    df["month"] = df["日期"].dt.to_period("M")
    return df


# ── 模拟引擎 ────────────────────────────────────────────────

def run_simulation(df: pd.DataFrame, buy_rules: List[Tuple],
                   sell_rules: Optional[List[Tuple]] = None) -> Dict:
    """
    按月模拟。
    buy_rules:  [(pe_threshold, bond_to_equity_pct, cooldown_months)]
    sell_rules: [(pe_threshold, equity_to_bond_pct)]
    """
    months = sorted(df["month"].unique())
    eq_units = 0.0        # 纳指"份额"
    bonds = float(INITIAL_BOND_RESERVE)
    last_deploy: Dict[float, int] = {}   # pe_threshold → month_index

    monthly_records = []
    deploy_log = []

    total_invested = INITIAL_BOND_RESERVE  # 累计投入 (含定投)

    for mi, month in enumerate(months):
        month_df = df[df["month"] == month]
        price = float(month_df.iloc[-1]["收盘"])
        pe = float(month_df.iloc[-1]["est_pe"])

        # 1) DCA
        eq_units += MONTHLY_AMOUNT / price
        total_invested += MONTHLY_AMOUNT

        # 2) 债券生息
        bonds *= (1 + BOND_YIELD / 12)

        # 3) 卖出规则 (高位减仓)
        if sell_rules:
            for hi_pe, sell_pct in sorted(sell_rules, reverse=True):
                if pe > hi_pe:
                    eq_val = eq_units * price
                    sell_amt = eq_val * sell_pct
                    eq_units -= sell_amt / price
                    bonds += sell_amt

        # 4) 买入规则 (PE 低估加仓) — 按 PE 从低到高检查, 触发最低那条
        for pe_th, deploy_pct, cooldown in sorted(buy_rules):
            if pe < pe_th and bonds > 1000:  # 债基至少剩 1000
                last = last_deploy.get(pe_th, -999)
                if mi - last >= cooldown:
                    amt = bonds * deploy_pct
                    eq_units += amt / price
                    bonds -= amt
                    last_deploy[pe_th] = mi
                    deploy_log.append({
                        "date": str(month),
                        "pe": round(pe, 1),
                        "threshold": pe_th,
                        "amount": round(amt),
                        "price": round(price, 1),
                    })

        # 5) 记录月末
        eq_val = eq_units * price
        monthly_records.append({
            "month": str(month),
            "price": round(price, 1),
            "pe": round(pe, 1),
            "equity": round(eq_val),
            "bonds": round(bonds),
            "total": round(eq_val + bonds),
        })

    final_price = float(df[df["month"] == months[-1]].iloc[-1]["收盘"])
    final_eq = eq_units * final_price
    final_total = final_eq + bonds
    years = len(months) / 12

    # CAGR
    cash_flows = [(0, -INITIAL_BOND_RESERVE)]
    for mi in range(len(months)):
        cash_flows.append((mi / 12, -MONTHLY_AMOUNT))
    for d in deploy_log:
        deploy_yr = (list(months).index(pd.Period(d["date"]))) / 12
        cash_flows.append((deploy_yr, -d["amount"]))
    cash_flows.append((years, final_total))

    cagr = (final_total / total_invested) ** (1 / years) - 1 if total_invested > 0 else 0

    # 最大回撤 — 重跑一次获取净值序列
    eq2, bd2 = 0.0, float(INITIAL_BOND_RESERVE)
    peak = INITIAL_BOND_RESERVE
    max_dd = 0.0
    ld2: Dict[float, int] = {}
    for mi, month in enumerate(months):
        md = df[df["month"] == month]
        p = float(md.iloc[-1]["收盘"])
        pe = float(md.iloc[-1]["est_pe"])
        eq2 += MONTHLY_AMOUNT / p
        bd2 *= (1 + BOND_YIELD / 12)
        if sell_rules:
            for hi_pe, sp in sorted(sell_rules, reverse=True):
                if pe > hi_pe:
                    sv = eq2 * p * sp
                    eq2 -= sv / p
                    bd2 += sv
        for pe_th, dp, cd in sorted(buy_rules):
            if pe < pe_th and bd2 > 1000:
                l = ld2.get(pe_th, -999)
                if mi - l >= cd:
                    amt = bd2 * dp
                    eq2 += amt / p
                    bd2 -= amt
                    ld2[pe_th] = mi
        val = eq2 * p + bd2
        if val > peak:
            peak = val
        dd = (val - peak) / peak
        if dd < max_dd:
            max_dd = dd

    return {
        "total": round(final_total),
        "equity": round(final_eq),
        "bonds": round(bonds),
        "total_invested": round(total_invested),
        "cagr": cagr,
        "max_drawdown": max_dd,
        "deployments": len(deploy_log),
        "deploy_log": deploy_log,
        "monthly": monthly_records,
    }


# ── 主入口 ──────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  PE 阶梯加仓策略回测 — 纯 DCA vs 低估加仓")
    print(f"  初始债券: ¥{INITIAL_BOND_RESERVE:,}  |  月定投: ¥{MONTHLY_AMOUNT:,}")
    print(f"  债券年化: {BOND_YIELD:.0%}  |  运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 80)

    print("\n  📡 获取纳指 100 历史数据...", end=" ")
    df = get_nasdaq_data()
    months = sorted(df["month"].unique())
    final_pe = float(df[df["month"] == months[-1]].iloc[-1]["est_pe"])
    print(f"✓ {df['日期'].iloc[0].strftime('%Y-%m-%d')} → {df['日期'].iloc[-1].strftime('%Y-%m-%d')} ({len(months)} 月)")
    print(f"  当前 PE: {final_pe:.1f}")

    # PE 分布概况
    all_pe = df["est_pe"].values
    print(f"\n  📊 PE 分布: 最低 {all_pe.min():.1f}  |  中位 {np.median(all_pe):.1f}  |  最高 {all_pe.max():.1f}")
    for th in [22, 24, 26, 28]:
        pct = (all_pe < th).sum() / len(all_pe) * 100
        print(f"     PE < {th}: {pct:.0f}% 时间")

    # 运行所有策略
    print(f"\n  🔬 对比 {len(STRATEGIES)} 种策略...\n")

    results = {}
    for key, cfg in STRATEGIES.items():
        label = cfg["label"]
        buy_rules = cfg.get("buy_rules", [])
        sell_rules = cfg.get("sell_rules")
        r = run_simulation(df, buy_rules, sell_rules)

        results[key] = {
            "label": label,
            "buy_rules": [f"PE<{t[0]}→{t[1]:.0%}" for t in buy_rules],
            "sell_rules": [f"PE>{t[0]}→{t[1]:.0%}" for t in sell_rules] if sell_rules else [],
            **{k: v for k, v in r.items() if k not in ("monthly", "deploy_log")},
        }

    # 打印对比表
    header = f"  {'策略':<28} {'最终资产':>14} {'年化':>8} {'最大回撤':>8} {'加仓次数':>6}"
    print(header)
    print("  " + "-" * 66)
    for key, r in results.items():
        name = r["label"]
        marker = " ⭐" if key == "6_big_lump" else ("  ★" if key == "3_balanced" else "  ")
        print(f"{marker} {name:<26} ¥{r['total']:>13,} {r['cagr']:>7.1%} {r['max_drawdown']:>7.1%} {r['deployments']:>6}")

    # 最优 vs 基准
    baseline = results["1_baseline"]
    best_key = max(
        [k for k in results if "sell" not in k.lower()],
        key=lambda k: results[k]["cagr"],
    )
    best = results[best_key]
    extra = best["total"] - baseline["total"]
    cagr_diff = best["cagr"] - baseline["cagr"]

    print(f"\n  ── 最优策略: {best['label']} ──")
    print(f"  相比纯 DCA: +¥{extra:,} (+{extra/baseline['total']*100:.1f}%), 年化 +{cagr_diff:.1%}")
    print(f"  加仓详情: {best['deployments']} 次触发")

    # 打印加仓记录 (最优策略)
    deploy_log = run_simulation(df, STRATEGIES[best_key].get("buy_rules", []),
                                STRATEGIES[best_key].get("sell_rules"))["deploy_log"]
    if deploy_log:
        print(f"\n  📋 {best['label']} — 加仓记录:")
        print(f"  {'日期':<12} {'PE':>6} {'触发':>8} {'加仓金额':>14} {'纳指':>10}")
        print("  " + "-" * 54)
        for d in deploy_log:
            print(f"  {d['date']:<12} {d['pe']:>5.1f}  PE<{d['threshold']:>3.0f} ¥{d['amount']:>13,} {d['price']:>10.1f}")

    # 保存 JSON
    output = {
        "run_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_range": f"{df['日期'].iloc[0].strftime('%Y-%m-%d')} → {df['日期'].iloc[-1].strftime('%Y-%m-%d')}",
        "current_pe": final_pe,
        "params": {
            "monthly_dca": MONTHLY_AMOUNT,
            "initial_bond_reserve": INITIAL_BOND_RESERVE,
            "bond_yield": BOND_YIELD,
        },
        "results": results,
    }
    out_path = OUTPUT_DIR / "pe_lumpsum_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  📁 结果已保存: {out_path}")

    # 尝试画图
    try:
        _plot(results, df)
    except Exception as e:
        print(f"  ⚠️ 图表跳过: {e}")

    print("\n" + "=" * 80)
    print("  ✅ 分析完成")
    print("=" * 80 + "\n")


def _plot(results: Dict, df: pd.DataFrame):
    import matplotlib
    matplotlib.rcParams['font.family'] = ['Songti SC', 'Heiti TC', 'Hiragino Sans GB', 'sans-serif']
    matplotlib.rcParams['axes.unicode_minus'] = False
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    months = sorted(df["month"].unique())

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    colors = ["#888", "#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0"]

    # 上: 净值曲线
    ax1 = axes[0]
    for i, (key, r) in enumerate(results.items()):
        color = colors[i % len(colors)]
        ls = "-" if "baseline" in key else ("--" if "sell" in key else "-")
        lw = 2.5 if "balanced" in key else (2.0 if "big_lump" in key else 1.2)
        # 重新跑一次获取 monthly 数据
        cfg = STRATEGIES[key]
        sim = run_simulation(df, cfg.get("buy_rules", []), cfg.get("sell_rules"))
        totals = [m["total"] for m in sim["monthly"]]
        dates = [pd.Period(m["month"]).to_timestamp() for m in sim["monthly"]]
        ax1.plot(dates, [v / 1e6 for v in totals], color=color, ls=ls, lw=lw,
                 label=r["label"], alpha=0.9)

    ax1.set_ylabel("Total Assets (¥M)", fontsize=12)
    ax1.set_title("PE阶梯加仓策略 — 净值曲线对比", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=9, loc="upper left")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"¥{x:.0f}M"))
    ax1.grid(True, alpha=0.3)

    # 下: PE 走势
    ax2 = axes[1]
    pe_series = [float(df[df["month"] == m].iloc[-1]["est_pe"]) for m in months]
    pe_dates = [pd.Period(m).to_timestamp() for m in months]
    ax2.fill_between(pe_dates, pe_series, alpha=0.15, color="#2196F3")
    ax2.plot(pe_dates, pe_series, color="#2196F3", lw=1)
    ax2.axhline(y=26, color="#4CAF50", ls="--", lw=1, alpha=0.6, label="PE=26 (均衡加仓线)")
    ax2.axhline(y=22, color="#FF9800", ls="--", lw=1, alpha=0.6, label="PE=22 (大幅加仓线)")
    ax2.axhline(y=35, color="#F44336", ls=":", lw=1, alpha=0.5, label="PE=35 (当前)")
    ax2.set_ylabel("Estimated PE", fontsize=12)
    ax2.set_xlabel("Date", fontsize=12)
    ax2.legend(fontsize=9, loc="upper left")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    chart_path = OUTPUT_DIR / "pe_lumpsum_chart.png"
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📈 图表已保存: {chart_path}")


if __name__ == "__main__":
    main()
