"""
多只纳指ETF DCA定投 + 跟踪误差对比
重点对比: 513100(国泰), 513300(华夏), 159501(嘉实), 513870(富国), 159509(纳指科技), 159696(易方达)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from datetime import datetime
import json
import time
import requests
import warnings
warnings.filterwarnings('ignore')

CACHE = Path(__file__).parent.parent / "data" / "cache"
NDX_CACHE = CACHE / "ndx_index.csv"
OUT = Path(__file__).parent.parent / "data" / "results"

# ── ETF 列表 ─────────────────────────────────────────────
ETFS_TO_COMPARE = [
    ("513100", "国泰纳斯达克100", "2013-04-25", 0.80, "NDX100"),
    ("513300", "华夏纳斯达克100", "2020-10-22", 0.80, "NDX100"),
    ("159501", "嘉实纳斯达克100", "2023-07-20", 0.60, "NDX100"),
    ("513870", "富国纳斯达克100", "2023-07-05", 0.60, "NDX100"),
    ("159509", "景顺纳指科技",     "2023-07-19", 0.80, "NDXTECH"),
    ("159696", "易方达纳斯达克100", "2023-06-19", 0.60, "NDX100"),
    ("159941", "广发纳斯达克100",  "2015-06-10", 1.00, "NDX100"),
]

# ── 1) Try to fetch ETF data ────────────────────────────
def fetch_etf(code, name):
    """Fetch ETF daily data, with fallback"""
    cache_file = CACHE / "etf_pool" / f"{code}.csv"

    # Check cache first
    if cache_file.exists():
        df = pd.read_csv(cache_file, parse_dates=['日期'])
        df = df.rename(columns={'日期': 'date', '收盘': 'close'}).sort_values('date')
        print(f"  {code} {name}: 缓存 {len(df)} 条 ({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})")
        return df

    # Try akshare
    try:
        import akshare as ak
        df = ak.fund_etf_hist_em(symbol=code, period='daily', start_date='20130101', end_date='20260518', adjust='qfq')
        df = df.rename(columns={'日期': 'date', '收盘': 'close'}).sort_values('date')
        if len(df) > 0:
            df.to_csv(cache_file, index=False)
            print(f"  {code} {name}: akshare {len(df)} 条 ({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})")
            return df
    except Exception as e:
        print(f"  {code} {name}: akshare失败 ({str(e)[:50]})")

    print(f"  {code} {name}: 无数据")
    return None

# ── 2) Fetch all ETFs ────────────────────────────────────
print("=" * 100)
print("纳指ETF DCA定投 + 跟踪误差 综合对比")
print("=" * 100)
print("\n[1/4] 获取ETF历史数据...")

etf_data = {}
for code, name, since, fee, bench in ETFS_TO_COMPARE:
    df = fetch_etf(code, name)
    if df is not None and len(df) > 60:
        etf_data[code] = {"df": df, "name": name, "since": since, "fee": fee, "bench": bench}

# ── 3) Load NDX index ────────────────────────────────────
print(f"\n[2/4] 加载Nasdaq 100指数...")
ndx = None
if NDX_CACHE.exists():
    ndx = pd.read_csv(NDX_CACHE, parse_dates=['date'])
    print(f"  NDX: {len(ndx)} 条 ({ndx['date'].iloc[0].date()} → {ndx['date'].iloc[-1].date()})")

# ── 4) Compute monthly returns and tracking error ───────
print(f"\n[3/4] 计算月度收益 & 跟踪误差...")

if ndx is not None:
    ndx['ym'] = ndx['date'].dt.to_period('M')
    ndx_monthly = ndx.groupby('ym').agg(ndx_close=('close', 'last')).reset_index()

all_results = []

for code, info in etf_data.items():
    df = info['df'].copy()
    df['ym'] = df['date'].dt.to_period('M')

    # Monthly close prices (last trading day of month)
    monthly = df.groupby('ym').agg(
        etf_close=('close', 'last'),
        date=('date', 'last'),
    ).reset_index()

    if ndx is not None:
        merged = pd.merge(monthly, ndx_monthly, on='ym', how='inner')
        if len(merged) >= 6:
            merged['etf_ret'] = merged['etf_close'].pct_change()
            merged['ndx_ret'] = merged['ndx_close'].pct_change()
            merged = merged.dropna(subset=['etf_ret', 'ndx_ret'])

            if len(merged) > 0:
                # Tracking error metrics
                te = merged['etf_ret'] - merged['ndx_ret']
                te_annual = te.std() * np.sqrt(12) * 100  # annualized tracking error
                te_mean_monthly = te.mean() * 100
                corr = merged['etf_ret'].corr(merged['ndx_ret'])

                # Total return comparison
                etf_total = (merged['etf_close'].iloc[-1] / merged['etf_close'].iloc[0] - 1) * 100
                ndx_total = (merged['ndx_close'].iloc[-1] / merged['ndx_close'].iloc[0] - 1) * 100
                n_years = len(merged) / 12
                etf_ann = ((1 + etf_total/100) ** (1/n_years) - 1) * 100 if n_years > 0 else 0
                ndx_ann = ((1 + ndx_total/100) ** (1/n_years) - 1) * 100 if n_years > 0 else 0

                # DCA simulation
                monthly_cash = 30000
                etf_shares = 0.0
                ndx_shares = 0.0
                invested = 0.0

                for _, row in merged.iterrows():
                    if row['etf_close'] > 0:
                        etf_shares += monthly_cash / row['etf_close']
                    # Normalized NDX for DCA comparison (same start price as ETF)
                    ndx_norm_px = row['ndx_close'] / merged['ndx_close'].iloc[0] * merged['etf_close'].iloc[0]
                    ndx_shares += monthly_cash / ndx_norm_px
                    invested += monthly_cash

                final_etf = etf_shares * merged['etf_close'].iloc[-1]
                final_ndx = ndx_shares * merged['etf_close'].iloc[-1]  # sell at ETF price
                dca_etf = (final_etf / invested - 1) * 100
                dca_ndx = (final_ndx / invested - 1) * 100
                dca_etf_ann = ((1 + dca_etf/100) ** (1/n_years) - 1) * 100
                dca_ndx_ann = ((1 + dca_ndx/100) ** (1/n_years) - 1) * 100

                all_results.append({
                    "code": code,
                    "name": info['name'],
                    "fee": info['fee'],
                    "bench": info['bench'],
                    "since": info['since'],
                    "n_months": len(merged),
                    "n_years": n_years,
                    "start": merged['date'].iloc[0].strftime('%Y-%m-%d'),
                    "end": merged['date'].iloc[-1].strftime('%Y-%m-%d'),
                    "etf_ann": etf_ann,
                    "ndx_ann": ndx_ann,
                    "te_annual": te_annual,
                    "te_monthly": te_mean_monthly,
                    "correlation": corr,
                    "dca_etf_ann": dca_etf_ann,
                    "dca_ndx_ann": dca_ndx_ann,
                    "dca_diff": dca_etf_ann - dca_ndx_ann,
                    "total_fee_drag": info['fee'] * n_years,
                })

# ── 5) Print Results ─────────────────────────────────────
print(f"\n[4/4] 结果汇总\n")

if all_results:
    print(f"{'─' * 100}")
    print("A. 跟踪误差排名 (年化跟踪误差，越小越好)")
    print(f"{'─' * 100}")
    print(f"{'排名':<5} {'代码':<8} {'名称':<20s} {'区间':>6s} {'年化TE':>9s} {'月均TE':>9s} {'相关性':>7s}")
    print(f"{'─' * 80}")

    for rank, r in enumerate(sorted(all_results, key=lambda x: x['te_annual'])):
        medal = "🥇" if rank == 0 else "🥈" if rank == 1 else "🥉" if rank == 2 else f"{rank+1:2d}."
        print(f"{medal} {r['code']:<8} {r['name']:<20s} {r['n_years']:>4.1f}年 {r['te_annual']:>8.2f}% {r['te_monthly']:>+8.3f}% {r['correlation']:>6.4f}")

    print(f"\n{'─' * 100}")
    print("B. DCA定投收益对比 (每月 ¥30,000)")
    print(f"{'─' * 100}")
    print(f"{'排名':<5} {'代码':<8} {'名称':<20s} {'区间':>6s} {'ETF年化':>9s} {'NDX年化':>9s} {'差异':>9s} {'费率':>6s}")
    print(f"{'─' * 90}")

    for rank, r in enumerate(sorted(all_results, key=lambda x: x['dca_etf_ann'], reverse=True)):
        medal = "🥇" if rank == 0 else "🥈" if rank == 1 else "🥉" if rank == 2 else f"{rank+1:2d}."
        print(f"{medal} {r['code']:<8} {r['name']:<20s} {r['n_years']:>4.1f}年 {r['dca_etf_ann']:>+8.2f}% {r['dca_ndx_ann']:>+8.2f}% {r['dca_diff']:>+8.2f}% {r['fee']:>5.2f}%")

    # ── Same-period comparison (2023-2026) ───────────────
    recent_results = [r for r in all_results if r['start'] >= '2023-01-01']
    older_results = [r for r in all_results if r['start'] < '2023-01-01']

    if len(recent_results) >= 2:
        print(f"\n{'─' * 100}")
        print("C. 同期对比 (2023-2026，所有新ETF的共同区间)")
        print(f"{'─' * 100}")
        print(f"{'排名':<5} {'代码':<8} {'名称':<20s} {'年化TE':>8s} {'DCA年化':>9s} {'vsNDX':>8s} {'费率':>5s}")
        print(f"{'─' * 70}")

        for rank, r in enumerate(sorted(recent_results, key=lambda x: x['te_annual'])):
            medal = "🥇" if rank == 0 else "🥈" if rank == 1 else "🥉" if rank == 2 else f"{rank+1:2d}."
            print(f"{medal} {r['code']:<8} {r['name']:<20s} {r['te_annual']:>7.2f}% {r['dca_etf_ann']:>+8.2f}% {r['dca_diff']:>+7.2f}% {r['fee']:>4.2f}%")

    # ── Long-term comparison (513100 vs 513300 vs 159941) ─
    if len(older_results) >= 2:
        print(f"\n{'─' * 100}")
        print("D. 长期对比 (5年+ 老牌ETF)")
        print(f"{'─' * 100}")
        for r in sorted(older_results, key=lambda x: x['te_annual']):
            print(f"  {r['code']} {r['name']:<20s} ({r['start']}→{r['end']}, {r['n_years']:.1f}年)")
            print(f"    跟踪误差: 年化 {r['te_annual']:.2f}% | 月均 {r['te_monthly']:+.3f}% | 相关性 {r['correlation']:.4f}")
            print(f"    DCA年化:  {r['dca_etf_ann']:+.2f}% (vs NDX完美跟踪 {r['dca_ndx_ann']:+.2f}%, 差异 {r['dca_diff']:+.2f}%)")
            print(f"    费率拖累: ~{r['total_fee_drag']:.1f}% (累计 {r['n_years']:.1f}年 × {r['fee']:.2f}%/年)")

    # ── 159509 special note ──────────────────────────────
    tech = [r for r in all_results if r['code'] == '159509']
    if tech:
        t = tech[0]
        print(f"\n{'─' * 100}")
        print("E. 159509 纳指科技ETF — 特别说明")
        print(f"{'─' * 100}")
        print(f"  ⚠ 159509 跟踪的是'纳斯达克科技市值加权指数'(Nasdaq Technology Index)")
        print(f"     而非'纳斯达克100指数'，两者成分股和权重不同")
        print(f"     纳指科技 = 纳指100中筛选的科技股子集 (更集中、波动更大)")
        print(f"     区间: {t['start']} → {t['end']} ({t['n_years']:.1f}年)")
        print(f"     年化收益: {t['etf_ann']:+.2f}% (vs NDX100 {t['ndx_ann']:+.2f}%)")
        print(f"     DCA年化:  {t['dca_etf_ann']:+.2f}%")
        print(f"     ⚠ 与NDX100对比的'跟踪误差'无意义(不同指数)，此处仅展示收益对比")

    # ── Final ranking ────────────────────────────────────
    print(f"\n{'=' * 100}")
    print("最终排名 (综合: 跟踪误差 + DCA收益 + 费率)")
    print(f"{'=' * 100}")

    # Score: lower TE is better, higher DCA return is better, lower fee is better
    max_dca = max(r['dca_etf_ann'] for r in all_results)
    min_te = min(r['te_annual'] for r in all_results)
    min_fee = min(r['fee'] for r in all_results)

    scored = []
    for r in all_results:
        # Normalize: 0-5 scale for each
        te_norm = max(0, 5 - (r['te_annual'] - min_te) / max(1, max(r2['te_annual'] for r2 in all_results) - min_te) * 5)
        dca_norm = (r['dca_etf_ann'] / max_dca) * 5 if max_dca > 0 else 0
        fee_norm = max(0, 5 - (r['fee'] - min_fee) / 0.5 * 5)

        # Weights: TE 35%, DCA 30%, Fee 25%, Track record 10%
        years_norm = min(r['n_years'] / 10, 1) * 5
        composite = te_norm * 0.35 + dca_norm * 0.30 + fee_norm * 0.25 + years_norm * 0.10

        scored.append({**r, "score": round(composite, 1)})

    for rank, r in enumerate(sorted(scored, key=lambda x: x['score'], reverse=True)):
        medal = "🥇" if rank == 0 else "🥈" if rank == 1 else "🥉" if rank == 2 else f"{rank+1:2d}."
        print(f"{medal} {r['code']} {r['name']:<20s} 综合{r['score']:.1f}/5 "
              f"| TE年化{r['te_annual']:.1f}% | DCA{r['dca_etf_ann']:+.1f}% | 费率{r['fee']:.2f}% | 样本{r['n_years']:.1f}年")

print(f"\n报告时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

# Save JSON
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "nasdaq_etf_compare.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str, ensure_ascii=False)
print(f"详细数据: {OUT / 'nasdaq_etf_compare.json'}")
