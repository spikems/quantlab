"""
纳指ETF 每日溢价率对比
找出溢价最低的纳指ETF，用于定投择优买入
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from datetime import datetime
import time
import json
import requests
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = Path(__file__).parent.parent / "data" / "results"
CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
NAV_DIR = CACHE_DIR / "etf_nav"

# ── 纳指100 ETF 列表 ─────────────────────────────────────
NASDAQ_ETFS = [
    ("513100", "国泰", "sh513100"),
    ("513300", "华夏", "sh513300"),
    ("513110", "华泰柏瑞", "sh513110"),
    ("513390", "博时", "sh513390"),
    ("513870", "富国", "sh513870"),
    ("159501", "嘉实", "sz159501"),
    ("159632", "华安", "sz159632"),
    ("159659", "招商", "sz159659"),
    ("159660", "汇添富", "sz159660"),
    ("159696", "易方达", "sz159696"),
    ("159941", "广发", "sz159941"),
    ("159513", "大成", "sz159513"),
]

# ── 1) 批量获取市场价 (新浪API) ──────────────────────────
print("=" * 90)
print("纳指ETF 每日溢价率对比")
print("=" * 90)
print(f"\n[1/3] 获取 {len(NASDAQ_ETFS)} 只ETF市场价格...")

session = requests.Session()
session.headers.update({
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
    'Referer': 'https://finance.sina.com.cn/',
})

price_data = {}
for code, name, sina_code in NASDAQ_ETFS:
    try:
        url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
        params = {"symbol": sina_code, "scale": "240", "ma": "no", "datalen": "2000"}
        r = session.get(url, params=params, timeout=15)
        data = json.loads(r.text)
        if len(data) > 60:
            rows = []
            for d in data:
                rows.append({'date': d['day'], 'close': float(d['close'])})
            df = pd.DataFrame(rows)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            price_data[code] = df
            print(f"  ✓ {code} {name}: {len(df)} 条 ({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})")
        else:
            print(f"  ⚠ {code} {name}: 仅{len(data)}条")
    except Exception as e:
        print(f"  ✗ {code} {name}: {str(e)[:60]}")
    time.sleep(0.3)

# ── 2) 批量获取净值 (akshare缓存) ────────────────────────
print(f"\n[2/3] 获取ETF净值...")
NAV_DIR.mkdir(parents=True, exist_ok=True)

nav_data = {}
for code, name, _ in NASDAQ_ETFS:
    nav_cache = NAV_DIR / f"{code}.csv"
    if nav_cache.exists():
        df = pd.read_csv(nav_cache, parse_dates=['date'])
        if len(df) > 60:
            nav_data[code] = df
            print(f"  ✓ {code} {name}: 缓存 {len(df)} 条")
            continue

    try:
        import akshare as ak
        raw = ak.fund_etf_fund_info_em(fund=code, start_date="20150101", end_date="20260518")
        if raw is not None and len(raw) > 60:
            df = raw[['净值日期', '单位净值']].copy()
            df.columns = ['date', 'nav']
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            df.to_csv(nav_cache, index=False)
            nav_data[code] = df
            print(f"  ✓ {code} {name}: akshare {len(df)} 条")
    except Exception as e:
        # Fallback: try loading from existing cache files
        alt_cache = CACHE_DIR / "etf_pool" / f"{code}.csv"
        if alt_cache.exists():
            print(f"  ⚠ {code} {name}: 净值获取失败，仅展示价格对比")
        else:
            print(f"  ✗ {code} {name}: {str(e)[:50]}")

# ── 3) 合并计算溢价率 ────────────────────────────────────
print(f"\n[3/3] 计算溢价率...")

all_premiums = {}
for code, name, _ in NASDAQ_ETFS:
    if code not in price_data or code not in nav_data:
        continue
    pdf = price_data[code]
    ndf = nav_data[code]
    merged = pd.merge(pdf, ndf, on='date', how='inner')
    if len(merged) < 30:
        continue
    merged['premium'] = (merged['close'] / merged['nav'] - 1) * 100
    merged['code'] = code
    merged['name'] = name
    all_premiums[code] = merged

print(f"  成功计算 {len(all_premiums)} 只ETF的溢价率")

# ── 4) 近期溢价对比 (重点) ───────────────────────────────
print(f"\n{'=' * 90}")
print("当前溢价排名 (最近5个交易日平均)")
print(f"{'=' * 90}")

current = {}
for code, df in all_premiums.items():
    recent = df[df['date'] >= df['date'].max() - pd.Timedelta(days=10)]
    if len(recent) >= 3:
        current[code] = {
            'name': recent['name'].iloc[0],
            'last': recent['premium'].iloc[-1],
            'avg5': recent.tail(5)['premium'].mean(),
            'min5': recent.tail(5)['premium'].min(),
            'max5': recent.tail(5)['premium'].max(),
            'date': recent['date'].iloc[-1],
        }

print(f"\n{'代码':<8} {'名称':<10s} {'最新溢价':>9s} {'5日均值':>9s} {'5日最低':>9s} {'5日最高':>9s} {'数据日期':<12s}")
print(f"{'─' * 75}")
for code, info in sorted(current.items(), key=lambda x: x[1]['avg5']):
    name = info['name']
    print(f"{code:<8} {name:<10s} {info['last']:>+8.2f}% {info['avg5']:>+8.2f}% {info['min5']:>+8.2f}% {info['max5']:>+8.2f}% {info['date'].strftime('%Y-%m-%d'):<12s}")

best_code = min(current, key=lambda x: current[x]['avg5'])
best = current[best_code]
worst_code = max(current, key=lambda x: current[x]['avg5'])
worst = current[worst_code]
print(f"\n  💡 溢价最低: {best_code} {best['name']} (均值 {best['avg5']:+.1f}%)")
print(f"  ⚠ 溢价最高: {worst_code} {worst['name']} (均值 {worst['avg5']:+.1f}%)")
print(f"  差价: {(worst['avg5'] - best['avg5']):.1f}% — 每月定投¥30,000可省 ¥{(worst['avg5'] - best['avg5'])/100 * 30000:.0f}")

# ── 5) 月度溢价均值对比 ──────────────────────────────────
print(f"\n{'=' * 90}")
print("近12个月月度溢价均值对比")
print(f"{'=' * 90}")

# Find common date range
all_months = None
for code, df in all_premiums.items():
    df_monthly = df.set_index('date').resample('ME')['premium'].mean().reset_index()
    df_monthly.columns = ['month', code]
    if all_months is None:
        all_months = df_monthly
    else:
        all_months = pd.merge(all_months, df_monthly, on='month', how='outer')

if all_months is not None and len(all_months) > 0:
    recent_months = all_months[all_months['month'] >= '2025-01-01']
    if len(recent_months) > 0:
        etf_cols = [c for c in recent_months.columns if c != 'month']

        # Header
        print(f"\n{'月份':<10s}", end="")
        for code in etf_cols:
            info = NASDAQ_ETFS[[e[0] for e in NASDAQ_ETFS].index(code)]
            print(f" {code:<8s}", end="")
        print(f" {'最低ETF':<12s}")
        print(f"{'─' * (20 + 12*len(etf_cols))}")

        for _, row in recent_months.iterrows():
            print(f"{row['month'].strftime('%Y-%m'):<10s}", end="")
            row_vals = {}
            for code in etf_cols:
                val = row[code]
                if pd.notna(val):
                    print(f" {val:>+7.2f}%", end="")
                    row_vals[code] = val
                else:
                    print(f" {'—':>8s}", end="")
            if row_vals:
                min_code = min(row_vals, key=row_vals.get)
                min_name = NASDAQ_ETFS[[e[0] for e in NASDAQ_ETFS].index(min_code)][1]
                print(f" {min_code} {min_name}", end="")
            print()

# ── 6) 统计：谁溢价最低的天数最多 ─────────────────────────
print(f"\n{'=' * 90}")
print("过去1年: 每天哪只ETF溢价最低？(统计天数排名)")
print(f"{'=' * 90}")

daily_min_count = {}
for code, df in all_premiums.items():
    daily_min_count[code] = 0

# Find common dates across all ETFs
date_sets = [set(df['date']) for df in all_premiums.values()]
common_dates = sorted(set.intersection(*date_sets)) if date_sets else []
recent_common = [d for d in common_dates if d >= pd.Timestamp('2025-05-01')]

for d in recent_common:
    day_premiums = {}
    for code, df in all_premiums.items():
        row = df[df['date'] == d]
        if len(row) > 0:
            day_premiums[code] = row['premium'].iloc[0]
    if day_premiums:
        min_code = min(day_premiums, key=day_premiums.get)
        daily_min_count[min_code] += 1

print(f"\n{'排名':<5} {'代码':<8} {'名称':<10s} {'最低天数':>8s} {'占比':>8s}")
print(f"{'─' * 45}")
total_days = len(recent_common)
for rank, (code, count) in enumerate(sorted(daily_min_count.items(), key=lambda x: x[1], reverse=True)):
    name = NASDAQ_ETFS[[e[0] for e in NASDAQ_ETFS].index(code)][1]
    pct = count / total_days * 100 if total_days > 0 else 0
    bar = '█' * int(pct / 2)
    print(f"{'🥇' if rank==0 else '🥈' if rank==1 else '🥉' if rank==2 else str(rank+1)+'.':<5} {code:<8} {name:<10s} {count:>6d}天 {pct:>6.1f}% {bar}")

# ── 7) 长期溢价统计 ──────────────────────────────────────
print(f"\n{'=' * 90}")
print("历史溢价统计 (各自有数据以来)")
print(f"{'=' * 90}")
print(f"{'代码':<8} {'名称':<10s} {'均值':>7s} {'中位数':>7s} {'最大':>7s} {'最小':>7s} {'>5%天数':>8s} {'<0%天数':>8s} {'区间':>15s}")
print(f"{'─' * 95}")

stats = []
for code, df in all_premiums.items():
    p = df['premium'].dropna()
    name = df['name'].iloc[0]
    stats.append({
        'code': code, 'name': name,
        'avg': p.mean(), 'med': p.median(),
        'max': p.max(), 'min': p.min(),
        'days_above_5': (p > 5).sum(),
        'days_below_0': (p < 0).sum(),
        'total_days': len(p),
        'start': df['date'].iloc[0],
        'end': df['date'].iloc[-1],
    })

for s in sorted(stats, key=lambda x: x['avg']):
    print(f"{s['code']:<8} {s['name']:<10s} {s['avg']:>+6.2f}% {s['med']:>+6.2f}% {s['max']:>+6.2f}% {s['min']:>+6.2f}% {s['days_above_5']:>7d} {s['days_below_0']:>7d} {s['start'].strftime('%Y-%m'):>8s}→{s['end'].strftime('%Y-%m'):<8s}")

# ── 8) 综合推荐 ──────────────────────────────────────────
print(f"\n{'=' * 90}")
print("定投择时建议")
print(f"{'=' * 90}")
print("""
  溢价率 = (ETF市价 / 实时净值 - 1) × 100%
  溢价越低 → 买入越划算（同样的钱买更多份额）

  策略建议:
  1. 每月定投日，查看当前溢价率排名
  2. 优先选择溢价最低的纳指100 ETF
  3. 溢价 >5% 暂缓，溢价 <3% 加仓
  4. 折价（负溢价）是难得的加仓良机
  5. 换ETF频率不宜太高（月换1次足够，注意手续费万3）
""")

# ── 保存 ────────────────────────────────────────────────
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 保存合并后的溢价数据
for code, df in all_premiums.items():
    out_path = OUT_DIR / f"premium_{code}.csv"
    df[['date', 'close', 'nav', 'premium']].to_csv(out_path, index=False, encoding='utf-8-sig')

# 保存每日对比表
if recent_common:
    compare_rows = []
    for d in recent_common[-90:]:  # last 90 days
        row = {'date': d.strftime('%Y-%m-%d')}
        for code, df in all_premiums.items():
            dr = df[df['date'] == d]
            if len(dr) > 0:
                row[code] = round(dr['premium'].iloc[0], 2)
        if len(row) > 1:
            row['最低'] = min((v for k, v in row.items() if k != 'date'), default=0)
            compare_rows.append(row)

    compare_df = pd.DataFrame(compare_rows)
    compare_path = OUT_DIR / "premium_compare_daily.csv"
    compare_df.to_csv(compare_path, index=False, encoding='utf-8-sig')
    print(f"\n✅ 每日溢价对比表: {compare_path}")
    print(f"   包含 {len(compare_df)} 个交易日，{len(all_premiums)} 只ETF")

print(f"✅ 各ETF详细溢价: {OUT_DIR}/premium_*.csv")
print(f"\n运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
