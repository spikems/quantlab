"""
全球主流指数 DCA 定投对比
对比: 纳指/标普/日经/恒指/KOSPI/台湾加权/DAX/SENSEX/澳洲等
计算: 指定年限每月定投 ¥30,000 的年化收益、波动率、最大回撤

用法:
  python tools/global_index_dca_compare.py        # 默认 5年 + 10年双版
  python tools/global_index_dca_compare.py --years 5   # 仅5年
  python tools/global_index_dca_compare.py --years 10  # 仅10年
  python tools/global_index_dca_compare.py --years 5 10  # 5年+10年
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

RESULTS_DIR = Path(__file__).parent.parent / "data" / "results"
CACHE_DIR = Path(__file__).parent.parent / "data" / "cache" / "global_indices"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── 指数列表 ──
# 格式: (fetch_func, symbol, name, region, group)
# fetch_func: "sina_global" | "sina_us" | "a_index" | "hk_index" | "cached_ndx"

INDICES = [
    # 美股 (用 sina US API + 缓存)
    ("cached_ndx", ".NDX",   "纳斯达克100",  "美国", "美股"),
    ("sina_us",    ".INX",   "标普500",      "美国", "美股"),
    ("sina_us",    ".DJI",   "道琼斯",       "美国", "美股"),
    # 亚太
    ("sina_global", "日经225指数",          "日经225",      "日本",   "亚太"),
    ("sina_global", "首尔综合指数",         "韩国KOSPI",    "韩国",   "亚太"),
    ("sina_global", "中国台湾加权指数",      "台湾加权",      "台湾",   "亚太"),
    ("sina_global", "印度孟买SENSEX指数",   "印度SENSEX",   "印度",   "亚太"),
    ("sina_global", "澳大利亚标准普尔200指数", "澳洲标普200", "澳洲",   "亚太"),
    ("sina_global", "富时新加坡海峡时报",    "新加坡海峡",   "新加坡", "亚太"),
    ("sina_global", "印度尼西亚雅加达综合指数", "印尼雅加达", "印尼",   "亚太"),
    # 中国
    ("a_index",    "000001",  "上证指数",    "中国",   "A股"),
    ("a_index",    "399300",  "沪深300",     "中国",   "A股"),
    ("a_index",    "399006",  "创业板指",    "中国",   "A股"),
    # 港股
    ("hk_index",   "HSI",     "恒生指数",    "香港",   "港股"),
    ("hk_index",   "HSTECH",  "恒生科技",    "香港",   "港股"),
    # 欧洲
    ("sina_global", "德国DAX 30种股价指数",  "德国DAX",    "德国",   "欧洲"),
    ("sina_global", "英国富时100指数",       "英国富时100", "英国",   "欧洲"),
    ("sina_global", "法CAC40指数",          "法国CAC40",   "法国",   "欧洲"),
    ("sina_global", "欧洲Stoxx50指数",       "欧洲Stoxx50", "欧洲",   "欧洲"),
    # 美洲
    ("sina_global", "巴西BOVESPA股票指数",   "巴西BOVESPA", "巴西",   "美洲"),
    ("sina_global", "加拿大S&P/TSX综合指数", "加拿大TSX",    "加拿大", "美洲"),
    ("sina_global", "墨西哥BOLSA指数",       "墨西哥BOLSA",  "墨西哥", "美洲"),
]


def fetch_cached_ndx(symbol, name):
    """Use cached NDX data"""
    cache_file = Path(__file__).parent.parent / "data" / "cache" / "ndx_index.csv"
    if cache_file.exists():
        df = pd.read_csv(cache_file, parse_dates=['date'])
        if len(df) > 60:
            print(f"  {name}: 缓存 {len(df)} 条 ({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})")
            return df
    return None


def fetch_sina_us(symbol, name):
    """Fetch US index via sina"""
    safe = symbol.replace('.', '_')
    cache_file = CACHE_DIR / f"us_{safe}.csv"
    if cache_file.exists():
        try:
            df = pd.read_csv(cache_file, parse_dates=['date'])
            if len(df) > 60:
                print(f"  {name}: 缓存 {len(df)} 条")
                return df
        except Exception:
            pass

    try:
        import akshare as ak
        df = ak.index_us_stock_sina(symbol=symbol)
        if df is not None and len(df) > 60:
            # Decode the obfuscated data
            df = df.rename(columns={'日期': 'date', '收盘': 'close'})
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            df.to_csv(cache_file, index=False)
            print(f"  {name}: {len(df)} 条 ({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})")
            return df
    except Exception as e:
        print(f"  {name}: 失败 ({str(e)[:60]})")
    return None


def fetch_sina_global(symbol, name):
    """Fetch global index via sina"""
    safe = symbol.replace('/', '_').replace(' ', '_')
    cache_file = CACHE_DIR / f"sg_{safe}.csv"
    if cache_file.exists():
        try:
            df = pd.read_csv(cache_file, parse_dates=['date'])
            if len(df) > 60:
                print(f"  {name}: 缓存 {len(df)} 条")
                return df
        except Exception:
            pass

    try:
        import akshare as ak
        df = ak.index_global_hist_sina(symbol=symbol)
        if df is not None and len(df) > 60:
            df = df.rename(columns={'d': 'date', 'c': 'close'})
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            df.to_csv(cache_file, index=False)
            print(f"  {name}: {len(df)} 条 ({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})")
            return df
    except Exception as e:
        print(f"  {name}: 失败 ({str(e)[:60]})")
    return None


def fetch_a_index(code, name):
    """Fetch A-share index"""
    cache_file = CACHE_DIR / f"a_{code}.csv"
    if cache_file.exists():
        try:
            df = pd.read_csv(cache_file, parse_dates=['date'])
            if len(df) > 60:
                print(f"  {name}: 缓存 {len(df)} 条")
                return df
        except Exception:
            pass

    try:
        import akshare as ak
        symbol = f"sh{code}" if code.startswith("000") or code.startswith("880") else f"sz{code}"
        df = ak.stock_zh_index_daily(symbol=symbol)
        if df is not None and len(df) > 60:
            df = df.rename(columns={'日期': 'date', '收盘': 'close'})
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            df.to_csv(cache_file, index=False)
            print(f"  {name}: {len(df)} 条 ({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})")
            return df
    except Exception as e:
        print(f"  {name}: 失败 ({str(e)[:60]})")
    return None


def fetch_hk_index(code, name):
    """Fetch HK index via sina"""
    cache_file = CACHE_DIR / f"hk_{code}.csv"
    if cache_file.exists():
        try:
            df = pd.read_csv(cache_file, parse_dates=['date'])
            if len(df) > 60:
                print(f"  {name}: 缓存 {len(df)} 条")
                return df
        except Exception:
            pass

    try:
        import akshare as ak
        df = ak.stock_hk_index_daily_sina(symbol=code)
        if df is not None and len(df) > 60:
            df = df.rename(columns={'日期': 'date', '收盘': 'close'})
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            df.to_csv(cache_file, index=False)
            print(f"  {name}: {len(df)} 条 ({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})")
            return df
    except Exception as e:
        print(f"  {name}: 失败 ({str(e)[:60]})")
    return None


FETCHERS = {
    "cached_ndx": fetch_cached_ndx,
    "sina_us": fetch_sina_us,
    "sina_global": fetch_sina_global,
    "a_index": fetch_a_index,
    "hk_index": fetch_hk_index,
}


def dca_sim(df, monthly_cash=30000, years=5):
    """Monthly DCA simulation for last N years"""
    if len(df) < 12:
        return None

    df = df.copy()
    cutoff = df['date'].max() - pd.DateOffset(years=years)
    df5 = df[df['date'] >= cutoff].copy()
    if len(df5) < 12:
        df5 = df.copy()

    df5['ym'] = df5['date'].dt.to_period('M')
    monthly = df5.groupby('ym').agg(
        close=('close', 'last'),
        date=('date', 'last')
    ).reset_index()

    if len(monthly) < 12:
        return None

    shares = 0.0
    invested = 0.0
    for _, row in monthly.iterrows():
        if row['close'] > 0:
            shares += monthly_cash / row['close']
        invested += monthly_cash

    final_value = shares * monthly['close'].iloc[-1]
    total_ret = final_value / invested - 1
    n_years = len(monthly) / 12
    ann_ret = (1 + total_ret) ** (1/n_years) - 1 if n_years > 0 and total_ret > -1 else 0

    monthly['ret'] = monthly['close'].pct_change()
    rets = monthly['ret'].dropna()
    ann_vol = rets.std() * np.sqrt(12) if len(rets) > 1 else 0

    cum = (1 + rets).cumprod()
    peak = cum.cummax()
    dd = (cum / peak - 1).min()

    sharpe = (ann_ret - 0.03) / ann_vol if ann_vol > 0 else 0

    return {
        "n_months": len(monthly),
        "n_years": n_years,
        "start": monthly['date'].iloc[0].strftime('%Y-%m'),
        "end": monthly['date'].iloc[-1].strftime('%Y-%m'),
        "total_ret": total_ret,
        "annual_ret": ann_ret,
        "annual_vol": ann_vol,
        "max_dd": dd,
        "sharpe": sharpe,
        "final_value": final_value,
        "invested": invested,
    }


def print_report(all_results, years_label):
    """打印一个版本的排名报告"""
    if not all_results:
        print(f"  [{years_label}] 无可用数据")
        return None

    print(f"\n{'=' * 110}")
    print(f"全球主流指数 DCA 定投对比 (每月 ¥30,000, 过去{years_label})")
    print(f"{'=' * 110}\n")

    print(f"{'─' * 110}")
    print(f"A. 按年化收益排名 (过去{years_label}定投)")
    print(f"{'─' * 110}")
    print(f"{'排名':<5} {'指数':<16s} {'地区':>6s} {'区间':>5s} {'年化收益':>9s} {'波动率':>8s} {'最大回撤':>9s} {'夏普':>7s} {'终值':>11s}")
    print(f"{'─' * 110}")

    for rank, r in enumerate(sorted(all_results, key=lambda x: x['annual_ret'], reverse=True)):
        medal = "🥇" if rank == 0 else "🥈" if rank == 1 else "🥉" if rank == 2 else f"{rank+1:2d}."
        print(f"{medal} {r['name']:<16s} {r['region']:>6s} {r['n_years']:>4.1f}年 "
              f"{r['annual_ret']*100:>+8.1f}% {r['annual_vol']*100:>7.1f}% {r['max_dd']*100:>8.1f}% "
              f"{r['sharpe']:>6.2f} ¥{r['final_value']/10000:>8.0f}万")

    print(f"\n{'─' * 110}")
    print(f"B. 按夏普比率排名 (风险调整后收益, 过去{years_label})")
    print(f"{'─' * 110}")
    print(f"{'排名':<5} {'指数':<16s} {'年化收益':>9s} {'波动率':>8s} {'最大回撤':>9s} {'夏普':>7s}")
    print(f"{'─' * 70}")

    for rank, r in enumerate(sorted(all_results, key=lambda x: x['sharpe'], reverse=True)):
        medal = "🥇" if rank == 0 else "🥈" if rank == 1 else "🥉" if rank == 2 else f"{rank+1:2d}."
        print(f"{medal} {r['name']:<16s} {r['annual_ret']*100:>+8.1f}% {r['annual_vol']*100:>7.1f}% "
              f"{r['max_dd']*100:>8.1f}% {r['sharpe']:>6.2f}")

    # ─ 综合排名 ───────────────────────────────────────────────────
    print(f"\n{'=' * 110}")
    print(f"C. 综合排名 (年化收益×40% + 夏普×30% + 回撤×30%, 过去{years_label})")
    print(f"{'=' * 110}")

    max_ret = max(r['annual_ret'] for r in all_results)
    min_ret = min(r['annual_ret'] for r in all_results)
    max_sharpe = max(r['sharpe'] for r in all_results)
    min_sharpe = min(r['sharpe'] for r in all_results)
    max_dd = max(abs(r['max_dd']) for r in all_results)

    scored = []
    for r in all_results:
        ret_norm = ((r['annual_ret'] - min_ret) / max(max_ret - min_ret, 0.01)) * 5
        sharpe_norm = ((r['sharpe'] - min_sharpe) / max(max_sharpe - min_sharpe, 0.01)) * 5
        dd_norm = (1 - abs(r['max_dd']) / max_dd) * 5
        composite = ret_norm * 0.40 + sharpe_norm * 0.30 + dd_norm * 0.30
        scored.append({**r, "score": round(composite, 1)})

    for rank, r in enumerate(sorted(scored, key=lambda x: x['score'], reverse=True)):
        medal = "🥇" if rank == 0 else "🥈" if rank == 1 else "🥉" if rank == 2 else f"{rank+1:2d}."
        print(f"{medal} {r['name']:<16s} {r['region']:>6s} 综合{r['score']:.1f}/5 "
              f"| 年化{r['annual_ret']*100:+.1f}% | 回撤{r['max_dd']*100:.1f}% | 夏普{r['sharpe']:.2f} | {r['n_years']:.1f}年")

    # ── Top-10 推荐 ──────────────────────────────────────────────────
    top10 = sorted(scored, key=lambda x: x['score'], reverse=True)[:10]
    print(f"\n{'=' * 110}")
    print(f"★ Top-10 值得定投的全球指数 (过去{years_label})")
    print(f"{'=' * 110}")

    for rank, r in enumerate(top10):
        print(f"\n  {rank+1}. {r['name']} ({r['region']})")
        print(f"     定投年化: {r['annual_ret']*100:+.1f}%  |  最大回撤: {r['max_dd']*100:.1f}%  |  夏普: {r['sharpe']:.2f}")
        print(f"     区间: {r['start']} ~ {r['end']} ({r['n_years']:.1f}年)")
        print(f"     月投 ¥30,000 → 终值 ¥{r['final_value']/10000:.0f}万 (投入 ¥{r['invested']/10000:.0f}万)")

    return scored



# ── 主程序 ───────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='全球指数 DCA 定投对比')
parser.add_argument('--years', nargs='+', type=int, default=None,
                    help='指定年限，如 --years 5 10')
args = parser.parse_args()

if args.years:
    year_sets = args.years
else:
    year_sets = [5, 10]  # 默认跑5年和10年

print("获取指数数据...")

# 先拉取所有数据（只拉一次）
all_data = []
for fetcher_key, symbol, name, region, group in INDICES:
    fetcher = FETCHERS.get(fetcher_key)
    if fetcher:
        df = fetcher(symbol, name)
        if df is not None:
            all_data.append((fetcher_key, symbol, name, region, group, df))

print(f"\n共 {len(all_data)} 个指数可用\n")

if not all_data:
    print("无可用数据")
    sys.exit(1)

all_scored = {}
for y in year_sets:
    y_label = f"{y}年"
    results = []
    for fetcher_key, symbol, name, region, group, df in all_data:
        r = dca_sim(df, years=y)
        if r:
            results.append({"symbol": symbol, "name": name, "region": region, "group": group, **r})

    scored = print_report(results, y_label)
    if scored:
        all_scored[y_label] = scored

print(f"\n{'=' * 110}")
print(f"报告时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

# Save
import json
output = {"timestamp": datetime.now().isoformat()}
for y_label, scored in all_scored.items():
    scored.sort(key=lambda x: x.get("score", 0), reverse=True)
    output[y_label] = scored

out_file = RESULTS_DIR / "global_index_dca_compare" / "report.json"
out_file.parent.mkdir(parents=True, exist_ok=True)
with open(out_file, "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2, default=str)
print(f"详细数据: {out_file}")
