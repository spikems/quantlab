"""纳指 ETF 专区 — 溢价率 + PE定投分析 + 历史定投收益。

自动刷新ETF净值 → 计算实时溢价 → 结合PE估算定投收益。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import time
import requests
import numpy as np
import pandas as pd
from typing import Optional
from datetime import datetime

from tools.nasdaq_current_pe import (
    load_nasdaq_data, estimate_pe, get_pe_for_month,
    HISTORICAL_PE, PE_FAIR, PE_LOW, PE_VERY_LOW, PE_VERY_HIGH, MONTHLY_BASE,
)

CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "cache" / "etf_nav"
PREMIUM_DIR = Path(__file__).parent.parent.parent / "data" / "results"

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


def _fetch_price(code: str, sina_code: str) -> Optional[pd.DataFrame]:
    """从新浪获取日K数据。"""
    try:
        session = requests.Session()
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
            'Referer': 'https://finance.sina.com.cn/',
        })
        url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
        params = {"symbol": sina_code, "scale": "240", "ma": "no", "datalen": "2000"}
        r = session.get(url, params=params, timeout=15)
        data = json.loads(r.text)
        if len(data) > 60:
            rows = [{'date': d['day'], 'close': float(d['close'])} for d in data]
            df = pd.DataFrame(rows)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            return df
    except Exception:
        pass
    return None


def _refresh_nav(code: str) -> Optional[pd.DataFrame]:
    """从 akshare 拉取最新ETF净值，更新缓存。"""
    try:
        import akshare as ak
        end = datetime.now()
        start = end - pd.DateOffset(months=2)
        raw = ak.fund_etf_fund_info_em(
            fund=code,
            start_date=start.strftime('%Y%m%d'),
            end_date=end.strftime('%Y%m%d'),
        )
        if raw is not None and len(raw) > 0:
            df = raw[['净值日期', '单位净值']].copy()
            df.columns = ['date', 'nav']
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            # 追加写入缓存（如果缓存存在则 append）
            nav_cache = CACHE_DIR / f"{code}.csv"
            if nav_cache.exists():
                old = pd.read_csv(nav_cache, parse_dates=['date'])
                merged = pd.concat([old, df]).drop_duplicates(subset='date', keep='last')
                merged = merged.sort_values('date').reset_index(drop=True)
                merged.to_csv(nav_cache, index=False)
            else:
                df.to_csv(nav_cache, index=False)
            return df
    except Exception:
        pass
    return None


def _load_nav(code: str) -> Optional[pd.DataFrame]:
    """从缓存加载ETF净值。"""
    nav_cache = CACHE_DIR / f"{code}.csv"
    if nav_cache.exists():
        try:
            df = pd.read_csv(nav_cache, parse_dates=['date'])
            df = df.dropna(subset=['nav', 'date'])  # remove NaT rows from bad appends
            if len(df) > 60:
                return df
        except Exception:
            pass
    return None


def _xirr_binary(cashflows, dates):
    """Binary search XIRR. Returns percentage (e.g. 12.5 means 12.5%)."""
    if len(cashflows) < 2:
        return float('nan')
    days = (dates - dates[0]).astype("timedelta64[D]").astype(np.float64)
    years = days / 365.0
    lo, hi = -0.99, 10.0
    npv_lo = np.sum(cashflows / (1 + lo) ** years)
    npv_hi = np.sum(cashflows / (1 + hi) ** years)
    if npv_lo * npv_hi > 0:
        return float('nan')
    for _ in range(200):
        mid = (lo + hi) / 2
        npv_mid = np.sum(cashflows / (1 + mid) ** years)
        if abs(npv_mid) < 0.01:
            return float(mid * 100)
        if npv_mid > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-8:
            return float(mid * 100)
    return float(mid * 100)


def _simulate_dca_on_prices(prices, dates, monthly_amount=1000):
    """在给定价格序列上模拟月定投，返回 XIRR 和总收益率。"""
    prices = np.array(prices, dtype=float)
    if len(prices) < 12 or np.any(prices <= 0):
        return None

    amounts = np.full(len(prices), monthly_amount, dtype=float)
    shares = amounts / prices
    cumulative_shares = np.cumsum(shares)
    final_value = cumulative_shares[-1] * prices[-1]

    cashflows = np.concatenate([-monthly_amount * np.ones(len(dates) - 1), [final_value]])

    xirr = _xirr_binary(cashflows, np.array(dates))
    total_invested = len(dates) * monthly_amount
    total_return = (final_value / total_invested - 1) * 100

    return {
        "xirr": round(float(xirr), 1) if not np.isnan(xirr) else 0,
        "total_return": round(float(total_return), 1),
    }


def _compute_pe_dca_analysis(nasdaq_df) -> list:
    """基于历史PE水平，计算不同PE档位下持有1/3/5年的定投收益。

    方法：
    - 对每个历史月份，取该月PE值
    - 向前看1年/3年/5年，定投每月 ¥1000，计算XIRR和总收益
    - 按PE档位分组取中位数
    """
    nasdaq_df = nasdaq_df.copy()
    nasdaq_df['日期'] = pd.to_datetime(nasdaq_df['日期'])
    nasdaq_df['收盘'] = pd.to_numeric(nasdaq_df['收盘'], errors='coerce')
    nasdaq_df = nasdaq_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)

    # 按月取首个交易日价格
    nasdaq_df['month'] = nasdaq_df['日期'].dt.to_period('M')
    monthly = nasdaq_df.groupby('month').first().reset_index()
    monthly['month_ts'] = monthly['month'].dt.to_timestamp()

    pe_records = []
    for i, row in monthly.iterrows():
        year = row['month_ts'].year
        month_num = row['month_ts'].month
        pe = get_pe_for_month(nasdaq_df, year, month_num)
        price = row['收盘']
        idx = i  # row index in monthly

        result = {'pe': round(pe, 1), 'price': round(price, 2),
                  'month': row['month_ts'].strftime('%Y-%m')}

        # Forward 1 year (12 months)
        if idx + 12 < len(monthly):
            fwd_prices = monthly.iloc[idx:idx + 12]['收盘'].values
            fwd_dates = monthly.iloc[idx:idx + 12]['month_ts'].values
            r = _simulate_dca_on_prices(fwd_prices, fwd_dates)
            if r:
                result['xirr_1y'] = r['xirr']
                result['total_1y'] = r['total_return']

        # Forward 3 years (36 months)
        if idx + 36 < len(monthly):
            fwd_prices = monthly.iloc[idx:idx + 36]['收盘'].values
            fwd_dates = monthly.iloc[idx:idx + 36]['month_ts'].values
            r = _simulate_dca_on_prices(fwd_prices, fwd_dates)
            if r:
                result['xirr_3y'] = r['xirr']
                result['total_3y'] = r['total_return']

        # Forward 5 years (60 months)
        if idx + 60 < len(monthly):
            fwd_prices = monthly.iloc[idx:idx + 60]['收盘'].values
            fwd_dates = monthly.iloc[idx:idx + 60]['month_ts'].values
            r = _simulate_dca_on_prices(fwd_prices, fwd_dates)
            if r:
                result['xirr_5y'] = r['xirr']
                result['total_5y'] = r['total_return']

        pe_records.append(result)

    # Bin by PE ranges
    pe_bins_cfg = [
        (0, 22, "<22"), (22, 26, "22-26"), (26, 28, "26-28"),
        (28, 32, "28-32"), (32, 36, "32-36"), (36, 40, "36-40"),
        (40, 44, "40-44"), (44, 50, "44-50"), (50, 100, ">50"),
    ]

    results = []
    for lo, hi, label in pe_bins_cfg:
        subset = [r for r in pe_records if lo <= r['pe'] < hi]
        if not subset:
            continue
        rec = {
            'pe_range': label, 'count': len(subset),
            'pe_avg': round(np.mean([r['pe'] for r in subset]), 1),
        }
        for key in ['xirr_1y', 'total_1y', 'xirr_3y', 'total_3y', 'xirr_5y', 'total_5y']:
            vals = [r[key] for r in subset if key in r]
            rec[f'{key}_med'] = round(float(np.median(vals)), 1) if vals else None
            rec[f'{key}_p25'] = round(float(np.percentile(vals, 25)), 1) if vals else None
            rec[f'{key}_p75'] = round(float(np.percentile(vals, 75)), 1) if vals else None
            rec[f'{key}_min'] = round(float(np.min(vals)), 1) if vals else None
            rec[f'{key}_max'] = round(float(np.max(vals)), 1) if vals else None
        results.append(rec)

    return results


def get_etf_premium() -> dict:
    """获取纳指ETF专区完整数据。

    1. 自动刷新ETF净值（akshare）
    2. 计算当前溢价率排名
    3. PE定投前瞻收益（1/3/5年）
    4. 过去5年/10年定投历史收益
    """
    # 0. 拉取纳指行情
    try:
        nasdaq_df = load_nasdaq_data()
        today = datetime.now()
        year_base_pe = HISTORICAL_PE.get(today.year, HISTORICAL_PE[2025])
        current_pe, latest_ndx_price, _ = estimate_pe(nasdaq_df, year_base_pe, today.year)

        # 近N个周期收益
        now = nasdaq_df['日期'].max()
        ret = {}
        for label, days in [('1周', 7), ('1月', 30), ('3月', 90), ('6月', 180), ('1年', 365), ('3年', 1095), ('5年', 1825)]:
            cutoff = now - pd.Timedelta(days=days)
            period = nasdaq_df[nasdaq_df['日期'] >= cutoff]
            if len(period) >= 2:
                ret[label] = round((period.iloc[-1]['收盘'] / period.iloc[0]['收盘'] - 1) * 100, 2)
            else:
                ret[label] = None

        pe_zone_label = "极度低估" if current_pe < PE_VERY_LOW else \
            "低估" if current_pe < PE_LOW else \
            "合理偏低" if current_pe < PE_FAIR else \
            "合理偏高" if current_pe < PE_VERY_HIGH else "极度高估"
        pe_zone_color = "#22c55e" if current_pe < PE_VERY_LOW else \
            "#22c55e" if current_pe < PE_LOW else \
            "#eab308" if current_pe < PE_FAIR else \
            "#f97316" if current_pe < PE_VERY_HIGH else "#ef4444"

        # PE百分位
        all_pe = []
        for year in HISTORICAL_PE:
            for month in range(1, 13):
                pe_val = get_pe_for_month(nasdaq_df, year, month)
                if pe_val:
                    all_pe.append(pe_val)
        all_pe.sort()
        pe_percentile = round(sum(1 for p in all_pe if p < current_pe) / max(len(all_pe), 1) * 100, 1)

        # 历史PE月度序列（2016至今）
        pe_history = []
        for year in range(2016, now.year + 1):
            for month in range(1, 13):
                if year == now.year and month > now.month:
                    break
                pe_val = get_pe_for_month(nasdaq_df, year, month)
                if pe_val:
                    pe_history.append({
                        'month': f'{year}-{month:02d}',
                        'pe': round(pe_val, 1),
                    })

        # 过去10个自然年度收益
        yearly = []
        for year in range(now.year - 9, now.year + 1):
            yd = nasdaq_df[nasdaq_df['日期'].dt.year == year]
            if len(yd) >= 2:
                r = (yd.iloc[-1]['收盘'] / yd.iloc[0]['收盘'] - 1) * 100
                yearly.append({'year': year, 'return_pct': round(r, 2)})

        # 过去12个自然月收益
        monthly_ret = []
        for m_offset in range(11, -1, -1):
            target = now - pd.DateOffset(months=m_offset)
            y, mo = target.year, target.month
            md = nasdaq_df[(nasdaq_df['日期'].dt.year == y) & (nasdaq_df['日期'].dt.month == mo)]
            if len(md) >= 2:
                r = (md.iloc[-1]['收盘'] / md.iloc[0]['收盘'] - 1) * 100
                monthly_ret.append({'month': f'{y}-{mo:02d}', 'return_pct': round(r, 2)})

        pe_info = {
            "current_pe": round(current_pe, 1),
            "latest_price": round(latest_ndx_price, 2),
            "zone_label": pe_zone_label,
            "zone_color": pe_zone_color,
            "returns": ret,
            "pe_percentile": pe_percentile,
            "pe_history": pe_history,
            "yearly_returns": yearly,
            "monthly_returns": monthly_ret,
        }
    except Exception as e:
        print(f"[WARN] PE data: {e}")
        nasdaq_df = None
        pe_info = {"current_pe": "-", "latest_price": "-", "zone_label": "未知", "zone_color": "#9ca3af",
                   "returns": {}, "pe_percentile": None, "pe_history": [], "yearly_returns": [], "monthly_returns": []}

    # 1. 自动刷新净值
    for code, name, _ in NASDAQ_ETFS:
        _refresh_nav(code)
        time.sleep(0.3)

    # 2. 获取市场价格
    price_data = {}
    for code, name, sina_code in NASDAQ_ETFS:
        df = _fetch_price(code, sina_code)
        if df is not None:
            price_data[code] = df

    # 3. 加载净值
    nav_data = {}
    for code, name, _ in NASDAQ_ETFS:
        df = _load_nav(code)
        if df is not None:
            nav_data[code] = df

    # 4. 合并计算溢价
    all_premiums = {}
    for code, name, _ in NASDAQ_ETFS:
        if code not in price_data or code not in nav_data:
            continue
        pdf = price_data[code]
        ndf = nav_data[code]
        # Try exact date match first
        merged = pd.merge(pdf, ndf, on='date', how='inner')
        # If latest NAV date doesn't match latest price date,
        # append one row with latest price + latest NAV for real-time premium
        if len(merged) < 30:
            continue

        # Also compute "real-time" premium: latest price / latest NAV (even if dates differ)
        latest_price_row = pdf.iloc[-1]
        latest_nav_row = ndf.iloc[-1]
        real_time_premium = (latest_price_row['close'] / latest_nav_row['nav'] - 1) * 100
        # Append to merged so "latest" uses real-time data
        extra = pd.DataFrame([{
            'date': latest_price_row['date'],
            'close': latest_price_row['close'],
            'nav': latest_nav_row['nav'],
            'premium': real_time_premium,
            'code': code,
            'name': name,
        }])
        merged = pd.concat([merged, extra], ignore_index=True)
        merged['premium'] = (merged['close'] / merged['nav'] - 1) * 100
        merged['code'] = code
        merged['name'] = name
        all_premiums[code] = merged

    if not all_premiums:
        return {"error": "无法获取溢价数据，请稍后重试"}

    # 5. 当前溢价排名
    current = {}
    for code, df in all_premiums.items():
        recent = df[df['date'] >= df['date'].max() - pd.Timedelta(days=10)]
        if len(recent) >= 3:
            cutoff_1m = df['date'].max() - pd.Timedelta(days=30)
            cutoff_3m = df['date'].max() - pd.Timedelta(days=90)
            cutoff_12m = df['date'].max() - pd.Timedelta(days=365)
            current[code] = {
                'name': recent['name'].iloc[0],
                'premium_latest': round(recent['premium'].iloc[-1], 2),
                'premium_avg5': round(recent.tail(5)['premium'].mean(), 2),
                'premium_min5': round(recent.tail(5)['premium'].min(), 2),
                'premium_max5': round(recent.tail(5)['premium'].max(), 2),
                'avg_1m': round(df[df['date'] >= cutoff_1m]['premium'].mean(), 2),
                'avg_3m': round(df[df['date'] >= cutoff_3m]['premium'].mean(), 2),
                'avg_12m': round(df[df['date'] >= cutoff_12m]['premium'].mean(), 2),
            }

    ranking_list = []
    for code, info in sorted(current.items(), key=lambda x: x[1]['premium_avg5']):
        item = {'code': code, **info}
        hist_df = all_premiums[code]
        p = hist_df['premium'].dropna()
        item['hist_avg'] = round(p.mean(), 2)
        item['hist_med'] = round(p.median(), 2)
        item['hist_max'] = round(p.max(), 2)
        item['hist_min'] = round(p.min(), 2)
        item['pct_above_5'] = round((p > 5).sum() / len(p) * 100, 1)
        item['pct_below_0'] = round((p < 0).sum() / len(p) * 100, 1)

        ranking_list.append(item)

    # 6. NDX 历史定投收益（5年 + 10年）
    dca_5y = None
    dca_10y = None
    if nasdaq_df is not None:
        dca_5y = _compute_ndx_past_dca(nasdaq_df, 60)
        dca_10y = _compute_ndx_past_dca(nasdaq_df, 120)

    # 7. PE定投分析
    pe_dca = []
    if nasdaq_df is not None:
        pe_dca = _compute_pe_dca_analysis(nasdaq_df)

    # 8. 月度趋势
    monthly_rows = []
    all_months = None
    for code, df in all_premiums.items():
        df_monthly = df.set_index('date').resample('ME')['premium'].mean().reset_index()
        df_monthly.columns = ['month', code]
        if all_months is None:
            all_months = df_monthly
        else:
            all_months = pd.merge(all_months, df_monthly, on='month', how='outer')

    if all_months is not None:
        recent_months = all_months[all_months['month'] >= '2025-01-01'].sort_values('month')
        for _, row in recent_months.iterrows():
            m = {'month': row['month'].strftime('%Y-%m')}
            for code, name, _ in NASDAQ_ETFS:
                val = row.get(code)
                m[code] = round(val, 2) if pd.notna(val) else None
            monthly_rows.append(m)

    # 8. 最低天数统计
    date_sets = [set(df['date']) for df in all_premiums.values()]
    common_dates = sorted(set.intersection(*date_sets)) if date_sets else []
    recent_common = [d for d in common_dates if d >= pd.Timestamp('2025-05-01')]

    daily_min_count = {code: 0 for code in all_premiums}
    for d in recent_common:
        day_premiums = {}
        for code, df in all_premiums.items():
            row = df[df['date'] == d]
            if len(row) > 0:
                day_premiums[code] = row['premium'].iloc[0]
        if day_premiums:
            min_code = min(day_premiums, key=day_premiums.get)
            daily_min_count[min_code] += 1

    total_days = len(recent_common)
    lowest_days = []
    for code, count in sorted(daily_min_count.items(), key=lambda x: x[1], reverse=True):
        if count == 0:
            continue
        name = NASDAQ_ETFS[[e[0] for e in NASDAQ_ETFS].index(code)][1]
        lowest_days.append({
            'code': code, 'name': name,
            'days': count,
            'pct': round(count / total_days * 100, 1) if total_days > 0 else 0,
        })

    best = min(current, key=lambda x: current[x]['premium_avg5'])
    worst = max(current, key=lambda x: current[x]['premium_avg5'])
    diff = current[worst]['premium_avg5'] - current[best]['premium_avg5']

    return {
        "as_of": datetime.now().strftime('%Y-%m-%d'),
        "pe_info": pe_info,
        "current_ranking": ranking_list,
        "pe_dca_analysis": pe_dca,
        "monthly_trend": monthly_rows,
        "lowest_days_ranking": lowest_days,
        "dca_5y": dca_5y,
        "dca_10y": dca_10y,
        "best_etf": {
            "code": best, "name": current[best]['name'],
            "avg5": current[best]['premium_avg5'],
        },
        "worst_etf": {
            "code": worst, "name": current[worst]['name'],
            "avg5": current[worst]['premium_avg5'],
        },
        "savings_hint": f"每月定投¥30,000可省约¥{diff/100 * 30000:.0f}",
        "data_coverage": len(all_premiums),
    }


def _compute_ndx_past_dca(nasdaq_df: pd.DataFrame, months_ago: int) -> Optional[dict]:
    """在纳斯达克100指数上模拟月定投，返回 XIRR 和总收益率。"""
    df = nasdaq_df.copy()
    df['日期'] = pd.to_datetime(df['日期'])
    df['收盘'] = pd.to_numeric(df['收盘'], errors='coerce')
    df = df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)

    now = df['日期'].max()
    cutoff = now - pd.DateOffset(months=months_ago)
    recent = df[df['日期'] >= cutoff]
    if len(recent) < 20:
        return None

    # 按月取首个交易日
    recent['month'] = recent['日期'].dt.to_period('M')
    monthly = recent.groupby('month').first().reset_index()
    if len(monthly) < 12:
        return None

    dates = monthly['month'].dt.to_timestamp()
    prices = monthly['收盘'].values

    monthly_amount = 1000
    amounts = np.full(len(dates), monthly_amount, dtype=float)
    shares = amounts / prices
    cumulative_shares = np.cumsum(shares)
    final_value = cumulative_shares[-1] * prices[-1]

    cashflows = np.concatenate([-monthly_amount * np.ones(len(dates) - 1), [final_value]])
    xirr = _xirr_binary(cashflows, np.array(dates))
    total_invested = len(dates) * monthly_amount
    total_return = (final_value / total_invested - 1) * 100

    if np.isnan(xirr):
        return None

    return {
        "xirr": round(float(xirr), 1),
        "total_return": round(float(total_return), 1),
    }
