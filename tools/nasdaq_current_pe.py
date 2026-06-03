"""
纳斯达克100 PE 查询 — 当前估值 + 历史分档统计表
用法:
    python tools/nasdaq_current_pe.py           # 当前PE + 定投建议
    python tools/nasdaq_current_pe.py --table   # 历史PE分档统计表
"""
import argparse
import akshare as ak
import pandas as pd
from datetime import datetime, timedelta

MONTHLY_BASE = 30000
PE_FAIR = 32
PE_LOW = 28
PE_VERY_LOW = 26
PE_VERY_HIGH = 45

HISTORICAL_PE = {
    2016: 26.8, 2017: 29.5, 2018: 27.8, 2019: 31.2,
    2020: 36.5, 2021: 38.2, 2022: 28.5, 2023: 32.8, 2024: 38.5, 2025: 35.2
}


def load_nasdaq_data():
    df = ak.index_us_stock_sina(symbol=".NDX")
    df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
    df['日期'] = pd.to_datetime(df['日期'])
    df['收盘'] = pd.to_numeric(df['收盘'], errors='coerce')
    df = df.dropna(subset=['收盘', '日期'])
    return df.sort_values('日期').reset_index(drop=True)


def estimate_pe(df, year_base_pe, current_year):
    """基于年初均价估算当前PE"""
    year_data = df[df['日期'].dt.year == current_year]
    latest_price = df.iloc[-1]['收盘']
    avg_price = year_data['收盘'].mean() if len(year_data) > 0 else latest_price
    pe = year_base_pe * (latest_price / avg_price) if avg_price > 0 else year_base_pe
    return max(20, min(50, pe)), latest_price, avg_price


def get_pe_for_month(nasdaq_df, year, month):
    # Find the most recent year with a known base PE
    known_years = [y for y in HISTORICAL_PE if y <= year]
    if not known_years:
        return PE_FAIR
    base_year = max(known_years)
    base_pe = HISTORICAL_PE[base_year]

    year_data = nasdaq_df[nasdaq_df['日期'].dt.year == year]
    if len(year_data) > 0:
        avg_price = year_data['收盘'].mean()
        month_data = year_data[year_data['日期'].dt.month == month]
        if len(month_data) > 0:
            month_avg = month_data['收盘'].mean()
            if avg_price > 0:
                return max(20, min(50, base_pe * month_avg / avg_price))
        return base_pe

    # No data for this year yet — return the base year PE
    return base_pe


def show_current_pe():
    """当前PE + 定投建议"""
    print("=" * 60)
    print("纳斯达克100指数 - 当前PE计算")
    print("=" * 60)

    df = load_nasdaq_data()
    today = datetime.now()
    current_year = today.year

    # 本周数据
    week_start = today - timedelta(days=today.weekday())
    week_start = week_start.replace(hour=0, minute=0, second=0, microsecond=0)
    week_data = df[df['日期'] >= week_start]

    if len(week_data) > 0:
        latest = week_data.iloc[-1]
        print(f"\n本周最新 ({latest['日期'].strftime('%Y-%m-%d')}): 收盘 {latest['收盘']:.2f}")
    else:
        latest = df.iloc[-1]
        print(f"\n最新 ({latest['日期'].strftime('%Y-%m-%d')}): 收盘 {latest['收盘']:.2f}")

    year_base_pe = HISTORICAL_PE.get(current_year, HISTORICAL_PE[2025])
    current_pe, latest_price, avg_price = estimate_pe(df, year_base_pe, current_year)

    print(f"\nPE计算: {year_base_pe} × ({latest_price:.2f} / {avg_price:.2f}) ≈ {current_pe:.1f}")

    if current_pe < PE_VERY_LOW:
        signal, factor, investment = "极度低估 - 加码买入!", 1.5, 45000
    elif current_pe < PE_LOW:
        signal, factor, investment = "低估 - 适度加码", 1.25, 37500
    elif current_pe < PE_FAIR:
        signal, factor, investment = "合理偏低", 1.0, 30000
    elif current_pe < PE_VERY_HIGH:
        signal, factor, investment = "合理偏高", 1.0, 30000
    else:
        signal, factor, investment = "极度高估 - 注意风险", 1.0, 30000

    print(f"\n估值状态: {signal}")
    print(f"当前PE: {current_pe:.1f} | 建议定投: ¥{investment:,}/月 (系数 {factor}x)")
    print(f"\n历史参考: 合理PE={PE_FAIR}, 低估<{PE_LOW}, 极低<{PE_VERY_LOW}, 极高>{PE_VERY_HIGH}")
    print("=" * 60)


def show_pe_table():
    """历史PE分档统计表"""
    print("=" * 70)
    print("纳斯达克100指数 PE分档统计表")
    print("=" * 70)

    df = load_nasdaq_data()
    df = df[(df['日期'] >= '2016-01-01') & (df['日期'] < '2026-01-01')]
    df['月份'] = df['日期'].dt.to_period('M')
    monthly_data = df.groupby('月份').first().reset_index()

    def get_factor(pe):
        if pe < PE_VERY_LOW:
            return 1.5
        elif pe < PE_LOW:
            return 1.25
        return 1.0

    records = []
    for _, row in monthly_data.iterrows():
        year, month = row['日期'].year, row['日期'].month
        price = row['收盘']
        pe = get_pe_for_month(df, year, month)
        factor = get_factor(pe)
        investment = int(MONTHLY_BASE * factor)
        records.append({
            '月份': str(row['月份']), '点位': price, 'PE': pe,
            '系数': factor, '定投': investment, '份额': investment / price
        })

    stats_df = pd.DataFrame(records)
    pe_bins = [0, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 50, 100]
    pe_labels = ['<22', '22-24', '24-26', '26-28', '28-30', '30-32',
                 '32-34', '34-36', '36-38', '38-40', '40-42', '42-44', '44-50', '>50']
    stats_df['PE档位'] = pd.cut(stats_df['PE'], bins=pe_bins, labels=pe_labels, right=False)

    pe_stats = stats_df.groupby('PE档位', observed=True).agg(
        次数=('月份', 'count'),
        PE均值=('PE', 'mean'),
        总投入=('定投', 'sum'),
    ).reset_index()

    print(f"\n总定投次数: {len(stats_df)} 次")
    print(f"\n{'PE档位':^10} {'次数':^6} {'PE均值':^8} {'总投入':>12}")
    print("-" * 40)
    for _, row in pe_stats.iterrows():
        print(f"{str(row['PE档位']):^10} {int(row['次数']):^6} {row['PE均值']:^8.1f} ¥{int(row['总投入']):>10,}")

    # 分区统计
    very_low = stats_df[stats_df['PE'] < 26]
    low = stats_df[(stats_df['PE'] >= 26) & (stats_df['PE'] < 28)]
    normal = stats_df[stats_df['PE'] >= 28]
    total = len(stats_df)

    print(f"\n{'估值区间':^12} {'次数':^6} {'占比':^8} {'总投入':>12}")
    print("-" * 40)
    for name, subset in [('极度低估', very_low), ('低估', low), ('正常/高估', normal)]:
        print(f"{name:^12} {len(subset):^6} {len(subset)/total*100:^7.1f}% ¥{int(subset['定投'].sum()):>10,}")

    print(f"\n低估时段(PE<28): {len(very_low)+len(low)}次, 占{(len(very_low)+len(low))/total*100:.1f}%")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="纳斯达克100 PE 查询")
    parser.add_argument("--table", action="store_true", help="显示历史PE分档统计表")
    args = parser.parse_args()

    if args.table:
        show_pe_table()
    else:
        show_current_pe()
