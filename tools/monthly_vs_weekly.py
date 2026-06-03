import akshare as ak
import pandas as pd
import numpy as np

print("=" * 70)
print("纳斯达克100 - 月定投 vs 周定投 对比分析")
print("=" * 70)

# 参数设置
MONTHLY_AMOUNT = 30000  # 月度定投金额
WEEKLY_AMOUNT = MONTHLY_AMOUNT / 4  # 每周定投金额（每月约4周）

print(f"\n【定投参数】")
print(f"  月定投金额: ¥{MONTHLY_AMOUNT:,}/月")
print(f"  周定投金额: ¥{WEEKLY_AMOUNT:,.0f}/周")
print(f"  测试周期: 2016年1月 - 2025年12月 (10年)")

# 获取纳斯达克100数据
nasdaq_df = ak.index_us_stock_sina(symbol=".NDX")
nasdaq_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
nasdaq_df['日期'] = pd.to_datetime(nasdaq_df['日期'])
nasdaq_df['收盘'] = pd.to_numeric(nasdaq_df['收盘'], errors='coerce')
nasdaq_df = nasdaq_df.dropna(subset=['收盘', '日期'])
nasdaq_df = nasdaq_df.sort_values('日期').reset_index(drop=True)

# 筛选10年数据
df = nasdaq_df[(nasdaq_df['日期'] >= '2016-01-01') & (nasdaq_df['日期'] < '2026-01-01')]

print(f"\n【数据概览】")
print(f"  数据起始日期: {df['日期'].min().strftime('%Y-%m-%d')}")
print(f"  数据结束日期: {df['日期'].max().strftime('%Y-%m-%d')}")
print(f"  交易日总数: {len(df)}")

# ========== 月定投策略 ==========
print(f"\n【月定投计算】")
df['月份'] = df['日期'].dt.to_period('M')
monthly_groups = df.groupby('月份')

monthly_records = []
monthly_total_shares = 0
monthly_total_invested = 0

for month, group in monthly_groups:
    first_day = group.iloc[0]
    price = first_day['收盘']
    date = first_day['日期']
    shares = MONTHLY_AMOUNT / price
    monthly_total_shares += shares
    monthly_total_invested += MONTHLY_AMOUNT
    current_value = monthly_total_shares * price
    
    monthly_records.append({
        '日期': date,
        '月份': str(month),
        '价格': price,
        '投入': MONTHLY_AMOUNT,
        '份额': shares,
        '累计份额': monthly_total_shares,
        '累计投入': monthly_total_invested,
        '当前市值': current_value,
        '收益率': (current_value - monthly_total_invested) / monthly_total_invested * 100
    })

monthly_df = pd.DataFrame(monthly_records)

# ========== 周定投策略 ==========
print(f"【周定投计算】")
df['周'] = df['日期'].dt.to_period('W')
weekly_groups = df.groupby('周')

weekly_records = []
weekly_total_shares = 0
weekly_total_invested = 0

for week, group in weekly_groups:
    first_day = group.iloc[0]
    price = first_day['收盘']
    date = first_day['日期']
    shares = WEEKLY_AMOUNT / price
    weekly_total_shares += shares
    weekly_total_invested += WEEKLY_AMOUNT
    current_value = weekly_total_shares * price
    
    weekly_records.append({
        '日期': date,
        '周': str(week),
        '价格': price,
        '投入': WEEKLY_AMOUNT,
        '份额': shares,
        '累计份额': weekly_total_shares,
        '累计投入': weekly_total_invested,
        '当前市值': current_value,
        '收益率': (current_value - weekly_total_invested) / weekly_total_invested * 100
    })

weekly_df = pd.DataFrame(weekly_records)

# 最终统计
final_price = df.iloc[-1]['收盘']
monthly_final_value = monthly_total_shares * final_price
monthly_profit = monthly_final_value - monthly_total_invested
monthly_return = monthly_profit / monthly_total_invested * 100
monthly_annual = ((monthly_final_value / monthly_total_invested) ** (1/10) - 1) * 100

weekly_final_value = weekly_total_shares * final_price
weekly_profit = weekly_final_value - weekly_total_invested
weekly_return = weekly_profit / weekly_total_invested * 100
weekly_annual = ((weekly_final_value / weekly_total_invested) ** (1/10) - 1) * 100

print(f"\n" + "=" * 70)
print(f"【月定投 vs 周定投 对比结果】")
print(f"=" * 70)

print(f"\n                    月定投           周定投           差值")
print(f"  ─────────────────────────────────────────────────────────────")
print(f"  投入频率:           每月1次         每周1次")
print(f"  单次投入:         ¥{MONTHLY_AMOUNT:>10,}      ¥{WEEKLY_AMOUNT:>10,.0f}")
print(f"  投入次数:          {len(monthly_df):>10}          {len(weekly_df):>10}")
print(f"  ─────────────────────────────────────────────────────────────")
print(f"  总投入金额:       ¥{monthly_total_invested:>10,}    ¥{weekly_total_invested:>10,.0f}    ¥{(weekly_total_invested-monthly_total_invested):>10,.0f}")
print(f"  最终市值:         ¥{monthly_final_value:>10,.2f}    ¥{weekly_final_value:>10,.2f}    ¥{(weekly_final_value-monthly_final_value):>10,.2f}")
print(f"  总收益金额:       ¥{monthly_profit:>10,.2f}    ¥{weekly_profit:>10,.2f}    ¥{(weekly_profit-monthly_profit):>10,.2f}")
print(f"  总收益率:           {monthly_return:>10.2f}%        {weekly_return:>10.2f}%        {(weekly_return-monthly_return):>10.2f}%")
print(f"  年化收益率:         {monthly_annual:>10.2f}%        {weekly_annual:>10.2f}%        {(weekly_annual-monthly_annual):>10.2f}%")

# 统计分析
monthly_shares_avg_cost = monthly_total_invested / monthly_total_shares
weekly_shares_avg_cost = weekly_total_invested / weekly_total_shares

print(f"\n【成本分析】")
print(f"  ─────────────────────────────────────")
print(f"  最终点位: {final_price:.2f}")
print(f"  月定投平均成本: {monthly_shares_avg_cost:.2f}")
print(f"  周定投平均成本: {weekly_shares_avg_cost:.2f}")
print(f"  成本优势: 周定投比月定投低 {(monthly_shares_avg_cost-weekly_shares_avg_cost):.2f}点 ({(1-weekly_shares_avg_cost/monthly_shares_avg_cost)*100:.2f}%)")

# 波动性分析
monthly_returns = monthly_df['收益率'].pct_change().dropna()
weekly_returns = weekly_df['收益率'].pct_change().dropna()

print(f"\n【风险收益比】")
print(f"  ─────────────────────────────────────")
print(f"  月定投收益波动率: {monthly_returns.std()*100:.2f}%")
print(f"  周定投收益波动率: {weekly_returns.std()*100:.2f}%")

# 最大回撤对比
print(f"\n【最大回撤分析】")
print(f"  ─────────────────────────────────────")
monthly_max_drawdown = 0
monthly_max_value = 0
for idx, row in monthly_df.iterrows():
    monthly_max_value = max(monthly_max_value, row['当前市值'])
    drawdown = (row['当前市值'] - monthly_max_value) / monthly_max_value * 100
    monthly_max_drawdown = min(monthly_max_drawdown, drawdown)

weekly_max_drawdown = 0
weekly_max_value = 0
for idx, row in weekly_df.iterrows():
    weekly_max_value = max(weekly_max_value, row['当前市值'])
    drawdown = (row['当前市值'] - weekly_max_value) / weekly_max_value * 100
    weekly_max_drawdown = min(weekly_max_drawdown, drawdown)

print(f"  月定投最大回撤: {monthly_max_drawdown:.2f}%")
print(f"  周定投最大回撤: {weekly_max_drawdown:.2f}%")

print(f"\n" + "=" * 70)
print(f"【结论】")
print(f"=" * 70)

if weekly_return > monthly_return:
    diff = weekly_return - monthly_return
    print(f"\n  ✅ 周定投表现更好!")
    print(f"     收益率高出 {diff:.2f}个百分点")
    print(f"     主要原因: 周定投能更均匀地分摊成本，在市场波动时")
    print(f"     能以更低的平均成本买入更多份额")
else:
    diff = monthly_return - weekly_return
    print(f"\n  🟡 月定投表现更好!")
    print(f"     收益率高出 {diff:.2f}个百分点")

print(f"\n  📊 选择建议:")
print(f"     1. 如果追求更高收益且能承受频繁操作: 选择周定投")
print(f"     2. 如果追求操作简便、省心: 选择月定投")
print(f"     3. 长期来看，两者差距通常在1-2个百分点以内")

print(f"\n⚠️  以上回测结果仅供参考，不构成投资建议")
print(f"   实际投资需考虑交易成本、汇率、税费等因素")
print(f"=" * 70)