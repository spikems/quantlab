"""
Nasdaq 动态定投策略回测脚本
回撤20%时加码至4万，恢复后回到3万
"""
import sys
sys.path.insert(0, '/Users/taylor/coder')

from lib import data_fetcher, utils
from config import (
    MONTHLY_AMOUNT, 
    DYNAMIC_DRAWDOWN_THRESHOLD,
    DYNAMIC_INVESTMENT_ENHANCE,
    DYNAMIC_RECOVERY_THRESHOLD,
    BACKTEST_START_DATE,
    BACKTEST_END_DATE
)
import pandas as pd

print("=" * 70)
print("纳斯达克100指数 - 动态定投策略回测")
print(f"(回撤{DYNAMIC_DRAWDOWN_THRESHOLD*100:.0f}%时加码至{DYNAMIC_INVESTMENT_ENHANCE:,}，恢复后回到{MONTHLY_AMOUNT:,})")
print("=" * 70)

print(f"\n【回测参数】")
print(f"  基础定投金额: ¥{MONTHLY_AMOUNT:,}")
print(f"  加码定投金额: ¥{DYNAMIC_INVESTMENT_ENHANCE:,}")
print(f"  回撤触发阈值: {DYNAMIC_DRAWDOWN_THRESHOLD*100:.0f}%")
print(f"  回撤恢复阈值: {DYNAMIC_RECOVERY_THRESHOLD*100:.0f}%")
print(f"  回测周期: {BACKTEST_START_DATE} 至 {BACKTEST_END_DATE}")

# 获取数据
print(f"\n【数据获取】")
nasdaq_df = data_fetcher.get_nasdaq_index()
if nasdaq_df is None:
    print("  ❌ 无法获取数据")
    exit(1)

# 添加月份信息
nasdaq_df = utils.add_monthly_info(nasdaq_df)
monthly_data = utils.get_monthly_first_price(nasdaq_df)

print(f"  ✅ 获取成功，共{len(monthly_data)}个月的数据")

# 动态定投模拟
print(f"\n" + "=" * 70)
print(f"【动态定投策略回测】")
print(f"=" * 70)

total_shares = 0
total_invested = 0
peak_price = 0
is_enhanced = False
investment_records = []
trade_events = []

for idx, row in monthly_data.iterrows():
    price = row['收盘']
    month = str(row['月份'])
    
    if price <= 0:
        continue
    
    # 判断是否超过高点
    if price > peak_price:
        if is_enhanced and peak_price > 0:
            trade_events.append({
                'type': '恢复',
                'month': month,
                'price': price,
                'reason': f'恢复至{peak_price:.2f}高点'
            })
        peak_price = price
        is_enhanced = False
        current_investment = MONTHLY_AMOUNT
    else:
        # 计算回撤比例
        drawdown = (peak_price - price) / peak_price
        
        if drawdown >= DYNAMIC_DRAWDOWN_THRESHOLD and not is_enhanced:
            is_enhanced = True
            trade_events.append({
                'type': '加码',
                'month': month,
                'price': price,
                'reason': f'回撤{drawdown*100:.1f}%，触发加码'
            })
            current_investment = DYNAMIC_INVESTMENT_ENHANCE
        elif drawdown < DYNAMIC_RECOVERY_THRESHOLD and is_enhanced:
            is_enhanced = False
            trade_events.append({
                'type': '恢复',
                'month': month,
                'price': price,
                'reason': f'回撤恢复至{drawdown*100:.1f}%'
            })
            current_investment = MONTHLY_AMOUNT
        else:
            current_investment = DYNAMIC_INVESTMENT_ENHANCE if is_enhanced else MONTHLY_AMOUNT
    
    shares = current_investment / price
    total_shares += shares
    total_invested += current_investment
    
    current_value = total_shares * price
    profit_rate = (current_value - total_invested) / total_invested * 100 if total_invested > 0 else 0
    
    investment_records.append({
        '月份': month,
        '价格': price,
        '投入': current_investment,
        '购入份额': shares,
        '累计份额': total_shares,
        '累计投入': total_invested,
        '当前市值': current_value,
        '收益率': profit_rate,
        '加码状态': '加码' if is_enhanced else '基础'
    })

# 最终统计
result_df = pd.DataFrame(investment_records)
final_price = nasdaq_df['收盘'].iloc[-1]
final_value = total_shares * final_price
total_profit = final_value - total_invested
total_return = (total_profit / total_invested * 100) if total_invested > 0 else 0
annual_return = ((final_value / total_invested) ** (1/10) - 1) * 100

print(f"\n📊 最终收益统计")
print(f"  期初点位: {result_df.iloc[0]['价格']:.2f}")
print(f"  期末点位: {final_price:.2f}")
print(f"  累计投入: ¥{total_invested:,.2f}")
print(f"  最终市值: ¥{final_value:,.2f}")
print(f"  总收益: ¥{total_profit:,.2f}")
print(f"  总收益率: {total_return:.2f}%")
print(f"  年化收益率: {annual_return:.2f}%")

print(f"\n📈 加码记录 ({len(trade_events)}次)")
print(f"  {'-' * 70}")
for event in trade_events:
    print(f"  {event['month']}: {event['type']:4s} - {event['reason']}")

# 对比基础策略
basic_total = MONTHLY_AMOUNT * len(investment_records)
print(f"\n📊 与基础策略对比")
print(f"  基础策略投入: ¥{basic_total:,.2f}")
print(f"  动态策略投入: ¥{total_invested:,.2f}")
print(f"  额外投入: ¥{total_invested - basic_total:,.2f}")

# 保存结果
output_file = "/Users/taylor/coder/data/results/nasdaq_backtest_dynamic.csv"
result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"\n✅ 结果已保存到: {output_file}")
print("=" * 70)
