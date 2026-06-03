"""
每日PE计算器 - 纳斯达克100定投建议
"""
import sys
sys.path.insert(0, '/Users/taylor/coder')

from lib import data_fetcher
from config import MONTHLY_AMOUNT
from datetime import datetime
import pandas as pd

print("=" * 70)
print("纳斯达克100 - 每日定投金额计算器")
print("=" * 70)

# 策略参数
PE_FAIR = 32
PE_LOW = 28
PE_VERY_LOW = 26
PE_HIGH = 38
PE_VERY_HIGH = 45

today = datetime.now()
current_year = today.year
current_month = today.month

print(f"\n📅 当前日期: {today.strftime('%Y-%m-%d %H:%M')}")

# 获取纳斯达克数据
nasdaq_df = data_fetcher.get_nasdaq_index()
if nasdaq_df is None:
    print("❌ 无法获取数据")
    exit(1)

latest_row = nasdaq_df.iloc[-1]
latest_price = latest_row['收盘']
latest_date = latest_row['日期']

print(f"\n📈 最新纳斯达克100数据:")
print(f"   日期: {latest_date.strftime('%Y-%m-%d')}")
print(f"   点位: {latest_price:.2f}")

# 历史PE估算
historical_pe = {
    2016: 26.8, 2017: 29.5, 2018: 27.8, 2019: 31.2,
    2020: 36.5, 2021: 38.2, 2022: 28.5, 2023: 32.8, 2024: 38.5, 2025: 35.2
}

current_pe = historical_pe.get(current_year, PE_FAIR)

print(f"\n📊 估值数据:")
print(f"   本月估算PE: {current_pe:.1f}")
print(f"   合理PE中枢: {PE_FAIR}")

# 确定调整系数
if current_pe < PE_VERY_LOW:
    factor = 1.5
    signal = "🔴 极度低估 - 加码买入!"
elif current_pe < PE_LOW:
    factor = 1.25
    signal = "🟡 低估 - 适度加码"
elif current_pe < PE_FAIR:
    factor = 1.0
    signal = "🟢 合理偏低 - 正常定投"
elif current_pe < PE_HIGH:
    factor = 1.0
    signal = "🟢 合理偏高 - 正常定投"
elif current_pe < PE_VERY_HIGH:
    factor = 0.75
    signal = "🟠 高估 - 适度减码"
else:
    factor = 0.5
    signal = "🔴 极度高估 - 大幅减码"

investment = int(MONTHLY_AMOUNT * factor)

print(f"\n💰 建议定投方案")
print(f"   {signal}")
print(f"   调整系数: {factor:.2f}x")
print(f"   建议投入: ¥{investment:,}")
print(f"   基础投入: ¥{MONTHLY_AMOUNT:,}")

print(f"\n📋 PE档位参考")
print(f"   {'< 26':20s} 极度低估 (1.5x)")
print(f"   {'26 - 28':20s} 低估 (1.25x)")
print(f"   {'28 - 32':20s} 合理偏低 (1.0x)")
print(f"   {'32 - 38':20s} 合理偏高 (1.0x)")
print(f"   {'38 - 45':20s} 高估 (0.75x)")
print(f"   {'> 45':20s} 极度高估 (0.5x)")

print("=" * 70)
