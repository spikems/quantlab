"""
Nasdaq 基础定投回测脚本
"""
import sys
sys.path.insert(0, '/Users/taylor/coder')

from lib import data_fetcher, backtest_engine
from config import MONTHLY_AMOUNT
import pandas as pd

print("=" * 70)
print("纳斯达克100指数 - 月定投基础回测")
print("=" * 70)

print(f"\n【回测参数】")
print(f"  月投入金额: ¥{MONTHLY_AMOUNT:,}")
print(f"  回测周期: 2016-01-01 至 2026-01-01 (10年)")

# 获取纳斯达克数据
print(f"\n【数据获取】")
nasdaq_df = data_fetcher.get_nasdaq_index()

if nasdaq_df is None:
    print("  ❌ 无法获取纳斯达克数据")
    exit(1)

print(f"  ✅ 获取成功，共 {len(nasdaq_df)} 条记录")

# 执行回测
result = backtest_engine.simulate_monthly_investment(nasdaq_df)
if result is None:
    print("  ❌ 回测失败")
    exit(1)

# 输出结果
print(f"\n" + "=" * 70)
print(f"【纳斯达克100 - 回测结果】")
print(f"=" * 70)

print(f"\n📊 收益统计")
print(f"  回测周期: {result['investment_years']:.1f}年 ({result['investment_months']}个月)")
print(f"  期初点位: {result['records'][0]['价格']:.2f}")
print(f"  期末点位: {result['final_price']:.2f}")
print(f"  点位涨幅: {((result['final_price'] - result['records'][0]['价格']) / result['records'][0]['价格'] * 100):.2f}%")
print(f"  累计投入: ¥{result['total_invested']:,.2f}")
print(f"  最终市值: ¥{result['final_value']:,.2f}")
print(f"  总收益: ¥{result['total_profit']:,.2f}")
print(f"  总收益率: {result['total_return']:.2f}%")
print(f"  年化收益率: {result['annual_return']:.2f}%")

print(f"\n📉 风险统计")
print(f"  夏普比率: {result['sharpe_ratio']:.2f}")
print(f"  最大回撤: {result['max_drawdown']:.2f}%")

# 显示最近12个月
print(f"\n📅 最近12个月定投记录")
print(f"  {'-' * 90}")
recent = result['records'][-12:]
for rec in recent:
    print(f"  {rec['月份']}: {rec['价格']:>10.2f} | ¥{rec['投入']:>9,} | 收益率 {rec['收益率']:>7.2f}%")

# 保存结果
result_df = pd.DataFrame(result['records'])
output_file = "/Users/taylor/coder/data/results/nasdaq_backtest_basic.csv"
result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"\n✅ 结果已保存到: {output_file}")
print("=" * 70)
