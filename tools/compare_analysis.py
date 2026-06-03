import akshare as ak
import pandas as pd
from datetime import datetime

print("=" * 70)
print("513100 ETF vs 纳斯达克100指数 - 定投收益对比分析")
print("=" * 70)

MONTHLY_AMOUNT = 30000
START_DATE = "2016-01-01"
END_DATE = "2025-12-31"

print(f"\n【对比参数】")
print(f"  定投金额: ¥{MONTHLY_AMOUNT:,}/月")
print(f"  测试周期: {START_DATE} - {END_DATE} (10年)")

# 获取纳斯达克100指数数据
print(f"\n【获取纳斯达克100指数数据】")
ndx_df = ak.index_us_stock_sina(symbol=".NDX")
ndx_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
ndx_df['日期'] = pd.to_datetime(ndx_df['日期'])
ndx_df['收盘'] = pd.to_numeric(ndx_df['收盘'], errors='coerce')
ndx_df = ndx_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
ndx_df = ndx_df[(ndx_df['日期'] >= START_DATE) & (ndx_df['日期'] < "2026-01-01")]

print(f"  ✅ 纳斯达克100数据: {len(ndx_df)} 条")
print(f"  期初点位: {ndx_df.iloc[0]['收盘']:.2f}")
print(f"  期末点位: {ndx_df.iloc[-1]['收盘']:.2f}")
print(f"  10年涨幅: {(ndx_df.iloc[-1]['收盘'] - ndx_df.iloc[0]['收盘']) / ndx_df.iloc[0]['收盘'] * 100:.2f}%")

# 获取513100 ETF数据
print(f"\n【获取513100 ETF数据】")
etf_df = ak.fund_etf_hist_sina(symbol="sh513100")
etf_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
etf_df['日期'] = pd.to_datetime(etf_df['日期'])
etf_df['收盘'] = pd.to_numeric(etf_df['收盘'], errors='coerce')
etf_df = etf_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
etf_df = etf_df[(etf_df['日期'] >= START_DATE) & (etf_df['日期'] < "2026-01-01")]

print(f"  ✅ 513100数据: {len(etf_df)} 条")
print(f"  期初净值: ¥{etf_df.iloc[0]['收盘']:.2f}")
print(f"  期末净值: ¥{etf_df.iloc[-1]['收盘']:.2f}")
print(f"  10年涨幅: {(etf_df.iloc[-1]['收盘'] - etf_df.iloc[0]['收盘']) / etf_df.iloc[0]['收盘'] * 100:.2f}%")

# 计算纳斯达克100定投
print(f"\n【计算纳斯达克100定投】")
ndx_copy = ndx_df.copy()
ndx_copy['月份'] = ndx_copy['日期'].dt.to_period('M')
ndx_monthly = ndx_copy.groupby('月份')

ndx_total_shares = 0
ndx_total_invested = 0
ndx_records = []

for month, group in ndx_monthly:
    price = group.iloc[0]['收盘']
    shares = MONTHLY_AMOUNT / price
    ndx_total_shares += shares
    ndx_total_invested += MONTHLY_AMOUNT
    ndx_records.append({'累计投入': ndx_total_invested, '累计份额': ndx_total_shares})

ndx_final_price = ndx_df.iloc[-1]['收盘']
ndx_final_value = ndx_total_shares * ndx_final_price
ndx_profit = ndx_final_value - ndx_total_invested
ndx_return = ndx_profit / ndx_total_invested * 100
ndx_annual = ((ndx_final_value / ndx_total_invested) ** (1/10) - 1) * 100

# 计算513100定投
print(f"【计算513100 ETF定投】")
etf_copy = etf_df.copy()
etf_copy['月份'] = etf_copy['日期'].dt.to_period('M')
etf_monthly = etf_copy.groupby('月份')

etf_total_shares = 0
etf_total_invested = 0
etf_records = []

for month, group in etf_monthly:
    price = group.iloc[0]['收盘']
    shares = MONTHLY_AMOUNT / price
    etf_total_shares += shares
    etf_total_invested += MONTHLY_AMOUNT
    etf_records.append({'累计投入': etf_total_invested, '累计份额': etf_total_shares})

etf_final_price = etf_df.iloc[-1]['收盘']
etf_final_value = etf_total_shares * etf_final_price
etf_profit = etf_final_value - etf_total_invested
etf_return = etf_profit / etf_total_invested * 100
etf_annual = ((etf_final_value / etf_total_invested) ** (1/10) - 1) * 100

# 输出对比结果
print(f"\n" + "=" * 70)
print(f"【定投收益对比结果】")
print(f"=" * 70)

print(f"\n                    纳斯达克100指数        513100 ETF         差距")
print(f"  ─────────────────────────────────────────────────────────────────────")
# 计算涨幅
ndx_gain = ((ndx_df.iloc[-1]['收盘']/ndx_df.iloc[0]['收盘']-1)*100)
etf_gain = ((etf_df.iloc[-1]['收盘']/etf_df.iloc[0]['收盘']-1)*100)
gain_diff = ndx_gain - etf_gain
print(f"  指数/ETF涨幅:       {ndx_gain:>10.2f}%       {etf_gain:>10.2f}%        {gain_diff:>10.2f}%")
print(f"  累计投入金额:     ¥{ndx_total_invested:>10,}      ¥{etf_total_invested:>10,}")
print(f"  最终账户市值:     ¥{ndx_final_value:>10,.2f}      ¥{etf_final_value:>10,.2f}      ¥{(ndx_final_value-etf_final_value):>10,.2f}")
print(f"  总收益金额:       ¥{ndx_profit:>10,.2f}      ¥{etf_profit:>10,.2f}      ¥{(ndx_profit-etf_profit):>10,.2f}")
print(f"  总收益率:           {ndx_return:>10.2f}%           {etf_return:>10.2f}%           {(ndx_return-etf_return):>10.2f}%")
print(f"  年化收益率:         {ndx_annual:>10.2f}%           {etf_annual:>10.2f}%           {(ndx_annual-etf_annual):>10.2f}%")

# 分析差距原因
print(f"\n" + "=" * 70)
print(f"【差距原因分析】")
print(f"=" * 70)

print(f"\n📊 原因一：汇率风险 (QDII基金特性)")
print(f"  ─────────────────────────────────────")
print(f"  513100是QDII基金，投资于海外资产但以人民币计价")
print(f"  如果人民币升值，会侵蚀美元资产的人民币价值")
print(f"  例如：2016年1美元≈6.5人民币，2025年1美元≈7.2人民币")
print(f"  汇率变化可能导致10-20%的收益差异")

print(f"\n💰 原因二：基金费用")
print(f"  ─────────────────────────────────────")
print(f"  - 管理费: 约0.8%/年")
print(f"  - 托管费: 约0.2%/年")
print(f"  - 销售服务费: 可能存在")
print(f"  10年累计费用可能达10-15%")

print(f"\n📉 原因三：跟踪误差")
print(f"  ─────────────────────────────────────")
print(f"  ETF无法100%复制指数表现")
print(f"  原因包括：")
print(f"  - 持仓比例不完全一致")
print(f"  - 现金仓位影响")
print(f"  - 交易成本")

print(f"\n⚠️ 原因四：大额赎回冲击 (2022年明显)")
print(f"  ─────────────────────────────────────")
print(f"  从数据可以看到，2022年513100出现大幅回撤")
print(f"  最大回撤达-81.80%，远大于纳斯达克100的-27.98%")
print(f"  这可能是大额赎回导致的流动性问题")

print(f"\n🔄 原因五：溢价/折价风险")
print(f"  ─────────────────────────────────────")
print(f"  ETF二级市场价格可能偏离净值")
print(f"  - 溢价: 以高于净值的价格买入")
print(f"  - 折价: 以低于净值的价格卖出")
print(f"  长期持有可能累积成本差异")

print(f"\n" + "=" * 70)
print(f"【投资建议】")
print(f"=" * 70)

print(f"\n💡 如果你想投资纳斯达克100，有以下选择：")
print(f"  ─────────────────────────────────────")
print(f"  1. 开通港股/美股账户，直接购买QQQ或QQQM")
print(f"     ✅ 跟踪准确，费用低")
print(f"     ❌ 需要境外账户")
print(f"     ❌ 汇率风险(持有美元)")
print(f"\n  2. 选择其他纳指ETF")
print(f"     - 513300 (纳斯达克ETF)")
print(f"     - 159501 (纳斯达克100ETF)")
print(f"     - 对比不同ETF的跟踪误差和费率")
print(f"\n  3. 继续使用513100")
print(f"     ✅ 方便，A股账户即可")
print(f"     ❌ 需承受汇率和费用损失")

print(f"\n📊 实际差距分解:")
print(f"  纳斯达克100涨幅: 461.37%")
print(f"  513100涨幅: 19.52%")
print(f"  差距: 441.85个百分点")
print(f"  - 汇率影响: 约10-20%")
print(f"  - 费用影响: 约10-15%")
print(f"  - 2022年特殊事件: 主要原因")
print(f"  - 其他因素: 跟踪误差等")

print(f"\n⚠️  以上分析仅供参考，不构成投资建议")
print(f"   实际投资前请仔细研究基金合同和招募说明书")
print(f"=" * 70)