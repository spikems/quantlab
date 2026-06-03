import akshare as ak
import pandas as pd
import sys
from datetime import datetime

print("=" * 70)
print("基金月定投回测分析")
print("支持普通开放式基金和ETF")
print("=" * 70)

# 获取命令行参数
if len(sys.argv) > 1:
    FUND_CODE = sys.argv[1]
else:
    FUND_CODE = "270042"  # 默认值

MONTHLY_AMOUNT = 30000

print(f"\n【回测参数】")
print(f"  基金代码: {FUND_CODE}")
print(f"  定投金额: ¥{MONTHLY_AMOUNT:,}/月")
print(f"  测试周期: 2016年1月 - 2025年12月 (10年)")

# 获取基金数据
print(f"\n【获取基金数据】")
fund_df = None

# 尝试获取基金净值数据
try:
    fund_df = ak.fund_open_fund_info_em(symbol=FUND_CODE, indicator="单位净值走势")
    print(f"  ✅ 使用 fund_open_fund_info_em 获取数据成功")
except Exception as e:
    print(f"  ❌ fund_open_fund_info_em 失败: {e}")
    print(f"  ⚠️ 尝试其他数据源...")
    
    # 尝试新浪接口
    try:
        fund_df = ak.fund_etf_hist_sina(symbol=f"sh{FUND_CODE}")
        fund_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
        print(f"  ✅ 使用 fund_etf_hist_sina 获取数据成功")
    except Exception as e2:
        print(f"  ❌ fund_etf_hist_sina 失败: {e2}")
        print(f"  ⚠️ 尝试东方财富接口...")
        
        # 尝试东方财富接口
        try:
            fund_df = ak.fund_etf_hist_em(symbol=FUND_CODE)
            print(f"  ✅ 使用 fund_etf_hist_em 获取数据成功")
        except Exception as e3:
            print(f"  ❌ fund_etf_hist_em 失败: {e3}")
            print(f"  ❌ 无法获取基金数据")
            sys.exit(1)

# 处理数据
if fund_df is not None:
    # 统一列名处理
    if '净值日期' in fund_df.columns:
        fund_df = fund_df.rename(columns={'净值日期': '日期', '单位净值': '收盘'})
    elif '日期' not in fund_df.columns and len(fund_df.columns) >= 7:
        fund_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
    
    fund_df['日期'] = pd.to_datetime(fund_df['日期'])
    fund_df['收盘'] = pd.to_numeric(fund_df['收盘'], errors='coerce')
    fund_df = fund_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)

    # 筛选10年数据
    df = fund_df[(fund_df['日期'] >= '2016-01-01') & (fund_df['日期'] < '2026-01-01')]

    print(f"\n【数据概览】")
    print(f"  数据起始日期: {df['日期'].min().strftime('%Y-%m-%d')}")
    print(f"  数据结束日期: {df['日期'].max().strftime('%Y-%m-%d')}")
    print(f"  交易日总数: {len(df)}")
    print(f"  期初净值: ¥{df.iloc[0]['收盘']:.4f}")
    print(f"  期末净值: ¥{df.iloc[-1]['收盘']:.4f}")
    print(f"  10年涨幅: {(df.iloc[-1]['收盘'] - df.iloc[0]['收盘']) / df.iloc[0]['收盘'] * 100:.2f}%")

    # 月定投计算
    print(f"\n【月定投计算】")
    df_copy = df.copy()
    df_copy['月份'] = df_copy['日期'].dt.to_period('M')
    monthly_groups = df_copy.groupby('月份')

    records = []
    total_shares = 0
    total_invested = 0

    for month, group in monthly_groups:
        first_day = group.iloc[0]
        price = first_day['收盘']
        date = first_day['日期']
        
        shares = MONTHLY_AMOUNT / price
        total_shares += shares
        total_invested += MONTHLY_AMOUNT
        
        current_value = total_shares * price
        return_rate = (current_value - total_invested) / total_invested * 100 if total_invested > 0 else 0
        
        records.append({
            '日期': date.strftime('%Y-%m-%d'),
            '月份': str(month),
            '净值': price,
            '投入': MONTHLY_AMOUNT,
            '份额': shares,
            '累计份额': total_shares,
            '累计投入': total_invested,
            '当前市值': current_value,
            '收益率': return_rate
        })

    result_df = pd.DataFrame(records)

    # 最终统计
    final_price = df.iloc[-1]['收盘']
    final_value = total_shares * final_price
    total_profit = final_value - total_invested
    total_return = total_profit / total_invested * 100
    annual_return = ((final_value / total_invested) ** (1/10) - 1) * 100

    # 最大回撤计算
    max_drawdown = 0
    max_value = 0
    for idx, row in result_df.iterrows():
        max_value = max(max_value, row['当前市值'])
        drawdown = (row['当前市值'] - max_value) / max_value * 100
        max_drawdown = min(max_drawdown, drawdown)

    print(f"\n" + "=" * 70)
    print(f"【{FUND_CODE} 基金 - 月定投回测结果】")
    print(f"=" * 70)

    print(f"\n📊 收益统计")
    print(f"  ─────────────────────────────────────")
    print(f"  期初净值 (2016-01): ¥{df.iloc[0]['收盘']:.4f}")
    print(f"  期末净值 (2025-12): ¥{final_price:.4f}")
    print(f"  累计投入金额: ¥{total_invested:,.0f}")
    print(f"  最终账户市值: ¥{final_value:,.2f}")
    print(f"  总收益金额: ¥{total_profit:,.2f}")
    print(f"  总收益率: {total_return:.2f}%")
    print(f"  年化收益率: {annual_return:.2f}%")
    print(f"  最大回撤: {max_drawdown:.2f}%")

    # 成本分析
    avg_cost = total_invested / total_shares
    print(f"\n💰 成本分析")
    print(f"  ─────────────────────────────────────")
    print(f"  平均持仓成本: ¥{avg_cost:.4f}")
    print(f"  期末净值: ¥{final_price:.4f}")
    print(f"  盈利空间: ¥{final_price - avg_cost:.4f} ({(final_price - avg_cost)/avg_cost*100:.2f}%)")

    print(f"\n" + "=" * 70)
    print(f"【风险提示】")
    print(f"=" * 70)
    print(f"  ⚠️ 以上回测结果仅供参考，不构成投资建议")
    print(f"  ⚠️ 实际投资需考虑:")
    print(f"     - 申购赎回费用")
    print(f"     - 基金管理费")
    print(f"     - 申购限制")
    print(f"     - 基金净值波动")
    print(f"  ⚠️ 过去表现不代表未来收益")
    print(f"=" * 70)

    # 保存结果到文件
    output_file = f"/Users/taylor/coder/ETF/{FUND_CODE}_fund_backtest_result.csv"
    result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n📁 结果已保存到: {output_file}")

    print(f"\n" + "=" * 70)
    print(f"【使用方法】")
    print(f"  python3 fund_backtest.py 000834    # 回测000834")
    print(f"  python3 fund_backtest.py 001592    # 回测其他基金")
    print(f"=" * 70)