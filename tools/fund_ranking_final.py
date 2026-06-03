import akshare as ak
import pandas as pd
import numpy as np

print("=" * 80)
print("ETF/基金定投收益排行榜 (最终版)")
print("筛选条件: 成立超过5年 | 每月定投¥30,000 | 按年化收益率排序 | 计算夏普率")
print("=" * 80)

FUND_LIST = [
    "513100",  # 纳指ETF
    "513500",  # 中概互联ETF
    "000834",  # 某混合基金
    "270042",  # 某科技基金
    "006373",  # 某新兴消费
    "539002",  # 某新兴成长
    "005698",  # 某创新成长
]

MONTHLY_AMOUNT = 30000

def get_fund_data(fund_code):
    """获取基金数据"""
    try:
        fund_df = ak.fund_open_fund_info_em(symbol=fund_code, indicator="单位净值走势")
        fund_df = fund_df.rename(columns={'净值日期': '日期', '单位净值': '收盘'})
        fund_df['日期'] = pd.to_datetime(fund_df['日期'])
        fund_df['收盘'] = pd.to_numeric(fund_df['收盘'], errors='coerce')
        fund_df = fund_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
        return fund_df, "em"
    except:
        try:
            fund_df = ak.fund_etf_hist_sina(symbol=f"sh{fund_code}")
            fund_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
            fund_df['日期'] = pd.to_datetime(fund_df['日期'])
            fund_df['收盘'] = pd.to_numeric(fund_df['收盘'], errors='coerce')
            fund_df = fund_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
            return fund_df, "sina"
        except:
            return None, None

def fix_fund_split(df):
    """修复基金折算/拆分问题"""
    df = df.copy()
    df['日涨跌幅'] = df['收盘'].pct_change() * 100
    split_days = df[df['日涨跌幅'] < -50]
    
    if len(split_days) > 0:
        for idx, row in split_days.iterrows():
            if idx > 0 and idx < len(df) - 1:
                pre_price = df.iloc[idx-1]['收盘']
                post_price = row['收盘']
                ratio = post_price / pre_price
                
                # 修复：将折算前所有数据（包括折算日）乘以比例
                mask = df.index < idx
                df.loc[mask, '收盘'] = df.loc[mask, '收盘'] * ratio
                
                # 同时修复折算日当天
                df.loc[idx, '收盘'] = (df.iloc[idx-1]['收盘'] + df.iloc[idx+1]['收盘']) / 2
    return df

def calculate_sharpe_ratio(daily_returns, risk_free_rate=0.03):
    """计算夏普比率"""
    if daily_returns is None or len(daily_returns) < 30:
        return 0
    daily_rf = risk_free_rate / 252
    excess_returns = daily_returns - daily_rf
    if excess_returns.std() == 0:
        return 0
    sharpe = np.sqrt(252) * excess_returns.mean() / excess_returns.std()
    return sharpe

def backtest_fund(fund_code, monthly_amount=30000):
    """回测基金定投收益"""
    fund_df, source = get_fund_data(fund_code)
    if fund_df is None or len(fund_df) < 100:
        return None
    
    # 特殊处理513100 ETF
    if fund_code == "513100" and source == "sina":
        fund_df = fix_fund_split(fund_df)
    
    start_date = fund_df['日期'].min()
    end_date = fund_df['日期'].max()
    years_of_data = (end_date - start_date).days / 365.25
    
    if years_of_data < 5:
        return None
    
    df = fund_df[(fund_df['日期'] >= '2016-01-01') & (fund_df['日期'] < '2026-01-01')].copy()
    if len(df) < 100:
        return None
    
    df = df.sort_values('日期').reset_index(drop=True)
    df['日收益率'] = df['收盘'].pct_change()
    
    df['月份'] = df['日期'].dt.to_period('M')
    monthly_groups = df.groupby('月份')
    
    total_shares = 0
    total_invested = 0
    
    for month, group in monthly_groups:
        price = group.iloc[0]['收盘']
        shares = monthly_amount / price
        total_shares += shares
        total_invested += monthly_amount
    
    final_price = df.iloc[-1]['收盘']
    final_value = total_shares * final_price
    total_profit = final_value - total_invested
    total_return = total_profit / total_invested * 100
    years = 10
    annual_return = ((final_value / total_invested) ** (1/years) - 1) * 100
    
    daily_returns = df['日收益率'].dropna()
    sharpe_ratio = calculate_sharpe_ratio(daily_returns)
    
    max_drawdown = 0
    max_value = 0
    for idx, row in df.iterrows():
        current_value = total_shares * row['收盘']
        max_value = max(max_value, current_value)
        drawdown = (current_value - max_value) / max_value * 100
        max_drawdown = min(max_drawdown, drawdown)
    
    return {
        'code': fund_code,
        'start_date': start_date.strftime('%Y-%m-%d'),
        'years_of_data': years_of_data,
        'total_invested': total_invested,
        'final_value': final_value,
        'total_profit': total_profit,
        'total_return': total_return,
        'annual_return': annual_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
    }

print(f"\n【正在回测基金】")
results = []

for fund_code in FUND_LIST:
    print(f"  正在回测 {fund_code}...", end=" ")
    result = backtest_fund(fund_code)
    if result:
        results.append(result)
        print(f"✅ 年化{result['annual_return']:.2f}% 夏普率{result['sharpe_ratio']:.2f}")
    else:
        print(f"❌ 数据不足5年或获取失败")

results.sort(key=lambda x: x['annual_return'], reverse=True)

print(f"\n" + "=" * 80)
print(f"【月定投¥30,000 | 年化收益前5名 | 成立超过5年】")
print(f"=" * 80)

print(f"\n{'排名':<4} {'代码':<8} {'成立时间':<12} {'数据年数':<8} {'总收益率':<10} {'年化收益':<10} {'夏普比率':<10} {'最大回撤':<10}")
print(f"{'─'*4} {'─'*8} {'─'*12} {'─'*8} {'─'*10} {'─'*10} {'─'*10} {'─'*10}")

for i, r in enumerate(results[:5], 1):
    print(f"{i:<4} {r['code']:<8} {r['start_date']:<12} {r['years_of_data']:<6.1f}年  {r['total_return']:>8.2f}% {r['annual_return']:>8.2f}% {r['sharpe_ratio']:>8.2f} {r['max_drawdown']:>8.2f}%")

print(f"\n【夏普比率说明】")
print(f"  夏普比率 = (年化收益率 - 无风险利率) / 年化波动率")
print(f"    夏普比率 > 1: 较好")
print(f"    夏普比率 > 2: 很好")
print(f"    夏普比率 > 3: 卓越")

print(f"\n【完整排名】")
print(f"{'排名':<4} {'代码':<8} {'年化收益':<10} {'夏普比率':<10} {'评价'}")
print(f"{'─'*4} {'─'*8} {'─'*10} {'─'*10} {'─'*15}")

for i, r in enumerate(results, 1):
    if r['sharpe_ratio'] > 2:
        level = "卓越"
    elif r['sharpe_ratio'] > 1:
        level = "良好"
    else:
        level = "一般"
    print(f"{i:<4} {r['code']:<8} {r['annual_return']:>8.2f}% {r['sharpe_ratio']:>8.2f} {level}")

result_df = pd.DataFrame(results)
result_df.to_csv("/Users/taylor/coder/ETF/fund_ranking_result.csv", index=False, encoding='utf-8-sig')
print(f"\n📁 完整排名已保存到: /Users/taylor/coder/ETF/fund_ranking_result.csv")

print(f"\n" + "=" * 80)
print(f"【结论】")
print(f"  以上结果仅供参考，不构成投资建议")
print(f"  过去表现不代表未来收益")
print(f"=" * 80)