import akshare as ak
import pandas as pd
import numpy as np
import time

print("=" * 80)
print("全市场ETF月定投收益排行榜")
print("筛选条件: 成立超过5年 | 每月定投¥30,000 | 按年化收益率排序")
print("=" * 80)

MONTHLY_AMOUNT = 30000
MIN_YEARS = 5

def get_all_etfs():
    """获取全市场ETF列表"""
    print(f"\n【获取全市场ETF列表】")
    try:
        etf_list = ak.fund_etf_em()
        print(f"  ✅ 获取到 {len(etf_list)} 只ETF")
        return etf_list
    except Exception as e:
        print(f"  ❌ 获取ETF列表失败: {e}")
        return None

def get_fund_data(fund_code):
    """获取ETF数据"""
    try:
        fund_df = ak.fund_etf_hist_sina(symbol=f"sh{fund_code}")
        fund_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
        fund_df['日期'] = pd.to_datetime(fund_df['日期'])
        fund_df['收盘'] = pd.to_numeric(fund_df['收盘'], errors='coerce')
        fund_df = fund_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
        return fund_df
    except:
        try:
            fund_df = ak.fund_etf_hist_em(symbol=f"{fund_code}")
            if len(fund_df.columns) >= 7:
                fund_df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
            fund_df['日期'] = pd.to_datetime(fund_df['日期'])
            fund_df['收盘'] = pd.to_numeric(fund_df['收盘'], errors='coerce')
            fund_df = fund_df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
            return fund_df
        except:
            return None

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
                
                mask = df.index < idx
                df.loc[mask, '收盘'] = df.loc[mask, '收盘'] * ratio
                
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

def backtest_fund(fund_code, fund_name=""):
    """回测ETF定投收益"""
    fund_df = get_fund_data(fund_code)
    if fund_df is None or len(fund_df) < 100:
        return None
    
    # 检查数据年限
    start_date = fund_df['日期'].min()
    end_date = fund_df['日期'].max()
    years_of_data = (end_date - start_date).days / 365.25
    
    if years_of_data < MIN_YEARS:
        return None
    
    # 修复折算问题
    fund_df = fix_fund_split(fund_df)
    
    # 筛选10年数据
    df = fund_df[(fund_df['日期'] >= '2016-01-01') & (fund_df['日期'] < '2026-01-01')].copy()
    if len(df) < 50:
        return None
    
    df = df.sort_values('日期').reset_index(drop=True)
    df['日收益率'] = df['收盘'].pct_change()
    
    df['月份'] = df['日期'].dt.to_period('M')
    monthly_groups = df.groupby('月份')
    
    total_shares = 0
    total_invested = 0
    
    for month, group in monthly_groups:
        price = group.iloc[0]['收盘']
        shares = MONTHLY_AMOUNT / price
        total_shares += shares
        total_invested += MONTHLY_AMOUNT
    
    final_price = df.iloc[-1]['收盘']
    final_value = total_shares * final_price
    total_profit = final_value - total_invested
    total_return = total_profit / total_invested * 100
    years = len(monthly_groups) / 12
    if years < 1:
        return None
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
        'name': fund_name,
        'start_date': start_date.strftime('%Y-%m-%d'),
        'years_of_data': years_of_data,
        'total_invested': total_invested,
        'final_value': final_value,
        'total_profit': total_profit,
        'total_return': total_return,
        'annual_return': annual_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'data_months': len(monthly_groups)
    }

# 获取全市场ETF列表
etf_list = get_all_etfs()
if etf_list is None:
    print("无法获取ETF列表，程序退出")
    exit()

# 提取ETF代码和名称
etf_codes = []
for _, row in etf_list.iterrows():
    code = str(row['基金代码']).zfill(6)
    name = row.get('基金名称', '')
    etf_codes.append({'code': code, 'name': name})

print(f"\n【开始回测全市场ETF】")
print(f"  待测试ETF数量: {len(etf_codes)}")
print(f"  筛选条件: 成立超过{MIN_YEARS}年")
print(f"  定投金额: ¥{MONTHLY_AMOUNT:,}/月")

results = []
success_count = 0
fail_count = 0

for i, etf in enumerate(etf_codes, 1):
    code = etf['code']
    name = etf['name']
    
    if i % 20 == 0:
        print(f"\n  进度: {i}/{len(etf_codes)} ({success_count}成功, {fail_count}失败)")
    
    try:
        result = backtest_fund(code, name)
        if result:
            results.append(result)
            success_count += 1
        else:
            fail_count += 1
    except Exception as e:
        fail_count += 1

# 按年化收益率排序
results.sort(key=lambda x: x['annual_return'], reverse=True)

# 输出前20名
print(f"\n" + "=" * 80)
print(f"【全市场ETF月定投收益排行榜 - 前20名】")
print(f"=" * 80)

print(f"\n{'排名':<4} {'代码':<8} {'名称':<20} {'成立时间':<12} {'年化收益':<10} {'夏普比率':<10} {'最大回撤':<10}")
print(f"{'─'*4} {'─'*8} {'─'*20} {'─'*12} {'─'*10} {'─'*10} {'─'*10}")

for i, r in enumerate(results[:20], 1):
    print(f"{i:<4} {r['code']:<8} {r['name'][:18]:<20} {r['start_date']:<12} {r['annual_return']:>8.2f}% {r['sharpe_ratio']:>8.2f} {r['max_drawdown']:>8.2f}%")

# 保存完整结果
result_df = pd.DataFrame(results)
result_df.to_csv("/Users/taylor/coder/ETF/all_etf_ranking_result.csv", index=False, encoding='utf-8-sig')
print(f"\n📁 完整排名已保存到: /Users/taylor/coder/ETF/all_etf_ranking_result.csv")
print(f"  成功回测: {success_count} 只ETF")
print(f"  失败/跳过: {fail_count} 只ETF")

print(f"\n" + "=" * 80)
print(f"【结论】")
print(f"  以上结果仅供参考，不构成投资建议")
print(f"  过去表现不代表未来收益")
print(f"=" * 80)