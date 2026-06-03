"""
三资产组合定投回测：纳斯达克100 + 日经225 + 黄金ETF

功能：
- 每月定投 ¥30,000
- 配置比例：50% 纳指 + 30% 日经 + 20% 黄金
- 只买不卖，长期持有
- 计算年化收益、最大回撤、夏普比率
- 对比不同配置比例

用法：
    python tools/portfolio_3assets_backtest.py
    python tools/portfolio_3assets_backtest.py --amount 10000
    python tools/portfolio_3assets_backtest.py --compare-all
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import akshare as ak
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 配置
MONTHLY_AMOUNT = 30000  # 默认月投金额
START_DATE = "2016-01-01"

# 三个资产
ASSETS = {
    "513100": {"name": "纳指100ETF", "weight": 0.50, "source": "etf"},
    "513880": {"name": "日经225ETF", "weight": 0.30, "source": "etf"},
    "518880": {"name": "黄金ETF", "weight": 0.20, "source": "etf"},
}


def fetch_etf_data(code: str, name: str) -> pd.DataFrame:
    """获取ETF数据 - 尝试多个数据源"""
    print(f"  📡 获取 {code} {name}...")

    # 方法1: 尝试从新浪ETF获取
    try:
        df = ak.fund_etf_hist_sina(symbol=f"sh{code}")
        if df is not None and len(df) > 100:
            df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
            df['日期'] = pd.to_datetime(df['日期'])
            df['收盘'] = pd.to_numeric(df['收盘'], errors='coerce')
            df = df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
            print(f"     ✓ 新浪ETF: {len(df)} 条记录 ({df['日期'].iloc[0].date()} ~ {df['日期'].iloc[-1].date()})")
            return df[['日期', '收盘']].rename(columns={'日期': 'date', '收盘': 'close'})
    except Exception as e:
        pass

    # 方法2: 尝试从东方财富ETF获取
    try:
        df = ak.fund_etf_hist_em(symbol=code)
        if df is not None and len(df) > 100:
            df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额'][:len(df.columns)]
            df['日期'] = pd.to_datetime(df['日期'])
            df['收盘'] = pd.to_numeric(df['收盘'], errors='coerce')
            df = df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
            print(f"     ✓ 东方财富ETF: {len(df)} 条记录 ({df['日期'].iloc[0].date()} ~ {df['日期'].iloc[-1].date()})")
            return df[['日期', '收盘']].rename(columns={'日期': 'date', '收盘': 'close'})
    except Exception as e:
        pass

    # 方法3: 尝试从场外基金获取（部分ETF有联接基金）
    try:
        df = ak.fund_open_fund_info_em(symbol=code, indicator="单位净值走势")
        if df is not None and len(df) > 100:
            df = df.rename(columns={'净值日期': '日期', '单位净值': '收盘'})
            df['日期'] = pd.to_datetime(df['日期'])
            df['收盘'] = pd.to_numeric(df['收盘'], errors='coerce')
            df = df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
            print(f"     ✓ 场外基金: {len(df)} 条记录 ({df['日期'].iloc[0].date()} ~ {df['日期'].iloc[-1].date()})")
            return df[['日期', '收盘']].rename(columns={'日期': 'date', '收盘': 'close'})
    except Exception as e:
        pass

    print(f"     ❌ 无法获取数据")
    return None


def fetch_nasdaq_index() -> pd.DataFrame:
    """获取纳斯达克100指数"""
    print(f"  📡 获取 纳斯达克100指数...")

    # 尝试从缓存获取
    cache_file = Path(__file__).parent.parent / "data" / "cache" / "ndx_index.csv"
    if cache_file.exists():
        try:
            df = pd.read_csv(cache_file, parse_dates=['date'])
            if len(df) > 100:
                print(f"     ✓ 缓存: {len(df)} 条 ({df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()})")
                return df[['date', 'close']]
        except:
            pass

    # 从网上获取
    try:
        df = ak.index_us_stock_sina(symbol=".NDX")
        df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
        df['日期'] = pd.to_datetime(df['日期'])
        df['收盘'] = pd.to_numeric(df['收盘'], errors='coerce')
        df = df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)

        # 缓存
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_file, index=False)

        print(f"     ✓ 在线: {len(df)} 条 ({df['日期'].iloc[0].date()} ~ {df['日期'].iloc[-1].date()})")
        return df[['日期', '收盘']].rename(columns={'日期': 'date', '收盘': 'close'})
    except Exception as e:
        print(f"     ❌ 获取失败: {e}")
        return None


def dca_backtest(df: pd.DataFrame, monthly_cash: float, weights: dict) -> dict:
    """
    月定投回测 - 支持多资产配置

    Args:
        df: 包含 'date' 和 'close' 列的数据框（多资产用merge合并）
        monthly_cash: 每月总投入
        weights: {asset_name: weight}

    Returns:
        回测结果 dict
    """
    if df is None or len(df) < 12:
        return None

    df = df.copy()
    df = df.sort_values("date").reset_index(drop=True)

    # 按月聚合（取每月第一个交易日）
    df['ym'] = df['date'].dt.to_period('M')
    monthly = df.groupby('ym').first().reset_index()

    if len(monthly) < 12:
        return None

    # 初始化
    shares = {k: 0.0 for k in weights.keys()}
    invested = {k: 0.0 for k in weights.keys()}
    total_invested = 0.0

    # 每月定投
    for _, row in monthly.iterrows():
        for asset, weight in weights.items():
            if asset in row and pd.notna(row[asset]) and row[asset] > 0:
                amount = monthly_cash * weight
                share = amount / row[asset]
                shares[asset] += share
                invested[asset] += amount
                total_invested += amount

    # 计算最终市值
    final_prices = {}
    final_values = {}
    for asset in weights.keys():
        if asset in monthly.iloc[-1]:
            final_prices[asset] = monthly.iloc[-1][asset]
            final_values[asset] = shares[asset] * final_prices[asset]

    final_value = sum(final_values.values())
    total_profit = final_value - total_invested
    total_return = (total_profit / total_invested * 100) if total_invested > 0 else 0

    # 年化收益
    years = len(monthly) / 12
    cagr = ((final_value / total_invested) ** (1 / years) - 1) * 100 if total_invested > 0 and years > 0 else 0

    # 计算组合的日收益率序列（用于夏普和回撤）
    daily_values = []
    for _, row in monthly.iterrows():
        day_value = sum(shares.get(a, 0) * row[a] for a in weights.keys() if a in row)
        daily_values.append(day_value)

    # 最大回撤
    peak = pd.Series(daily_values).cummax()
    drawdown = (pd.Series(daily_values) / peak - 1)
    max_dd = drawdown.min() * 100

    # 夏普比率（假设无风险利率3%）
    returns = pd.Series(daily_values).pct_change().dropna()
    if len(returns) > 1 and returns.std() > 0:
        sharpe = (returns.mean() * 12 - 0.03) / (returns.std() * np.sqrt(12))
    else:
        sharpe = 0

    return {
        "months": len(monthly),
        "years": round(years, 1),
        "start": monthly['date'].iloc[0].strftime('%Y-%m'),
        "end": monthly['date'].iloc[-1].strftime('%Y-%m'),
        "total_invested": round(total_invested, 0),
        "final_value": round(final_value, 0),
        "total_profit": round(total_profit, 0),
        "total_return": round(total_return, 1),
        "cagr": round(cagr, 1),
        "max_dd": round(max_dd, 1),
        "sharpe": round(sharpe, 2),
        "daily_values": daily_values,
    }


def single_asset_backtest(df: pd.DataFrame, monthly_cash: float) -> dict:
    """单资产定投回测 - 列名统一为 close"""
    if df is None or len(df) < 12:
        return None

    # 确保有 date 和 close 列
    df = df.copy()
    if 'date' not in df.columns or 'close' not in df.columns:
        # 尝试找到价格列
        price_col = [c for c in df.columns if c != 'date'][0]
        df = df.rename(columns={price_col: 'close'})

    df = df.sort_values("date").reset_index(drop=True)
    df['ym'] = df['date'].dt.to_period('M')
    monthly = df.groupby('ym').first().reset_index()

    total_shares = 0.0
    total_invested = 0.0

    for _, row in monthly.iterrows():
        if row['close'] > 0:
            share = monthly_cash / row['close']
            total_shares += share
            total_invested += monthly_cash

    final_price = monthly.iloc[-1]['close']
    final_value = total_shares * final_price
    years = len(monthly) / 12
    cagr = ((final_value / total_invested) ** (1 / years) - 1) * 100 if total_invested > 0 and years > 0 else 0

    # 回撤
    daily_values = []
    cumulative = 0
    for _, row in monthly.iterrows():
        cumulative += monthly_cash
        daily_values.append(total_shares * row['close'])

    peak = pd.Series(daily_values).cummax()
    drawdown = (pd.Series(daily_values) / peak - 1)
    max_dd = drawdown.min() * 100

    return {
        "total_invested": round(total_invested, 0),
        "final_value": round(final_value, 0),
        "cagr": round(cagr, 1),
        "max_dd": round(max_dd, 1),
    }


def print_report(result: dict, name: str):
    """���印回测报告"""
    print(f"\n{'=' * 60}")
    print(f"📊 {name}")
    print(f"{'=' * 60}")
    print(f"  回测区间: {result['start']} ~ {result['end']} ({result['years']}年)")
    print(f"  累计投入: ¥{result['total_invested']:,.0f}")
    print(f"  期末市值: ¥{result['final_value']:,.0f}")
    print(f"  累计收益: ¥{result['total_profit']:,.0f} ({result['total_return']:.1f}%)")
    print(f"  年化收益: {result['cagr']:.1f}%")
    print(f"  最大回撤: {result['max_dd']:.1f}%")
    print(f"  夏普比率: {result['sharpe']:.2f}")


def main():
    parser = argparse.ArgumentParser(description="三资产组合定投回测")
    parser.add_argument("--amount", type=float, default=MONTHLY_AMOUNT, help=f"每月投入金额 (默认 {MONTHLY_AMOUNT})")
    parser.add_argument("--compare-all", action="store_true", help="对比所有配置比例")
    parser.add_argument("--start", type=str, default=START_DATE, help="开始日期")
    args = parser.parse_args()

    print(f"\n{'=' * 70}")
    print(f"📈 三资产组合定投回测: 纳指100 + 日经225 + 黄金ETF")
    print(f"{'=' * 70}")
    print(f"  每月投入: ¥{args.amount:,}")
    print(f"  开始日期: {args.start}")

    # 获取数据
    print(f"\n【获取数据】")

    # 1. 纳斯达克100指数
    ndx_df = fetch_nasdaq_index()
    if ndx_df is None:
        print("❌ 无法获取纳斯达克数据")
        return

    # 2. 日经225 ETF
    nikkei_df = fetch_etf_data("513880", "日经225ETF")

    # 3. 黄金ETF
    gold_df = fetch_etf_data("518880", "黄金ETF")

    # 合并数据（按日期）
    print(f"\n【合并数据】")

    # 重命名列以便合并
    ndx_df = ndx_df.rename(columns={'close': 'nasdaq', 'date': 'date'})
    ndx_df = ndx_df[ndx_df['date'] >= args.start]

    if nikkei_df is not None:
        nikkei_df = nikkei_df.rename(columns={'close': 'nikkei', 'date': 'date'})
        nikkei_df = nikkei_df[nikkei_df['date'] >= args.start]

    if gold_df is not None:
        gold_df = gold_df.rename(columns={'close': 'gold', 'date': 'date'})
        gold_df = gold_df[gold_df['date'] >= args.start]

    # 合并
    merged = ndx_df[['date', 'nasdaq']]
    if nikkei_df is not None:
        merged = merged.merge(nikkei_df, on='date', how='inner')
    if gold_df is not None:
        merged = merged.merge(gold_df, on='date', how='inner')

    merged = merged.sort_values('date').reset_index(drop=True)
    print(f"  合并后数据: {len(merged)} 个月 ({merged['date'].iloc[0].strftime('%Y-%m')} ~ {merged['date'].iloc[-1].strftime('%Y-%m')})")

    if len(merged) < 12:
        print("❌ 数据不足，无法回测")
        return

    # 检查可用资产
    available_assets = []
    if 'nasdaq' in merged.columns and merged['nasdaq'].notna().sum() > 12:
        available_assets.append('nasdaq')
    if 'nikkei' in merged.columns and merged['nikkei'].notna().sum() > 12:
        available_assets.append('nikkei')
    if 'gold' in merged.columns and merged['gold'].notna().sum() > 12:
        available_assets.append('gold')

    print(f"  可用资产: {available_assets}")

    if len(available_assets) < 2:
        print("❌ 可用资产不足2个，无法做组合回测")
        return

    # 单资产回测
    print(f"\n【单资产回测】")
    single_results = {}
    for asset in available_assets:
        asset_df = merged[['date', asset]].dropna()
        result = single_asset_backtest(asset_df, args.amount)
        if result:
            single_results[asset] = result
            name = {"nasdaq": "纳指100", "nikkei": "日经225", "gold": "黄金ETF"}[asset]
            print(f"  {name}: 年化 {result['cagr']:+.1f}%, 最大回撤 {result['max_dd']:.1f}%")

    # 组合回测 - 进攻型 (50:30:20)
    print(f"\n【组合回测 - 进攻型 50:30:20】")

    weights = {}
    for asset in available_assets:
        if asset == 'nasdaq':
            weights[asset] = 0.50
        elif asset == 'nikkei':
            weights[asset] = 0.30
        elif asset == 'gold':
            weights[asset] = 0.20

    # 归一化权重
    total_weight = sum(weights.values())
    weights = {k: v/total_weight for k, v in weights.items()}

    result = dca_backtest(merged, args.amount, weights)
    if result:
        print_report(result, "三资产组合 (进攻型 50:30:20)")

    # 对比其他配置
    if args.compare_all:
        print(f"\n{'=' * 70}")
        print(f"📊 不同配置比例对比")
        print(f"{'=' * 70}")

        configs = [
            ("进攻型 50:30:20", {'nasdaq': 0.50, 'nikkei': 0.30, 'gold': 0.20}),
            ("均衡型 40:30:30", {'nasdaq': 0.40, 'nikkei': 0.30, 'gold': 0.30}),
            ("保守型 30:30:40", {'nasdaq': 0.30, 'nikkei': 0.30, 'gold': 0.40}),
            ("纳指为主 60:25:15", {'nasdaq': 0.60, 'nikkei': 0.25, 'gold': 0.15}),
            ("等权 33:33:34", {'nasdaq': 0.33, 'nikkei': 0.33, 'gold': 0.34}),
        ]

        print(f"\n{'配置':<20} {'年化收益':>10} {'最大回撤':>10} {'夏普':>8}")
        print(f"{'-' * 50}")

        for name, w in configs:
            # 只用可用的资产
            available_weights = {k: v for k, v in w.items() if k in available_assets}
            if sum(available_weights.values()) > 0:
                available_weights = {k: v/sum(available_weights.values()) for k, v in available_weights.items()}
                r = dca_backtest(merged, args.amount, available_weights)
                if r:
                    print(f"{name:<20} {r['cagr']:>+9.1f}% {r['max_dd']:>9.1f}% {r['sharpe']:>7.2f}")

    print(f"\n{'=' * 70}")
    print(f"✅ 回测完成")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()