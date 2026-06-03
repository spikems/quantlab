"""
全市场基金月度 Top-10 轮动策略回测

从 ~15,000 只公募基金中每月选出 Top-10，等权配置，复利滚动。
目标: 年化 15%+ | 最大回撤 ≤ 30% | 月投 3 万 | 3 年周期

用法:
    python strategies/fund_rotation_backtest.py              # 完整回测
    python strategies/fund_rotation_backtest.py --mode quick # 快速验证(仅筛池)
    python strategies/fund_rotation_backtest.py --mode sweep # 参数扫描
"""
import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import copy
from typing import Dict, Optional
from datetime import datetime

import pandas as pd
import numpy as np

from config import (
    FUND_ROTATION, MONTHLY_AMOUNT, RISK_FREE_RATE,
    BACKTEST_START_DATE, BACKTEST_END_DATE,
    MONTHLY_REQUEST_DELAY, VERBOSE,
)
from lib import data_fetcher
from lib.fund_universe import (
    build_eligible_universe, get_fund_type_map, get_fund_name_map,
)
from lib.fund_scoring import (
    score_funds_monthly, score_absolute_momentum, score_multi_timeframe,
    score_trend_following, score_inflection_reversion,
    classify_all_funds,
)
from lib.fund_rotation_engine import run_fund_rotation

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
NAV_CACHE_DIR = CACHE_DIR / "fund_nav"
NAV_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 以当前日期为回测终点（实盘视角），或固定日期
ROTATION_START = "2016-01-01"
ROTATION_END = "2026-05-01"


# ============================================================================
# NAV 数据缓存
# ============================================================================

def fetch_nav_cache(
    codes: list,
    force_refresh: bool = False,
    max_funds: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """
    批量获取基金净值历史并缓存到 CSV。

    Args:
        codes: 基金代码列表
        force_refresh: True 强制重新拉取所有
        max_funds: 限制拉取数量（调试用）

    Returns:
        {code: DataFrame(净值日期, 单位净值, 日增长率)}
    """
    import akshare as ak

    nav_cache: Dict[str, pd.DataFrame] = {}

    # 先加载已缓存的
    for code in codes:
        cache_file = NAV_CACHE_DIR / f"{code}.csv"
        if cache_file.exists() and not force_refresh:
            try:
                df = pd.read_csv(cache_file)
                if len(df) >= 100:
                    nav_cache[code] = df
            except Exception:
                pass

    # 需要拉取的
    missing = [c for c in codes if c not in nav_cache]
    if max_funds:
        missing = missing[:max_funds]

    if not missing:
        print(f"[nav_cache] 全部 {len(codes)} 只基金已缓存")
        return nav_cache

    print(f"[nav_cache] 需拉取 {len(missing)} 只基金净值 (已缓存 {len(codes) - len(missing)} 只)")
    n_fetched = 0
    n_failed = 0

    for i, code in enumerate(missing):
        try:
            df = ak.fund_open_fund_info_em(symbol=code, indicator="单位净值走势")
            if df is not None and len(df) >= 50:
                df.to_csv(NAV_CACHE_DIR / f"{code}.csv", index=False)
                nav_cache[code] = df
                n_fetched += 1
            else:
                n_failed += 1
        except Exception:
            n_failed += 1

        # 进度
        if (i + 1) % 50 == 0 or i == len(missing) - 1:
            print(f"  ... {i + 1}/{len(missing)} (成功 {n_fetched}, 失败 {n_failed})")

        time.sleep(MONTHLY_REQUEST_DELAY)

    print(f"[nav_cache] 拉取完成: {n_fetched} 成功, {n_failed} 失败, 共 {len(nav_cache)} 只可用")
    return nav_cache


# ============================================================================
# 基准策略
# ============================================================================

def run_baseline_nasdaq_dca(
    start_date: str, end_date: str, monthly_amount: float,
) -> Dict:
    """基准 A: 纯纳指定投 (000834 大成纳斯达克100A)"""
    from lib.backtest_engine import backtest_fund
    result = backtest_fund(
        "000834", "大成纳斯达克100A",
        monthly_amount=monthly_amount,
    )
    if result:
        return {
            "name": "纳指定投 (000834)",
            "annual_return_pct": result.get("annual_return", 0),
            "max_drawdown_pct": result.get("max_drawdown", 0),
            "total_return_pct": result.get("total_return", 0),
            "sharpe_ratio": result.get("sharpe_ratio", 0),
        }
    return {"name": "纳指定投 (000834)", "error": "数据不足"}


def run_baseline_equal_basket(
    nav_cache: Dict[str, pd.DataFrame],
    start_date: str, end_date: str, monthly_amount: float, top_n: int,
) -> Dict:
    """基准 B: 等权买入所有合格基金（不轮动）"""
    if len(nav_cache) == 0:
        return {"name": "等权篮子", "error": "无数据"}

    # 用引擎的等权逻辑：始终持有前 top_n 只基金（按代码排序固定），不轮动
    fixed_codes = sorted(nav_cache.keys())[:top_n]

    # 简化为：每月等额定投到固定基金池
    from lib.fund_rotation_engine import _get_rebalance_dates, _get_nav_on_or_after, _get_nav_before_or_on

    rebalance_dates = _get_rebalance_dates(nav_cache, start_date, end_date)
    if len(rebalance_dates) < 2:
        return {"name": "等权篮子", "error": "调仓日不足"}

    holdings: Dict[str, float] = {}
    total_invested = 0.0
    value_curve = []
    monthly_rets = []

    for i in range(len(rebalance_dates) - 1):
        buy_date = rebalance_dates[i]
        sell_date = rebalance_dates[i + 1]

        per_fund = monthly_amount / len(fixed_codes)
        total_invested += monthly_amount

        for code in fixed_codes:
            px = _get_nav_on_or_after(nav_cache.get(code, pd.DataFrame()), buy_date)
            if px and px > 0:
                shares = (per_fund * 0.9985) / px  # 扣除申购费
                holdings[code] = holdings.get(code, 0) + shares

        # 月末估值
        port_value = 0.0
        for code, shares in holdings.items():
            px_end = _get_nav_before_or_on(nav_cache.get(code, pd.DataFrame()), sell_date)
            if px_end:
                port_value += shares * px_end

        value_curve.append(port_value)
        prev_v = value_curve[-2] if len(value_curve) > 1 else total_invested - monthly_amount
        m_ret = (port_value - prev_v - monthly_amount) / (prev_v + 0.5 * monthly_amount) if prev_v > 0 else 0
        monthly_rets.append(m_ret)

    if len(value_curve) < 2:
        return {"name": "等权篮子", "error": "数据不足"}

    from lib import indicators
    cumulative = value_curve[-1] / total_invested if total_invested > 0 else 1
    n_years = len(value_curve) / 12.0
    annual_ret = (cumulative ** (1 / n_years) - 1) if n_years > 0 else 0
    max_dd = indicators.calculate_max_drawdown(pd.Series(value_curve))
    sharpe = indicators.calculate_sharpe_ratio(pd.Series(monthly_rets), risk_free_rate=RISK_FREE_RATE, periods=12)

    return {
        "name": f"等权篮子 ({len(fixed_codes)}只固定)",
        "annual_return_pct": round(annual_ret * 100, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "total_return_pct": round((cumulative - 1) * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
    }


# ============================================================================
# 主入口
# ============================================================================

def run_full_backtest(top_n: int = 10, verbose: bool = True):
    """完整回测：选池 → 拉净值 → 跑轮动 → 输出报告"""
    freq = FUND_ROTATION.get("rebalance_frequency", "monthly")
    freq_label = {"monthly": "月度", "quarterly": "季度", "annual": "年度"}[freq]
    top_n_config = FUND_ROTATION.get("top_n", top_n)
    print("=" * 70)
    print(f"  全市场基金 {freq_label} Top-{top_n_config} 轮动策略回测")
    print("=" * 70)
    print(f"  回测区间: {ROTATION_START} → {ROTATION_END}")
    max_dd = FUND_ROTATION.get("max_drawdown_limit", 0.35)
    print(f"  月投入: ¥{MONTHLY_AMOUNT:,.0f} | 目标年化: 15%+ | 最大回撤: ≤{max_dd*100:.0f}%")
    print()

    # Step 1: 构建合格基金池
    print("─" * 50)
    print("Phase 1: 构建合格基金池")
    print("─" * 50)
    eligible_codes = build_eligible_universe()
    if not eligible_codes:
        print("[ERROR] 合格基金池为空，检查 akshare 数据源")
        return
    print(f"合格基金池: {len(eligible_codes)} 只\n")

    # Step 2: 拉取净值历史
    print("─" * 50)
    print("Phase 2: 获取基金净值历史")
    print("─" * 50)
    nav_cache = fetch_nav_cache(eligible_codes)
    print(f"净值缓存: {len(nav_cache)} 只可用\n")

    # Step 3: 获取类型 & 名称映射
    type_map = get_fund_type_map(list(nav_cache.keys()))
    name_map = get_fund_name_map(list(nav_cache.keys()))
    print(f"类型映射: {len(type_map)} 只, 名称映射: {len(name_map)} 只")

    # 赛道分类 (用于分散约束)
    sector_map = {}
    if FUND_ROTATION.get("sector_diversify", False) and name_map:
        sector_map = classify_all_funds(name_map)
        sector_names = set(sector_map.values())
        print(f", 赛道分类: {len(sector_names)} 个赛道\n")

    # Step 3b: QDII-only 模式过滤
    if FUND_ROTATION.get("qdii_only_mode"):
        from lib.fund_rotation_engine import _is_overseas_fund
        # 排除中国/香港主题基金 (恒生/中概/中国/香港/教育等)
        china_hk_patterns = ["恒生", "中概", "中国互联", "香港", "教育ETF", "中国新经济", "亚洲精选"]
        qdii_codes = []
        for c in nav_cache:
            if _is_overseas_fund(c, type_map):
                name = name_map.get(c, "")
                if not any(p in name for p in china_hk_patterns):
                    qdii_codes.append(c)
        nav_cache = {c: nav_cache[c] for c in qdii_codes}
        print(f"QDII-only 模式: {len(nav_cache)} 只海外基金 (排除中国/香港主题)\n")

    # Step 4: 运行轮动回测
    print("─" * 50)
    freq_cn = {"monthly": "月度", "quarterly": "季度", "annual": "年度"}.get(freq, freq)
    print(f"Phase 3: 运行{freq_cn}轮动回测")
    print("─" * 50)

    # 选择打分函数
    scoring_mode = FUND_ROTATION.get("scoring_mode", "cross_sectional")
    if scoring_mode == "trend_following":
        ma_m = FUND_ROTATION.get("trend_ma_months", 10)
        def scoring_fn(eligible, as_of):
            return score_trend_following(eligible, as_of, ma_months=ma_m)
        print(f"打分模式: 趋势跟踪 (MA={ma_m}m crossover)")
    elif scoring_mode == "multi_timeframe":
        from lib.fund_scoring import score_multi_timeframe
        tfs = FUND_ROTATION.get("multi_timeframe_periods", (6, 12, 24))
        gate_m = FUND_ROTATION.get("abs_momentum_gate_months", 0)
        def scoring_fn(eligible, as_of):
            return score_multi_timeframe(eligible, as_of,
                                         timeframes=tfs,
                                         gate_months=gate_m)
        print(f"打分模式: 多时间框架动量 (timeframes={tfs}, gate={gate_m}m)")
    elif scoring_mode == "absolute_momentum":
        gate_m = FUND_ROTATION.get("abs_momentum_gate_months", 12)
        score_m = FUND_ROTATION.get("abs_momentum_score_months", 6)
        sec_gate_m = FUND_ROTATION.get("abs_momentum_secondary_gate_6m", 6)
        sec_thresh = FUND_ROTATION.get("abs_momentum_secondary_threshold", 0.05)
        def scoring_fn(eligible, as_of):
            return score_absolute_momentum(eligible, as_of,
                                           gate_months=gate_m, score_months=score_m,
                                           secondary_gate_months=sec_gate_m,
                                           secondary_gate_threshold=sec_thresh)
        print(f"打分模式: 绝对动量双门槛 (主={gate_m}m>0, 副={sec_gate_m}m>{sec_thresh*100:.0f}%, score={score_m}m)")
    elif scoring_mode == "inflection_reversion":
        use_theme = FUND_ROTATION.get("inflection_use_theme_bonus", False)
        use_dynamic = FUND_ROTATION.get("inflection_dynamic_themes", False)
        themes = FUND_ROTATION.get("inflection_hot_themes", [])
        def scoring_fn(eligible, as_of):
            return score_inflection_reversion(
                eligible, as_of,
                name_map=name_map,
                short_w6=FUND_ROTATION.get("inflection_short_weight_6m", 0.5),
                short_w12=FUND_ROTATION.get("inflection_short_weight_12m", 0.3),
                reversion_w24=FUND_ROTATION.get("inflection_reversion_weight_24m", 0.1),
                reversion_w36=FUND_ROTATION.get("inflection_reversion_weight_36m", 0.2),
                hot_themes=themes,
                use_theme_bonus=use_theme,
                dynamic_theme_detection=use_dynamic,
                theme_top_n=FUND_ROTATION.get("inflection_theme_top_n", 3),
                theme_bonus=FUND_ROTATION.get("inflection_theme_bonus", 0.05),
                min_history_months=FUND_ROTATION.get("min_history_months", 48),
            )
        print(f"打分模式: 拐点反转 (short 6m/12m + mean-reversion 24m/36m)")
        print(f"  主题加分: {'动态检测' if use_dynamic else ('静态' if use_theme else '关闭')}")
    else:
        scoring_fn = score_funds_monthly
        print(f"打分模式: 横截面多因子")

    result = run_fund_rotation(
        nav_cache=nav_cache,
        scoring_fn=scoring_fn,
        start_date=ROTATION_START,
        end_date=ROTATION_END,
        top_n=None,  # use config value
        type_map=type_map,
        name_map=name_map,
        sector_map=sector_map,
        verbose=verbose,
    )

    if "error" in result:
        print(f"[ERROR] {result['error']}")
        return

    summary = result["summary"]

    # Step 5: 打印结果
    print()
    print("=" * 70)
    print("  回测结果")
    print("=" * 70)
    freq_label = {"annual": "年", "quarterly": "季", "monthly": "月"}.get(freq, "期")
    freq_label2 = {"annual": "年", "quarterly": "季", "monthly": "月"}.get(freq, "期")
    print(f"  总投入:        ¥{summary['total_invested']:,.0f}")
    print(f"  最终市值:      ¥{summary['final_value']:,.0f}")
    print(f"  总收益:        {summary['total_return_pct']}%")
    print(f"  年化收益(IRR): {summary['annual_return_pct']}%")
    print(f"  夏普比率:      {summary['sharpe_ratio']}")
    print(f"  索提诺比率:    {summary['sortino_ratio']}")
    print(f"  卡尔玛比率:    {summary['calmar_ratio']}")
    print(f"  最大回撤:      {summary['max_drawdown_pct']}%")
    print(f"  {freq_label}胜率:        {summary['hit_rate_pct']}%")
    print(f"  {freq_label}均换手率:    {summary['avg_turnover_pct']}%")
    print(f"  回撤触发次数:  {summary['drawdown_breach_events']}")
    print(f"  预估交易成本:  ¥{summary['total_commission']:,.0f}")
    print(f"  回测期数:      {summary['n_periods']} {freq_label2} ({summary['n_years']} 年)")
    print()
    print("  逐年收益:")
    for y, v in summary.get("annual_returns", {}).items():
        bar = "█" * max(0, int(v / 2)) if v > 0 else "░" * max(0, int(abs(v) / 2))
        print(f"    {y}: {v:+.1f}% {bar}")

    # Step 6: 基准对比
    print()
    print("─" * 50)
    print("Phase 4: 基准对比")
    print("─" * 50)

    benchmarks = []

    print("  基准 A: 纯纳指定投...")
    b_a = run_baseline_nasdaq_dca(ROTATION_START, ROTATION_END, MONTHLY_AMOUNT)
    benchmarks.append(b_a)

    print("  基准 B: 等权篮子...")
    b_b = run_baseline_equal_basket(nav_cache, ROTATION_START, ROTATION_END, MONTHLY_AMOUNT, top_n)
    benchmarks.append(b_b)

    print()
    print(f"  {'策略':<30} {'年化收益':>10} {'最大回撤':>10} {'夏普':>8} {'总收益':>10}")
    print(f"  {'─'*30} {'─'*10} {'─'*10} {'─'*8} {'─'*10}")
    print(f"  {'【轮动 Top-{}】'.format(top_n_config):<30} {summary['annual_return_pct']:>9.1f}% {summary['max_drawdown_pct']:>9.1f}% {summary['sharpe_ratio']:>7.3f} {summary['total_return_pct']:>9.1f}%")
    for b in benchmarks:
        if "error" in b:
            print(f"  {b['name']:<30} {'(数据不足)':>10}")
        else:
            print(f"  {b['name']:<30} {b['annual_return_pct']:>9.1f}% {b['max_drawdown_pct']:>9.1f}% {b['sharpe_ratio']:>7.3f} {b['total_return_pct']:>9.1f}%")

    # Step 7: 保存月度记录
    output_file = Path(__file__).parent.parent / "data" / "results" / "fund_rotation_result.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result["monthly_records"]).to_csv(output_file, index=False)
    print(f"\n月度记录已保存: {output_file}")

    # Step 8: 生成 pyfolio 可视化报告
    try:
        import matplotlib
        matplotlib.use('Agg')
        matplotlib.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS']
        matplotlib.rcParams['axes.unicode_minus'] = False
        import matplotlib.pyplot as plt
        import pyfolio as pf

        records = pd.DataFrame(result["monthly_records"])
        returns = pd.Series(records["monthly_return"].values,
                            index=pd.to_datetime(records["month"]))

        # 从 value_curve 构建净值
        value_curve = pd.Series(result["value_curve"],
                                index=pd.to_datetime(records["month"]))

        print(f"\n{'='*60}")
        print(f"  回测可视化报告")
        print(f"{'='*60}")

        fig = plt.figure(figsize=(16, 20))

        # 1. 净值曲线 + 回撤
        gs = fig.add_gridspec(4, 2)

        ax1 = fig.add_subplot(gs[0, :])
        (value_curve / value_curve.iloc[0]).plot(ax=ax1, lw=2, color='navy')
        ax1.set_title('策略净值曲线 (归一化)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('净值')
        ax1.grid(True, alpha=0.3)

        ax2 = fig.add_subplot(gs[1, :])
        dd_series = value_curve / value_curve.cummax() - 1
        dd_series.plot(ax=ax2, lw=1.5, color='red', label='回撤')
        ax2.fill_between(dd_series.index, dd_series.values, 0, alpha=0.3, color='red')
        ax2.set_title('回撤曲线', fontsize=14, fontweight='bold')
        ax2.set_ylabel('回撤')
        ax2.grid(True, alpha=0.3)

        # 2. 季度收益柱状图
        ax3 = fig.add_subplot(gs[2, 0])
        colors = ['green' if r > 0 else 'red' for r in returns.values]
        bars = ax3.bar(range(len(returns)), returns.values * 100, color=colors, width=0.6)
        ax3.set_title('各季度收益率', fontsize=12, fontweight='bold')
        ax3.set_ylabel('收益率 (%)')
        ax3.set_xticks(range(len(returns)))
        ax3.set_xticklabels(records['month'].values, rotation=90, fontsize=6)
        ax3.grid(True, alpha=0.3, axis='y')

        # 3. 收益率分布直方图
        ax4 = fig.add_subplot(gs[2, 1])
        ax4.hist(returns.values * 100, bins=15, color='steelblue', edgecolor='white', alpha=0.7)
        ax4.axvline(returns.mean() * 100, color='red', linestyle='--', lw=2, label=f'均值 {returns.mean()*100:.1f}%')
        ax4.set_title('季度收益率分布', fontsize=12, fontweight='bold')
        ax4.set_xlabel('收益率 (%)')
        ax4.set_ylabel('频数')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 4. 关键指标汇总
        ax5 = fig.add_subplot(gs[3, :])
        ax5.axis('off')
        metrics_text = f"""
        📊 策略绩效总览  |  区间 {records['month'].iloc[0]} ~ {records['month'].iloc[-1]}

        年化收益: {summary['annual_return_pct']:+.1f}%     最大回撤: {summary['max_drawdown_pct']:.1f}%     卡尔玛: {summary['calmar_ratio']:.3f}
        夏普比率: {summary['sharpe_ratio']:.3f}     索提诺: {summary['sortino_ratio']:.3f}     季胜率: {summary['hit_rate_pct']:.1f}%
        最终市值: ¥{summary['final_value']:,.0f}     总投入: ¥{summary['total_invested']:,.0f}     总收益: {summary['total_return_pct']:.1f}%
        """
        ax5.text(0.5, 0.5, metrics_text, transform=ax5.transAxes, fontsize=12,
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightsteelblue', alpha=0.4))

        fig.tight_layout(pad=2)
        chart_path = Path(__file__).parent.parent / "data" / "results" / "backtest_chart.png"
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✅ 图表已保存: {chart_path}")

        # 5. pyfolio 简易指标（手动计算，避开 numpy 兼容性 bug）
        print(f"\n  pyfolio 标准指标:")
        cum_ret = (1 + returns).cumprod().iloc[-1]
        ann_ret = (1 + returns.mean()) ** 4 - 1
        vol = returns.std() * np.sqrt(4)
        sharpe = (ann_ret - RISK_FREE_RATE) / vol if vol > 0 else 0
        downside = returns[returns < 0]
        sortino = (ann_ret - RISK_FREE_RATE) / (downside.std() * np.sqrt(4)) if len(downside) > 0 and downside.std() > 0 else 0
        daily_dd = (value_curve / value_curve.cummax() - 1).min()
        calmar = ann_ret / abs(daily_dd) if daily_dd != 0 else 0
        print(f"    Cumulative Return:  {cum_ret:.2f}")
        print(f"    Annual Return:      {ann_ret:.2%}")
        print(f"    Annual Volatility:  {vol:.2%}")
        print(f"    Sharpe Ratio:       {sharpe:.3f}")
        print(f"    Sortino Ratio:      {sortino:.3f}")
        print(f"    Max Drawdown:       {daily_dd:.2%}")
        print(f"    Calmar Ratio:       {calmar:.3f}")

        # pyfolio 月度收益统计
        print(f"\n  pyfolio 收益分析:")
        print(f"    Best Quarter:  {returns.max():.2%}")
        print(f"    Worst Quarter: {returns.min():.2%}")
        print(f"    Avg Return:    {returns.mean():.2%}")
        print(f"    Gain/loss:     {(returns > 0).sum()}W / {(returns < 0).sum()}L")

        # 季度收益明细
        print(f"\n  季度收益明细:")
        print(f"    {'期间':>10}  {'收益率':>8}  {'累计净值':>8}")
        cum = 1.0
        for _, row in records.iterrows():
            r = row['monthly_return']
            cum *= (1 + r)
            sign = '+' if r > 0 else '-'
            print(f"    {row['month']:>10}  {sign}{abs(r)*100:>6.1f}%  {cum:>7.2f}")

    except ImportError:
        print("\n  pyfolio 未安装: pip install pyfolio")
    except Exception as e:
        print(f"\n  可视化生成失败: {e}")

    return result


def run_quick_check():
    """快速验证：仅执行基金池筛选，不拉取净值"""
    print("快速基金池筛选验证")
    print("=" * 50)
    eligible = build_eligible_universe()
    print(f"\n合格基金池: {len(eligible)} 只")
    if eligible:
        names = get_fund_name_map(eligible)
        types = get_fund_type_map(eligible)
        # 类型分布
        type_counts = {}
        for code in eligible[:200]:  # 采样前 200
            t = types.get(code, "未知")
            type_counts[t] = type_counts.get(t, 0) + 1
        print("\n类型分布 (前200采样):")
        for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"  {t}: {c} 只")
        print("\n示例基金 (前10):")
        for code in eligible[:10]:
            print(f"  {code}  {names.get(code, '?')}  [{types.get(code, '?')}]")


def run_parameter_sweep(sweep_type: str = "sell"):
    """参数敏感性扫描

    Args:
        sweep_type: "sell" — 卖出参数扫描 (min_hold / sell_pct / 频率)
                    "topn" — Top-N 对比扫描
    """
    import copy
    from lib.fund_scoring import score_inflection_reversion

    print("=" * 90)
    print(f"  参数扫描模式: {'卖出参数' if sweep_type == 'sell' else 'Top-N 对比'}")
    print("=" * 90)

    print("\n[Setup] 构建合格基金池...")
    eligible = build_eligible_universe()
    print(f"  合格池: {len(eligible)} 只\n")
    print("[Setup] 获取净值缓存...")
    nav_cache = fetch_nav_cache(eligible)
    type_map = get_fund_type_map(list(nav_cache.keys()))
    name_map = get_fund_name_map(list(nav_cache.keys()))

    sector_map = {}
    if FUND_ROTATION.get("sector_diversify", False) and name_map:
        sector_map = classify_all_funds(name_map)

    def scoring_fn(eligible_codes, as_of):
        return score_inflection_reversion(
            eligible_codes, as_of,
            name_map=name_map,
            short_w6=FUND_ROTATION.get("inflection_short_weight_6m", 0.5),
            short_w12=FUND_ROTATION.get("inflection_short_weight_12m", 0.3),
            reversion_w24=FUND_ROTATION.get("inflection_reversion_weight_24m", 0.1),
            reversion_w36=FUND_ROTATION.get("inflection_reversion_weight_36m", 0.3),
            hot_themes=FUND_ROTATION.get("inflection_hot_themes", []),
            use_theme_bonus=FUND_ROTATION.get("inflection_use_theme_bonus", False),
            dynamic_theme_detection=FUND_ROTATION.get("inflection_dynamic_themes", False),
            theme_top_n=FUND_ROTATION.get("inflection_theme_top_n", 3),
            theme_bonus=FUND_ROTATION.get("inflection_theme_bonus", 0.05),
            min_history_months=FUND_ROTATION.get("min_history_months", 48),
        )

    results = []
    original_config = copy.deepcopy({k: v for k, v in FUND_ROTATION.items()})

    if sweep_type == "sell":
        variants = [
            ("月度/minHold=1/sell<30%", "monthly", 1, 0.30, 0),
            ("月度/minHold=3/sell<30%", "monthly", 3, 0.30, 0),
            ("月度/minHold=1/sell<20%", "monthly", 1, 0.20, 0),
            ("月度/minHold=3/sell<20%", "monthly", 3, 0.20, 0),
            ("季度/minHold=1/sell<30%", "quarterly", 1, 0.30, 0),
            ("季度/minHold=1/sell<20%", "quarterly", 1, 0.20, 0),
        ]
        for label, freq, min_hold, sell_pct, force_elim in variants:
            FUND_ROTATION["rebalance_frequency"] = freq
            FUND_ROTATION["min_hold_months"] = min_hold
            FUND_ROTATION["sell_min_score_percentile"] = sell_pct
            FUND_ROTATION["force_eliminate_count"] = force_elim
            freq_cn = {"monthly": "月", "quarterly": "季"}[freq]
            print(f"\n  --- {label} ---")
            result = run_fund_rotation(
                nav_cache=nav_cache, scoring_fn=scoring_fn,
                start_date=ROTATION_START, end_date=ROTATION_END,
                top_n=None, type_map=type_map, name_map=name_map,
                sector_map=sector_map, verbose=False,
            )
            if "error" not in result:
                s = result["summary"]
                results.append({
                    "参数": label, "年化IRR": f"{s['annual_return_pct']}%",
                    "最大回撤": f"{s['max_drawdown_pct']}%", "夏普": s['sharpe_ratio'],
                    "卡尔玛": s['calmar_ratio'], f"{freq_cn}胜率": f"{s['hit_rate_pct']}%",
                    f"{freq_cn}均换手": f"{s['avg_turnover_pct']}%",
                    "总收益": f"{s['total_return_pct']}%",
                })
    else:
        for top_n in [5, 7, 10]:
            print(f"\n  --- Top-{top_n} ---")
            result = run_fund_rotation(
                nav_cache=nav_cache, scoring_fn=scoring_fn,
                start_date=ROTATION_START, end_date=ROTATION_END,
                top_n=top_n, type_map=type_map, verbose=False,
            )
            if "error" not in result:
                s = result["summary"]
                results.append({
                    "Top-N": top_n, "年化收益": f"{s['annual_return_pct']}%",
                    "最大回撤": f"{s['max_drawdown_pct']}%", "夏普": s['sharpe_ratio'],
                    "换手率": f"{s['avg_turnover_pct']}%", "总收益": f"{s['total_return_pct']}%",
                })

    # Restore config
    for k, v in original_config.items():
        FUND_ROTATION[k] = v

    if results:
        print("\n" + "=" * 90)
        print("  参数扫描结果")
        print("=" * 90)
        df = pd.DataFrame(results)
        print(df.to_string(index=False))
        best = max(results, key=lambda r: float(list(r.values())[1].replace("%", "")))
        print(f"\n  ★ 最优: {list(best.values())[0]} (IRR={list(best.values())[1]})")

    return results


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="全市场基金月度 Top-N 轮动回测")
    parser.add_argument("--mode", choices=["full", "quick", "sweep"], default="full",
                        help="运行模式: full=完整回测, quick=仅筛池验证, sweep=参数扫描")
    parser.add_argument("--top-n", type=int, default=10,
                        help="每月持有基金数 (默认 10)")
    parser.add_argument("--sweep-type", choices=["sell", "topn"], default="sell",
                        help="参数扫描类型: sell=卖出参数, topn=Top-N对比")
    parser.add_argument("--quiet", action="store_true",
                        help="减少输出")
    args = parser.parse_args()

    if args.mode == "quick":
        run_quick_check()
    elif args.mode == "sweep":
        run_parameter_sweep(sweep_type=args.sweep_type)
    else:
        run_full_backtest(top_n=args.top_n, verbose=not args.quiet)
