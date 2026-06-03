"""
阶段二+三：Top-3 ETF 选股策略回测 + 引擎改进对比

每月从 43 只候选 ETF 中选 3 只，等权/加权买入，持有后换仓。
对比所有打分方法 + 灵活调仓/风控参数的效果。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict
import pandas as pd
import numpy as np
from tabulate import tabulate

from config import ETF_CANDIDATE_POOL
from lib.scoring import METHODS, reversal_3m
from lib.portfolio_engine import run_walk_forward

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache" / "etf_pool"
START_DATE = "2019-01-01"
END_DATE = "2026-05-01"
TOP_N = 3
MONTHLY_AMOUNT = 30000
COMMISSION_PCT = 0.0003  # 万3，A股 ETF 单边费率


def load_etf_data() -> tuple:
    """加载所有缓存中的 ETF 数据"""
    etf_data = {}
    etf_names = {}
    for code, name in ETF_CANDIDATE_POOL.items():
        f = CACHE_DIR / f"{code}.csv"
        if not f.exists():
            print(f"  ⚠ {code} {name}: 缓存文件不存在，跳过")
            continue
        df = pd.read_csv(f, parse_dates=['日期'])
        df = df.sort_values('日期').reset_index(drop=True)
        etf_data[code] = df
        etf_names[code] = name
    return etf_data, etf_names


def run_all_methods():
    etf_data, etf_names = load_etf_data()
    print(f"已加载 {len(etf_data)} 只 ETF 数据")
    print(f"回测区间: {START_DATE} → {END_DATE}")
    print(f"每月选 Top {TOP_N}，等权分配 ¥{MONTHLY_AMOUNT:,}\n")

    results = []
    best_result = None  # track the full result of the best method for MWR computation

    for display_name, (key, stype, fn) in METHODS.items():
        print(f"正在运行: {display_name} ({key})...", end=" ", flush=True)
        result = run_walk_forward(
            etf_data=etf_data,
            etf_names=etf_names,
            scoring_fn=fn,
            scoring_type=stype,
            start_date=START_DATE,
            end_date=END_DATE,
            top_n=TOP_N,
            monthly_amount=MONTHLY_AMOUNT,
            min_months=6,
            commission_pct=COMMISSION_PCT,
        )
        if "error" in result:
            print(f"✗ {result['error']}")
            continue

        s = result["summary"]
        print(f"✓ 年化 {s['annual_return_pct']:+.2f}% │ "
              f"命中 {s['hit_rate_pct']:.0f}% │ "
              f"夏普 {s['sharpe_ratio']:.3f} │ "
              f"回撤 {s['max_drawdown_pct']:.1f}%")

        results.append({
            "method": display_name,
            "key": key,
            "annual_return": s['annual_return_pct'],
            "total_return": s['total_return_pct'],
            "sharpe": s['sharpe_ratio'],
            "sortino": s.get('sortino_ratio', 0),
            "calmar": s.get('calmar_ratio', 0),
            "max_dd": s['max_drawdown_pct'],
            "hit_rate": s['hit_rate_pct'],
            "win_avg": s.get('win_avg_pct', 0),
            "loss_avg": s.get('loss_avg_pct', 0),
            "win_loss": s.get('win_loss_ratio', 0),
            "max_consec": s.get('max_consecutive_losses', 0),
            "turnover": s['avg_turnover_pct'],
            "cost_est": s.get('total_cost_est_pct', 0),
            "n_months": s.get('n_periods', s.get('n_months', 0)),
            "n_years": s['n_years'],
            "annual_returns": s.get('annual_returns', {}),
        })
        # Track best result for MWR computation
        if best_result is None or s['annual_return_pct'] > best_result['summary']['annual_return_pct']:
            best_result = result

        # 保存详细记录
        out_dir = Path(__file__).parent.parent / "data" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        monthly = result["monthly_records"]
        rows = []
        for rec in monthly:
            for e in rec["etfs"]:
                rows.append({
                    "月份": rec["buy_month"],
                    "ETF代码": e["code"],
                    "ETF名称": e["name"],
                    "得分": e["score"],
                    "买入价": e["buy"],
                    "卖出价": e["sell"],
                    "月收益": e["return"],
                    "组合月均收益": rec["avg_return"],
                })
        pd.DataFrame(rows).to_csv(out_dir / f"top3_{key}.csv", index=False)

    # ── 汇总对比表 ────────────────────────────────────────
    print(f"\n{'='*90}")
    print(f"Top-3 ETF 选股策略 — {len(METHODS)} 种方法对比")
    print(f"回测区间: {START_DATE} → {END_DATE} │ 候选池: {len(etf_data)} 只 ETF")
    print(f"{'='*90}")

    table = []
    for r in sorted(results, key=lambda x: x['annual_return'], reverse=True):
        rank = sorted(results, key=lambda x: x['annual_return'], reverse=True).index(r) + 1
        prefix = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f" {rank}."
        table.append([
            f"{prefix} {r['method']}",
            f"{r['annual_return']:+.2f}%",
            f"{r['total_return']:+.1f}%",
            f"{r['sharpe']:.3f}",
            f"{r['sortino']:.3f}",
            f"{r['calmar']:.2f}",
            f"{r['max_dd']:.1f}%",
            f"{r['hit_rate']:.1f}%",
            f"{r['win_loss']:.2f}",
            f"{r['max_consec']}期",
            f"{r['turnover']:.1f}%",
            f"{r['cost_est']:.1f}%",
            f"{r['n_months']}月",
        ])

    headers = ["方法", "年化收益", "累计收益", "夏普", "索提诺", "卡尔玛", "最大回撤", "胜率", "盈亏比", "最大连亏", "月换手", "成本估损", "回测月数"]
    print(tabulate(table, headers=headers, tablefmt="simple", colalign=("left",) + ("right",) * 12))

    # ── 逐年收益（最优方法） ──────────────────────────────
    if results:
        best = max(results, key=lambda x: x['annual_return'])
        ar = best.get('annual_returns', {})
        if ar:
            print(f"\n逐年收益（{best['method']}）：")
            yr_table = [[str(yr), f"{ar[yr]:+.1f}%"] for yr in sorted(ar.keys())]
            print(tabulate(yr_table, headers=["年份", "收益"], tablefmt="simple"))

    # ── 基准：纳指 ETF (513100) TWR + DCA ──────────────────
    print(f"\n{'='*90}")
    print("基准对比：纳指ETF (513100) — 同口径 TWR vs TWR")
    nasdaq_code = "513100"
    if nasdaq_code in etf_data:
        ndf = etf_data[nasdaq_code]
        ndf_sub = ndf[(ndf['日期'] >= START_DATE) & (ndf['日期'] < END_DATE)].copy()
        ndf_sub['ym'] = ndf_sub['日期'].dt.to_period('M')
        nas_first = ndf_sub.groupby('ym').first().reset_index()

        # Nasdaq TWR: compound monthly returns (first-day to first-day)
        nas_rets = []
        for i in range(len(nas_first) - 1):
            r = float(nas_first.iloc[i+1]['收盘'] / nas_first.iloc[i]['收盘'] - 1)
            nas_rets.append(r)
        nas_cum = 1.0
        for r in nas_rets:
            nas_cum *= (1 + r)
        nas_years = len(nas_rets) / 12
        nas_twr_ann = (nas_cum ** (1/nas_years) - 1) * 100 if nas_years > 0 else 0
        nas_twr_total = (nas_cum - 1) * 100

        # Nasdaq DCA: ¥30,000/month buying shares
        nas_shares = 0.0
        nas_invested = 0.0
        for i in range(len(nas_first) - 1):
            px = float(nas_first.iloc[i]['收盘'])
            nas_shares += MONTHLY_AMOUNT / px
            nas_invested += MONTHLY_AMOUNT
        nas_dca_final = nas_shares * float(nas_first.iloc[-1]['收盘'])
        nas_dca_total = (nas_dca_final / nas_invested - 1) * 100
        nas_dca_ann = ((1 + nas_dca_total/100) ** (1/nas_years) - 1) * 100 if nas_years > 0 else 0

        # Reversal MWR: compute from best method's monthly records
        best_monthly = [r["avg_return"] for r in best_result["monthly_records"]]
        rev_invested = 0.0
        rev_final = 0.0
        for i, ret in enumerate(best_monthly):
            growth = 1.0
            for j in range(i, len(best_monthly)):
                growth *= (1 + best_monthly[j])
            rev_final += MONTHLY_AMOUNT * growth
            rev_invested += MONTHLY_AMOUNT
        rev_mwr_total = (rev_final / rev_invested - 1) * 100
        rev_mwr_ann = ((1 + rev_mwr_total/100) ** (1/nas_years) - 1) * 100 if nas_years > 0 else 0

        print(f"\n  {'':20s} {'TWR(时间加权)':>15s} {'DCA/MWR(资金加权)':>17s}")
        print(f"  {'反转策略':20s} {best['annual_return']:>+14.2f}% {rev_mwr_ann:>+16.2f}%")
        print(f"  {'纳指ETF':20s} {nas_twr_ann:>+14.2f}% {nas_dca_ann:>+16.2f}%")
        print(f"  {'差额':20s} {(best['annual_return']-nas_twr_ann):>+14.2f}% {(rev_mwr_ann-nas_dca_ann):>+16.2f}%")
        print(f"\n  TWR = 假设期初一次性全额投入（衡量策略选股能力）")
        print(f"  DCA = 每月定投 ¥{MONTHLY_AMOUNT:,} 的真实资金加权收益率")

    print(f"{'='*90}")

    return results


def run_engine_comparison():
    """测试引擎参数对最优策略（反转）的影响"""
    etf_data, etf_names = load_etf_data()
    print(f"\n{'='*90}")
    print("引擎参数对比 — 反转(均值回归)策略")
    print(f"{'='*90}")

    configs = [
        # (标签, {参数})
        ("月调仓(基准)", {}),
        ("周调仓", {"rebalance_frequency": "weekly"}),
        ("行业中性", {"sector_neutral": True}),
        ("得分加权", {"position_sizing": "score_weighted"}),
        ("止损8%", {"stop_loss_pct": 0.08}),
        ("周调+行业中性", {"rebalance_frequency": "weekly", "sector_neutral": True}),
        ("行业中性+得分加权", {"sector_neutral": True, "position_sizing": "score_weighted"}),
        ("周调+行业中性+止损8%", {"rebalance_frequency": "weekly", "sector_neutral": True, "stop_loss_pct": 0.08}),
    ]

    base_args = {
        "etf_data": etf_data, "etf_names": etf_names,
        "scoring_fn": reversal_3m, "scoring_type": "per_etf",
        "start_date": START_DATE, "end_date": END_DATE,
        "top_n": TOP_N, "monthly_amount": MONTHLY_AMOUNT, "min_months": 6,
        "commission_pct": COMMISSION_PCT,
    }

    results = []
    for label, extra in configs:
        args = {**base_args, **extra}
        result = run_walk_forward(**args)
        if "error" in result:
            print(f"  {label}: ✗ {result['error']}")
            continue

        s = result["summary"]
        freq = "周" if extra.get("rebalance_frequency") == "weekly" else "月"
        stops = f" 止损{s['stop_loss_events']}次" if "stop_loss_events" in s and s["stop_loss_events"] > 0 else ""
        print(f"  {label:<22s} 年化 {s['annual_return_pct']:>+7.2f}% │ "
              f"夏普 {s['sharpe_ratio']:.3f} │ 回撤 {s['max_drawdown_pct']:>+6.1f}% │ "
              f"换手 {s['avg_turnover_pct']:.0f}%{stops}")

        results.append({
            "method": label,
            "annual_return": s['annual_return_pct'],
            "total_return": s['total_return_pct'],
            "sharpe": s['sharpe_ratio'],
            "sortino": s.get('sortino_ratio', 0),
            "calmar": s.get('calmar_ratio', 0),
            "max_dd": s['max_drawdown_pct'],
            "hit_rate": s['hit_rate_pct'],
            "win_loss": s.get('win_loss_ratio', 0),
            "max_consec": s.get('max_consecutive_losses', 0),
            "turnover": s['avg_turnover_pct'],
            "cost_est": s.get('total_cost_est_pct', 0),
            "n_periods": s['n_periods'],
            "stops": s.get("stop_loss_events", 0),
            "annual_returns": s.get('annual_returns', {}),
        })

    # 对比表
    print(f"\n{'='*90}")
    print("引擎参数效果对比（按年化收益排序）")
    print(f"{'='*90}")

    table = []
    for r in sorted(results, key=lambda x: x['annual_return'], reverse=True):
        rank = sorted(results, key=lambda x: x['annual_return'], reverse=True).index(r) + 1
        prefix = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f" {rank}."
        stops_str = f" 止损{r['stops']}次" if r['stops'] > 0 else ""
        table.append([
            f"{prefix} {r['method']}{stops_str}",
            f"{r['annual_return']:+.2f}%",
            f"{r['total_return']:+.1f}%",
            f"{r['sharpe']:.3f}",
            f"{r['sortino']:.3f}",
            f"{r['calmar']:.2f}",
            f"{r['max_dd']:.1f}%",
            f"{r['hit_rate']:.1f}%",
            f"{r['win_loss']:.2f}",
            f"{r['max_consec']}期",
            f"{r['turnover']:.1f}%",
            f"{r['cost_est']:.1f}%",
            f"{r['n_periods']}期",
        ])

    headers = ["配置", "年化收益", "累计收益", "夏普", "索提诺", "卡尔玛", "最大回撤", "胜率", "盈亏比", "最大连亏", "换手率", "成本估损", "期数"]
    print(tabulate(table, headers=headers, tablefmt="simple", colalign=("left",) + ("right",) * 12))

    # ── 逐年收益对比 ────────────────────────────────────────
    if results:
        best = max(results, key=lambda x: x['annual_return'])
        print(f"\n逐年收益（{best['method']}）：")
        yr_table = []
        for yr in sorted(best.get('annual_returns', {}).keys()):
            yr_table.append([str(yr), f"{best['annual_returns'][yr]:+.1f}%"])
        if yr_table:
            print(tabulate(yr_table, headers=["年份", "收益"], tablefmt="simple"))

    # Compute Nasdaq TWR for same-period comparison
    ndf = etf_data["513100"]
    ndf_sub = ndf[(ndf['日期'] >= START_DATE) & (ndf['日期'] < END_DATE)].copy()
    ndf_sub['ym'] = ndf_sub['日期'].dt.to_period('M')
    nas_first = ndf_sub.groupby('ym').first().reset_index()
    nas_rets = []
    for i in range(len(nas_first) - 1):
        nas_rets.append(float(nas_first.iloc[i+1]['收盘'] / nas_first.iloc[i]['收盘'] - 1))
    nas_cum = 1.0
    for r in nas_rets:
        nas_cum *= (1 + r)
    nas_years_eng = len(nas_rets) / 12
    nas_twr_ann_eng = (nas_cum ** (1/nas_years_eng) - 1) * 100 if nas_years_eng > 0 else 0

    base_method = next((r for r in results if r['method'] == '月调仓(基准)'), results[0] if results else None)
    base_ann = base_method['annual_return'] if base_method else 0
    diff_vs_nasdaq = base_ann - nas_twr_ann_eng
    print(f"\n同口径 TWR 对比: 反转 {base_ann:+.2f}% vs 纳指 {nas_twr_ann_eng:+.2f}% (差额 {diff_vs_nasdaq:+.1f}%)")


if __name__ == "__main__":
    run_all_methods()
    run_engine_comparison()
