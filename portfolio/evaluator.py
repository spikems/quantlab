"""
组合评估框架 — 定义"更好"的标准，baseline vs 候选组合对比

核心思想：
  组合优化不是只看收益，而是多维度评估。
  每条标准独立打分，最终看综合改善。

评估维度（共 8 项）：
  🎯 收益类:  总收益率、年化 XIRR
  🛡️ 风险类:  最大回撤、夏普比率、Calmar 比率(收益/回撤)
  📉 极端情况: 最差年度收益、亏损年数
  🔀 结构类:  Top-3 集中度、QDII 占比
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from lib import data_fetcher
from portfolio.daily_backtest import simulate_daily_investment


# ── 当前 Baseline ──────────────────────────────────────────────
# 从 portfolio_state 导入, 消除数据重复

def _load_baseline():
    try:
        from portfolio.optimizer.portfolio_state import to_baseline
        return to_baseline()
    except ImportError:
        pass
    # fallback
    return [
        {"code": "006373", "name": "国富全球科技互联",     "amount": 100, "category": "QDII-全球科技"},
        {"code": "000834", "name": "大成纳斯达克100",       "amount": 400, "category": "QDII-纳指"},
        {"code": "007721", "name": "天弘标普500",           "amount": 100, "category": "QDII-标普500"},
        {"code": "012733", "name": "易方达人工智能主题",     "amount": 100, "category": "QDII-AI主题"},
        {"code": "005698", "name": "华夏全球科技先锋",       "amount": 100, "category": "QDII-全球科技"},
        {"code": "017730", "name": "嘉实全球产业升级",       "amount": 100, "category": "QDII-全球产业"},
        {"code": "000218", "name": "国泰黄金ETF联接",       "amount": 50,  "category": "黄金"},
        {"code": "270023", "name": "广发全球精选股票",       "amount": 100, "category": "QDII-全球精选"},
        {"code": "008072", "name": "景顺创业板综指增强",     "amount": 200, "category": "A股-创业板"},
        {"code": "003949", "name": "兴全稳泰债券A",         "amount": 0,   "category": "债券-长债"},
        {"code": "012920", "name": "易方达全球成长精选",     "amount": 20,  "category": "QDII-全球成长"},
        {"code": "013402", "name": "华夏恒生科技ETF",       "amount": 400, "category": "QDII-恒生科技"},
        {"code": "010011", "name": "景顺景颐招利债券A",     "amount": 0,   "category": "债券-混合二级"},
        {"code": "014678", "name": "永赢添添悦混合A",       "amount": 0,   "category": "混合-偏债"},
    ]

BASELINE = _load_baseline()


# ── 评估指标计算 ─────────────────────────────────────────────

def _compute_xirr(cf: np.ndarray, dates: np.ndarray) -> float:
    """二分查找 XIRR"""
    if len(cf) < 2: return float("nan")
    days = (dates - dates[0]).astype("timedelta64[D]").astype(np.float64)
    years = days / 365.0

    def npv(r):
        return np.sum(cf / (1 + r) ** years)

    lo, hi = -0.99, 10.0
    if npv(lo) * npv(hi) > 0: return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        v = npv(mid)
        if abs(v) < 0.01: return float(mid * 100)
        if v > 0: lo = mid
        else: hi = mid
        if hi - lo < 1e-8: return float(mid * 100)
    return float(mid * 100)


def evaluate_portfolio(
    funds: List[Dict],
    label: str = "",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    全面评估一个组合，返回所有指标。

    funds: [{"code": "006373", "name": "...", "amount": 100}, ...]
    """
    # 1. 获取数据
    fund_data = {}
    for f in funds:
        df, src = data_fetcher.get_fund_data(f["code"])
        if df is not None:
            df = df.sort_values("日期").reset_index(drop=True)
            fund_data[f["code"]] = df

    if len(fund_data) < 2:
        return {}

    # 统一日期类型为 pd.Timestamp
    for code in fund_data:
        fund_data[code]["日期"] = pd.to_datetime(fund_data[code]["日期"])

    # 共同区间 end = 所有基金都有的最晚日期
    common_end = min(df.iloc[-1]["日期"] for df in fund_data.values())

    # start = 当日投入金额 >= 总投入 50% 的最早日期（避免初期只有少数基金时失真）
    all_fund_dates = {}
    for f in funds:
        code = f["code"]
        if code in fund_data:
            all_fund_dates[code] = set(fund_data[code]["日期"].values)

    all_dates_union = sorted(set().union(*all_fund_dates.values()))
    daily_total_full = sum(f["amount"] for f in funds)
    common_start = None
    for d in all_dates_union:
        active_amount = 0
        for f in funds:
            code = f["code"]
            if code in all_fund_dates and d in all_fund_dates[code]:
                active_amount += f["amount"]
        if active_amount >= daily_total_full * 0.5:
            common_start = d
            break

    if common_start is None:
        common_start = max(df.iloc[0]["日期"] for df in fund_data.values())

    # 收集所有交易日构建组合现金流
    all_dates = sorted(
        d for d in all_dates_union
        if common_start <= d <= common_end
    )

    # 2. 构建组合每日现金流 & 市值
    cf_list, dt_list = [], []
    running_shares = {f["code"]: 0.0 for f in funds}
    last_prices = {f["code"]: 1.0 for f in funds}  # 前向填充价格
    portfolio_values = []
    daily_total = sum(f["amount"] for f in funds)

    for d in all_dates:
        day_total = 0.0
        for f in funds:
            code = f["code"]
            if code in fund_data:
                df = fund_data[code]
                row = df[df["日期"] == d]
                if len(row) > 0:
                    price = float(row.iloc[0]["收盘"])
                    last_prices[code] = price
                    running_shares[code] += f["amount"] / price
                    day_total += f["amount"]
        if day_total > 0:
            cf_list.append(-day_total)
            dt_list.append(np.datetime64(d))

        # 当日市值（用最新已知价格，避免不同交易日历导致假回撤）
        day_value = sum(running_shares[code] * last_prices[code] for code in running_shares)
        portfolio_values.append(day_value)

    if not cf_list:
        return {}

    # 最终市值
    final_value = portfolio_values[-1] if portfolio_values else 0
    cf_list.append(final_value)
    dt_list.append(np.datetime64(all_dates[-1]))

    total_invested = sum(abs(c) for c in cf_list[:-1])  # exclude final value
    total_profit = final_value - total_invested
    total_return = (total_profit / total_invested * 100) if total_invested > 0 else 0
    years = len(all_dates) / 252
    xirr = _compute_xirr(np.array(cf_list, dtype=np.float64), np.array(dt_list))

    # 3. 风险指标（跳过前 20 天让初始建仓稳定）
    warmup = 20
    max_dd = 0.0
    peak = portfolio_values[warmup] if warmup < len(portfolio_values) else 0.0
    for v in portfolio_values[warmup:]:
        peak = max(peak, v)
        if peak > 0:
            dd = (v - peak) / peak * 100
            max_dd = min(max_dd, dd)

    # 日收益率
    pv_series = pd.Series(portfolio_values)
    daily_ret = pv_series.pct_change().dropna()
    sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0

    # Calmar 比率 = 年化收益 / 最大回撤绝对值
    calmar = abs(xirr / max_dd) if max_dd != 0 and not np.isnan(xirr) else 0

    # 4. 年度收益分析
    cs = pd.Timestamp(common_start)
    ce = pd.Timestamp(common_end)
    yearly_returns = {}
    for year in range(cs.year, ce.year + 1):
        yr_start = f"{year}-01-01"
        yr_end = f"{year+1}-01-01"

        yr_dates = [d for d in all_dates if yr_start <= str(d)[:10] < yr_end]
        if len(yr_dates) < 50:
            continue

        # 年初市值
        start_idx = all_dates.index(yr_dates[0])
        end_idx = all_dates.index(yr_dates[-1])
        start_val = portfolio_values[start_idx - 1] if start_idx > 0 else 0
        end_val = portfolio_values[end_idx]

        # 当年投入
        yr_invested = 0.0
        yr_cf_start = len([d for d in all_dates[:start_idx] if d >= common_start])
        yr_cf_end = len([d for d in all_dates[:end_idx + 1] if d >= common_start])
        yr_invested = sum(abs(cf_list[i]) for i in range(yr_cf_start, min(yr_cf_end, len(cf_list))))

        if start_val > 0:
            yr_ret = (end_val - start_val - yr_invested) / start_val * 100
            yearly_returns[year] = yr_ret

    # 5. 结构指标 — 直接用 running_shares × last_prices
    fund_values = {}
    for f in funds:
        code = f["code"]
        if code in fund_data and code in running_shares and code in last_prices:
            fund_values[code] = running_shares[code] * last_prices[code]

    total_fv = sum(fund_values.values()) if fund_values else 1
    sorted_fv = sorted(fund_values.values(), reverse=True)
    top3_conc = sum(sorted_fv[:3]) / total_fv * 100 if len(sorted_fv) >= 3 else 100

    # QDII 占比
    qdii_value = sum(
        fund_values.get(f["code"], 0) for f in funds
        if f.get("category", "").startswith("QDII")
    )
    qdii_pct = qdii_value / total_fv * 100 if total_fv > 0 else 0

    worst_year = min(yearly_returns.values()) if yearly_returns else 0
    losing_years = sum(1 for v in yearly_returns.values() if v < 0)

    result = {
        "label": label,
        "fund_count": len(funds),
        "daily_total": daily_total,
        "common_period": f"{pd.Timestamp(common_start).strftime('%Y-%m-%d')} → {pd.Timestamp(common_end).strftime('%Y-%m-%d')}",
        "trading_days": len(all_dates),
        "investment_years": round(years, 2),
        # 收益
        "total_invested": round(total_invested, 0),
        "final_value": round(final_value, 0),
        "total_return": round(total_return, 2),
        "xirr": round(xirr, 2) if not np.isnan(xirr) else 0,
        # 风险
        "max_drawdown": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        # 极端
        "worst_year": round(worst_year, 2),
        "losing_years": losing_years,
        "yearly_returns": yearly_returns,
        # 结构
        "top3_concentration": round(top3_conc, 1),
        "qdii_pct": round(qdii_pct, 1),
    }

    return result


# ── 对比框架 ─────────────────────────────────────────────────

def compare(baseline: Dict, candidate: Dict) -> Dict[str, Dict]:
    """
    对比 baseline vs candidate，逐项打分。

    Returns:
        dict of metric_name -> {
            "baseline": value,
            "candidate": value,
            "delta": change,
            "verdict": "better" | "worse" | "same" | "neutral",
            "weight": importance weight,
            "score": contribution to overall score,
        }
    """
    metrics = {
        # (key, display_name, direction, weight, format_str)
        "xirr":          ("年化 XIRR",      "higher", 0.25, "{:.2f}%"),
        "total_return":  ("总收益率",        "higher", 0.10, "{:.2f}%"),
        "max_drawdown":  ("最大回撤",        "lower",  0.20, "{:.2f}%"),
        "sharpe":        ("夏普比率",        "higher", 0.15, "{:.2f}"),
        "calmar":        ("Calmar 比率",     "higher", 0.10, "{:.2f}"),
        "worst_year":    ("最差年度收益",     "higher", 0.10, "{:.2f}%"),
        "losing_years":  ("亏损年数",        "lower",  0.05, "{}"),
        "top3_concentration": ("Top-3 集中度", "lower", 0.05, "{:.1f}%"),
    }

    results = {}
    total_score = 0.0
    max_score = 0.0

    for key, (display, direction, weight, fmt) in metrics.items():
        b_val = baseline.get(key, 0)
        c_val = candidate.get(key, 0)

        if key == "losing_years":
            delta = c_val - b_val
        else:
            delta = c_val - b_val

        # 判断好坏
        if abs(delta) < 0.01:
            verdict = "same"
        elif direction == "higher":
            verdict = "better" if delta > 0 else "worse"
        else:
            verdict = "better" if delta < 0 else "worse"

        # 给分: better=+1, same=0, worse=-1, 乘以权重
        score = (1 if verdict == "better" else (-1 if verdict == "worse" else 0)) * weight
        total_score += score
        max_score += weight

        # 格式化数值
        if "%" in fmt:
            b_str = fmt.format(b_val)
            c_str = fmt.format(c_val)
            d_str = f"{delta:+.2f}%" if key != "losing_years" else f"{delta:+.0f}"
        else:
            b_str = fmt.format(b_val)
            c_str = fmt.format(c_val)
            d_str = f"{delta:+.2f}"

        results[key] = {
            "display": display,
            "baseline": b_str,
            "candidate": c_str,
            "delta": d_str,
            "verdict": verdict,
            "weight": weight,
            "score": score,
        }

    # 总分归一化到 -100 ~ +100
    overall = (total_score / max_score * 100) if max_score > 0 else 0

    return results, overall


def print_comparison(baseline: Dict, candidate: Dict):
    """打印对比报告"""
    results, overall = compare(baseline, candidate)

    sep = "=" * 100

    b_label = baseline.get("label", "Baseline")
    c_label = candidate.get("label", "Candidate")

    print(f"\n{sep}")
    print(f"  ⚖️  组合对比")
    print(f"  {b_label}  vs  {c_label}")
    print(f"  对比区间: {baseline.get('common_period', 'N/A')}")
    print(f"{sep}")

    print(f"\n  {'指标':<16} {'Baseline':>12} {'Candidate':>12} {'变化':>10}   判断  权重   得分")
    print(f"  {'-' * 90}")

    for key, r in results.items():
        flag = "🟢" if r["verdict"] == "better" else ("🔴" if r["verdict"] == "worse" else "⚪")
        sign = "+" if r["score"] > 0 else ""
        print(f"  {r['display']:<16} {r['baseline']:>12} {r['candidate']:>12} {r['delta']:>10}   {flag} {r['verdict']:<6} {r['weight']:.0%}  {sign}{r['score']:.2f}")

    print(f"  {'-' * 90}")

    # 总分
    if overall > 5:
        verdict_str = f"🟢 综合更优 (+{overall:.0f} 分)"
    elif overall < -5:
        verdict_str = f"🔴 综合更差 ({overall:.0f} 分)"
    else:
        verdict_str = f"⚪ 无明显差异 ({overall:+.0f} 分)"

    print(f"\n  📊 综合评分: {verdict_str}")
    print(f"     (满分 ±100，正分 = 优于 baseline)\n")

    # 年度收益对比
    b_yearly = baseline.get("yearly_returns", {})
    c_yearly = candidate.get("yearly_returns", {})
    all_years = sorted(set(b_yearly.keys()) | set(c_yearly.keys()))

    print(f"  {'年度收益对比':^70}")
    print(f"  {'年份':>6} {'Baseline':>10} {'Candidate':>10} {'差异':>10}")
    for y in all_years:
        b_y = b_yearly.get(y, None)
        c_y = c_yearly.get(y, None)
        if b_y is not None and c_y is not None:
            diff = c_y - b_y
            flag = "🟢" if diff > 0 else ("🔴" if diff < 0 else "⚪")
            print(f"  {y:>6} {b_y:>9.2f}% {c_y:>9.2f}% {flag} {diff:>+.2f}%")
        elif b_y is not None:
            print(f"  {y:>6} {b_y:>9.2f}% {'--':>10}    --")
        else:
            print(f"  {y:>6} {'--':>10} {c_y:>9.2f}%    --")

    print(f"\n{sep}\n")

    return overall


# ── CLI ──────────────────────────────────────────────────────

def main():
    print("=" * 100)
    print("  📊 组合评估框架 — Baseline 诊断")
    print("=" * 100)

    baseline = evaluate_portfolio(BASELINE, label="当前持仓")
    if not baseline:
        print("❌ 评估失败")
        return

    print(f"\n  基金: {baseline['fund_count']} 只")
    print(f"  每日投入: ¥{baseline['daily_total']:,.0f}")
    print(f"  回测区间: {baseline['common_period']}")
    print(f"  累计投入: ¥{baseline['total_invested']:,.0f}")
    print(f"  期末市值: ¥{baseline['final_value']:,.0f}")

    print(f"\n  ── 核心指标 ──")
    print(f"  年化 XIRR:     {baseline['xirr']:.2f}%")
    print(f"  总收益率:      {baseline['total_return']:.2f}%")
    print(f"  最大回撤:      {baseline['max_drawdown']:.2f}%")
    print(f"  夏普比率:      {baseline['sharpe']:.2f}")
    print(f"  Calmar 比率:   {baseline['calmar']:.2f}")
    print(f"  最差年度:      {baseline['worst_year']:.2f}%")
    print(f"  亏损年数:      {baseline['losing_years']}")
    print(f"  Top-3 集中度:  {baseline['top3_concentration']:.1f}%")
    print(f"  QDII 占比:     {baseline['qdii_pct']:.1f}%")

    print(f"\n  📅 年度收益:")
    for yr, ret in sorted(baseline["yearly_returns"].items()):
        flag = "🔴" if ret < 0 else "🟢"
        print(f"    {yr}: {flag} {ret:+.2f}%")

    print(f"\n  ✅ Baseline 已就绪。")
    print(f"  使用 evaluator.print_comparison(baseline, candidate) 对比优化方案。\n")


if __name__ == "__main__":
    main()
