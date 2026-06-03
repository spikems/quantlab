"""
组合长期报告 — 多基金定投综合分析与风险诊断
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from lib import data_fetcher
from lib.indicators import calculate_sharpe_ratio, calculate_max_drawdown
from portfolio.daily_backtest import simulate_daily_investment, _xirr_annual_return


# ── 配置 ──────────────────────────────────────────────────────

FUNDS = [
    {"code": "006373", "name": "国富全球科技互联",       "amount": 100, "category": "QDII-全球科技"},
    {"code": "000834", "name": "大成纳斯达克100",         "amount": 500, "category": "QDII-纳指"},
    {"code": "007721", "name": "天弘标普500",             "amount": 100, "category": "QDII-标普500"},
    {"code": "012733", "name": "易方达人工智能主题",       "amount": 100, "category": "QDII-AI主题"},
    {"code": "005698", "name": "华夏全球科技先锋",         "amount": 200, "category": "QDII-全球科技"},
    {"code": "017730", "name": "嘉实全球产业升级",         "amount": 100, "category": "QDII-全球产业"},
    {"code": "000218", "name": "国泰黄金ETF联接",         "amount": 50,  "category": "黄金"},
    {"code": "270023", "name": "广发全球精选股票",         "amount": 100, "category": "QDII-全球精选"},
    {"code": "008072", "name": "景顺创业板综指增强",       "amount": 100, "category": "A股-创业板"},
    {"code": "003949", "name": "兴全稳泰债券A",           "amount": 100, "category": "债券-长债"},
    {"code": "012920", "name": "易方达全球成长精选",       "amount": 100, "category": "QDII-全球成长"},
    {"code": "013402", "name": "华夏恒生科技ETF",         "amount": 100, "category": "QDII-恒生科技"},
    {"code": "010011", "name": "景顺景颐招利债券A",       "amount": 100, "category": "债券-混合二级"},
    {"code": "014678", "name": "永赢添添悦混合A",         "amount": 100, "category": "混合-偏债"},
]


# ── 工具 ──────────────────────────────────────────────────────

def _compute_xirr(cf: np.ndarray, dates: np.ndarray) -> float:
    """二分查找 XIRR"""
    if len(cf) < 2:
        return float("nan")

    def npv(r):
        years = (dates - dates[0]).astype("timedelta64[D]").astype(np.float64) / 365.0
        return np.sum(cf / (1 + r) ** years)

    lo, hi = -0.99, 10.0
    if npv(lo) * npv(hi) > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        v = npv(mid)
        if abs(v) < 0.01:
            return float(mid * 100)
        if v > 0: lo = mid
        else: hi = mid
        if hi - lo < 1e-8:
            return float(mid * 100)
    return float(mid * 100)


def align_xirr(fund_data: Dict[str, Tuple[pd.DataFrame, str]], start, end):
    """计算组合对齐后的 XIRR：构建每日总现金流"""
    # 收集所有交易日
    all_dates = set()
    for f in FUNDS:
        code = f["code"]
        if code in fund_data:
            df = fund_data[code][0]
            mask = (df["日期"] >= start) & (df["日期"] <= end)
            all_dates.update(df[mask]["日期"].values)

    all_dates = sorted(all_dates)
    cf_list, dt_list = [], []

    for d in all_dates:
        day_total = 0.0
        for f in FUNDS:
            code = f["code"]
            if code in fund_data:
                df = fund_data[code][0]
                row = df[df["日期"] == d]
                if len(row) > 0:
                    day_total += f["amount"]
        if day_total > 0:
            cf_list.append(-day_total)
            dt_list.append(np.datetime64(d))

    return cf_list, dt_list, all_dates


# ── 报告主体 ──────────────────────────────────────────────────

def generate_report():
    sep = "=" * 120
    sub = "-" * 120

    print(f"\n{sep}")
    print(f"  📊 支付宝持仓组合长期报告")
    print(f"  生成日期: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{sep}")

    # ── Step 1: 数据获取 ──
    print(f"\n📡 数据获取中...")
    fund_data: Dict[str, Tuple[pd.DataFrame, str]] = {}
    for f in FUNDS:
        code = f["code"]
        df, src = data_fetcher.get_fund_data(code)
        if df is not None:
            df = df.sort_values("日期").reset_index(drop=True)
            fund_data[code] = (df, src)
            print(f"   ✓ {code} {f['name']} — {src}, {len(df)} 条 ({df.iloc[0]['日期'].strftime('%Y-%m-%d')} → {df.iloc[-1]['日期'].strftime('%Y-%m-%d')})")
        else:
            print(f"   ❌ {code} {f['name']} — 获取失败")

    if len(fund_data) < 3:
        print("❌ 数据不足")
        return

    # ── Step 2: 各基金独立回测 ──
    print(f"\n{sep}")
    print(f"  📈 一、各基金全程回测")
    print(f"{sep}")

    common_start = max(df[0].iloc[0]["日期"] for df in fund_data.values())
    common_end = min(df[0].iloc[-1]["日期"] for df in fund_data.values())

    fund_results = []
    for f in FUNDS:
        code = f["code"]
        if code not in fund_data:
            continue
        df, src = fund_data[code]

        # 全程回测
        r_full = simulate_daily_investment(df, 100)
        # 同区间回测
        mask = (df["日期"] >= common_start) & (df["日期"] <= common_end)
        r_same = simulate_daily_investment(df[mask].copy(), 100) if mask.sum() > 20 else None

        if r_full:
            fund_results.append({
                **f,
                "full": r_full,
                "same": r_same,
                "data_start": df.iloc[0]["日期"].strftime("%Y-%m-%d"),
                "data_end": df.iloc[-1]["日期"].strftime("%Y-%m-%d"),
                "trading_days": len(df),
            })

    # 按同期 XIRR 排序
    fund_results.sort(
        key=lambda x: x["same"]["annual_return_xirr"] if x["same"] else 0,
        reverse=True,
    )

    # 打印表头
    header = f"{'':3} {'代码':<8} {'名称':<20} {'类别':<14} {'成立':>10} {'投入':>10} {'市值':>12} {'总收益':>8} {'全程XIRR':>8} {'同期XIRR':>8} {'回撤':>7}"
    print(header)
    print(sub)

    total_invested_all = 0.0
    total_value_all = 0.0

    for r in fund_results:
        x_full = r["full"]["annual_return_xirr"]
        x_same = r["same"]["annual_return_xirr"] if r["same"] else float("nan")
        dd = r["full"]["max_drawdown"]

        # 按实际金额缩放
        scale = r["amount"] / 100
        invested = r["full"]["total_invested"] * scale
        value = r["full"]["final_value"] * scale
        ret = r["full"]["total_return"]
        total_invested_all += invested
        total_value_all += value

        # 标记
        if x_same >= 50:
            flag, tier = "⭐", "S"
        elif x_same >= 35:
            flag, tier = "🟢", "A"
        elif x_same >= 20:
            flag, tier = "🟡", "B"
        else:
            flag, tier = "🔴", "C"

        print(f"{flag}{tier} {r['code']:<8} {r['name']:<20} {r['category']:<14} "
              f"{r['data_start']:>10} ¥{invested:>8,.0f} ¥{value:>10,.0f} "
              f"{ret:>6.1f}% {x_full:>7.2f}% {x_same:>7.2f}% {dd:>6.2f}%")

    print(sub)

    # ── Step 3: 组合汇总 ──
    total_profit = total_value_all - total_invested_all
    total_return = (total_profit / total_invested_all * 100) if total_invested_all > 0 else 0
    daily_total = sum(f["amount"] for f in FUNDS)

    # 组合 XIRR — 从最早成立日对齐所有基金现金流
    earliest_start = min(df[0].iloc[0]["日期"] for df in fund_data.values())
    cf_list, dt_list, all_dates = align_xirr(fund_data, earliest_start, common_end)
    if cf_list:
        cf_list.append(total_value_all)
        dt_list.append(np.datetime64(all_dates[-1]))
        combo_xirr = _compute_xirr(np.array(cf_list, dtype=np.float64), np.array(dt_list))
    else:
        combo_xirr = float("nan")

    # 市值加权 XIRR
    weighted_xirr = sum(
        r["full"]["annual_return_xirr"] * (r["full"]["final_value"] * r["amount"] / 100)
        for r in fund_results
    ) / total_value_all if total_value_all > 0 else 0

    print(f"\n{sep}")
    print(f"  📊 二、组合汇总")
    print(f"{sep}")
    print(f"  基金数量:        {len(fund_results)} 只")
    print(f"  每日总投入:      ¥{daily_total:,.0f}")
    print(f"  累计总投入:      ¥{total_invested_all:,.0f}")
    print(f"  期末总市值:      ¥{total_value_all:,.0f}")
    print(f"  累计收益:        ¥{total_profit:,.0f}")
    print(f"  总收益率:        {total_return:.2f}%")
    print(f"  组合 XIRR (现金流): {combo_xirr:.2f}%")
    print(f"  组合 XIRR (市值加权): {weighted_xirr:.2f}%")

    # ── Step 4: 资产类别分析 ──
    print(f"\n{sep}")
    print(f"  🏷️  三、资产类别分布")
    print(f"{sep}")

    categories: Dict[str, Dict] = {}
    for r in fund_results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"invested": 0, "value": 0, "daily": 0, "count": 0, "funds": []}
        scale = r["amount"] / 100
        categories[cat]["invested"] += r["full"]["total_invested"] * scale
        categories[cat]["value"] += r["full"]["final_value"] * scale
        categories[cat]["daily"] += r["amount"]
        categories[cat]["count"] += 1
        categories[cat]["funds"].append(r["name"])

    print(f"  {'类别':<18} {'数量':>4} {'每日':>8} {'投入':>12} {'市值':>12} {'占比':>8} {'收益':>10}")
    print(f"  {sub[:100]}")
    for cat, d in sorted(categories.items(), key=lambda x: x[1]["value"], reverse=True):
        pct = d["value"] / total_value_all * 100
        profit = d["value"] - d["invested"]
        ret = (profit / d["invested"] * 100) if d["invested"] > 0 else 0
        print(f"  {cat:<18} {d['count']:>4} ¥{d['daily']:>6,.0f} ¥{d['invested']:>10,.0f} ¥{d['value']:>10,.0f} {pct:>7.1f}% {ret:>8.1f}%")

    # ── Step 4: 年度收益 ──
    print(f"\n{sep}")
    print(f"  📅 四、年度收益")
    print(f"{sep}")

    # 计算组合年度收益：从最早基金成立年份开始
    min_year = min(int(r["data_start"][:4]) for r in fund_results)
    max_year = pd.Timestamp.now().year

    print(f"\n  各基金年度 XIRR (%):")
    print(f"  {'基金':<22}", end="")
    years_header = list(range(min_year, max_year + 1))
    for y in years_header:
        print(f" {y:>7}", end="")
    print()

    for r in fund_results:
        code = r["code"]
        name = r["name"]
        df = fund_data[code][0]
        print(f"  {code} {name:<18}", end="")

        for year in years_header:
            yr_start = f"{year}-01-01"
            yr_end = f"{year+1}-01-01"
            mask = (df["日期"] >= yr_start) & (df["日期"] < yr_end)
            df_year = df[mask]
            if len(df_year) < 50:
                print(f" {'-':>7}", end="")
            else:
                r_yr = simulate_daily_investment(df_year, 100, yr_start, yr_end)
                if r_yr:
                    x = r_yr["annual_return_xirr"]
                    # XIRR 可能因数据不足返回 nan
                    if np.isnan(x):
                        x = r_yr["total_return"]
                    print(f" {x:>6.1f}%", end="")
                else:
                    print(f" {'-':>7}", end="")
        print()

    # 组合年度投入和市值
    print(f"\n  组合年度概览:")
    print(f"  {'年份':>6} {'年初市值':>14} {'当年投入':>12} {'年末市值':>14} {'当年收益':>10} {'当年收益率':>10}")
    print(f"  {'-' * 74}")

    # 构建组合每日现金流
    all_dates_full = set()
    for f in FUNDS:
        code = f["code"]
        if code in fund_data:
            df = fund_data[code][0]
            all_dates_full.update(df["日期"].values)
    all_dates_full = sorted(all_dates_full)

    running_value = 0.0
    running_shares: Dict[str, float] = {f["code"]: 0.0 for f in FUNDS}

    for year in years_header:
        yr_start = f"{year}-01-01"
        yr_end = f"{year+1}-01-01"

        # 年初市值（用上年底的份额 × 上年底价格）
        value_at_start = running_value
        invested_in_year = 0.0

        for d in all_dates_full:
            d_str = str(d)[:10]
            if d_str < yr_start or d_str >= yr_end:
                continue

            for f in FUNDS:
                code = f["code"]
                if code not in fund_data:
                    continue
                df = fund_data[code][0]
                row = df[df["日期"] == d]
                if len(row) > 0:
                    price = float(row.iloc[0]["收盘"])
                    # 买入
                    shares_add = f["amount"] / price
                    running_shares[code] += shares_add
                    invested_in_year += f["amount"]

        # 年末市值
        value_at_end = 0.0
        for f in FUNDS:
            code = f["code"]
            if code not in fund_data:
                continue
            df = fund_data[code][0]
            # 找年末最后一个交易日
            yr_data = df[(df["日期"] >= yr_start) & (df["日期"] < yr_end)]
            if len(yr_data) > 0:
                price = float(yr_data.iloc[-1]["收盘"])
                value_at_end += running_shares[code] * price

        if value_at_end > 0:
            yr_profit = value_at_end - value_at_start - invested_in_year
            yr_return = (yr_profit / value_at_start * 100) if value_at_start > 0 else float("nan")
            print(f"  {year:>6} ¥{value_at_start:>12,.0f} ¥{invested_in_year:>10,.0f} ¥{value_at_end:>12,.0f} ¥{yr_profit:>8,.0f} {yr_return:>9.2f}%")
            running_value = value_at_end
        else:
            print(f"  {year:>6} {'--':>14} {'--':>12} {'--':>14} {'--':>10} {'--':>10}")

    # ── Step 5: 风险诊断 ──
    print(f"\n{sep}")
    print(f"  ⚠️  五、风险诊断")
    print(f"{sep}")

    # 找出回撤最大的 3 只
    worst_dd = sorted(fund_results, key=lambda r: r["full"]["max_drawdown"])[:3]
    print(f"\n  🔻 最大回撤前三:")
    for r in worst_dd:
        print(f"     {r['code']} {r['name']}: {r['full']['max_drawdown']:.2f}%")

    # 集中度风险
    top3_value = sum(
        r["full"]["final_value"] * r["amount"] / 100
        for r in sorted(fund_results, key=lambda r: r["full"]["final_value"] * r["amount"] / 100, reverse=True)[:3]
    )
    print(f"\n  🎯 集中度风险:")
    print(f"     Top-3 基金占比: {top3_value / total_value_all * 100:.1f}%")
    if top3_value / total_value_all > 0.7:
        print(f"     ⚠️ 过于集中，建议分散")

    # 相关性提示
    qdii_count = sum(1 for r in fund_results if "QDII" in r["category"])
    qdii_value = sum(
        r["full"]["final_value"] * r["amount"] / 100
        for r in fund_results if "QDII" in r["category"]
    )
    print(f"\n  🌐 QDII 海外资产:")
    print(f"     {qdii_count}/{len(fund_results)} 只, 占比 {qdii_value/total_value_all*100:.1f}%")
    print(f"     ⚠️ 汇率风险集中 — 人民币升值将侵蚀收益")

    # 债券缓冲
    bond_value = sum(
        r["full"]["final_value"] * r["amount"] / 100
        for r in fund_results if "债券" in r["category"] or "偏债" in r["category"]
    )
    print(f"\n  🛡️ 防御仓位 (债券/偏债):")
    print(f"     占比 {bond_value/total_value_all*100:.1f}% — 提供下行缓冲")

    # ── Step 6: 收益分层 ──
    print(f"\n{sep}")
    print(f"  🏆 六、收益分层")
    print(f"{sep}")

    # 定义分层区间: (min, max, label)
    tier_defs = [
        (50, 999, "⭐ 顶级 (>50% XIRR)"),
        (35, 50, "🟢 优秀 (35-50%)"),
        (20, 35, "🟡 良好 (20-35%)"),
        (0, 20, "🔴 一般 (<20%)"),
    ]

    for lo, hi, label in tier_defs:
        funds_in_tier = [
            r for r in fund_results
            if lo <= (r["same"]["annual_return_xirr"] if r["same"] else 0) < hi
        ]
        if not funds_in_tier:
            continue
        tier_value = sum(r["full"]["final_value"] * r["amount"] / 100 for r in funds_in_tier)
        print(f"  {label}: {len(funds_in_tier)} 只, 市值占比 {tier_value/total_value_all*100:.1f}%")
        for r in funds_in_tier:
            print(f"     {r['code']} {r['name']:<20} 同期 XIRR {r['same']['annual_return_xirr']:.1f}%")

    # ── Footer ──
    print(f"\n{sep}")
    print(f"  📝 免责声明: 历史回测不代表未来收益。本报告仅供个人参考，不构成投资建议。")
    print(f"{sep}\n")


if __name__ == "__main__":
    generate_report()
