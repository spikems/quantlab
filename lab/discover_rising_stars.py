"""
QDII 上升之星扫描器 — 在基金爆发前挖掘出来

核心思路:
  现有系统 min_age=5 会错过第 3-5 年爆发的好基金 (如 012920, XIRR 65% 但满5年时已是橱窗基金)
  此脚本扫描成立 2-5 年的 QDII 股票型基金, 评估"加速度"指标, 提前纳入观察。

运行: python lab/discover_rising_stars.py
输出: 控制台排名表 + data/results/rising_stars.json
"""

import json
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import akshare as ak

from config import QDII_CANDIDATE_POOL
from lib import data_fetcher
from portfolio.daily_backtest import simulate_daily_investment
from portfolio.optimizer.watchlist import load_state, save_state

OUTPUT_DIR = Path(__file__).parent.parent / "data/results"

# ── 配置 ──────────────────────────────────────────────────────

MIN_AGE_YEARS = 2.0        # 最低成立年限
MAX_AGE_YEARS = 5.0        # 最高 (超过走正常 Tier1-Tier3)
MIN_NAV_DAYS = 200         # 最少交易日

# QDII 股票型分类
EQUITY_TYPES = [
    "QDII-普通股票",
    "QDII-混合偏股",
    "QDII-混合灵活",
    "QDII-指数型-股票",
    "QDII-指数型-海外股票",
]

# 排除含 C/D 类的份额 (后缀)
EXCLUDE_SUFFIXES = ["(QDII)C", "(QDII)D", "美元现汇", "美元现钞", "港元", "澳元"]

# 评分权重
SCORE_WEIGHTS = {
    "momentum_accel": 0.30,    # 近期加速度: 1yr XIRR vs 3yr XIRR
    "sharpe_1yr": 0.25,         # 近1年夏普
    "low_drawdown": 0.20,       # 回撤控制
    "capacity": 0.15,           # 还能买 (未限购)
    "consistency": 0.10,        # 年度胜率
}


# ── 数据获取 ──────────────────────────────────────────────────

def get_qdii_equity_funds() -> pd.DataFrame:
    """获取所有 QDII 股票型基金"""
    all_funds = ak.fund_name_em()

    # 类型筛选
    type_mask = all_funds["基金类型"].isin(EQUITY_TYPES)
    qdii = all_funds[type_mask].copy()

    # 排除 C/D 类 + 外币份额
    for suffix in EXCLUDE_SUFFIXES:
        qdii = qdii[~qdii["基金简称"].str.contains(suffix, regex=False)]

    # 排除后端收费
    qdii = qdii[~qdii["基金简称"].str.contains("后端", regex=False)]

    return qdii.reset_index(drop=True)


def get_purchase_limits() -> Dict[str, Dict]:
    """获取申购限额信息"""
    try:
        df = ak.fund_purchase_em()
        limits = {}
        for _, row in df.iterrows():
            code = row["基金代码"]
            limit_val = row.get("日累计限定金额", float("inf"))
            status = row.get("申购状态", "未知")
            limits[code] = {
                "daily_limit": float(limit_val) if limit_val and limit_val > 0 else float("inf"),
                "status": status,
            }
        return limits
    except Exception:
        return {}


# ── 指标计算 ──────────────────────────────────────────────────

def calc_metrics(nav_df: pd.DataFrame) -> Optional[Dict]:
    """计算单个基金的上升之星指标"""
    nav_df = nav_df.sort_values("日期").reset_index(drop=True)
    nav_df["日期"] = pd.to_datetime(nav_df["日期"])
    nav_df["收盘"] = pd.to_numeric(nav_df["收盘"], errors="coerce")
    nav_df = nav_df.dropna(subset=["收盘"])

    if len(nav_df) < MIN_NAV_DAYS:
        return None

    prices = nav_df["收盘"].values
    dates = nav_df["日期"]
    latest_date = dates.iloc[-1]

    # 分阶段回测: 近 1 年 / 近 2 年 / 近 3 年
    results = {}
    for label, offset in [("1yr", 1), ("2yr", 2), ("3yr", 3)]:
        cutoff = latest_date - pd.DateOffset(years=offset)
        segment = nav_df[nav_df["日期"] >= cutoff]
        if len(segment) >= 60:
            r = simulate_daily_investment(segment, 100)
            if r and r.get("total_invested", 0) > 0:
                results[label] = r

    if "1yr" not in results:
        return None

    r1 = results["1yr"]
    r2 = results.get("2yr")
    r3 = results.get("3yr")

    # 核心指标: 加速度 = 近1年XIRR - 近3年XIRR (正值 = 加速中)
    xirr_1yr = r1["annual_return_xirr"]
    xirr_3yr = r3["annual_return_xirr"] if r3 else xirr_1yr
    momentum_accel = xirr_1yr - xirr_3yr

    # 夏普 (1yr)
    sharpe_1yr = r1.get("sharpe_ratio", 0)

    # 最大回撤 (全程)
    peak = prices[0]
    max_dd = 0.0
    for p in prices:
        peak = max(peak, p)
        dd = (p - peak) / peak
        max_dd = min(max_dd, dd)

    # 年度胜率
    nav_df["year"] = nav_df["日期"].dt.year
    yearly_returns = {}
    for yr, grp in nav_df.groupby("year"):
        if len(grp) >= 50:
            r = simulate_daily_investment(grp, 100)
            if r:
                yearly_returns[yr] = r["total_return"]
    win_years = sum(1 for v in yearly_returns.values() if v > 0)
    total_years = len(yearly_returns)
    win_rate = win_years / total_years if total_years > 0 else 0.5

    # 全期 XIRR
    r_full = simulate_daily_investment(nav_df, 100)
    xirr_full = r_full["annual_return_xirr"] if r_full else 0

    age_years = (latest_date - dates.iloc[0]).days / 365.25

    return {
        "xirr_1yr": round(xirr_1yr, 2),
        "xirr_2yr": round(r2["annual_return_xirr"], 2) if r2 else None,
        "xirr_3yr": round(xirr_3yr, 2) if r3 else None,
        "xirr_full": round(xirr_full, 2),
        "momentum_accel": round(momentum_accel, 2),
        "sharpe_1yr": round(sharpe_1yr, 2),
        "max_drawdown": round(max_dd * 100, 2),
        "win_rate": round(win_rate, 2),
        "total_years": total_years,
        "age": round(age_years, 1),
        "data_days": len(nav_df),
    }


# ── 评分 ──────────────────────────────────────────────────────

def score_fund(m: Dict, limit_info: Optional[Dict] = None) -> float:
    """综合评分, 越高越好"""
    score = 0.0

    # 1) 加速度: 近1年 > 近3年 = 上升趋势
    accel = m["momentum_accel"]
    if accel > 5:
        score += SCORE_WEIGHTS["momentum_accel"] * 1.0
    elif accel > 0:
        score += SCORE_WEIGHTS["momentum_accel"] * 0.6
    elif accel > -10:
        score += SCORE_WEIGHTS["momentum_accel"] * 0.3

    # 2) 夏普
    sharpe = m["sharpe_1yr"]
    if sharpe >= 1.5:
        score += SCORE_WEIGHTS["sharpe_1yr"] * 1.0
    elif sharpe >= 1.0:
        score += SCORE_WEIGHTS["sharpe_1yr"] * 0.7
    elif sharpe >= 0.5:
        score += SCORE_WEIGHTS["sharpe_1yr"] * 0.3

    # 3) 回撤控制
    dd = abs(m["max_drawdown"])
    if dd < 20:
        score += SCORE_WEIGHTS["low_drawdown"] * 1.0
    elif dd < 30:
        score += SCORE_WEIGHTS["low_drawdown"] * 0.6
    elif dd < 40:
        score += SCORE_WEIGHTS["low_drawdown"] * 0.2

    # 4) 还能买 (未限购)
    if limit_info:
        daily = limit_info.get("daily_limit", float("inf"))
        status = limit_info.get("status", "")
        if status == "开放申购" and daily >= 10000:
            score += SCORE_WEIGHTS["capacity"] * 1.0
        elif status == "开放申购" and daily >= 1000:
            score += SCORE_WEIGHTS["capacity"] * 0.7
        elif status == "限大额":
            score += SCORE_WEIGHTS["capacity"] * 0.4
        elif status == "开放申购":
            score += SCORE_WEIGHTS["capacity"] * 0.5
    else:
        score += SCORE_WEIGHTS["capacity"] * 0.5  # 未知状态中性分

    # 5) 年度胜率
    wr = m["win_rate"]
    if wr >= 0.8:
        score += SCORE_WEIGHTS["consistency"] * 1.0
    elif wr >= 0.6:
        score += SCORE_WEIGHTS["consistency"] * 0.6
    elif wr >= 0.4:
        score += SCORE_WEIGHTS["consistency"] * 0.2

    return round(score, 3)


# ── 主扫描 ────────────────────────────────────────────────────

def scan(verbose: bool = True) -> List[Dict]:
    if verbose:
        print("=" * 90)
        print("  QDII 上升之星扫描器 — 挖掘爆发前的好基金")
        print(f"  目标: 成立 {MIN_AGE_YEARS}-{MAX_AGE_YEARS} 年 QDII 股票型, 追踪加速度")
        print(f"  运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print("=" * 90)

    # Step 1: 获取全市场 QDII 股票型基金
    if verbose:
        print("\n  📡 Step 1/4: 获取 QDII 股票型基金列表...", end=" ")
    qdii_funds = get_qdii_equity_funds()
    if verbose:
        print(f"{len(qdii_funds)} 只")

    # Step 2: 获取申购限额
    if verbose:
        print("  📡 Step 2/4: 获取申购限额数据...", end=" ")
    limits = get_purchase_limits()
    if verbose:
        print(f"{len(limits)} 条")

    # Step 3: 逐只拉取 NAV + 计算指标
    if verbose:
        print(f"  📡 Step 3/4: 逐只评估...")
        print(f"  {'代码':<8} {'名称':<28} {'成立':>5} {'1yr':>8} {'3yr':>8} {'加速':>7} {'夏普':>6} {'回撤':>7} {'胜率':>5}")
        print(f"  {'-' * 90}")

    results = []
    errors = 0
    in_pool_codes = set(QDII_CANDIDATE_POOL.keys())

    for i, (_, row) in enumerate(qdii_funds.iterrows()):
        code = row["基金代码"]
        name = row["基金简称"]

        # 获取 NAV (带缓存)
        try:
            df, _ = data_fetcher.get_fund_data(code)
        except Exception:
            errors += 1
            continue

        if df is None or len(df) < MIN_NAV_DAYS:
            continue

        # 计算指标
        m = calc_metrics(df)
        if m is None:
            continue

        # 年龄筛选
        if not (MIN_AGE_YEARS <= m["age"] <= MAX_AGE_YEARS):
            continue

        # 限购信息
        lim = limits.get(code)

        # 评分
        score = score_fund(m, lim)

        in_pool = code in in_pool_codes

        results.append({
            "code": code,
            "name": name,
            "type": row["基金类型"],
            "in_pool": in_pool,
            "score": score,
            "limit_status": lim.get("status") if lim else "未知",
            "daily_limit": lim.get("daily_limit") if lim else None,
            **m,
        })

        if verbose:
            pool_mark = "★" if in_pool else " "
            print(f"  {code:<8} {name:<28} {m['age']:>4.1f}年 {m['xirr_1yr']:>7.1f}% {m.get('xirr_3yr') or 0:>7.1f}% "
                  f"{m['momentum_accel']:>+6.1f}% {m['sharpe_1yr']:>5.2f} {m['max_drawdown']:>6.1f}% "
                  f"{m['win_rate']:>4.0%} {pool_mark}")

        time.sleep(0.3)  # 避免请求过快

    # 按评分排序
    results.sort(key=lambda r: r["score"], reverse=True)

    if verbose:
        print(f"\n  📊 Step 4/4: 评分完成 ({len(results)} 只符合条件, {errors} 只拉取失败)")

    return results


# ── 输出 ──────────────────────────────────────────────────────

def print_report(results: List[Dict]):
    """打印上升之星报告"""
    if not results:
        print("\n  ⚠️ 未发现符合条件的上升之星")
        return

    top_n = min(10, len(results))

    print(f"\n  {'='*90}")
    print(f"  🏆 上升之星 TOP {top_n}")
    print(f"  {'='*90}")
    print(f"  {'排名':<5} {'代码':<8} {'名称':<28} {'评分':>6} {'成立':>5} {'1yr':>7} {'加速':>6} {'夏普':>5} {'回撤':>7} {'限额':>6} {'池'}")
    print(f"  {'-' * 90}")

    for rank, r in enumerate(results[:top_n], 1):
        lim_str = f"¥{r['daily_limit']:,.0f}" if r.get("daily_limit") and r["daily_limit"] < 1e9 else "开放"
        pool_mark = "★" if r["in_pool"] else "+"
        print(f"  {rank:<5} {r['code']:<8} {r['name']:<28} {r['score']:>5.1%} {r['age']:>4.1f}年 "
              f"{r['xirr_1yr']:>6.1f}% {r['momentum_accel']:>+5.1f}% {r['sharpe_1yr']:>5.2f} "
              f"{r['max_drawdown']:>6.1f}% {lim_str:>6} {pool_mark}")

    # 不在池中的新发现
    not_in_pool = [r for r in results if not r["in_pool"]]
    if not_in_pool:
        print(f"\n  🆕 未在备选池中的新发现 ({len(not_in_pool)} 只):")
        for r in not_in_pool[:5]:
            print(f"     {r['code']} {r['name']} (评分 {r['score']:.1%}) — 建议加入 QDII_CANDIDATE_POOL")

    # 有加速度但回撤大的风险提示
    high_risk = [r for r in results[:top_n] if abs(r["max_drawdown"]) > 35]
    if high_risk:
        print(f"\n  ⚠️ 高回撤提示 (max DD < -35%):")
        for r in high_risk:
            print(f"     {r['code']} {r['name']}: max DD {r['max_drawdown']:.1f}%, 需注意波动风险")


def save_results(results: List[Dict]):
    """保存到 JSON + 更新 watchlist"""
    output = {
        "scan_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "criteria": {
            "min_age": MIN_AGE_YEARS,
            "max_age": MAX_AGE_YEARS,
            "equity_types": EQUITY_TYPES,
        },
        "total_scanned": len(results),
        "rising_stars": [
            {k: v for k, v in r.items() if k not in ("yearly_returns",)}
            for r in results[:15]
        ],
    }

    out_path = OUTPUT_DIR / "rising_stars.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  📁 结果已保存: {out_path}")

    # 同步到 watchlist (标记为 rising_star)
    if results:
        state = load_state()
        funds = state.setdefault("funds", {})
        for r in results[:10]:
            code = r["code"]
            if code not in funds:
                funds[code] = {
                    "name": r["name"],
                    "category": "rising_star",
                    "added": datetime.now().strftime("%Y-%m-%d"),
                    "history": [],
                }
            # 追加 rising_star 标记
            funds[code]["rising_star_score"] = r["score"]
            funds[code]["rising_star_date"] = datetime.now().strftime("%Y-%m-%d")
        save_state(state)
        print(f"  📁 Watchlist 已更新 (新增 {len([r for r in results[:10] if r['code'] not in load_state().get('funds',{})])} 只)")


# ── CLI ──────────────────────────────────────────────────────

def main():
    results = scan(verbose=True)
    print_report(results)
    if results:
        save_results(results)
    print("\n" + "=" * 90)
    print("  ✅ 扫描完成")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
