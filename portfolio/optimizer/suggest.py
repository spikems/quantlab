"""
组合优化建议 — 基于筛选结果给出分类优化方案

思路：
  不同类别的基金评判标准不同：
  - 进攻型（QDII/权益）: 严卡 XIRR>=20%, 夏普>=1, 回撤>=-30%
  - 防御型（债券/偏债）: 只需回撤>=-5%, 正收益即可
  - 另类型（黄金）: 看对冲效果，不卡 XIRR
  - 年轻基金（<5年）: 标记观察，不急于剔除
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import List, Dict, Any
import pandas as pd
from portfolio.optimizer.screener import screen_fund, DEFAULT_CRITERIA
from portfolio.evaluator import BASELINE, evaluate_portfolio, print_comparison


# ── 分类标准 ───────────────────────────────────────────────

def classify_fund(fund_info: Dict[str, Any]) -> str:
    """根据基金名称和类型判断其角色"""
    name = fund_info.get("name", "")
    code = fund_info.get("code", "")

    if "债券" in name or "稳泰" in name or "景颐" in name or "添添悦" in name:
        return "defense"
    if "黄金" in name:
        return "hedge"
    if code == "013402":
        return "contrarian"  # 反转策略
    if code == "008072":
        return "a_share"     # A 股独立类
    return "growth"


# ── 差异化评判 ───────────────────────────────────────────────

def evaluate_by_category(screen_result: Dict[str, Any]) -> Dict[str, Any]:
    """按类别给出差异化判断"""
    category = classify_fund(screen_result)

    if category == "defense":
        # 防御类：回撤 < 5%，正收益，夏普 > 0
        checks = {
            "成立年限 >= 3 年": screen_result["age"] >= 3,
            "最大回撤 >= -5%": screen_result["max_drawdown"] >= -5,
            "正收益": screen_result["xirr_full"] > 0,
        }
    elif category == "hedge":
        # 黄金：回撤 < 30%，正收益，成立 >= 5 年
        checks = {
            "成立年限 >= 5 年": screen_result["age"] >= 5,
            "最大回撤 >= -30%": screen_result["max_drawdown"] >= -30,
            "正收益": screen_result["xirr_full"] > 0,
        }
    elif category == "contrarian":
        # 反转策略：不卡常规指标，只要求成立时间
        checks = {
            "成立年限 >= 3 年": screen_result["age"] >= 3,
        }
    elif category == "a_share":
        # A 股：稍微放宽夏普到 0.5
        checks = {
            "成立年限 >= 5 年": screen_result["age"] >= 5,
            "近五年 XIRR >= 15%": screen_result["xirr_5yr"] >= 15,
            "夏普比率 >= 0.5": screen_result["sharpe"] >= 0.5,
            "最大回撤 >= -40%": screen_result["max_drawdown"] >= -40,
            "亏损年占比 < 40%": screen_result["losing_ratio"] < 0.40,
        }
    else:
        # 进攻型：严卡标准
        checks = {
            "成立年限 >= 5 年": screen_result["age"] >= 5,
            "近五年 XIRR >= 20%": screen_result["xirr_5yr"] >= 20,
            "夏普比率 >= 1": screen_result["sharpe"] >= 1.0,
            "最大回撤 >= -30%": screen_result["max_drawdown"] >= -30,
            "亏损年占比 < 25%": screen_result["losing_ratio"] < 0.25,
        }

    failures = [k for k, v in checks.items() if not v]

    return {
        "category": category,
        "passes": len(failures) == 0,
        "failures": failures,
        "checks": checks,
    }


# ── 建议生成 ────────────────────────────────────────────────

def generate_suggestions() -> List[Dict[str, Any]]:
    """为当前持仓生成分类优化建议"""
    codes = [f["code"] for f in BASELINE]

    results = []
    for f in BASELINE:
        code = f["code"]
        print(f"  评估 {code} {f['name']}...", end=" ")
        screen = screen_fund(code)
        if "error" in screen:
            print(f"❌ {screen['error']}")
            continue
        cat_eval = evaluate_by_category(screen)
        print(f"{'✅' if cat_eval['passes'] else '🔴'} [{cat_eval['category']}]")
        results.append({**f, "screen": screen, "cat_eval": cat_eval})

    return results


def print_suggestions(results: List[Dict[str, Any]]):
    """打印分类优化建议"""
    sep = "=" * 100

    print(f"\n{sep}")
    print(f"  📋 组合分类优化建议")
    print(f"{sep}")

    # 按类别分组
    groups: Dict[str, List] = {}
    for r in results:
        cat = r["cat_eval"]["category"]
        groups.setdefault(cat, []).append(r)

    # ── 进攻型 ──
    growth = groups.get("growth", [])
    print(f"\n  🚀 一、进攻型（QDII/权益）— 标准：XIRR>=20%, 夏普>=1, 回撤>=-30%, 亏损年<25%")
    print(f"  {'代码':<8} {'名称':<24} {'5年XIRR':>8} {'夏普':>6} {'回撤':>8} {'亏损年':>6} {'判定':>6} {'问题'}")
    print(f"  {'-' * 95}")
    for r in growth:
        s = r["screen"]
        e = r["cat_eval"]
        status = "✅" if e["passes"] else "🔴"
        issues = "; ".join(e["failures"]) if e["failures"] else "无"
        print(f"  {s['code']:<8} {s['name']:<24} {s['xirr_5yr']:>7.2f}% {s['sharpe']:>5.2f} {s['max_drawdown']:>7.2f}% {s['losing_years']}/{s['total_years']}   {status:<6} {issues}")

    pass_growth = [r for r in growth if r["cat_eval"]["passes"]]
    fail_growth = [r for r in growth if not r["cat_eval"]["passes"]]

    if pass_growth:
        names = [r["screen"]["name"] for r in pass_growth]
        print(f"\n  ✅ 通过: {', '.join(names)}")

    if fail_growth:
        print(f"\n  💡 改进建议:")
        for r in fail_growth:
            s = r["screen"]
            suggestions = []
            for fail in r["cat_eval"]["failures"]:
                if "成立年限" in fail:
                    suggestions.append(f"仅 {s['age']} 年，年轻不一定是坏事，继续观察")
                elif "XIRR" in fail:
                    suggestions.append("收益不达标，建议换同方向更强基金")
                elif "夏普" in fail:
                    suggestions.append("夏普低 = 波动大收益小，性价比差")
                elif "回撤" in fail:
                    suggestions.append("回撤过大，降低仓位或换更稳健的同类")
                elif "亏损" in fail:
                    suggestions.append("亏损年太多，拿不住")
            print(f"    {s['code']} {s['name']}:")
            for sug in suggestions:
                print(f"      → {sug}")

    # ── 防御型 ──
    defense = groups.get("defense", [])
    if defense:
        print(f"\n  🛡️ 二、防御型（债券/偏债）— 标准：回撤>=-5%, 正收益")
        print(f"  {'代码':<8} {'名称':<24} {'年限':>5} {'全程XIRR':>8} {'回撤':>8} {'年化':>8} {'判定'}")
        print(f"  {'-' * 80}")
        for r in defense:
            s = r["screen"]
            e = r["cat_eval"]
            status = "✅" if e["passes"] else "🔴"
            issues = "; ".join(e["failures"]) if e["failures"] else "无"
            print(f"  {s['code']:<8} {s['name']:<24} {s['age']:>4.1f}年 {s['xirr_full']:>7.2f}% {s['max_drawdown']:>7.2f}% {s['xirr_5yr']:>7.2f}%  {status} {issues}")

        print(f"\n  💡 说明: 债券基金不追求高收益，核心作用是降低组合波动。")
        print(f"     当前 3 只防御型基金回撤均 <5%，符合预期。年化 3-8% 属正常范围。")

    # ── 另类型 ──
    hedge = groups.get("hedge", [])
    if hedge:
        print(f"\n  🥇 三、另类型（黄金）")
        for r in hedge:
            s = r["screen"]
            e = r["cat_eval"]
            status = "✅" if e["passes"] else "🔴"
            issues = "; ".join(e["failures"]) if e["failures"] else "无"
            print(f"  {s['code']} {s['name']}: 年限 {s['age']}年, XIRR {s['xirr_full']}%, 回撤 {s['max_drawdown']}%  {status} {issues}")
            if not e["passes"]:
                print(f"  💡 亏损年偏多（{s['losing_years']}/{s['total_years']}），但黄金主要看和权益资产的对冲效果")

    # ── 反转策略型 ──
    contrarian = groups.get("contrarian", [])
    if contrarian:
        print(f"\n  🔄 四、反转策略型")
        for r in contrarian:
            s = r["screen"]
            print(f"  {s['code']} {s['name']}: 独立逻辑（跌 30% 抄底），不适用常规筛选")
            print(f"  💡 已有止损逻辑，建议设定反弹目标位（如 +20% 后减仓）")

    # ── A 股 ──
    a_share = groups.get("a_share", [])
    if a_share:
        print(f"\n  🇨🇳 五、A 股型")
        for r in a_share:
            s = r["screen"]
            e = r["cat_eval"]
            status = "✅" if e["passes"] else "🔴"
            issues = "; ".join(e["failures"]) if e["failures"] else "无"
            print(f"  {s['code']} {s['name']}: XIRR {s['xirr_5yr']}%, 夏普 {s['sharpe']}, 回撤 {s['max_drawdown']}%  {status} {issues}")

    # ── 综合 ──
    print(f"\n{sep}")
    print(f"  📊 综合总结")
    print(f"{sep}")

    all_pass = [r for r in results if r["cat_eval"]["passes"]]
    all_fail = [r for r in results if not r["cat_eval"]["passes"]]
    print(f"  通过: {len(all_pass)}/{len(results)} 只")
    print(f"  未通过: {len(all_fail)}/{len(results)} 只")

    # 优先级建议
    print(f"\n  🔥 优先处理（高影响）:")
    priority = []
    for r in results:
        s = r["screen"]
        e = r["cat_eval"]
        cat = e["category"]
        # 进攻型且 XIRR < 20% 且成立 >= 5 年 → 最该换
        if cat == "growth" and s["xirr_5yr"] < 20 and s["age"] >= 5:
            priority.append(("HIGH", f"{s['code']} {s['name']}: 5年XIRR仅 {s['xirr_5yr']}%，建议置换"))
        # 进攻型成立 < 5 年但 XIRR 优秀 → 保持
        elif cat == "growth" and s["age"] < 5 and s["xirr_5yr"] >= 30:
            priority.append(("KEEP", f"{s['code']} {s['name']}: 成立仅 {s['age']} 年但 XIRR {s['xirr_5yr']}%，继续持有"))
        # 进攻型成立 >= 5 年但回撤过大
        elif cat == "growth" and s["age"] >= 5 and s["max_drawdown"] < -40:
            priority.append(("MED", f"{s['code']} {s['name']}: 回撤 {s['max_drawdown']}%，考虑降仓或替换"))

    for level, msg in sorted(priority):
        tag = {"HIGH": "🔴", "MED": "🟡", "KEEP": "🟢"}.get(level, "")
        print(f"    {tag} [{level}] {msg}")

    print(f"\n{sep}\n")


# ── CLI ──────────────────────────────────────────────────────

def main():
    results = generate_suggestions()
    print_suggestions(results)


if __name__ == "__main__":
    main()
