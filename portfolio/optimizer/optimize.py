"""
组合优化引擎 — 基于实际持仓 + 限购约束给出可执行方案

运行: python -m portfolio.optimizer.optimize
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import List, Dict
import numpy as np
from portfolio.evaluator import (
    BASELINE, evaluate_portfolio, print_comparison
)
from portfolio.optimizer.portfolio_state import HOLDINGS, TOTAL_VALUE, SEVERE_LIMIT_FUNDS


# ── 场景定义 ─────────────────────────────────────────────────

def build_scenario(label: str, overrides: Dict[str, int]) -> List[Dict]:
    """基于 BASELINE，用 overrides 覆盖每日金额"""
    funds = []
    for f in BASELINE:
        code = f["code"]
        funds.append({
            **f,
            "amount": overrides.get(code, f["amount"]),
        })
    return funds


# ── 场景 A: 当前实际持仓 ─────────────────────────────────────

SCENARIO_CURRENT = build_scenario("A_当前实际", {})


# ── 场景 B: 013402 → ¥200/天 (恒生科技反转加码) ─────────────

# 013402 补齐到 2 万后改为每日 200
#   - 当前持有 1.7 万, 目标 2 万 → 一次性从债券补 ¥3,000
#   - 之后每日 ¥200 (当前 ¥400 → 达到 2 万后降为 ¥200)
SCENARIO_013402_BOOST = build_scenario("B_恒科加码", {
    "013402": 200,   # 达到 2 万目标后, 每日 ¥200 定投
})


# ── 场景 C: 激进稀释债券 → 权益 (目标 3 年后债券 ~25%) ──────

# 当前债券 43%, 3 年稀释到 25%:
#   - 权益每日 ¥1,670 (不变), 债券 ¥0
#   - 3 年后权益市值约 1670*750=125万新增, 债券无新增
#   - 如果当前权益 20万, 债券 17.4万, 3 年后权益增长 12%+ 回报
#   - 稀释速度取决于权益涨幅
#   - 我们不做极端 scenario, 只把原来给债券的 ¥300 日定投重新分配给权益
#
# 可加仓的 QDII 标的(无实质限购):
#   - 005698 华夏全球科技先锋 (限额 1万/天, 当前只用了 100)
#   - 270023 广发全球精选 (限额 2000/天, 当前只用了 100)
#   - 012733 易方达人工智能 (无限额, 当前只用了 100)
#   - 013402 华夏恒生科技 (无限额, 独立逻辑)

SCENARIO_DILUTE = build_scenario("C_稀释债券", {
    # 原来给债券的 ¥300/天 重新分配:
    "005698": 200,    # +100 (限额宽裕)
    "270023": 200,    # +100 (限额宽裕)
    "008072": 300,    # +100 (A股, 无限额)
    "013402": 200,    # 恒科加码 (达到 2 万后)
})


# ── 场景 D: 优化 → ¥2,030/天 (美股为主, 85% QDII) ──────────
# 005698 +200 (限额1万, 宽裕) | 270023 +150 (限额2K, 宽裕)
# 012733 +80 (无限额) | 008072 -100 (减A股) | 013402 → 200 (达标后)

SCENARIO_OPTIMAL = build_scenario("D_优化方案", {
    "005698": 300,    # +200
    "270023": 250,    # +150
    "012733": 180,    # +80
    "008072": 100,    # -100 (减A股, 美股为主)
    "013402": 200,    # 达标后降
})


# ── 主流程 ───────────────────────────────────────────────────

def print_scenario_header(scenario: List[Dict]):
    """打印场景概览"""
    total_daily = sum(f["amount"] for f in scenario)
    equity_qdii = sum(f["amount"] for f in scenario if f["category"].startswith("QDII"))
    a_share = sum(f["amount"] for f in scenario if f["category"].startswith("A股"))
    defense = sum(f["amount"] for f in scenario
                  if f["category"].startswith("债券") or f["category"].startswith("混合"))
    gold = sum(f["amount"] for f in scenario if f["category"] == "黄金")

    print(f"\n  {'代码':<8} {'名称':<22} {'类别':<16} {'日定投':>6}")
    print(f"  {'-' * 54}")
    for f in scenario:
        print(f"  {f['code']:<8} {f['name']:<22} {f['category']:<16} ¥{f['amount']:>5,}")
    print(f"  {'-' * 54}")
    print(f"  {'合计':>8} {'':<22} QDII权益: ¥{equity_qdii:,}  A股: ¥{a_share:,}  防御: ¥{defense:,}  黄金: ¥{gold:,}  = ¥{total_daily:,}/天")


def print_forward_projection():
    """打印前向稀释测算"""
    print(f"\n{'=' * 100}")
    print(f"  📐 前向稀释测算 — 债券从 43% → 25% 需要多久?")
    print(f"{'=' * 100}")

    # 当前状态
    equity_val = sum(h["shares_value"] for h in HOLDINGS
                     if h["category"].startswith("QDII") or h["category"].startswith("A股"))
    bond_val = sum(h["shares_value"] for h in HOLDINGS
                   if h["category"].startswith("债券") or h["category"].startswith("混合"))
    gold_val = sum(h["shares_value"] for h in HOLDINGS if h["category"] == "黄金")
    total_val = equity_val + bond_val + gold_val

    daily_equity = sum(f["amount"] for f in BASELINE
                       if f["category"].startswith("QDII") or f["category"].startswith("A股"))
    daily_bond = sum(f["amount"] for f in BASELINE
                     if f["category"].startswith("债券") or f["category"].startswith("混合"))
    daily_gold = sum(f["amount"] for f in BASELINE if f["category"] == "黄金")

    print(f"\n  当前:")
    print(f"    权益 ¥{equity_val:,.0f} ({equity_val/total_val*100:.1f}%)  日定投 ¥{daily_equity:,}/天")
    print(f"    债券 ¥{bond_val:,.0f} ({bond_val/total_val*100:.1f}%)  日定投 ¥{daily_bond:,}/天")
    print(f"    黄金 ¥{gold_val:,.0f} ({gold_val/total_val*100:.1f}%)  日定投 ¥{daily_gold:,}/天")
    print(f"    总计 ¥{total_val:,.0f}  日定投 ¥{daily_equity+daily_bond+daily_gold:,}/天")

    # 每年约 250 个交易日
    trading_days = 250
    monthly_inflow = (daily_equity + daily_bond + daily_gold) * trading_days / 12

    print(f"\n  每月增量资金: ¥{monthly_inflow:,.0f}")
    print(f"  其中权益: ¥{daily_equity * trading_days / 12:,.0f}/月")

    # 分 3 种权益年化假设
    for eq_return in [0.05, 0.12, 0.20]:
        print(f"\n  ── 假设权益年化 {eq_return:.0%}, 债券年化 4% ──")
        e_val, b_val, g_val = equity_val, bond_val, gold_val
        e_inflow = daily_equity * trading_days
        b_inflow = daily_bond * trading_days
        g_inflow = daily_gold * trading_days

        for yr in range(1, 6):
            # 年初注入
            e_val = e_val * (1 + eq_return) + e_inflow
            b_val = b_val * 1.04 + b_inflow
            g_val = g_val * 1.06 + g_inflow
            total = e_val + b_val + g_val
            bond_pct = b_val / total * 100
            marker = " ← 25% 目标" if bond_pct <= 25 else ""
            print(f"    第 {yr} 年末: 权益 ¥{e_val:,.0f} 债券 ¥{b_val:,.0f} ({bond_pct:.1f}%) 黄金 ¥{g_val:,.0f}{marker}")


def main():
    print("=" * 100)
    print("  🔧 组合优化引擎 — 基于实际持仓 + 限购约束")
    print("  日期: 2026-05-17")
    print("=" * 100)

    # ── 限购提醒 ──
    print(f"\n  ⚠️ 严重限购标的 (≤100元/天): {', '.join(SEVERE_LIMIT_FUNDS)}")
    print(f"    这些基金的现有限额是稀缺资源，停止定投后无法恢复！")

    # ── 各场景 ──
    scenarios = [
        ("A — 当前实际 (¥1,670/天)", SCENARIO_CURRENT),
        ("D — 优化方案 (¥2,030/天, 85%美股)", SCENARIO_OPTIMAL),
    ]

    for label, scenario in scenarios:
        print(f"\n{'─' * 100}")
        print(f"  📋 场景 {label}")
        print(f"{'─' * 100}")
        print_scenario_header(scenario)

    # ── 回测对比 ──
    print(f"\n{'=' * 100}")
    print(f"  📊 历史回测对比 (各场景如果用同样策略在过去的表现)")
    print(f"{'=' * 100}")
    print(f"  ⚠️ 注意: 回测反映历史，不代表未来。但能看出结构差异。")

    baseline = evaluate_portfolio(SCENARIO_CURRENT, label="场景A_当前")
    if not baseline:
        print("❌ 数据获取失败，请检查网络")
        return

    b_optimal = evaluate_portfolio(SCENARIO_OPTIMAL, label="场景D_优化")

    if b_optimal:
        print_comparison(baseline, b_optimal)

    # ── 前向稀释测算 ──
    print_forward_projection()

    # ── 综合建议 ──
    print(f"\n{'=' * 100}")
    print(f"  🎯 综合优化建议")
    print(f"{'=' * 100}")

    print(f"""
  1. 【立即可做】013402 恒生科技:
     - 从债券 (003949/010011/014678 任意一只) 赎回 ¥3,000
     - 一次性买入 013402, 使持有达到 ¥20,000
     - 然后将每日定投从 ¥400 降为 ¥200
     - 影响: 释放 ¥200/天现金流, 同时维持恒生科技敞口

  2. 【立即可做】债券停止定投，稀释到 25%:
     - 当前债券 ¥0/天定投 → 自然稀释中
     - 按权益年化 12% 算，约 3 年后债券降至 25%
     - 按权益年化 20% 算，约 2 年后降至 25%
     - 按权益年化 5% 算，约 5 年后降至 25%
     - 不需主动卖债券(债券本身不差, 只是增量不再追加)

  3. 【等 PE=30 时执行】主动降债券到 25%:
     - 触发条件: Nasdaq 100 PE ≤ 30
     - 操作: 赎回 ~¥70,000 债券, 分散加仓到不限购的 QDII 标的
     - 目标: 债券从 43% → 25%, 释放 ~18% 仓位给权益

  4. 【不要动现有限购额度】:
     - 000834 (纳指 ¥400/天), 006373, 007721, 017730, 012920
     - 这些额度一旦停止就回不来了
     - 维持现有定投不变

  5. 【可加仓的标的】(不限购或额度宽裕):
     - 005698 华夏全球科技先锋: 限额 1万/天, 当前只用了 ¥100
     - 270023 广发全球精选: 限额 2000/天, 当前只用了 ¥100
     - 012733 易方达人工智能: 无限额, 当前只用了 ¥100
     - 013402 华夏恒生科技: 无限额, 独立反转逻辑
     - 008072 景顺创业板: A股无限额
""")

    print(f"{'=' * 100}\n")


if __name__ == "__main__":
    main()
