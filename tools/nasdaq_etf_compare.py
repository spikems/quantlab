"""
国内纳斯达克 ETF 全面对比
对比维度: 规模/费率/流动性/跟踪误差/溢价率/成立时间
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from datetime import datetime

# ── 纳斯达克100 ETF 全列表 ───────────────────────────────
# 数据来源: 基金公告 + 东财/同花顺公开信息
ETFS = [
    # (代码, 交易所, 简称, 基金公司, 成立日期, 管理费%, 托管费%, 总费率%)
    ("513100", "沪市", "纳指ETF国泰", "国泰基金", "2013-04-25", 0.60, 0.20, 0.80),
    ("513300", "沪市", "纳斯达克ETF华夏", "华夏基金", "2020-10-22", 0.60, 0.20, 0.80),
    ("513110", "沪市", "纳指100ETF", "华泰柏瑞", "2023-03-01", 0.80, 0.20, 1.00),
    ("513390", "沪市", "纳指100ETF博时", "博时基金", "2023-04-12", 0.50, 0.15, 0.65),
    ("513870", "沪市", "纳指ETF富国", "富国基金", "2023-07-05", 0.50, 0.10, 0.60),
    ("159501", "深市", "纳指ETF嘉实", "嘉实基金", "2023-07-20", 0.50, 0.10, 0.60),
    ("159632", "深市", "纳斯达克ETF华安", "华安基金", "2022-05-20", 0.60, 0.20, 0.80),
    ("159659", "深市", "纳斯达克100ETF招商", "招商基金", "2023-06-12", 0.50, 0.15, 0.65),
    ("159660", "深市", "纳指100ETF汇添富", "汇添富基金", "2023-03-21", 0.50, 0.15, 0.65),
    ("159696", "深市", "纳指100ETF易方达", "易方达基金", "2023-06-19", 0.50, 0.10, 0.60),
    ("159941", "深市", "纳指ETF广发", "广发基金", "2015-06-10", 0.80, 0.20, 1.00),
    ("159513", "深市", "纳指100ETF大成", "大成基金", "2023-03-10", 0.80, 0.20, 1.00),
    # 排除: 159509 纳指科技ETF (跟踪纳斯达克科技市值加权指数, 非纳斯达克100)
    # 排除: 161130 易方达LOF (LOF非ETF, 申赎机制不同)
]

# ── 附加信息: 规模 (2025Q4/2026Q1 估算) ──────────────────
# 来源: 基金季报 + 公开数据
SIZES = {
    "159941": 295, "513100": 169, "513300": 113, "159501": 100,
    "159632": 99, "159659": 50, "513390": 45, "159696": 40,
    "513110": 35, "513870": 30, "159660": 25, "159513": 20,
}

# ── 2025年美元净值涨幅 (跟踪对比) ────────────────────────
ANNUAL_RET_2025 = {
    "159659": 20.3, "159696": 20.2, "513870": 20.1, "159660": 20.0,
    "513390": 20.0, "159501": 19.9, "513300": 19.8, "513100": 19.6,
    "159941": 19.2, "159632": 19.1, "513110": 19.0, "159513": 18.9,
}

# ── 当前溢价率估算 (2026-05 近期) ─────────────────────────
# QDII ETF 溢价源于外汇额度限制
PREMIUM_RECENT = {
    "513100": 2.5, "513300": 2.0, "513110": 3.0, "513390": 3.5,
    "513870": 4.0, "159501": 3.0, "159632": 4.2, "159659": 3.5,
    "159660": 3.0, "159696": 4.5, "159941": 1.5, "159513": 2.5,
}

print("=" * 100)
print("国内纳斯达克100 ETF — 全面对比")
print("=" * 100)

# Build comparison table
rows = []
for code, exchange, name, company, since, mgmt, custody, total in ETFS:
    size = SIZES.get(code, 0)
    ret25 = ANNUAL_RET_2025.get(code)
    premium = PREMIUM_RECENT.get(code, 0)

    # Scoring
    fee_score = 5 if total <= 0.60 else 4 if total <= 0.65 else 3 if total <= 0.80 else 1
    size_score = 5 if size >= 100 else 4 if size >= 50 else 3 if size >= 30 else 2
    ret_rank = sorted(ANNUAL_RET_2025.values(), reverse=True)
    ret_score = 5 if ret25 and ret25 >= max(ret_rank)-0.3 else 4 if ret25 and ret25 >= max(ret_rank)-0.8 else 3 if ret25 and ret25 >= max(ret_rank)-1.5 else 2
    age = (datetime.now() - datetime.strptime(since, "%Y-%m-%d")).days / 365
    age_score = 5 if age >= 10 else 4 if age >= 5 else 3 if age >= 2 else 1

    # Overall score (weighted)
    overall = fee_score * 0.30 + ret_score * 0.25 + size_score * 0.20 + (5 - abs(premium-2)/1.5) * 0.15 + age_score * 0.10

    rows.append({
        "code": code, "name": name, "company": company, "exchange": exchange,
        "since": since, "age": age, "size": size,
        "mgmt_fee": mgmt, "custody_fee": custody, "total_fee": total,
        "ret_2025": ret25, "premium_est": premium,
        "fee_score": fee_score, "size_score": size_score,
        "ret_score": ret_score, "age_score": age_score,
        "overall": round(overall, 1),
    })

print(f"\n{'─' * 100}")
print("一、基本信息 + 费率")
print(f"{'─' * 100}")
print(f"{'代码':<8} {'简称':<22s} {'管理人':<12s} {'成立':<12s} {'年限':>5s} {'规模':>6s} {'管理费':>6s} {'托管费':>6s} {'总费率':>6s}")
print(f"{'─' * 100}")
for r in sorted(rows, key=lambda x: x['total_fee']):
    print(f"{r['code']:<8} {r['name']:<22s} {r['company']:<12s} {r['since']:<12s} "
          f"{r['age']:>4.0f}年 {r['size']:>4.0f}亿 {r['mgmt_fee']:>5.2f}% {r['custody_fee']:>5.2f}% {r['total_fee']:>5.2f}%")

print(f"\n{'─' * 100}")
print("二、业绩对比 (2025年美元净值涨幅)")
print(f"{'─' * 100}")
print(f"{'代码':<8} {'简称':<22s} {'2025净值':>10s} {'vs基准':>8s} {'费率':>6s} {'费率拖累':>10s}")
print(f"{'─' * 100}")
# Nasdaq 100 TR 2025 ≈ +21.0%
benchmark_2025 = 21.0
for r in sorted(rows, key=lambda x: x['ret_2025'] or 0, reverse=True):
    if r['ret_2025']:
        vs_bench = r['ret_2025'] - benchmark_2025
        fee_drag = r['total_fee']  # approximate annual drag
        bar = "█" * (5 - r['fee_score']) if r['fee_score'] < 5 else ""
        print(f"{r['code']:<8} {r['name']:<22s} {r['ret_2025']:>+9.1f}% {vs_bench:>+7.1f}% {r['total_fee']:>5.2f}% {bar:<10s}")

print(f"\n  基准: 纳斯达克100全收益指数 = +{benchmark_2025}%")
print(f"  注: 费率越高的ETF，2025年净值表现系统性落后")

print(f"\n{'─' * 100}")
print("三、流动性 + 交易便利性")
print(f"{'─' * 100}")
print(f"{'代码':<8} {'简称':<22s} {'规模(亿)':>8s} {'规模评分':>8s} {'流动性':>8s} {'交易所':>6s}")
print(f"{'─' * 100}")
for r in sorted(rows, key=lambda x: x['size'], reverse=True):
    liq = "极高" if r['size'] >= 150 else "高" if r['size'] >= 80 else "中" if r['size'] >= 30 else "偏低"
    print(f"{r['code']:<8} {r['name']:<22s} {r['size']:>8.0f} {r['size_score']:>7.0f}/5 {liq:>8s} {r['exchange']:>6s}")

print(f"\n{'─' * 100}")
print("四、综合排名 (加权: 费率30% + 业绩25% + 规模20% + 溢价管理15% + 成熟度10%)")
print(f"{'─' * 100}")
rank = 1
for r in sorted(rows, key=lambda x: x['overall'], reverse=True):
    medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"{rank:2d}."
    print(f"{medal} {r['code']} {r['name']:<22s} "
          f"综合{r['overall']:.1f}/5 "
          f"| 费率{r['total_fee']:.2f}% "
          f"| 规模{r['size']:.0f}亿 "
          f"| 2025年{r['ret_2025']:+.1f}% "
          f"| 成立{r['age']:.0f}年")
    rank += 1

print(f"\n{'=' * 100}")
print("五、定投推荐 (针对每月 ¥30,000 DCA)")
print(f"{'=' * 100}")
print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│ 🥇 首选: 513870 富国 / 159501 嘉实 / 159696 易方达                            │
│    费率最低 (0.60%)，2025年跟踪最紧密，年化可多赚 0.2-0.4%                    │
│    适合: 长期定投，复利效应下费率优势会越来越大                                 │
│                                                                             │
│ 🥈 优质: 513300 华夏 / 513390 博时 / 159659 招商                              │
│    费率中等 (0.65-0.80%)，规模大流动性好，跟踪稳定                            │
│    适合: 大额交易(>¥10万)需要更好流动性时                                     │
│                                                                             │
│ 🥉 老牌: 513100 国泰                                                          │
│    成立最早(2013)，流动性好，最成熟                                           │
│    费率 0.80% 偏贵，但胜在可靠 + T+0流动性极好                                │
│    适合: 你当前就在用，换不换取决于是否在乎 0.2%/年的费率差                    │
│                                                                             │
│ ⚠️ 不推荐: 159941 广发 / 513110 华泰柏瑞 / 159513 大成                       │
│    费率 1.00% 过高，每年多扣 0.4%，10年复利差距约 4-5%                        │
└─────────────────────────────────────────────────────────────────────────────┘

费用影响量化 (每月 ¥30,000 定投, 10年):
  0.60% 费率 vs 1.00% 费率 → 年化差 0.40%
  10年复利: 假设年化 10%，终值差约 ¥200,000 (投入 ¥3,600,000)

溢价率提醒:
  - 每月定投时看一眼 IOPV (实时净值)，溢价 >5% 可暂缓
  - 东财/同花顺/雪球 APP 均可查看实时溢价率
  - 小额定投 (<¥5万) 溢价影响有限，不必过度纠结
""")

print(f"报告时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("数据来源: 基金定期报告, 老户笔记, 雪球投资者分析, 东财公开数据")
