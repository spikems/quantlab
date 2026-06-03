"""
持仓快照 — 2026-05-18
记录当前实际持仓、每日定投金额、限购状态，供优化器调用。

变更历史:
  - 2026/5/17: 270023 (广发全球精选, DD -54.4%) → 006555 (浦银全球智能, DD -32.9%)
  - 2026/5/18: 新增 016701 (银华海外数字经济, QDII不限购, 夏普1.17)
  - 2026/5/18: 撤销均衡优化方案 (PE高位减仓债券风险大，等PE<26再动)
"""

from typing import Dict, List

# ── 当前持仓明细 ─────────────────────────────────────────────

HOLDINGS: List[Dict] = [
    {
        "code": "006373",
        "name": "国富全球科技互联",
        "category": "QDII-全球科技",
        "shares_value": 33746,
        "return_pct": 70.56,
        "daily_dca": 100,
        "purchase_limit": 100,
        "limit_note": "QDII额度紧张，几乎等于关门",
    },
    {
        "code": "000834",
        "name": "大成纳斯达克100",
        "category": "QDII-纳指",
        "shares_value": 84176,
        "return_pct": 25.0,
        "daily_dca": 400,
        "purchase_limit": 100,
        "limit_note": "⚠️ 限购极严 (直销100/代销10)，现存定投可能是遗留额度，停止后无法恢复",
    },
    {
        "code": "012733",
        "name": "易方达人工智能主题",
        "category": "A股-AI主题",
        "shares_value": 16000,
        "return_pct": 25.0,
        "daily_dca": 100,
        "purchase_limit": 0,
        "limit_note": "暂无申购限制",
    },
    {
        "code": "006555",
        "name": "浦银安盛全球智能科技A",
        "category": "QDII-全球科技",
        "shares_value": 11000,
        "return_pct": 0.0,
        "daily_dca": 100,
        "purchase_limit": 100,
        "limit_note": "2026/5/17 替换270023→006555，限购100/天 (回撤-32.9%,夏普0.71)",
    },
    {
        "code": "014678",
        "name": "永赢添添悦混合A",
        "category": "混合-偏债",
        "shares_value": 62000,
        "return_pct": 3.18,
        "daily_dca": 0,
        "purchase_limit": 0,
        "limit_note": "偏债混合，无申购限制",
    },
    {
        "code": "008072",
        "name": "景顺创业板综指增强",
        "category": "A股-创业板",
        "shares_value": 5000,
        "return_pct": 13.0,
        "daily_dca": 200,
        "purchase_limit": 0,
        "limit_note": "A股基金，无申购限制",
    },
    {
        "code": "005698",
        "name": "华夏全球科技先锋",
        "category": "QDII-全球科技",
        "shares_value": 5000,
        "return_pct": 13.0,
        "daily_dca": 200,
        "purchase_limit": 10000,
        "limit_note": "2026/4/27起限额10000元/天，定投¥200/天",
    },
    {
        "code": "001668",
        "name": "汇添富全球移动互联A",
        "category": "QDII-全球科技",
        "shares_value": 0,            # 新建仓位
        "return_pct": 0.0,
        "daily_dca": 100,            # 新增定投
        "purchase_limit": 5000,
        "limit_note": "2026/5/23新增：Alpha+4.1%,Sharpe0.84,2022回撤-29%(vs005698的-37%),日限¥5K",
    },
    {
        "code": "017730",
        "name": "嘉实全球产业升级",
        "category": "QDII-全球产业",
        "shares_value": 2241,
        "return_pct": 13.0,
        "daily_dca": 100,
        "purchase_limit": 100,
        "limit_note": "代销渠道限额100元/天，直销10万/天",
    },
    {
        "code": "003949",
        "name": "兴全稳泰债券A",
        "category": "债券-长债",
        "shares_value": 46000,
        "return_pct": 0.22,
        "daily_dca": 0,
        "purchase_limit": 0,
        "limit_note": "纯债基金，无申购限制",
    },
    {
        "code": "012920",
        "name": "易方达全球成长精选",
        "category": "QDII-全球成长",
        "shares_value": 719,
        "return_pct": 11.41,
        "daily_dca": 20,
        "purchase_limit": 20,
        "limit_note": "🔴 橱窗基金！2026/5/11起限额仅20元/天，几乎无法加仓",
    },
    {
        "code": "000218",
        "name": "国泰黄金ETF联接",
        "category": "黄金",
        "shares_value": 11000,
        "return_pct": 0.0,
        "daily_dca": 50,
        "purchase_limit": 0,
        "limit_note": "黄金ETF联接，暂无申购限制",
    },
    {
        "code": "010011",
        "name": "景顺景颐招利债券A",
        "category": "债券-混合二级",
        "shares_value": 66000,
        "return_pct": -0.23,
        "daily_dca": 0,
        "purchase_limit": 0,
        "limit_note": "二级债基，无申购限制",
    },
    {
        "code": "013402",
        "name": "华夏恒生科技ETF联接",
        "category": "QDII-恒生科技",
        "shares_value": 17000,
        "return_pct": -1.25,
        "daily_dca": 100,
        "target_dca_after_20k": 100,
        "purchase_limit": 20000000,
        "limit_note": "日投已降至¥100，恒生科技低位，等反转",
    },
    {
        "code": "016701",
        "name": "银华海外数字经济量化选股A",
        "category": "QDII-全球科技",
        "shares_value": 15000,
        "return_pct": 0.0,
        "daily_dca": 100,
        "purchase_limit": 100000,
        "limit_note": "2026/5/18新增：QDII不限购(¥10万/天)，夏普1.17，3.2年XIRR+32.5%",
    },
]

# ── 汇总统计 ─────────────────────────────────────────────────

TOTAL_VALUE = sum(h["shares_value"] for h in HOLDINGS)
TOTAL_DAILY_DCA = sum(h["daily_dca"] for h in HOLDINGS)

# 按类别汇总
def _cat_sum(cat: str) -> float:
    return sum(h["shares_value"] for h in HOLDINGS if h["category"] == cat)

CATEGORY_BREAKDOWN = {
    "QDII-全球科技": _cat_sum("QDII-全球科技"),
    "QDII-纳指": _cat_sum("QDII-纳指"),
    "QDII-AI主题": _cat_sum("QDII-AI主题"),
    "QDII-全球精选": _cat_sum("QDII-全球精选"),
    "QDII-全球产业": _cat_sum("QDII-全球产业"),
    "QDII-全球成长": _cat_sum("QDII-全球成长"),
    "QDII-恒生科技": _cat_sum("QDII-恒生科技"),
    "A股-创业板": _cat_sum("A股-创业板"),
    "债券-长债": _cat_sum("债券-长债"),
    "债券-混合二级": _cat_sum("债券-混合二级"),
    "混合-偏债": _cat_sum("混合-偏债"),
    "黄金": _cat_sum("黄金"),
}

# 大类汇总
EQUITY_QDII = sum(v for k, v in CATEGORY_BREAKDOWN.items() if k.startswith("QDII"))
EQUITY_A = CATEGORY_BREAKDOWN.get("A股-创业板", 0)
DEFENSE = CATEGORY_BREAKDOWN.get("债券-长债", 0) + CATEGORY_BREAKDOWN.get("债券-混合二级", 0) + CATEGORY_BREAKDOWN.get("混合-偏债", 0)
GOLD = CATEGORY_BREAKDOWN.get("黄金", 0)

# ── 限购严重程度分级 ─────────────────────────────────────────

def get_limit_status(code: str) -> str:
    """返回限购状态: 'severe'(≤100), 'moderate'(100-10000), 'open'(>10000)"""
    for h in HOLDINGS:
        if h["code"] == code:
            limit = h["purchase_limit"]
            if limit == 0:
                return "open"
            if limit <= 100:
                return "severe"
            if limit <= 10000:
                return "moderate"
            return "open"
    return "unknown"

SEVERE_LIMIT_FUNDS = [h["code"] for h in HOLDINGS if get_limit_status(h["code"]) == "severe"]
# 006373, 000834, 006555, 017730, 012920 (QDII 几乎全限购 ¥100/天)

# ── 当前增量资金分配 ──────────────────────────────────────────

DAILY_INFLOW = {
    "QDII_equity": sum(h["daily_dca"] for h in HOLDINGS if h["category"].startswith("QDII")),
    "A_share": sum(h["daily_dca"] for h in HOLDINGS if h["category"].startswith("A股")),
    "defense": sum(h["daily_dca"] for h in HOLDINGS if h["category"].startswith("债券") or h["category"].startswith("混合")),
    "gold": sum(h["daily_dca"] for h in HOLDINGS if h["category"] == "黄金"),
}

# ── 可直接调仓的"自由资金"（无申购限制 + 非限购标的）─────────

FREE_FUNDS = [h for h in HOLDINGS if h["purchase_limit"] == 0 and h["daily_dca"] == 0]
# 003949 (4.6万), 010011 (6.6万), 014678 (6.2万) — 合计 ~17.4万可调用

# ── 便捷查询 ─────────────────────────────────────────────────

HOLDINGS_BY_CODE: Dict[str, Dict] = {h["code"]: h for h in HOLDINGS}
DAILY_DCA_BY_CODE: Dict[str, int] = {h["code"]: h["daily_dca"] for h in HOLDINGS}

# 按标签分类 (用于月度监控)
def _by_tag(tag: str) -> list:
    """查找 category 包含 tag 的持仓"""
    return [h for h in HOLDINGS if tag in h["category"]]

HOLDINGS_NASDAQ = _by_tag("纳指")
HOLDINGS_QDII_SATELLITE = [h for h in HOLDINGS
                            if h["category"].startswith("QDII") and "纳指" not in h["category"] and "恒生科技" not in h["category"]]
HOLDINGS_CONTRA = _by_tag("恒生科技")
HOLDINGS_A_SHARE = _by_tag("A股")
HOLDINGS_DEFENSE = [h for h in HOLDINGS if "债券" in h["category"] or "混合" in h["category"]]
HOLDINGS_GOLD = _by_tag("黄金")

# ── BASELINE 格式转换 ───────────────────────────────────────

def to_baseline() -> list:
    """将 HOLDINGS 转为 evaluator.py 所需的 BASELINE 格式"""
    return [
        {"code": h["code"], "name": h["name"],
         "amount": h["daily_dca"], "category": h["category"]}
        for h in HOLDINGS
    ]
