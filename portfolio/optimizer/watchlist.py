"""
基金备选池 — QDII A 类份额候选基金 + 月度筛选历史追踪

数据持久化到 data/watchlist_state.json
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    QDII_CANDIDATE_POOL,
    WATCHLIST_STATE_FILE,
    CONSECUTIVE_FAIL_THRESHOLD,
)


# ── 备选池定义 ──────────────────────────────────────────────

# 纳指核心基金代码
NASDAQ_CORE_CODES = {"000834", "040046", "270042", "017436"}

# 恒生科技 (反转策略, 独立跟踪)
CONTRA_CODES = {"013402", "012348"}

# 卫星基金代码 = 总池 - 纳指核心 - 恒生科技
SATELLITE_CODES = set(QDII_CANDIDATE_POOL.keys()) - NASDAQ_CORE_CODES - CONTRA_CODES


def _classify(code: str) -> str:
    """分类: nasdaq_core / qdii_satellite / contra"""
    if code in NASDAQ_CORE_CODES:
        return "nasdaq_core"
    if code in CONTRA_CODES:
        return "contra"
    return "qdii_satellite"


# ── 状态管理 ────────────────────────────────────────────────

def _state_path() -> Path:
    return Path(__file__).parent.parent.parent / WATCHLIST_STATE_FILE


def load_state() -> Dict:
    """加载持久化状态, 文件不存在则返回空"""
    p = _state_path()
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"funds": {}, "last_run": None}


def save_state(state: Dict):
    """保存状态到 JSON"""
    p = _state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    state["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(p, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=2, default=str)


# ── 历史追踪 ────────────────────────────────────────────────

def update_history(code: str, screen_result: Dict):
    """追加一条月度筛选记录"""
    state = load_state()
    funds = state.setdefault("funds", {})

    if code not in funds:
        funds[code] = {
            "name": QDII_CANDIDATE_POOL.get(code, ""),
            "category": _classify(code),
            "added": datetime.now().strftime("%Y-%m-%d"),
            "history": [],
        }

    entry = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "passes": screen_result.get("passes", False),
        "failures": screen_result.get("failures", []),
        "xirr_5yr": screen_result.get("xirr_5yr", 0),
        "sharpe": screen_result.get("sharpe", 0),
        "max_drawdown": screen_result.get("max_drawdown", 0),
        "tier2_count": screen_result.get("tier2_count", 0),
        "bonus_score": screen_result.get("bonus_score", 0),
    }

    # 保留最近 12 条
    funds[code]["history"].append(entry)
    if len(funds[code]["history"]) > 12:
        funds[code]["history"] = funds[code]["history"][-12:]

    save_state(state)


def get_consecutive_failures(code: str) -> int:
    """返回连续未通过的月数"""
    state = load_state()
    fund = state.get("funds", {}).get(code, {})
    history = fund.get("history", [])
    count = 0
    for entry in reversed(history):
        if not entry.get("passes", False):
            count += 1
        else:
            break
    return count


def get_last_screening(code: str) -> Optional[Dict]:
    """返回最近一次筛选结果"""
    state = load_state()
    fund = state.get("funds", {}).get(code, {})
    history = fund.get("history", [])
    return history[-1] if history else None


# ── 升级/降级判断 ───────────────────────────────────────────

def get_promotable(limit_status_fn) -> List[str]:
    """
    可升级基金: 最近一次通过 + 不限购或额度充裕。
    limit_status_fn(code) -> 'severe'|'moderate'|'open'
    """
    state = load_state()
    result = []
    for code, fund in state.get("funds", {}).items():
        last = get_last_screening(code)
        if last and last.get("passes"):
            ls = limit_status_fn(code)
            if ls != "severe":
                result.append(code)
    # 按 bonus_score 降序
    result.sort(key=lambda c: get_last_screening(c).get("bonus_score", 0), reverse=True)
    return result


def get_demotable() -> List[str]:
    """可降级基金: 连续 N 月未通过"""
    state = load_state()
    result = []
    for code in state.get("funds", {}):
        if get_consecutive_failures(code) >= CONSECUTIVE_FAIL_THRESHOLD:
            result.append(code)
    return result


def get_newly_watched(min_months: int = 1, max_months: int = 3) -> List[str]:
    """新观察基金: 历史 1-3 个月且通过筛选"""
    state = load_state()
    result = []
    for code, fund in state.get("funds", {}).items():
        history = fund.get("history", [])
        if min_months <= len(history) <= max_months:
            if history[-1].get("passes"):
                result.append(code)
    return result


def all_codes() -> List[str]:
    """返回备选池所有代码"""
    return list(QDII_CANDIDATE_POOL.keys())


def all_state_codes() -> List[str]:
    """返回已有历史追踪的所有代码"""
    state = load_state()
    return list(state.get("funds", {}).keys())
