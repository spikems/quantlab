"""
基金经理索引系统 — 构建经理→基金映射 + 复合XIRR计算

核心逻辑:
1. fund_scale_open_sina(QDII) 获取全市场 QDII 的基金经理字段
2. 构建 {经理名: [基金代码]} 索引
3. 对经理管理的每只基金跑 screener.screen_fund() 获取 5年XIRR
4. 取均值 = 经理复合XIRR
5. 缓存到 data/manager_index.json
"""

import sys
import json
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import Dict, List, Optional
from collections import defaultdict

from config import MONTHLY_REQUEST_DELAY, MONTHLY_RESULTS_DIR
from portfolio.optimizer.screener import screen_fund

MANAGER_INDEX_FILE = str(Path(__file__).parent.parent.parent / "data" / "manager_index.json")


def build_manager_index(force_refresh: bool = False,
                        fund_filter: set = None) -> Dict[str, dict]:
    """
    构建基金经理索引。

    Args:
        force_refresh: 强制重建
        fund_filter: 只计算这些基金的XIRR (set of codes), None=全部

    Returns:
        {manager_name: {
            "funds": [fund_code, ...],
            "composite_xirr_5yr": float | None,
            "funds_with_xirr": int,
            "total_funds_managed": int,
            "updated_at": "YYYY-MM-DD",
        }}
    """
    # 尝试读缓存 (有filter时不用缓存，因为数据可能不完整)
    if not force_refresh and fund_filter is None:
        cached = _load_index()
        if cached:
            return cached

    print("[manager_index] 构建基金经理索引...")

    # 获取全市场 QDII 基金
    try:
        import akshare as ak
        df = ak.fund_scale_open_sina(symbol="QDII基金")
        df["基金代码"] = df["基金代码"].astype(str).str.zfill(6)
    except Exception as e:
        print(f"[manager_index] 获取QDII基金列表失败: {e}")
        return {}

    # 构建 经理名 → 基金代码 映射
    manager_funds: Dict[str, List[str]] = defaultdict(list)

    for _, row in df.iterrows():
        code = row["基金代码"]
        manager_str = str(row.get("基金经理", ""))
        if not manager_str or manager_str == "nan":
            continue

        for name in _split_managers(manager_str):
            manager_funds[name].append(code)

    print(f"[manager_index] 共 {len(df)} 只QDII基金, {len(manager_funds)} 位基金经理")

    # 确定需要计算XIRR的基金集合
    if fund_filter:
        funds_to_score = fund_filter
    else:
        funds_to_score = set(df["基金代码"].tolist())

    # 先对所有需要的基金跑一次 screen_fund，缓存结果
    print(f"[manager_index] 计算 {len(funds_to_score)} 只基金的XIRR...")
    fund_xirr: Dict[str, float] = {}
    codes_list = sorted(funds_to_score)
    for i, code in enumerate(codes_list):
        if i > 0:
            time.sleep(MONTHLY_REQUEST_DELAY)
        result = screen_fund(code, verbose=False)
        if "error" not in result:
            xirr = result.get("xirr_5yr", 0)
            if xirr and xirr > -90:
                fund_xirr[code] = xirr

    # 计算每位经理的复合 XIRR
    index = {}
    for name, fund_codes in manager_funds.items():
        xirrs = [fund_xirr[c] for c in fund_codes if c in fund_xirr]
        composite_xirr = round(sum(xirrs) / len(xirrs), 2) if xirrs else None

        index[name] = {
            "funds": fund_codes,
            "composite_xirr_5yr": composite_xirr,
            "funds_with_xirr": len(xirrs),
            "total_funds_managed": len(fund_codes),
            "updated_at": time.strftime("%Y-%m-%d"),
        }

    # 保存缓存
    _save_index(index)
    print(f"[manager_index] 索引完成, {len(index)} 位经理")

    return index


# 基金代码 → 基金经理名 缓存
_fund_manager_cache: Dict[str, List[str]] = {}


def _lookup_fund_manager_names(fund_code: str) -> List[str]:
    """从基金基本信息API获取基金经理名"""
    if fund_code in _fund_manager_cache:
        return _fund_manager_cache[fund_code]
    try:
        import akshare as ak
        df = ak.fund_individual_basic_info_xq(fund_code)
        row = df[df["item"] == "基金经理"]
        if len(row) > 0:
            mgr_str = str(row["value"].values[0])
            names = _split_managers(mgr_str)
            _fund_manager_cache[fund_code] = names
            return names
    except Exception:
        pass
    _fund_manager_cache[fund_code] = []
    return []


def get_manager_xirr(manager_name: str, index: Dict = None) -> Optional[float]:
    """获取单个经理的复合XIRR"""
    if index is None:
        index = _load_index() or {}
    entry = index.get(manager_name, {})
    return entry.get("composite_xirr_5yr")


def get_fund_manager_stats(fund_code: str, index: Dict = None,
                           fund_xirr: float = None) -> Dict:
    """
    获取某只基金所有经理的统计信息。
    先通过 index 中基金→经理的映射查找，找不到则通过 API 查经理名再在 index 中反查。

    如果经理已找到但无复合XIRR，自动计算经理管理的其他基金的XIRR。

    Returns:
        {"managers": [name, ...], "best_xirr": float, "avg_xirr": float, "worst_xirr": float}
    """
    if index is None:
        index = _load_index() or {}

    fund_managers = []
    for name, entry in index.items():
        if fund_code in entry.get("funds", []):
            fund_managers.append(name)

    # 如果 index 中未找到该基金，通过 API 查经理名再在 index 中反查
    if not fund_managers:
        mgr_names = _lookup_fund_manager_names(fund_code)
        for name in mgr_names:
            if name in index:
                fund_managers.append(name)

    # 对找到但无XIRR的经理，现场计算
    from portfolio.optimizer.screener import screen_fund as _screen
    for name in fund_managers:
        entry = index.get(name, {})
        if entry.get("composite_xirr_5yr") is not None:
            continue
        mgr_funds = entry.get("funds", [])
        if not mgr_funds:
            continue
        xirrs = []
        for fc in mgr_funds:
            if fc == fund_code and fund_xirr is not None:
                xirr_val = fund_xirr
            else:
                time.sleep(0.3)
                r = _screen(fc, verbose=False)
                xirr_val = r.get("xirr_5yr", 0) if "error" not in r else 0
            if xirr_val and xirr_val > -90:
                xirrs.append(xirr_val)
        if xirrs:
            entry["composite_xirr_5yr"] = round(sum(xirrs) / len(xirrs), 2)
            entry["funds_with_xirr"] = len(xirrs)

    xirrs = []
    for name in fund_managers:
        entry = index.get(name, {})
        xirr = entry.get("composite_xirr_5yr")
        if xirr is not None:
            xirrs.append(xirr)

    return {
        "managers": fund_managers,
        "best_xirr": round(max(xirrs), 2) if xirrs else None,
        "avg_xirr": round(sum(xirrs) / len(xirrs), 2) if xirrs else None,
        "worst_xirr": round(min(xirrs), 2) if xirrs else None,
        "manager_count": len(fund_managers),
    }


def _split_managers(manager_str: str) -> List[str]:
    """拆分'狄星华 徐成' → ['狄星华', '徐成']"""
    names = []
    for sep in ["、", "，", ",", "  ", " "]:
        if sep in manager_str:
            parts = [p.strip() for p in manager_str.split(sep) if p.strip()]
            if len(parts) > 1:
                return parts
    # 没有分隔符, 尝试按空格拆 (中文名可能无空格)
    parts = manager_str.strip().split()
    return [p for p in parts if p]


def _load_index() -> Optional[Dict]:
    path = Path(MANAGER_INDEX_FILE)
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _save_index(index: Dict):
    path = Path(MANAGER_INDEX_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    index = build_manager_index(force_refresh=True)
    if index:
        # 打印前10位经理
        sorted_managers = sorted(
            [(n, e) for n, e in index.items() if e.get("composite_xirr_5yr")],
            key=lambda x: x[1]["composite_xirr_5yr"] or 0, reverse=True
        )
        print(f"\n{'经理':<12} {'管理基金数':>8} {'复合XIRR':>10}")
        print("-" * 35)
        for name, entry in sorted_managers[:10]:
            print(f"{name:<12} {entry['total_funds_managed']:>8} {entry['composite_xirr_5yr']:>9.2f}%")
