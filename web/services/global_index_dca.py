"""全球指数 DCA 定投排名服务 — 读取预计算结果"""
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from web.cache_manager import get_cache

ROOT = Path(__file__).parent.parent.parent
RESULTS_FILE = ROOT / "data" / "results" / "global_index_dca_compare.json"

CACHE_KEY = "global_index_dca"
CACHE_TTL = 24 * 3600  # 24h


def _load_global_index_dca():
    """Load global index DCA comparison from pre-computed JSON."""
    if not RESULTS_FILE.exists():
        return {"error": "数据文件不存在，请先运行 tools/global_index_dca_compare.py"}

    import json
    with open(RESULTS_FILE, encoding='utf-8') as f:
        data = json.load(f)

    results = data.get("results", [])
    results.sort(key=lambda x: x.get("score", 0), reverse=True)

    # Build all list + regions
    all_indices = []
    regions = set()
    for r in results:
        all_indices.append({
            "name": r["name"],
            "region": r["region"],
            "annual_ret": r["annual_ret"] * 100,
            "max_dd": r["max_dd"] * 100,
            "sharpe": r["sharpe"],
            "final_value": r["final_value"],
            "invested": r["invested"],
            "n_years": r["n_years"],
            "start": r["start"],
            "end": r["end"],
            "score": r.get("score", 0),
        })
        regions.add(r["region"])

    return {
        "as_of": datetime.now().strftime("%Y-%m-%d"),
        "all": all_indices,
        "regions": sorted(regions),
        "total_indices": len(results),
    }


def get_global_index_dca():
    """Get global index DCA ranking (cached)."""
    cache = get_cache()
    return cache.get(CACHE_KEY, CACHE_TTL, _load_global_index_dca)
