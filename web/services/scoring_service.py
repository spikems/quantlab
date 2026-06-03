"""Single fund 5-dimension scoring service + yearly returns."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from typing import Optional

from portfolio.optimizer.scoring_model import evaluate_fund
from lib import data_fetcher

ROOT = Path(__file__).parent.parent.parent
CACHE_DIR = ROOT / "data" / "cache" / "fund_nav"


def _load_cached_nav(fund_code: str) -> Optional[pd.DataFrame]:
    """从本地 CSV 缓存加载基金净值，避免重复网络请求。"""
    csv_file = CACHE_DIR / f"{fund_code}.csv"
    if not csv_file.exists():
        return None
    try:
        df = pd.read_csv(csv_file)
        if "净值日期" not in df.columns or "单位净值" not in df.columns:
            return None
        df = df.rename(columns={"净值日期": "日期", "单位净值": "收盘"})
        df["日期"] = pd.to_datetime(df["日期"])
        df["收盘"] = pd.to_numeric(df["收盘"], errors="coerce")
        df = df.dropna(subset=["收盘", "日期"]).sort_values("日期").reset_index(drop=True)
        if len(df) < 100:
            return None
        return df
    except Exception:
        return None


def _build_screener_info(df: pd.DataFrame) -> Optional[dict]:
    """从 cached NAV 构建 screener info dict，用于打分。"""
    from portfolio.optimizer.screener import _safe_simulate, _calc_yearly_stats
    from lib.indicators import calculate_recovery_days

    fund_start = df.iloc[0]["日期"]
    fund_end = df.iloc[-1]["日期"]
    age_years = (fund_end - fund_start).days / 365.25

    five_yr_ago = fund_end - pd.DateOffset(years=5)
    df_5yr = df[df["日期"] >= five_yr_ago]
    r_5yr = _safe_simulate(df_5yr, 100) if len(df_5yr) >= 200 else None
    r_full = _safe_simulate(df, 100)

    yearly_returns, losing_years, max_dd = _calc_yearly_stats(df)
    total_years = len(yearly_returns)
    losing_ratio = losing_years / total_years if total_years > 0 else 1.0

    sharpe = r_5yr["sharpe_ratio"] if r_5yr else 0
    xirr_5yr = r_5yr["annual_return_xirr"] if r_5yr else 0
    xirr_full = r_full["annual_return_xirr"] if r_full else 0

    recovery_days = calculate_recovery_days(df["收盘"].values)

    # 3年滚动最低XIRR
    xirr_3yr_min = None
    if len(df) >= 3 * 252:
        three_yr = pd.DateOffset(years=3)
        step = pd.DateOffset(years=1)
        ws = fund_start
        xs = []
        while ws + three_yr <= fund_end:
            we = ws + three_yr
            dw = df[(df["日期"] >= ws) & (df["日期"] <= we)]
            if len(dw) >= 400:
                rw = _safe_simulate(dw, 100)
                if rw:
                    x = rw.get("annual_return_xirr", np.nan)
                    if not np.isnan(x):
                        xs.append(x)
            ws += step
        if xs:
            xirr_3yr_min = round(min(xs), 2)

    return {
        "code": "",  # 调用方补
        "name": "",
        "fund_type": "",  # 调用方从 screener 或 akshare 补
        "age": round(age_years, 1),
        "xirr_5yr": round(xirr_5yr, 2),
        "xirr_full": round(xirr_full, 2),
        "xirr_3yr_min": xirr_3yr_min,
        "sharpe": round(sharpe, 2),
        "max_drawdown": round(max_dd, 2),
        "losing_years": losing_years,
        "total_years": total_years,
        "losing_ratio": round(losing_ratio, 2),
        "yearly_returns": yearly_returns,
        "recovery_days": recovery_days,
    }


def _yearly_from_nav(fund_code: str) -> list:
    """从缓存 CSV 计算年度收益列表；缓存不存在则通过网络拉取。"""
    csv_file = CACHE_DIR / f"{fund_code}.csv"
    df = None
    try:
        if csv_file.exists():
            df = pd.read_csv(csv_file)
        else:
            # Fallback: 从 akshare 拉取
            df = data_fetcher.get_fund_data(fund_code)[0]
            if df is None:
                return []
    except Exception:
        return []

    if df is None or len(df) == 0:
        return []

    # 兼容不同列名：'净值日期'/'单位净值' (QDII) 或 '日期'/'收盘' (ETF)
    if "净值日期" in df.columns:
        date_col, nav_col = "净值日期", "单位净值"
    elif "日期" in df.columns:
        date_col, nav_col = "日期", "收盘"
    else:
        return []

    try:
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col).sort_index()
        nav = df[nav_col].astype(float).dropna()
    except Exception:
        return []

    yearly = []
    for year in range(nav.index.min().year, nav.index.max().year + 1):
        yd = nav[nav.index.year == year]
        if len(yd) < 2:
            continue
        s = float(yd.iloc[0])
        e = float(yd.iloc[-1])
        yearly.append({
            "year": year,
            "start_nav": round(s, 4),
            "end_nav": round(e, 4),
            "return_pct": round((e / s - 1) * 100, 2),
        })
    return yearly


def _get_fund_type(fund_code: str) -> str:
    """从 akshare 获取基金类型（指数型/ETF等）。"""
    try:
        import akshare as ak
        all_funds = ak.fund_name_em()
        match = all_funds[all_funds["基金代码"] == fund_code]
        return match.iloc[0]["基金类型"] if len(match) > 0 else ""
    except Exception:
        return ""


def get_fund_score(fund_code: str) -> dict:
    cached = _load_cached_nav(fund_code)
    if cached is not None:
        info = _build_screener_info(cached)
        if info is not None:
            from portfolio.optimizer.scoring_model import ScoreModel, _get_manager_index
            from portfolio.optimizer.manager_index import get_fund_manager_stats

            info["fund_type"] = _get_fund_type(fund_code)

            index = _get_manager_index()
            mgr_stats = get_fund_manager_stats(fund_code, index, fund_xirr=info.get("xirr_5yr"))
            info["manager_info"] = {
                **mgr_stats,
                "tenure_years": info.get("age", 0),
                "recent_change": False,
                "total_funds_managed": len(index.get(
                    (mgr_stats.get("managers") or [""])[0], {}
                ).get("funds", [])),
            }

            model = ScoreModel()
            result = model.evaluate(info)
            result.fund_code = fund_code
            yearly = _yearly_from_nav(fund_code)
        else:
            result = evaluate_fund(fund_code, verbose=False)
            yearly = []
    else:
        result = evaluate_fund(fund_code, verbose=False)
        yearly = _yearly_from_nav(fund_code)  # fallback: 通过网络拉取

    if result.grade == "exclude" and result.score == 0:
        return {
            "fund_code": fund_code,
            "fund_name": result.fund_name or "未知基金",
            "score": 0,
            "grade": "exclude",
            "grade_label": result.grade_label or "数据不足",
            "error": result.fund_name,
            "dimensions": [],
            "yearly": [],
        }

    return {
        "fund_code": result.fund_code,
        "fund_name": result.fund_name,
        "score": round(result.score, 1),
        "grade": result.grade,
        "grade_label": result.grade_label,
        "dimensions": [
            {
                "name": d.name,
                "raw_score": round(d.raw_score, 1),
                "max_score": round(d.max_score, 1),
                "weighted": round(d.weighted, 1),
                "detail": d.detail,
                "pct": round(d.weighted / d.max_score * 100, 1) if d.max_score > 0 else 0,
            }
            for d in result.dimensions
        ],
        "yearly": yearly,
    }


def get_fund_yearly_returns(fund_code: str) -> dict:
    yearly = _yearly_from_nav(fund_code)
    if not yearly:
        return {"error": "基金净值数据不存在或数据不足"}
    return {"fund_code": fund_code, "yearly": yearly}
