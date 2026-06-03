"""
训练数据集构建

遍历每周调仓日，计算特征矩阵 + next-week rank label，
拼接为全量训练数据，缓存为 Parquet。
"""
import time
from pathlib import Path
from datetime import timedelta
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
DATASET_CACHE = CACHE_DIR / "ml_etf_features_monthly.csv"


def _get_monthly_rebalance_dates(
    etf_data: Dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
) -> List[pd.Timestamp]:
    """生成每月调仓日列表（每月首个共同交易日）"""
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    all_dates: set = set()
    for df in etf_data.values():
        d = df[(df["日期"] >= start_ts) & (df["日期"] < end_ts)]
        all_dates.update(d["日期"].dt.date)

    dates = sorted(all_dates)
    if len(dates) < 2:
        return []

    months: dict = {}
    for d in dates:
        key = (d.year, d.month)
        if key not in months:
            months[key] = pd.Timestamp(d)
    return sorted(months.values())


def _compute_next_month_return(
    etf_data: Dict[str, pd.DataFrame],
    buy_date: pd.Timestamp,
    sell_date: pd.Timestamp,
) -> Dict[str, float]:
    """
    计算每只 ETF 从 buy_date 到 sell_date 的收益。
    buy_date = 本月首个交易日, sell_date = 下月首个交易日
    """
    returns = {}
    for code, df in etf_data.items():
        buy_mask = df["日期"] >= buy_date
        sell_mask = df["日期"] >= sell_date
        if not buy_mask.any() or not sell_mask.any():
            continue
        buy_price = df.loc[buy_mask.idxmax(), "收盘"]
        sell_price = df.loc[sell_mask.idxmax(), "收盘"]
        if buy_price and sell_price and buy_price > 0:
            returns[code] = float(sell_price / buy_price - 1.0)
    return returns


def build_dataset(
    etf_data: Optional[Dict[str, pd.DataFrame]] = None,
    start_date: str = "2019-01-01",
    end_date: str = "2025-12-31",
    force_refresh: bool = False,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray, np.ndarray]:
    """
    构建全量训练数据集。

    Args:
        etf_data: {code: DataFrame}, 默认从 data_loader 加载
        start_date, end_date: 数据起止日期
        force_refresh: 是否强制重建
        verbose: 是否打印进度

    Returns:
        X: feature matrix (n_samples, n_features)
        y: label series (rank percentile, 0-1)
        groups: query group (week_id, for LambdaRank)
        years: year of each sample
        codes: ETF code of each sample
    """
    if not force_refresh and DATASET_CACHE.exists():
        if verbose:
            print(f"[dataset] 使用缓存: {DATASET_CACHE}")
        df = pd.read_csv(DATASET_CACHE, dtype={"code": str, "month_id": int, "year": int})
        feature_cols = [c for c in df.columns
                       if c not in ("label", "month_id", "year", "code")]
        return (
            df[feature_cols],
            df["label"],
            df["month_id"].values,
            df["year"].values,
            df["code"].values,
        )

    if etf_data is None:
        from ml.data_loader import load_all_etf_data
        etf_data = load_all_etf_data(verbose=verbose)

    from ml.features import compute_features
    from ml.universe import get_sector_map, get_name_map, get_etf_universe

    sector_map = get_sector_map()
    name_map = get_name_map()
    etf_meta = get_etf_universe()

    # 生成月调仓日
    rebalance_dates = _get_monthly_rebalance_dates(etf_data, start_date, end_date)
    n_months = len(rebalance_dates) - 1
    if verbose:
        print(f"[dataset] {start_date} → {end_date}: {n_months} 月, "
              f"{len(etf_data)} 只 ETF")

    all_parts = []
    skipped = 0

    for i in range(n_months):
        buy_date = rebalance_dates[i]
        sell_date = rebalance_dates[i + 1]
        as_of = buy_date - timedelta(days=1)

        # 特征
        X_month = compute_features(etf_data, as_of, sector_map, name_map, etf_meta)
        if X_month.empty or len(X_month) < 10:
            skipped += 1
            continue

        # Label: next-month return rank percentile
        rets = _compute_next_month_return(etf_data, buy_date, sell_date)
        codes_in_X = [c for c in X_month.index if c in rets]
        if len(codes_in_X) < 10:
            skipped += 1
            continue

        X_month = X_month.loc[codes_in_X]
        ret_vals = pd.Series({c: rets[c] for c in codes_in_X})

        # Rank: 1 = best
        ranks = ret_vals.rank(ascending=False)
        labels = ranks / len(ranks)  # (0, 1], 1 = best

        X_month["label"] = labels
        X_month["month_id"] = i
        X_month["year"] = buy_date.year
        X_month["code"] = X_month.index

        all_parts.append(X_month)

        if verbose and (i + 1) % 20 == 0:
            print(f"  ... {i + 1}/{n_months} 月 (已跳过 {skipped})")

    if not all_parts:
        raise RuntimeError("无有效训练数据！")

    full = pd.concat(all_parts, ignore_index=True)
    if verbose:
        print(f"[dataset] 总计 {len(full)} 样本, {n_months - skipped} 月有效, "
              f"跳过 {skipped} 月")

    # 缓存
    full.to_csv(DATASET_CACHE, index=False)
    if verbose:
        print(f"[dataset] 缓存 → {DATASET_CACHE}")

    feature_cols = [c for c in full.columns
                   if c not in ("label", "month_id", "year", "code")]
    return (
        full[feature_cols],
        full["label"],
        full["month_id"].values,
        full["year"].values,
        full["code"].values,
    )


if __name__ == "__main__":
    X, y, groups, years, codes = build_dataset(force_refresh=True)
    print(f"\n特征维度: {X.shape}")
    print(f"Label 分布: mean={y.mean():.3f}, std={y.std():.3f}")
    print(f"月数: {len(np.unique(groups))}")
    print(f"年范围: {years.min()} - {years.max()}")
    print(f"\n特征列表 ({X.shape[1]} 维):")
    for c in X.columns:
        null_pct = X[c].isna().mean() * 100
        print(f"  {c}: null={null_pct:.0f}%")
