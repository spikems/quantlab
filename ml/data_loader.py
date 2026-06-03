"""
批量 ETF 历史数据下载 + 缓存

从 akshare 获取全市场合格 ETF 的 OHLCV 日线数据，
标准化为统一列名，缓存到 data/cache/etf_pool/。
"""
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache" / "etf_pool"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 标准列名
STD_COLUMNS = ["日期", "开盘", "最高", "最低", "收盘", "成交量", "成交额"]


def _get_exchange_prefix(code: str) -> str:
    """根据代码判断交易所: sh (上海) 或 sz (深圳)"""
    code_int = int(code)
    if 500000 <= code_int < 600000:
        return "sh"
    elif 150000 <= code_int < 170000:
        return "sz"
    else:
        return "sh"  # 默认上海


def _fix_etf_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    修复 ETF 拆分/折算导致的价格跳空。

    检测单日跌幅 >50% 的位置，向前复权。
    """
    df = df.sort_values("日期").reset_index(drop=True).copy()
    df["日涨跌幅"] = df["收盘"].pct_change() * 100
    split_days = df[df["日涨跌幅"] < -50]

    if len(split_days) > 0:
        for idx in split_days.index:
            if idx > 0 and idx < len(df) - 1:
                pre_price = df.iloc[idx - 1]["收盘"]
                post_price = df.iloc[idx]["收盘"]
                ratio = post_price / pre_price
                mask = df.index < idx
                for col in ["开盘", "最高", "最低", "收盘"]:
                    df.loc[mask, col] = df.loc[mask, col] * ratio

    return df.drop(columns=["日涨跌幅"])


def fetch_one_etf(code: str) -> Optional[pd.DataFrame]:
    """
    获取单只 ETF 历史数据。

    Returns:
        DataFrame with columns: 日期, 开盘, 最高, 最低, 收盘, 成交量, 成交额
    """
    import akshare as ak

    prefix = _get_exchange_prefix(code)
    symbol = f"{prefix}{code}"

    try:
        df = ak.fund_etf_hist_sina(symbol=symbol)
    except Exception:
        # fallback: try the other exchange
        alt_prefix = "sz" if prefix == "sh" else "sh"
        try:
            symbol = f"{alt_prefix}{code}"
            df = ak.fund_etf_hist_sina(symbol=symbol)
        except Exception:
            return None

    if df is None or len(df) < 100:
        return None

    # 标准化列名 (sina 返回英文列名)
    rename_map = {
        "date": "日期", "open": "开盘", "high": "最高",
        "low": "最低", "close": "收盘", "volume": "成交量", "amount": "成交额",
    }
    # 只重命名存在的列
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # 确保日期列
    if "日期" not in df.columns:
        return None

    df["日期"] = pd.to_datetime(df["日期"])

    # 确保数值列
    for col in ["开盘", "最高", "最低", "收盘", "成交量", "成交额"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["收盘", "日期"]).sort_values("日期").reset_index(drop=True)

    # 修复拆分/折算
    df = _fix_etf_splits(df)

    # 只保留标准列
    available = [c for c in STD_COLUMNS if c in df.columns]
    return df[available]


def load_all_etf_data(
    codes: Optional[List[str]] = None,
    force_refresh: bool = False,
    min_days: int = 500,
    delay: float = 0.3,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    批量加载 ETF 历史数据。

    Args:
        codes: ETF 代码列表，默认从 universe 获取
        force_refresh: 是否强制重新下载
        min_days: 最少交易日数（用于过滤）
        delay: 请求间隔秒数

    Returns:
        {code: DataFrame(日期, 开盘, 最高, 最低, 收盘, 成交量, 成交额)}
        仅包含交易日 ≥ min_days 的 ETF
    """
    if codes is None:
        from ml.universe import get_eligible_codes
        codes = get_eligible_codes()

    cached = set()
    for f in CACHE_DIR.glob("*.csv"):
        cached.add(f.stem)

    to_fetch = [c for c in codes if force_refresh or c not in cached]
    already = len(codes) - len(to_fetch)

    if verbose:
        print(f"[data_loader] {len(codes)} 只 ETF: {already} 已缓存, {len(to_fetch)} 需下载")

    for i, code in enumerate(to_fetch):
        df = fetch_one_etf(code)
        if df is not None and len(df) >= 100:
            df.to_csv(CACHE_DIR / f"{code}.csv", index=False)
            if verbose and (i + 1) % 50 == 0:
                print(f"  ... {i + 1}/{len(to_fetch)}")
        time.sleep(delay)

    # 加载所有数据
    result = {}
    too_short = 0
    for code in codes:
        fpath = CACHE_DIR / f"{code}.csv"
        if not fpath.exists():
            continue
        df = pd.read_csv(fpath, parse_dates=["日期"])
        if len(df) >= min_days:
            result[code] = df
        else:
            too_short += 1

    if verbose:
        print(f"[data_loader] 加载 {len(result)} 只 ETF (≥{min_days}天), "
              f"排除 {too_short} 只数据不足")

    return result


if __name__ == "__main__":
    data = load_all_etf_data(force_refresh=False)
    # 打印数据概览
    oldest = min(df["日期"].min() for df in data.values())
    newest = max(df["日期"].max() for df in data.values())
    avg_days = int(np.mean([len(df) for df in data.values()]))
    print(f"\n数据概览:")
    print(f"  ETF 数量: {len(data)}")
    print(f"  时间范围: {oldest.date()} → {newest.date()}")
    print(f"  平均交易日: {avg_days} 天")
