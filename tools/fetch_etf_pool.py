"""
阶段一：ETF 候选池数据拉取与缓存

从 akshare 拉取 40 只主流行业 ETF 的全部历史数据，
以 CSV 格式缓存到 data/cache/etf_pool/ 目录。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import akshare as ak
import pandas as pd
from datetime import datetime
from config import ETF_CANDIDATE_POOL

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache" / "etf_pool"


def get_etf_sina(code: str) -> pd.DataFrame:
    """用新浪数据源拉取 ETF 日线数据，自动判断交易所前缀"""
    prefix = "sh" if code.startswith("5") else "sz"
    df = ak.fund_etf_hist_sina(symbol=f"{prefix}{code}")

    # 新浪返回的列名和顺序不统一，按英文名映射后统一为中文
    COLUMN_MAP = {
        'date': '日期', 'open': '开盘', 'high': '最高', 'low': '最低',
        'close': '收盘', 'volume': '成交量', 'amount': '成交额',
    }
    # 只保留需要的列，丢弃 prevclose 等
    rename = {k: v for k, v in COLUMN_MAP.items() if k in df.columns}
    df = df.rename(columns=rename)[list(rename.values())]

    df['日期'] = pd.to_datetime(df['日期'])
    for col in ['开盘', '最高', '最低', '收盘']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['成交量'] = pd.to_numeric(df['成交量'], errors='coerce')
    df['成交额'] = pd.to_numeric(df['成交额'], errors='coerce')
    df = df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
    return df


def fetch_all(codes: dict = None, force: bool = False):
    """拉取全部候选 ETF 数据并缓存"""
    if codes is None:
        codes = ETF_CANDIDATE_POOL

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    total = len(codes)

    for i, (code, name) in enumerate(codes.items()):
        cache_file = CACHE_DIR / f"{code}.csv"
        marker = f"[{i+1}/{total}]"

        # 命中缓存则跳过
        if not force and cache_file.exists():
            df = pd.read_csv(cache_file, parse_dates=['日期'])
            results[code] = {"name": name, "rows": len(df), "source": "cache"}
            print(f"{marker} {code} {name:10s} ← 缓存 ({len(df)} 行)")
            continue

        # 从 akshare 拉取
        try:
            df = get_etf_sina(code)
            df.to_csv(cache_file, index=False)
            results[code] = {"name": name, "rows": len(df), "source": "sina"}
            print(f"{marker} {code} {name:10s} ← sina ({len(df)} 行)")
        except Exception as e:
            # 新浪失败，尝试东方财富
            try:
                df = ak.fund_etf_hist_em(symbol=code)
                if len(df.columns) >= 7:
                    df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额']
                df['日期'] = pd.to_datetime(df['日期'])
                df['收盘'] = pd.to_numeric(df['收盘'], errors='coerce')
                df = df.dropna(subset=['收盘', '日期']).sort_values('日期').reset_index(drop=True)
                df.to_csv(cache_file, index=False)
                results[code] = {"name": name, "rows": len(df), "source": "em"}
                print(f"{marker} {code} {name:10s} ← em ({len(df)} 行)")
            except Exception as e2:
                results[code] = {"name": name, "rows": 0, "source": "failed", "error": str(e2)[:80]}
                print(f"{marker} {code} {name:10s} ✗ 失败: {str(e2)[:60]}")

        # akshare 新浪接口有频率限制，间隔 1.5s
        time.sleep(1.5)

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("阶段一：ETF 候选池数据拉取")
    print(f"候选池: {len(ETF_CANDIDATE_POOL)} 只 ETF")
    print(f"缓存目录: {CACHE_DIR}")
    print("=" * 60)
    fetch_all()
