"""
全市场 ETF 池管理

从 akshare 获取全量 ETF 列表，按规模/类型/流动性过滤，
赛道分类（关键词匹配），缓存结果。
"""
import time
from pathlib import Path
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
UNIVERSE_CACHE = CACHE_DIR / "ml_etf_universe.csv"

# 排除类型（债券/货币/理财）
EXCLUDE_TYPE_KEYWORDS = ["固收", "货币", "债", "理财", "逆回购"]

# 赛道分类：名称关键词 → 赛道名
SECTOR_KEYWORDS: Dict[str, List[str]] = {
    "宽基":     ["沪深300", "中证500", "中证1000", "中证2000", "创业板", "科创50", "科创100",
                 "上证50", "深证100", "A50", "A500", "MSCI", "中证A50", "国证2000"],
    "科技":     ["芯片", "半导体", "人工智能", "AI", "机器人", "计算机", "软件", "大数据",
                 "通信", "5G", "电子", "信息技术", "云计算", "物联网", "数字经济", "TMT"],
    "新能源":   ["新能源", "光伏", "电池", "锂电", "电力", "储能", "风电", "碳中和", "绿色"],
    "消费":     ["消费", "食品", "饮料", "酒", "家电", "农业", "养殖", "汽车", "新能源车"],
    "医药":     ["医药", "医疗", "生物", "健康", "医械", "中药", "创新药", "疫苗"],
    "金融":     ["证券", "券商", "银行", "保险", "金融", "非银"],
    "军工":     ["军工", "国防", "航天", "军民融合"],
    "周期":     ["有色", "化工", "煤炭", "钢铁", "基建", "建材", "资源", "稀土", "油气", "石油"],
    "传媒游戏": ["传媒", "游戏", "影视", "文化", "娱乐"],
    "红利价值": ["红利", "高股息", "价值", "国企", "央企", "一带一路"],
    "跨境QDII": ["纳斯达克", "纳指", "标普", "全球", "新兴市场", "亚太", "德国", "日经",
                 "印度", "恒生", "港股", "中概", "海外"],
    "黄金商品": ["黄金", "白银", "有色期货", "豆粕", "能源化工", "白银基金"],
}


def _classify_sector(name: str) -> str:
    """按名称关键词分类赛道，返回赛道名，未匹配返回 '其他'"""
    for sector, keywords in SECTOR_KEYWORDS.items():
        for kw in keywords:
            if kw in name:
                return sector
    return "其他"


def _is_excluded_type(fund_type: str) -> bool:
    """判断是否应排除的类型（债券/货币）"""
    for kw in EXCLUDE_TYPE_KEYWORDS:
        if kw in fund_type:
            return True
    return False


def get_etf_universe(force_refresh: bool = False) -> pd.DataFrame:
    """
    获取过滤后的全市场 ETF 池。

    Returns:
        DataFrame: columns = [代码, 名称, 类型, 赛道, 最新价, 最新份额,
                              市值估算, 日成交额, 纳入日期]
        缓存到 data/cache/ml_etf_universe.csv
    """
    if not force_refresh and UNIVERSE_CACHE.exists():
        mtime = datetime.fromtimestamp(UNIVERSE_CACHE.stat().st_mtime)
        if (datetime.now() - mtime).days < 1:
            df = pd.read_csv(UNIVERSE_CACHE, dtype={"代码": str})
            print(f"[universe] 使用缓存: {len(df)} 只 ETF")
            return df

    import akshare as ak

    print("[universe] 拉取全市场 ETF 列表...")
    spot = ak.fund_etf_spot_em()
    daily = ak.fund_etf_fund_daily_em()

    # 标准化列名
    spot = spot.rename(columns={"代码": "code", "名称": "name",
                                 "最新价": "price", "最新份额": "shares",
                                 "成交量": "volume", "成交额": "turnover"})
    daily = daily.rename(columns={"基金代码": "code", "基金简称": "name_daily",
                                   "类型": "fund_type"})

    # 合并
    merged = spot[["code", "name", "price", "shares", "volume", "turnover"]].merge(
        daily[["code", "fund_type"]], on="code", how="inner"
    )

    # 数值化
    for col in ["price", "shares", "volume", "turnover"]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    # 计算市值
    merged["market_cap"] = merged["shares"] * merged["price"]

    # ---- 过滤 ----
    n_before = len(merged)

    # 1. 排除债券/货币型
    merged = merged[~merged["fund_type"].apply(_is_excluded_type)]
    n_after_type = len(merged)

    # 2. 规模 ≥ 2 亿
    merged = merged[merged["market_cap"] >= 2e8]
    n_after_size = len(merged)

    # 3. 日成交额 ≥ 100 万
    merged = merged[merged["turnover"] >= 1e6]
    n_after_liq = len(merged)

    print(f"[universe] 过滤: {n_before} → 非债 {n_after_type} → "
          f"≥2亿 {n_after_size} → ≥100万成交 {n_after_liq}")

    # ---- 赛道分类 ----
    merged["sector"] = merged["name"].apply(_classify_sector)

    # 输出类型分布
    type_counts = merged["fund_type"].value_counts()
    sector_counts = merged["sector"].value_counts()
    print(f"[universe] 类型分布: {dict(type_counts)}")
    print(f"[universe] 赛道分布: {dict(sector_counts)}")

    # 整理输出
    result = merged[[
        "code", "name", "fund_type", "sector",
        "price", "shares", "market_cap", "turnover"
    ]].copy()
    result.columns = ["代码", "名称", "类型", "赛道", "最新价", "最新份额", "市值估算", "日成交额"]

    # 缓存
    result.to_csv(UNIVERSE_CACHE, index=False)
    print(f"[universe] 缓存 {len(result)} 只 ETF → {UNIVERSE_CACHE}")

    return result


def get_eligible_codes() -> List[str]:
    """返回合格 ETF 代码列表"""
    df = get_etf_universe()
    return df["代码"].tolist()


def get_sector_map() -> Dict[str, str]:
    """返回 {code: sector} 映射"""
    df = get_etf_universe()
    return dict(zip(df["代码"], df["赛道"]))


def get_name_map() -> Dict[str, str]:
    """返回 {code: name} 映射"""
    df = get_etf_universe()
    return dict(zip(df["代码"], df["名称"]))


if __name__ == "__main__":
    df = get_etf_universe(force_refresh=True)
    print(f"\n合格 ETF: {len(df)} 只")
    print(f"赛道数: {df['赛道'].nunique()}")
    print(f"\n各赛道 Top-3 市值:")
    for sector in df["赛道"].unique():
        top = df[df["赛道"] == sector].nlargest(3, "市值估算")
        for _, row in top.iterrows():
            print(f"  {sector}: {row['名称']} ({row['代码']}) "
                  f"市值={row['市值估算']/1e8:.0f}亿")
