"""
全市场基金池管理

从 akshare 获取全市场公募基金列表，通过份额类别 / 类型 / 规模 / 成立年限
等硬性门槛筛选出合格的候选基金池，供月度轮动策略使用。
"""
import re
import time
import datetime as dt
from pathlib import Path
from datetime import datetime, timedelta, date
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

from config import (
    FUND_ROTATION,
    MONTHLY_REQUEST_DELAY,
    VERBOSE,
)

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

UNIVERSE_CACHE_FILE = CACHE_DIR / "eligible_universe.csv"
FUND_LIST_CACHE_FILE = CACHE_DIR / "full_fund_list.csv"


# ============================================================================
# Step 1: 获取全市场基金列表
# ============================================================================

def get_full_fund_list(force_refresh: bool = False) -> pd.DataFrame:
    """
    ak.fund_name_em() → 全市场公募基金代码 + 简称 + 类型。

    缓存到 data/cache/full_fund_list.csv，默认 7 天内不重复拉取。
    """
    if not force_refresh and FUND_LIST_CACHE_FILE.exists():
        mtime = datetime.fromtimestamp(FUND_LIST_CACHE_FILE.stat().st_mtime)
        if (datetime.now() - mtime).days < 7:
            return pd.read_csv(FUND_LIST_CACHE_FILE, dtype={"基金代码": str})

    try:
        import akshare as ak
        df = ak.fund_name_em()
    except Exception as e:
        if FUND_LIST_CACHE_FILE.exists():
            if VERBOSE:
                print(f"[fund_universe] akshare 拉取失败, 使用缓存: {e}")
            return pd.read_csv(FUND_LIST_CACHE_FILE, dtype={"基金代码": str})
        raise

    df.to_csv(FUND_LIST_CACHE_FILE, index=False)
    return df


# ============================================================================
# Step 2: 份额类别过滤
# ============================================================================

def filter_by_share_class(
    df: pd.DataFrame,
    exclude_classes: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    剔除 B/C/D/E/H/O 类份额，仅保留 A 类 / 无后缀标准份额。

    匹配规则: 基金简称末尾为 '-B', 'C', 'D类' 等形式。
    不对 'A' 进行排除。
    """
    if exclude_classes is None:
        exclude_classes = FUND_ROTATION.get("exclude_share_classes", [])

    if not exclude_classes:
        return df

    name_col = "基金简称"
    if name_col not in df.columns:
        return df

    # 构造正则: 末尾为 (B|C|D|...)(类)? 且前面不是大写字母
    # 不匹配多字母缩写 (如 QDII, FOF, LOF)
    # 使用非捕获组 (?:...) 避免 warning
    pattern = r'(?<![A-Za-z])(?:' + '|'.join(exclude_classes) + r')(?:类)?$'
    mask = ~df[name_col].str.contains(pattern, regex=True, na=False)
    n_excluded = (~mask).sum()
    if VERBOSE:
        print(f"[fund_universe] 剔除 {n_excluded} 只非A类份额基金")
    return df[mask].copy()


# ============================================================================
# Step 3: 类型过滤
# ============================================================================

# fund_name_em() 返回的 granular 类型 → 允许/排除判断
_ALLOWED_TYPE_PATTERNS = [
    "股票型",              # 纯股票型
    "混合型-偏股",          # 偏股混合
    "混合型-灵活",          # 灵活配置
    "混合型-平衡",          # 平衡混合
    "指数型-股票",          # 股票指数
    "指数型-海外股票",       # 海外股票指数
    "QDII-普通股票",        # QDII 纯股
    "QDII-混合偏股",        # QDII 偏股
    "QDII-混合灵活",        # QDII 灵活
    "QDII-混合平衡",        # QDII 平衡
]

_EXCLUDE_TYPE_PATTERNS = [
    "债券型",               # 所有债券
    "货币型",               # 所有货币
    "FOF",                  # 所有 FOF
    "混合型-偏债",          # 偏债混合
    "混合型-绝对收益",       # 绝对收益目标
    "QDII-纯债",            # QDII 债券
    "QDII-商品",            # QDII 大宗商品
    "QDII-FOF",             # QDII FOF
    "QDII-REITs",           # QDII REITs
    "指数型-固收",           # 固收指数
    "保本型",               # 保本
    "Reits",                # 国内 REITs
    "联接",                 # ETF 联接 (跟踪 ETF, 双重收费)
]


def filter_by_name_patterns(
    df: pd.DataFrame,
    exclude_name_patterns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    按基金名称排除特定模式（如 ETF 联接、C 类等）。
    此函数独立于类型过滤，用于名称级别的二次筛选。
    """
    if exclude_name_patterns is None:
        exclude_name_patterns = ["联接", "C类", "D类", "后端"]

    name_col = "基金简称"
    if name_col not in df.columns:
        return df

    n_before = len(df)
    mask = pd.Series(True, index=df.index)
    for pat in exclude_name_patterns:
        mask &= ~df[name_col].str.contains(pat, na=False)
    df = df[mask].copy()
    if VERBOSE:
        print(f"[fund_universe] 名称过滤 ({exclude_name_patterns}): {n_before} → {len(df)} 只")
    return df


# ETF 代码前缀 (纯基金策略: 排除所有 ETF)
# 159 = 深交所, 510-518/560-563/588 = 上交所
# 注意: 不能用 "51" (会误杀 519xxx 普通基金, 如 519696 交银环球精选)
ETF_CODE_PREFIXES = [
    "159", "510", "511", "512", "513", "514",
    "515", "516", "517", "518", "560", "561",
    "562", "563", "588",
]


def filter_etf_codes(
    df: pd.DataFrame,
    exclude_prefixes: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    排除 ETF 代码 (按代码前缀)。

    ETF 代码规则:
      - 159xxx: 深交所 ETF
      - 510xxx-518xxx: 上交所宽基/行业 ETF
      - 560xxx-563xxx: 上交所行业 ETF
      - 588xxx: 上交所科创 50 ETF

    保留 519xxx 普通基金 (如 519696 交银环球精选)。
    保留 000xxx-016xxx 普通开放式基金。
    """
    if exclude_prefixes is None:
        exclude_prefixes = ETF_CODE_PREFIXES

    code_col = "基金代码"
    if code_col not in df.columns:
        return df

    n_before = len(df)
    mask = pd.Series(True, index=df.index)
    for prefix in exclude_prefixes:
        mask &= ~df[code_col].astype(str).str.startswith(prefix)
    df = df[mask].copy()
    if VERBOSE:
        print(f"[fund_universe] ETF 代码过滤 (前缀={exclude_prefixes}): {n_before} → {len(df)} 只")
    return df


def filter_by_type(
    df: pd.DataFrame,
    allowed_types: Optional[List[str]] = None,
    exclude_types: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    基金类型过滤：保留权益类，排除固收/货币/FOF 等。

    使用 substring 匹配 fund_name_em() 返回的 granular 类型名
    (如 "混合型-偏股", "指数型-股票", "QDII-普通股票")。
    """
    if allowed_types is None:
        allowed_types = _ALLOWED_TYPE_PATTERNS
    if exclude_types is None:
        exclude_types = _EXCLUDE_TYPE_PATTERNS

    type_col = "基金类型"
    if type_col not in df.columns:
        return df

    n_before = len(df)

    # 允许: 匹配任一 allowed_type pattern
    if allowed_types:
        mask_allowed = pd.Series(False, index=df.index)
        for pat in allowed_types:
            mask_allowed |= df[type_col].str.contains(pat, na=False)
        df = df[mask_allowed].copy()

    # 排除: 匹配任一 exclude_type pattern
    if exclude_types:
        mask_exclude = pd.Series(False, index=df.index)
        for pat in exclude_types:
            mask_exclude |= df[type_col].str.contains(pat, na=False)
        df = df[~mask_exclude]

    if VERBOSE:
        print(f"[fund_universe] 类型过滤: {n_before} → {len(df)} 只")
    return df


# ============================================================================
# Step 4: 获取基金规模 & 成立日期（按类型批量拉取）
# ============================================================================

def _parse_scale_shares(val) -> float:
    """解析份额字段，处理逗号分隔的字符串"""
    if pd.isna(val):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    return float(str(val).replace(",", ""))


def _parse_date(val):
    """解析日期为 datetime.date"""
    if pd.isna(val):
        return None
    if isinstance(val, date):
        return val
    if isinstance(val, datetime):
        return val.date()
    val_str = str(val).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d"):
        try:
            return datetime.strptime(val_str, fmt).date()
        except ValueError:
            continue
    try:
        import dateutil.parser
        return dateutil.parser.parse(val_str).date()
    except Exception:
        return None


def get_fund_scale_info(
    fund_types: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    按基金类型批量获取规模、成立日期、基金经理等信息。

    调用 ak.fund_scale_open_sina(symbol=类型): 股票型/混合型/QDII。
    注意: 该 API 不支持 "指数型基金" 参数，指数基金包含在 股票型基金 中。
    """
    if fund_types is None:
        fund_types = ["股票型基金", "混合型基金", "QDII基金"]

    try:
        import akshare as ak
    except ImportError:
        raise ImportError("需要 akshare 库")

    frames = []
    for ftype in fund_types:
        try:
            df_type = ak.fund_scale_open_sina(symbol=ftype)
            df_type["type_query"] = ftype
            frames.append(df_type)
            time.sleep(MONTHLY_REQUEST_DELAY)
        except Exception as e:
            if VERBOSE:
                print(f"[fund_universe] 获取 {ftype} 规模数据失败: {e}")
            continue

    if not frames:
        raise RuntimeError("未能获取任何类型的基金规模数据")

    df_all = pd.concat(frames, ignore_index=True)
    df_all["基金代码"] = df_all["基金代码"].astype(str).str.zfill(6)

    # 解析数值列
    if "单位净值" in df_all.columns:
        df_all["单位净值"] = df_all["单位净值"].apply(
            lambda x: float(str(x).replace(",", "")) if pd.notna(x) else np.nan
        )
    if "最近总份额" in df_all.columns:
        df_all["总份额_parsed"] = df_all["最近总份额"].apply(_parse_scale_shares)
    elif "总份额_parsed" not in df_all.columns:
        df_all["总份额_parsed"] = np.nan

    if "成立日期" in df_all.columns:
        # 成立日期可能是 datetime.date 或字符串
        df_all["成立日期_parsed"] = df_all["成立日期"].apply(
            lambda x: x if isinstance(x, date) else _parse_date(x)
        )

    # 估算规模 (亿元) = 单位净值 × 总份额 / 1e8
    if "单位净值" in df_all.columns and "总份额_parsed" in df_all.columns:
        df_all["估算规模_亿"] = (
            df_all["单位净值"] * df_all["总份额_parsed"] / 1e8
        )

    # 计算基金成立年限
    today = datetime.now().date()
    df_all["成立年限"] = df_all["成立日期_parsed"].apply(
        lambda d: (today - d).days / 365.25 if d is not None else np.nan
    )

    return df_all


# ============================================================================
# Step 5: 获取申购状态和限额
# ============================================================================

def get_purchase_status() -> pd.DataFrame:
    """
    ak.fund_purchase_em() → 全市场基金申赎状态 + 限购金额。

    返回 DataFrame, 列含: 基金代码, 申购状态, 赎回状态, 日累计限定金额, 手续费
    """
    try:
        import akshare as ak
        df = ak.fund_purchase_em()
        df["基金代码"] = df["基金代码"].astype(str).str.zfill(6)
        return df
    except Exception as e:
        if VERBOSE:
            print(f"[fund_universe] 获取申购状态失败: {e}")
        return pd.DataFrame()


# ============================================================================
# Step 6: 构建合格基金池
# ============================================================================

def build_eligible_universe(
    min_age_years: Optional[float] = None,
    min_fund_size_yi: Optional[float] = None,
    force_refresh: bool = False,
) -> List[str]:
    """
    构建合格基金候选池。

    流程:
      1. fund_name_em()      → 全市场基金列表
      2. filter_by_share_class → 剔除 B/C/D 类
      3. filter_by_type        → 保留权益类
      4. fund_scale_open_sina  → 获取规模 & 成立日期
      5. fund_purchase_em()    → 获取申购状态
      6. 硬性门槛筛选          → 成立年限 / 规模 / 申购状态

    Returns:
        合格基金代码列表 (6位字符串)
    """
    if min_age_years is None:
        min_age_years = FUND_ROTATION["min_age_years"]
    if min_fund_size_yi is None:
        min_fund_size_yi = FUND_ROTATION["min_fund_size_yi"]
    exclude_status = FUND_ROTATION.get("exclude_purchase_status", ["暂停申购", "封闭期"])

    # 1. 全市场基金列表
    if VERBOSE:
        print("[fund_universe] Step 1/6: 获取全市场基金列表...")
    df_all = get_full_fund_list(force_refresh=force_refresh)
    if VERBOSE:
        print(f"[fund_universe]   → 全市场 {len(df_all)} 只基金")

    # 2. 份额类别过滤
    if VERBOSE:
        print("[fund_universe] Step 2/6: 剔除 B/C/D 类份额...")
    df = filter_by_share_class(df_all)

    # 3. 类型过滤
    if VERBOSE:
        print("[fund_universe] Step 3/6: 类型过滤...")
    df = filter_by_type(df)

    # 3b. 名称模式过滤 (C类/D类/后端等)
    if VERBOSE:
        print("[fund_universe] Step 3b/6: 名称模式过滤...")
    name_patterns = FUND_ROTATION.get("exclude_name_patterns", ["联接", "C类", "D类", "后端"])
    df = filter_by_name_patterns(df, exclude_name_patterns=name_patterns)

    # 3c. ETF 代码过滤 (纯基金策略: 排除所有场内 ETF)
    if VERBOSE:
        print("[fund_universe] Step 3c/6: 剔除 ETF 代码...")
    etf_prefixes = FUND_ROTATION.get("exclude_etf_prefixes", [])
    if etf_prefixes:
        df = filter_etf_codes(df, exclude_prefixes=etf_prefixes)

    eligible_codes = set(df["基金代码"].tolist())
    if VERBOSE:
        print(f"[fund_universe]   → 类型过滤后 {len(eligible_codes)} 只")

    # 4. 获取规模 & 成立日期
    if VERBOSE:
        print("[fund_universe] Step 4/6: 获取基金规模 & 成立日期...")
    try:
        df_scale = get_fund_scale_info()
        scale_lookup = {}
        for _, row in df_scale.iterrows():
            code = row["基金代码"]
            age = row.get("成立年限", np.nan)
            size = row.get("估算规模_亿", np.nan)
            if not pd.isna(age) and not pd.isna(size):
                scale_lookup[code] = (age, size)
    except Exception as e:
        if VERBOSE:
            print(f"[fund_universe] 规模数据获取异常: {e}")
        scale_lookup = {}

    if VERBOSE:
        print(f"[fund_universe]   → 获取到 {len(scale_lookup)} 只基金的规模信息")

    # 5. 获取申购状态
    if VERBOSE:
        print("[fund_universe] Step 5/6: 获取申购状态...")
    try:
        df_purchase = get_purchase_status()
        purchase_lookup = {}
        for _, row in df_purchase.iterrows():
            purchase_lookup[row["基金代码"]] = {
                "申购状态": row.get("申购状态", ""),
                "赎回状态": row.get("赎回状态", ""),
                "日累计限定金额": row.get("日累计限定金额", 0),
            }
    except Exception:
        purchase_lookup = {}

    # 6. 硬性门槛筛选
    if VERBOSE:
        print("[fund_universe] Step 6/6: 硬性门槛筛选...")

    result = []
    for code in sorted(eligible_codes):
        # 规模 & 成立年限
        if code not in scale_lookup:
            continue
        age, size = scale_lookup[code]
        if np.isnan(age) or np.isnan(size):
            continue
        if age < min_age_years:
            continue
        if size < min_fund_size_yi:
            continue

        # 申购状态
        ps = purchase_lookup.get(code, {})
        if ps.get("申购状态") in exclude_status:
            continue

        result.append(code)

    if VERBOSE:
        print(f"[fund_universe]   → 最终合格池: {len(result)} 只基金")

    # 缓存合格池
    pd.DataFrame({"基金代码": result}).to_csv(UNIVERSE_CACHE_FILE, index=False)

    return result


# ============================================================================
# 辅助: 获取合格基金的类型映射
# ============================================================================

def get_fund_type_map(codes: List[str]) -> Dict[str, str]:
    """
    返回 {code: 基金类型} 映射。
    先从全市场列表缓存匹配，缺失的按 fund_scale_open_sina 补充。
    """
    type_map = {}
    if FUND_LIST_CACHE_FILE.exists():
        df = pd.read_csv(FUND_LIST_CACHE_FILE, dtype={"基金代码": str})
        for _, row in df.iterrows():
            code = str(row.get("基金代码", "")).zfill(6)
            if code in codes or not codes:
                type_map[code] = str(row.get("基金类型", ""))

    # 补充缺失的
    missing = [c for c in codes if c not in type_map]
    if missing and VERBOSE:
        print(f"[fund_universe] 类型映射缺失 {len(missing)} 只, 尝试补充...")

    return type_map


def get_fund_name_map(codes: List[str]) -> Dict[str, str]:
    """返回 {code: 基金简称} 映射"""
    name_map = {}
    if FUND_LIST_CACHE_FILE.exists():
        df = pd.read_csv(FUND_LIST_CACHE_FILE, dtype={"基金代码": str})
        for _, row in df.iterrows():
            code = str(row.get("基金代码", "")).zfill(6)
            if code in codes or not codes:
                name_map[code] = str(row.get("基金简称", ""))
    return name_map
