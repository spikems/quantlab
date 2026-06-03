"""
全市场基金月度多因子打分引擎

每月基于基金净值历史数据，计算多时间周期动量、风险调整收益、
收益稳定性等因子，横截面 z-score 标准化后加权求和，输出排序得分。
"""
from typing import Dict, Optional, List
import numpy as np
import pandas as pd

from config import FUND_ROTATION, RISK_FREE_RATE

# ============================================================================
# 赛道关键词 → 行业映射 (用于动态热点检测)
# ============================================================================

SECTOR_KEYWORD_MAP = {
    # —— 地理/市场分类 (优先级最高) ——
    "恒生/港股":      ["恒生", "港股", "香港"],
    "海外/QDII":      ["纳斯达克", "标普", "全球", "新兴市场", "亚太", "德国", "日经", "印度", "海外"],
    # —— 特定行业 (高优先级) ——
    "芯片/AI":        ["芯片", "半导体", "人工智能", "AI", "机器人", "计算机", "软件", "大数据", "科创"],
    "医药":           ["医药", "医疗", "生物", "健康", "医械", "中药", "创新药"],
    "军工":           ["军工", "国防", "航天", "军民融合"],
    "新能源":         ["新能源", "光伏", "电池", "锂电", "电力", "储能", "风电", "碳中和"],
    "金融/证券":      ["证券", "券商", "银行", "保险", "金融", "非银"],
    # —— 泛行业 (中等优先级) ——
    "消费":           ["消费", "食品", "饮料", "酒", "家电", "农业", "养殖"],
    "传媒/游戏":      ["传媒", "游戏", "影视", "文化", "娱乐"],
    "周期/制造":      ["有色", "化工", "煤炭", "汽车", "制造", "钢铁", "基建", "建材", "资源"],
    # —— 风格/宽泛 (低优先级) ——
    "红利/价值":      ["红利", "高股息", "价值", "稳健", "国企改革"],
    "科技/TMT":       ["科技", "互联网", "通信", "5G", "TMT", "数字经济", "电子", "信息"],
}


# ============================================================================
# 赛道分类 (用于分散约束)
# ============================================================================

def classify_fund_sector(
    fund_name: str,
    sector_map: Optional[Dict[str, List[str]]] = None,
) -> str:
    """
    按基金名称关键词匹配，归入赛道。

    使用最长匹配优先: 当多个关键词同时命中时, 选最长的
    (如"恒生科技" → "恒生"2字 vs "科技"2字 → 平局时按 sector 顺序)

    Args:
        fund_name: 基金简称
        sector_map: {赛道名: [关键词列表]}, 默认用 SECTOR_KEYWORD_MAP

    Returns:
        赛道名称, 无匹配返回 "其他"
    """
    if sector_map is None:
        sector_map = SECTOR_KEYWORD_MAP

    best_sector = "其他"
    best_len = 0
    for sector, keywords in sector_map.items():
        for kw in keywords:
            if kw in fund_name and len(kw) > best_len:
                best_sector = sector
                best_len = len(kw)
    return best_sector


def classify_all_funds(
    name_map: Dict[str, str],
    sector_map: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, str]:
    """
    批量基金赛道分类。

    Args:
        name_map: {code: fund_name}
        sector_map: {赛道名: [关键词列表]}

    Returns:
        {code: sector_name}
    """
    if sector_map is None:
        sector_map = SECTOR_KEYWORD_MAP

    return {
        code: classify_fund_sector(name, sector_map)
        for code, name in name_map.items()
    }


# ============================================================================
# 工具: 获取月度首日净值序列
# ============================================================================

def _get_monthly_nav_series(df: pd.DataFrame, price_col: str = "单位净值") -> pd.Series:
    """
    从日频净值 DataFrame 提取每月首个交易日的净值序列。

    优先使用 '单位净值' 列，回退到 '收盘' 列。
    """
    if df is None or len(df) == 0:
        return pd.Series(dtype=float)

    # 确定价格列
    for col in [price_col, "收盘", "单位净值"]:
        if col in df.columns:
            price_col = col
            break

    if price_col not in df.columns:
        return pd.Series(dtype=float)

    # 确保日期列
    date_col = "净值日期" if "净值日期" in df.columns else "日期"
    if date_col not in df.columns:
        return pd.Series(dtype=float)

    d = df[[date_col, price_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.dropna(subset=[price_col])
    d = d.sort_values(date_col)

    # 按月分组取首日
    d["year_month"] = d[date_col].dt.to_period("M")
    monthly = d.groupby("year_month").first()[price_col]
    monthly.index = monthly.index.to_timestamp()
    return monthly


def _sliced_monthly(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
    """获取 as_of 日期及之前的月度净值序列"""
    monthly = _get_monthly_nav_series(df)
    if len(monthly) == 0:
        return pd.Series(dtype=float)
    return monthly[monthly.index <= as_of]


# ============================================================================
# 因子计算 (per-fund)
# ============================================================================

def _momentum(monthly: pd.Series, months: int) -> Optional[float]:
    """计算 N 月动量收益率"""
    if len(monthly) < months + 1:
        return None
    current = monthly.iloc[-1]
    past = monthly.iloc[-(months + 1)]
    if pd.isna(current) or pd.isna(past) or past == 0:
        return None
    return float(current / past - 1.0)


def _volatility(monthly: pd.Series, months: int = 12) -> Optional[float]:
    """计算年化波动率 (从月度收益率)"""
    if len(monthly) < months + 1:
        return None
    # 取最近 N 个月的月度收益率
    recent = monthly.iloc[-(months + 1):]
    monthly_rets = recent.pct_change().dropna()
    if len(monthly_rets) < 6:
        return None
    return float(monthly_rets.std() * np.sqrt(12))  # 年化


def _rolling_sharpe(monthly: pd.Series, months: int) -> Optional[float]:
    """
    近 N 个月滚动年化夏普比率（近似）。
    使用月度收益率序列计算。
    """
    if len(monthly) < months + 1:
        return None
    rets = monthly.pct_change().dropna().iloc[-months:]
    if len(rets) < 3:
        return None
    mean_ret = rets.mean()
    std_ret = rets.std()
    if std_ret == 0:
        return 0.0
    rf_monthly = RISK_FREE_RATE / 12.0
    sharpe_monthly = (mean_ret - rf_monthly) / std_ret
    return float(sharpe_monthly * np.sqrt(12))


def _stability(monthly: pd.Series, months: int = 12) -> Optional[float]:
    """
    收益稳定性 = 近 N 个月中正收益月数占比。
    越高表示持续盈利能力强。
    """
    if len(monthly) < months + 1:
        return None
    rets = monthly.pct_change().dropna().iloc[-months:]
    if len(rets) == 0:
        return None
    return float((rets > 0).sum() / len(rets))


# ============================================================================
# 横截面 z-score 标准化
# ============================================================================

def _cross_sectional_zscore(raw_scores: Dict[str, Optional[float]]) -> Dict[str, float]:
    """
    对原始因子值做横截面 z-score 标准化。
    缺失值置为 -2.0（惩罚）。
    """
    valid = {k: v for k, v in raw_scores.items() if v is not None and not np.isnan(v) and not np.isinf(v)}
    if len(valid) < 2:
        return {k: 0.0 for k in raw_scores}

    vals = np.array(list(valid.values()))
    mean = vals.mean()
    std = vals.std()
    if std == 0:
        return {k: 0.0 for k in raw_scores}

    result = {}
    for k in raw_scores:
        v = raw_scores[k]
        if v is not None and not np.isnan(v) and not np.isinf(v):
            result[k] = float((v - mean) / std)
        else:
            result[k] = -2.0  # 数据不足的惩罚分
    return result


# ============================================================================
# 主打分函数
# ============================================================================

def score_funds_monthly(
    fund_data: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    weights: Optional[Dict[str, float]] = None,
    min_history_months: Optional[int] = None,
) -> Dict[str, float]:
    """
    全市场基金月度多因子打分。

    Args:
        fund_data: {code: DataFrame(日期/净值日期, 单位净值/收盘)}
        as_of: 评分截止日期（使用此日期及之前的数据，杜绝未来信息）
        weights: 因子权重，默认从 config.FUND_ROTATION.scoring_weights 读取
        min_history_months: 最少需要的历史月数，不够的基金直接排除

    Returns:
        {code: composite_score}  得分越高越好，降序即排名

    Look-ahead bias prevention:
      - 所有计算仅使用 monthly_nav[monthly_nav.index <= as_of] 的数据
      - 月度数据使用每月首日净值（不碰月末/下月数据）
    """
    if weights is None:
        weights = FUND_ROTATION.get("scoring_weights", {
            "momentum_1m": 0.20, "momentum_3m": 0.30,
            "momentum_6m": 0.25, "momentum_12m": 0.15,
            "sharpe_12m": 0.05, "stability": 0.05,
        })
    if min_history_months is None:
        min_history_months = FUND_ROTATION.get("min_history_months", 12)

    # —— 逐基金计算原始因子值 ——
    raw_factors: Dict[str, Dict[str, Optional[float]]] = {}

    for code, df in fund_data.items():
        monthly = _sliced_monthly(df, as_of)
        if len(monthly) < min_history_months:
            continue

        factors = {}
        factors["momentum_1m"] = _momentum(monthly, 1)
        factors["momentum_3m"] = _momentum(monthly, 3)
        factors["momentum_6m"] = _momentum(monthly, 6)
        factors["momentum_12m"] = _momentum(monthly, 12)
        factors["sharpe_12m"] = _rolling_sharpe(monthly, 12)
        factors["stability"] = _stability(monthly, 12)
        raw_factors[code] = factors

    if len(raw_factors) == 0:
        return {}

    # —— 每个因子独立做横截面 z-score ——
    factor_names = list(weights.keys())
    z_scores: Dict[str, Dict[str, float]] = {fn: {} for fn in factor_names}

    for fn in factor_names:
        raw = {code: raw_factors[code].get(fn) for code in raw_factors}
        z_scores[fn] = _cross_sectional_zscore(raw)

    # —— 加权求和 ——
    composite: Dict[str, float] = {}
    for code in raw_factors:
        score = 0.0
        for fn, w in weights.items():
            score += w * z_scores[fn].get(code, -2.0)
        if not np.isnan(score) and not np.isinf(score):
            composite[code] = float(score)

    return composite


# ============================================================================
# 绝对动量策略: 仅选正收益基金，按趋势强度排序
# ============================================================================

def score_absolute_momentum(
    fund_data: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    gate_months: int = 12,
    score_months: int = 6,
    min_history_months: int = 12,
    secondary_gate_months: int = 6,
    secondary_gate_threshold: float = 0.05,
) -> Dict[str, float]:
    """
    绝对动量打分（支持双门槛）。

    主门槛: gate_months 收益 > 0（长期趋势向上）
    副门槛: secondary_gate_months 收益 > secondary_gate_threshold
             AND 3-month 收益 > 0（强劲短期复苏）
    只要满足任一门槛即入选，按 score_months 收益排名。

    双门槛设计:
      - 主门槛保证不买入长期下跌的基金
      - 副门槛在 V 型复苏时快速重入（12m 可能仍为负，但 6m 已大涨）

    Returns:
        {code: score} — 得分 = score_months 收益，降序即排名
        如果通过门槛的基金 < 5 只，返回空 dict
    """
    raw_scores: Dict[str, float] = {}

    for code, df in fund_data.items():
        monthly = _sliced_monthly(df, as_of)
        if len(monthly) < max(gate_months, score_months, secondary_gate_months, 1) + 1:
            continue

        score_ret = _momentum(monthly, score_months)
        if score_ret is None:
            continue

        # 绝对动量门槛 (gate_months <= 0 时跳过门槛，全量入选)
        if gate_months > 0:
            ret_gate = _momentum(monthly, gate_months)
            primary_pass = ret_gate is not None and ret_gate > 0
            # 副门槛
            if secondary_gate_months > 0:
                ret_6m = _momentum(monthly, secondary_gate_months)
                ret_3m = _momentum(monthly, 3)
                secondary_pass = (ret_6m is not None and ret_6m > secondary_gate_threshold
                                  and ret_3m is not None and ret_3m > 0)
            else:
                secondary_pass = False
            if not (primary_pass or secondary_pass):
                continue

        raw_scores[code] = float(score_ret)

    if len(raw_scores) < 3:
        return {}

    return raw_scores


# ============================================================================
# 多时间框架动量: 平均多周期收益，降低单一周期反转风险
# ============================================================================

def score_multi_timeframe(
    fund_data: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    timeframes: tuple = (6, 12, 24),
    gate_months: int = 0,
    min_history_months: int = 24,
) -> Dict[str, float]:
    """
    多时间框架动量打分: 平均多个时间周期的收益，平滑单一周期反转风险。

    例如 timeframes=(6, 12, 24):
      得分 = (6m收益 + 12m收益 + 24m收益) / 3

    这避免了单一 12m 动量在拐点处买入顶部基金的问题——
    一个基金如果 12m 收益很高但 24m 很低（刚反弹），得分会被拉低。

    Returns:
        {code: avg_return} — 降序即排名
    """
    raw_scores: Dict[str, float] = {}

    for code, df in fund_data.items():
        monthly = _sliced_monthly(df, as_of)
        needed = max(timeframes) + 1
        if len(monthly) < needed:
            continue

        # 门槛检查
        if gate_months > 0:
            gate_ret = _momentum(monthly, gate_months)
            if gate_ret is None or gate_ret <= 0:
                continue

        # 计算各周期收益
        rets = []
        for tf in timeframes:
            r = _momentum(monthly, tf)
            if r is None:
                break
            rets.append(r)

        if len(rets) != len(timeframes):
            continue

        raw_scores[code] = float(np.mean(rets))

    if len(raw_scores) < 3:
        return {}

    return raw_scores


# ============================================================================
# 趋势跟踪: MA Crossover 打分 (买入: NAV>MA, 卖出: NAV<MA)
# ============================================================================

def score_trend_following(
    fund_data: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    ma_months: int = 10,
    min_history_months: int = 12,
) -> Dict[str, float]:
    """
    趋势跟踪打分: 基于月度 NAV 与 N 月均线的 crossover。

    买入信号: 月度 NAV > N 月 MA  → 得分 = NAV/MA 比率 (趋势强度)
    卖出信号: 月度 NAV < N 月 MA  → 不纳入得分 (从候选池移除)

    引擎配合:
      - 得分越高 = 趋势越强，排前面
      - 不在 scores 中的基金 = 卖出信号，会被引擎自动清仓
      - scores 数量 < min_required → 触发防御 (债券)

    Returns:
        {code: trend_strength} — 仅包含 trend > 1.0 (NAV > MA) 的基金
    """
    raw_scores: Dict[str, float] = {}

    for code, df in fund_data.items():
        monthly = _sliced_monthly(df, as_of)
        if len(monthly) < ma_months + 2:
            continue

        # 计算 MA
        ma = monthly.rolling(ma_months).mean().dropna()
        if len(ma) < 2:
            continue

        curr_nav = monthly.iloc[-1]
        curr_ma = ma.iloc[-1]

        if curr_ma <= 0:
            continue

        ratio = float(curr_nav / curr_ma)

        # 仅保留 NAV > MA 的基金 (上升趋势)
        if ratio > 1.0:
            raw_scores[code] = ratio

    if len(raw_scores) < 1:
        return {}

    return raw_scores


# ============================================================================
# 实时模式: 基于 fund_open_fund_rank_em() 快速打分
# ============================================================================

def score_from_rank_data(
    eligible_codes: List[str],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    实时打分模式：使用 ak.fund_open_fund_rank_em() 返回的全市场排名数据。

    这个 API 一次返回所有基金的 近1周/1月/3月/6月/1年 等收益数据，
    无需逐只拉取净值历史，适合实盘月度调仓前的快速打分。

    Args:
        eligible_codes: 合格基金代码列表
        weights: 因子权重

    Returns:
        {code: composite_score}
    """
    if weights is None:
        weights = FUND_ROTATION.get("scoring_weights", {
            "momentum_1m": 0.20, "momentum_3m": 0.30,
            "momentum_6m": 0.25, "momentum_12m": 0.15,
            "sharpe_12m": 0.05, "stability": 0.05,
        })

    try:
        import akshare as ak
        df_rank = ak.fund_open_fund_rank_em(symbol="全部")
        df_rank["基金代码"] = df_rank["基金代码"].astype(str).str.zfill(6)
    except Exception:
        return {}

    # 只保留合格池中的基金
    df_rank = df_rank[df_rank["基金代码"].isin(eligible_codes)].copy()
    if len(df_rank) == 0:
        return {}

    # 解析收益列（百分比字符串 → 浮点数）
    ret_cols = {
        "momentum_1m": "近1月",
        "momentum_3m": "近3月",
        "momentum_6m": "近6月",
        "momentum_12m": "近1年",
    }
    raw_factors: Dict[str, Dict[str, Optional[float]]] = {}

    for _, row in df_rank.iterrows():
        code = row["基金代码"]
        factors = {}
        for fn, col in ret_cols.items():
            val = row.get(col)
            try:
                factors[fn] = float(str(val).replace("%", "")) / 100.0
            except (ValueError, TypeError):
                factors[fn] = None
        # sharpe 和 stability 在实时模式不可用, 设为 None（z-score 时置-2）
        factors["sharpe_12m"] = None
        factors["stability"] = None
        raw_factors[code] = factors

    # 横截面 z-score + 加权
    factor_names = list(weights.keys())
    z_scores: Dict[str, Dict[str, float]] = {fn: {} for fn in factor_names}

    for fn in factor_names:
        raw = {code: raw_factors[code].get(fn) for code in raw_factors}
        z_scores[fn] = _cross_sectional_zscore(raw)

    composite: Dict[str, float] = {}
    for code in raw_factors:
        score = 0.0
        for fn, w in weights.items():
            score += w * z_scores[fn].get(code, -2.0)
        if not np.isnan(score) and not np.isinf(score):
            composite[code] = float(score)

    return composite


# ============================================================================
# 基金自身历史最大回撤 (用于质量过滤)
# ============================================================================

def compute_fund_max_dd(
    df: pd.DataFrame,
    min_months: int = 60,
    as_of: Optional[pd.Timestamp] = None,
) -> Optional[float]:
    """
    计算单只基金月度净值的最大回撤。

    用于 quality filter: 剔除自身 DD 过大的基金。

    Args:
        df: 净值 DataFrame
        min_months: 最少需要的历史月数
        as_of: 截止日期, None=使用全部数据。回测时必须传入以避免前视偏差。

    Returns:
        最大回撤 (负数, 如 -0.35 表示 -35%), 数据不足返回 None
    """
    if as_of is not None:
        monthly = _sliced_monthly(df, as_of)
    else:
        monthly = _get_monthly_nav_series(df)
    if len(monthly) < min_months:
        return None
    peak = monthly.cummax()
    dd = (monthly / peak - 1).min()
    return float(dd)


def _dd_recovery(monthly: pd.Series) -> Optional[float]:
    """计算 DD 修复程度: 当前已从最深处恢复的比例 (0=仍在底部, 1=完全修复)。

    公式: (current_dd - max_dd) / abs(max_dd)
    例如: max_dd=-60%, current_dd=-15% → recovery = 0.75 (75%已恢复)
    例如: max_dd=-30%, current_dd=-25% → recovery = 0.17 (17%已恢复)
    """
    if len(monthly) < 24:
        return None
    peak = monthly.cummax()
    dd_series = monthly / peak - 1.0
    max_dd = dd_series.min()
    current_dd = dd_series.iloc[-1]
    if max_dd >= 0 or abs(max_dd) < 0.01:
        return 0.0  # 未曾大幅回撤，修复程度为0
    recovery = (current_dd - max_dd) / abs(max_dd)
    return float(max(0.0, min(1.0, recovery)))  # clamp [0, 1]


# ============================================================================
# 动态热点赛道检测
# ============================================================================

def detect_hot_themes(
    fund_data: Dict[str, pd.DataFrame],
    name_map: Dict[str, str],
    as_of: pd.Timestamp,
    top_n: int = 3,
    lookback_months: int = 6,
    min_funds_per_sector: int = 3,
) -> List[str]:
    """
    基于基金名称关键词聚类 + 近期收益率，动态检测当前最热赛道。

    算法:
      1. 对每个赛道，找出名称匹配的基金
      2. 计算这些基金的近 N 月平均收益
      3. 按平均收益排名，取 Top-N 赛道
      4. 返回这些赛道的所有关键词（用于匹配基金名称加分）

    Args:
        fund_data: {code: 净值 DataFrame}
        name_map: {code: 基金简称}
        as_of: 检测截止日期
        top_n: 取收益最高的 N 个赛道
        lookback_months: 回溯期 (月数, 默认 6)
        min_funds_per_sector: 赛道至少有 N 只基金才纳入

    Returns:
        热门赛道关键词列表 (已去重)
    """
    # 计算每只基金的近期收益
    fund_rets: Dict[str, float] = {}
    for code, df in fund_data.items():
        monthly = _sliced_monthly(df, as_of)
        ret = _momentum(monthly, lookback_months)
        if ret is not None:
            fund_rets[code] = ret

    if len(fund_rets) < 10:
        return []

    # 按赛道聚合收益
    sector_returns: Dict[str, float] = {}
    sector_keywords: Dict[str, List[str]] = {}

    for sector, keywords in SECTOR_KEYWORD_MAP.items():
        sector_fund_rets = []
        for code, ret in fund_rets.items():
            name = name_map.get(code, "")
            if any(kw in name for kw in keywords):
                sector_fund_rets.append(ret)

        if len(sector_fund_rets) >= min_funds_per_sector:
            sector_returns[sector] = float(np.mean(sector_fund_rets))
            sector_keywords[sector] = keywords

    if len(sector_returns) < top_n:
        # 赛道不够，返回所有赛道名称
        return list(sector_keywords.keys())

    # 按收益排序，取 Top-N 赛道名
    ranked = sorted(sector_returns.items(), key=lambda x: x[1], reverse=True)
    return [sector for sector, _ in ranked[:top_n]]


# ============================================================================
# 拐点反转打分 (inflection_reversion)
# ============================================================================

def score_inflection_reversion(
    fund_data: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    name_map: Optional[Dict[str, str]] = None,
    short_w6: float = 0.5,
    short_w12: float = 0.3,
    reversion_w24: float = 0.1,
    reversion_w36: float = 0.2,
    vol_w: float = 0.0,
    dd_w: float = 0.0,
    hot_themes: Optional[List[str]] = None,
    use_theme_bonus: bool = False,
    dynamic_theme_detection: bool = False,
    theme_top_n: int = 3,
    theme_bonus: float = 0.05,
    min_history_months: int = 48,
) -> Dict[str, float]:
    """
    拐点反转打分: 选短期动量强 + 长期均值回归的基金。

    核心逻辑 (ML verified):
      - 6m/12m 收益高 → 短期趋势确立 (正向预测)
      - 24m/36m 收益低/为负 → 均值回归空间大 (负向预测)
      - 两者结合 = 底部拐点启动的基金

    公式:
      score = ret_6m * w6 + ret_12m * w12
            - ret_24m * w24 - ret_36m * w36
            - volatility * vol_w
            + dd_recovery * dd_w
            [+ theme_bonus (动态检测当前热门赛道)]

    负的长期收益会变成加分项 (minus negative = positive bonus).
    高波动率基金扣分，低波动率基金获得隐性加分。
    DD恢复程度奖励: 从最深处恢复越多的基金得分越高 (拐点特征)。

    Args:
        fund_data: {code: DataFrame(净值日期, 单位净值)}
        as_of: 评分截止日期
        name_map: {code: 基金简称} (主题检测和加分需要)
        short_w6, short_w12: 短期动量权重
        reversion_w24, reversion_w36: 长期反转权重
        vol_w: 波动率惩罚权重 (0=不惩罚)
        dd_w: DD修复奖励权重 (0=不奖励)
        hot_themes: 静态热门赛道关键词 (dynamic_theme_detection=False 时使用)
        use_theme_bonus: 是否启用主题加分
        dynamic_theme_detection: True=自动检测每年热门赛道
        theme_top_n: 动态检测时的赛道数量
        theme_bonus: 主题加分值 (默认 +0.05)
        min_history_months: 最少需要的历史月数

    Returns:
        {code: score} — 得分越高越好, 降序即排名
    """
    if name_map is None:
        name_map = {}

    # 动态检测热门赛道
    effective_themes: List[str] = []
    if use_theme_bonus:
        if dynamic_theme_detection:
            effective_themes = detect_hot_themes(
                fund_data, name_map, as_of,
                top_n=theme_top_n,
                lookback_months=6,
            )
        elif hot_themes:
            effective_themes = hot_themes

    scores: Dict[str, float] = {}

    for code, df in fund_data.items():
        monthly = _sliced_monthly(df, as_of)
        if len(monthly) < min_history_months:
            continue

        ret6 = _momentum(monthly, 6)
        ret12 = _momentum(monthly, 12)
        ret24 = _momentum(monthly, 24)
        ret36 = _momentum(monthly, 36)

        if ret6 is None or ret12 is None:
            continue

        short_score = ret6 * short_w6 + ret12 * short_w12
        reversion_score = 0.0
        if ret24 is not None:
            reversion_score -= ret24 * reversion_w24
        if ret36 is not None:
            reversion_score -= ret36 * reversion_w36

        vol_penalty = 0.0
        if vol_w > 0:
            vol = _volatility(monthly, months=12)
            if vol is not None:
                vol_penalty = vol * vol_w

        dd_bonus = 0.0
        if dd_w > 0:
            dd_rec = _dd_recovery(monthly)
            if dd_rec is not None:
                dd_bonus = dd_rec * dd_w

        score = short_score + reversion_score + dd_bonus - vol_penalty

        # 热门赛道加分: 赛道名是 "芯片/AI" 格式, 需要匹配关键词
        if effective_themes:
            name = name_map.get(code, "")
            for hot_sector in effective_themes:
                # 赛道名如 "芯片/AI"，匹配其关键词
                kws = SECTOR_KEYWORD_MAP.get(hot_sector, [])
                if any(kw in name for kw in kws):
                    score += theme_bonus
                    break

        if not np.isnan(score) and not np.isinf(score):
            scores[code] = float(score)

    return scores


# ============================================================================
# 动量健康度打分 (用于月度卖出判断)
# ============================================================================

def score_momentum_health(
    fund_data: Dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    lookback_months: int = 3,
    deterioration_months: int = 6,
    min_history_months: int = 9,
) -> Dict[str, float]:
    """
    动量健康度 — 衡量基金近期动量是否在恶化。

    公式:
      health = ret_short + 0.5 * min(0, ret_short - ret_long)

    含义:
      - ret_short (近 N 月) > 0 且加速 → 高分 (健康)
      - ret_short > 0 但减速 → 中等
      - ret_short < 0 → 低分 (恶化中)

    用于月度卖出判断的 fallback: 健康度持续垫底 → 优先淘汰。
    """
    scores = {}
    for code, df in fund_data.items():
        monthly = _sliced_monthly(df, as_of)
        if len(monthly) < min_history_months:
            continue

        ret_short = _momentum(monthly, lookback_months)
        ret_long = _momentum(monthly, deterioration_months)

        if ret_short is None or ret_long is None:
            continue

        delta = ret_short - ret_long
        health = ret_short + 0.5 * min(0.0, delta)

        if not np.isnan(health) and not np.isinf(health):
            scores[code] = float(health)

    return scores
