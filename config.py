"""
全局配置文件 - 所有脚本统一读取
AI Native: 修改此文件即可改变所有脚本的行为
"""

# ============ 投资参数 ============
MONTHLY_AMOUNT = 30000          # 每月定投金额 (元)
MIN_YEARS = 5                   # 基金/ETF最少成立年限
RISK_FREE_RATE = 0.03           # 无风险利率（夏普率计算）

# ============ 回测周期 ============
BACKTEST_START_DATE = "2016-01-01"  # 回测开始日期
BACKTEST_END_DATE = "2026-01-01"    # 回测结束日期
BACKTEST_YEARS = 10                 # 回测年限

# ============ 数据源 ============
DATA_SOURCES = {
    "akshare": True,          # 是否使用 akshare
    "cache_enabled": True,    # 是否启用缓存加速
    "cache_path": "data/cache"
}

# ============ 输出配置 ============
OUTPUT_DIR = "data/results"     # 结果输出目录
VERBOSE = True                  # 是否打印详细日志

# ============ 动态定投参数 ============
DYNAMIC_DRAWDOWN_THRESHOLD = 0.10       # 回撤触发阈值 (10%)
DYNAMIC_INVESTMENT_ENHANCE = 40000      # 加码后投资金额
DYNAMIC_RECOVERY_THRESHOLD = 0.05       # 恢复阈值 (5%)

# ============ ETF Top-3 候选池 (40只主流行业ETF) ============
ETF_CANDIDATE_POOL = {
    # ---- 宽基指数 ----
    "510300": "沪深300",
    "510500": "中证500",
    "159915": "创业板",
    "588000": "科创50",
    # ---- 科技/TMT ----
    "159995": "芯片",
    "512480": "半导体",
    "515050": "5G",
    "512720": "计算机",
    "515880": "通信",
    # ---- 新能源 ----
    "515030": "新能源车",
    "515790": "光伏",
    "159755": "电池",
    "159611": "电力",
    # ---- 消费 ----
    "512690": "酒",
    "515170": "食品饮料",
    "159996": "家电",
    # ---- 医药 ----
    "512010": "医药",
    "512170": "医疗",
    "512290": "生物医药",
    # ---- 金融 ----
    "512880": "证券",
    "512800": "银行",
    "512070": "证券保险",
    # ---- 军工 ----
    "512660": "军工",
    "512670": "国防",
    # ---- 周期/制造 ----
    "512400": "有色",
    "516020": "化工",
    "515220": "煤炭",
    "516110": "汽车",
    "159865": "养殖",
    # ---- 其他行业 ----
    "159869": "游戏",
    "512980": "传媒",
    "516950": "基建",
    # ---- 黄金 ----
    "518880": "黄金ETF",
    # ---- AI/机器人 ----
    "515070": "人工智能",
    "159770": "机器人",
    # ---- 跨境/海外 ----
    "513100": "纳指ETF",
    "159941": "纳指ETF(2)",
    "513500": "标普500",
    "513050": "中概互联",
    "159920": "恒生ETF",
    "513030": "德国30",
    "513520": "日经ETF",
    "164824": "印度基金",
}

# ============ 原有 ETF/基金列表 (向后兼容) ============
ETF_FUND_LIST = {
    "513100": "纳指ETF",
    "513500": "标普500",
    "000834": "混合基金",
    "270042": "科技基金",
    "006373": "新兴消费",
    "539002": "新兴成长",
    "005698": "创新成长",
}

# ============ 纳指相关参数 ============
NASDAQ_SYMBOLS = {
    "us_nasdaq_100": ".NDX",
}

# ============ QDII 基金候选池 (剔除 C/D 类份额) ============
# 原则: 只要不是 C/D 类就纳入 (A类/标准份额/B类均可), 由三层次筛选过滤质量
# 用于月度筛选和轮换对比
QDII_CANDIDATE_POOL = {
    # -- 纳指核心 (≥35% 目标) --
    # 被动指数, 压舱石, 不参与主动轮换
    "000834": "大成纳斯达克100A",
    "040046": "华安纳斯达克100A",
    "270042": "广发纳斯达克100A",
    "017436": "华宝纳斯达克精选A",

    # -- QDII 全球科技 (卫星仓, 主动选股) --
    "006373": "国富全球科技互联A",
    "005698": "华夏全球科技先锋A",
    "017730": "嘉实全球产业升级A",
    "001668": "汇添富全球移动互联A",
    "012920": "易方达全球成长精选A",
    "016664": "天弘全球高端制造A",
    "539002": "建信新兴市场A",
    "018229": "易方达全球优质企业A",
    "008253": "华宝致远A",
    "100055": "富国全球科技互联网A",
    "006555": "浦银安盛全球智能科技A",
    "016701": "银华海外数字经济A",

    # -- QDII 标普500 (卫星仓, 美股宽基) --
    "007721": "天弘标普500A",
    "050025": "博时标普500A",

    # -- QDII 全球精选 (卫星仓, 全球多行业) --
    "270023": "广发全球精选A",
    "013328": "嘉实全球价值A",
    "007455": "富国蓝筹精选A",
    "486002": "工银全球精选A",
    "012535": "万家全球成长A",

    # -- QDII 行业主题 (卫星仓) --
    "017653": "创金合信全球芯片A",
    "018155": "创金合信全球医药A",
    "501226": "长城全球新能源车A",
    "164212": "天弘全球新能源汽车A",
    "006105": "宏利印度股票A",

    # -- QDII 亚太/新兴 (卫星仓) --
    "457001": "国富亚洲机会A",
    "002891": "华夏移动互联",
    "519696": "交银环球精选A",
    "000041": "华夏全球股票",

    # -- QDII 恒生科技 (反转策略, 独立跟踪) --
    "013402": "华夏恒生科技A",
    "012348": "天弘恒生科技A",
}

# ============ QDII 三层次筛选参数 ============
SCREENING_TIER1 = {          # 硬性门槛
    "min_age_years": 5,
    "min_fund_size_yi": 5,   # 基金规模 ≥ 5亿
    "min_trading_days": 500,
}
SCREENING_TIER2 = {          # 业绩筛选 (5项满足3项)
    "min_5yr_xirr": 20.0,    # ≥ 20%
    "min_sharpe": 1.0,       # ≥ 1
    "max_drawdown": -30.0,   # ≥ -30%
    "max_losing_ratio": 0.25, # < 25%
    "min_calmar": 0.8,       # ≥ 0.8
    "required_count": 3,     # 5项中满足3项即可
}
SCREENING_TIER3_INDEX = {    # 纳指基金加分
    "no_limit_or_ge_2000": 3,
    "low_fee_le_08pct": 3,
    "sharpe_ge_12": 1,
    "manager_tenure_ge_3yr": 1,
}
SCREENING_TIER3_SATELLITE = {  # 卫星基金加分
    "xirr_ge_25": 2,
    "sharpe_ge_12": 2,
    "no_limit_or_ge_2000": 1,
    "manager_tenure_ge_3yr": 1,
    "us_exposure_ge_60pct": 1,
}

# ============ 类别目标权重 ============
CATEGORY_WEIGHT_TARGETS = {
    "nasdaq_core":    (0.35, 0.45),   # 纳指核心 35-45%
    "qdii_satellite": (0.25, 0.35),   # QDII 卫星 25-35%
    "a_share":        (0.05, 0.10),   # A股 5-10%
    "gold":           (0.03, 0.05),   # 黄金 3-5%
    "defense":        (0.15, 0.25),   # 债券 15-25%
}

# ============ 月度监控配置 ============
MONTHLY_REQUEST_DELAY = 0.5           # akshare 请求间隔 (秒)
MONTHLY_RESULTS_DIR = "data/results/monthly"
WATCHLIST_STATE_FILE = "data/watchlist_state.json"
CONSECUTIVE_FAIL_THRESHOLD = 3        # 连续不通过月数触发卖出信号
SEVERE_LIMIT_THRESHOLD = 100          # ≤此值视为严重限购, 永不出售

# ============ 显示格式 ============
REPORT_HEADERS = {
    "sep_line": "=" * 80,
    "subsep_line": "-" * 40,
}

# ============ 全市场基金轮动策略参数 ============
FUND_ROTATION = {
    "top_n": 5,                        # 每期持有基金数 (年度集中持有 5 只)
    "min_history_months": 48,          # 最少历史数据月数 (4年, 满足36m回看需求)
    "position_sizing": "equal",        # "equal" or "score_weighted"
    "max_single_weight": 0.25,         # 单只基金最大权重 25% (5只等权=20%)
    "max_drawdown_limit": 0.35,        # 组合最大回撤约束 35%
    "dd_recover_threshold": 0.20,      # 回撤回落至 20% 以下恢复进攻
    "defense_fund_code": "003949",     # 防御基金: 兴全稳泰债券A
    "subscription_fee": 0.0015,        # 申购费 0.15%（线上折后）
    "redemption_fee": 0.005,           # 赎回费 0.5%（持有 ≥30 天）
    "scoring_mode": "inflection_reversion",  # "inflection_reversion" | "trend_following" | "multi_timeframe" | "absolute_momentum" | "cross_sectional"
    "trend_ma_months": 10,                # 趋势跟踪 MA 周期 (月, 仅 trend_following)
    "multi_timeframe_periods": (12, 24, 36), # 多时间框架周期 (仅 multi_timeframe 模式)
    "abs_momentum_gate_months": 0,        # 主门槛: 0=无门槛 (仅 absolute_momentum)
    "abs_momentum_score_months": 12,      # 排名周期 (仅 absolute_momentum 模式)
    "abs_momentum_secondary_gate_6m": 0,    # 副门槛周期 (0=禁用)
    "abs_momentum_secondary_threshold": 0.0,  # 副门槛阈值
    "min_hold_months": 1,                 # 最小持有期数 (1=至少持有1期, 年度=1年)
    "rotation_threshold": 0.0,            # 换仓阈值 (0=不偏向旧持仓, 纯按得分)
    "min_overseas_slots": 0,              # 海外基金最低配置 (全市场模式不限制)
    "nasdaq_core_slots": 1,               # 强制纳指核心仓位 (1=每年强制配置1只纳指基金)
    "enable_market_regime": False,        # 是否启用 CSI300 择时
    "qdii_only_mode": False,              # False=全市场基金池 (不限QDII)
    "rebalance_frequency": "quarterly",   # "annual" | "monthly" | "quarterly"
    # ---- 拐点反转打分参数 (仅 inflection_reversion 模式) ----
    # ---- V5 基线 (2026-05-23): 高短期动量 + 无主题加分, IRR=14.3%, MaxDD=-19.3%, Calmar=0.741 ----
    "inflection_short_weight_6m": 0.7,    # 6月动量权重
    "inflection_short_weight_12m": 0.3,   # 12月动量权重
    "inflection_reversion_weight_24m": 0.1,  # 24月均值回归奖励权重
    "inflection_reversion_weight_36m": 0.2,  # 36月均值回归奖励权重
    "inflection_volatility_weight": 0.0,     # 波动率惩罚权重 (DD过滤已覆盖)
    "inflection_dd_recovery_weight": 0.0,    # DD修复奖励权重 (预计算与引擎存在偏差,待修复)
    "inflection_use_theme_bonus": False,  # 关闭主题赛道加分 (网格搜索显示无帮助)
    "inflection_dynamic_themes": False,   # 关闭动态检测
    "inflection_theme_top_n": 3,          # 每年取收益最高的 N 个赛道作为热点
    "inflection_theme_bonus": 0.0,        # 热点赛道加分值 (已关闭)
    "inflection_hot_themes": [            # 静态关键词 (仅 dynamic_themes=False 时生效)
        "数字经济", "半导体", "芯片", "科创", "新能源", "制造",
        "人工智能", "科技", "电池", "有色", "创业板", "医疗", "汽车",
    ],
    "min_fund_max_dd": -0.40,             # 基金自身历史最大回撤下限 (≥-40% 才纳入)
    "min_fund_max_dd_lookup_months": 60,  # 计算基金DD所需最少历史月数
    # ---- 候选池硬性门槛 ----
    "min_age_years": 3,                   # 成立 ≥ 3 年
    "min_fund_size_yi": 2,                # 规模 ≥ 2 亿
    "allowed_types": ["股票型", "混合型", "指数型", "QDII"],
    "exclude_types": ["债券型", "货币型", "定开债券", "保本型", "FOF"],
    "exclude_share_classes": ["B", "C", "D", "E", "H", "O"],
    "exclude_purchase_status": ["封闭期"],  # 不排除"暂停申购" — QDII 限购可分批买入
    # ---- 打分权重 (仅 cross_sectional 模式使用) ----
    "scoring_weights": {
        "momentum_1m": 0.0,
        "momentum_3m": 0.0,
        "momentum_6m": 0.30,
        "momentum_12m": 0.60,
        "sharpe_12m": 0.05,
        "stability": 0.05,
    },
    # ---- ETF 排除 (纯基金策略) ----
    # ETF 代码前缀: 159=深交所, 510-518/560-563/588=上交所
    # 注意: 不能用 "51" (会误杀 519xxx 普通基金), 不能用 "56" (会误杀 560xxx 之外的)
    "exclude_name_patterns": ["C类", "D类", "后端"],  # 不排除"联接" — ETF联接是场外指数投资主渠道
    "exclude_etf_prefixes": [
        "159", "510", "511", "512", "513", "514",
        "515", "516", "517", "518", "560", "561",
        "562", "563", "588",
    ],
    # ---- 赛道分散约束 ----
    "sector_diversify": True,              # 启用赛道硬约束
    "sector_max_per_sector": 1,            # 每个赛道最多 1 只 (轮动仓位)
    "sector_exempt_slots": ["nasdaq_core"], # 豁免赛道约束的仓位类型
    # ---- 月度卖出逻辑 ----
    "sell_mode": "relative_decline",       # "relative_decline" | "absolute_threshold"
    "sell_min_score_percentile": 0.20,     # 得分处于 eligible pool 底部 20% → 卖出
    "force_eliminate_count": 0,            # 每月强制淘汰至少 N 只 (0=仅得分淘汰)
    "force_eliminate_exempt": ["nasdaq_core"], # 豁免强制淘汰的仓位
}

# ============ 基金可选度打分模型 ============
SCORING_MODEL = {
    # ── 五维度权重 (总和 1.0) ──
    "weights": {
        "return":     0.30,   # 基金收益
        "risk":       0.20,   # 风险控制
        "recovery":   0.15,   # 修复质量
        "manager":    0.20,   # 基金经理
        "stability":  0.15,   # 稳定性
    },

    # ── 收益维度 ──
    "return": {
        "xirr_5yr_full": 25.0,    # ≥25% 满分
        "xirr_5yr_min":   0.0,    # ≤0% 零分
        "xirr_3yr_floor_bonus": 5, # 3年滚动最低XIRR≥15%额外加分
        "xirr_3yr_floor_threshold": 15.0,
    },

    # ── 风险维度 ──
    "risk": {
        "max_dd_best":  -25.0,    # ≥-25% 满分
        "max_dd_worst": -40.0,    # ≤-40% 零分
        "calmar_best":  0.8,      # ≥0.8 满分
        "calmar_worst": 0.0,      # ≤0 零分
    },

    # ── 修复质量维度 ──
    "recovery": {
        "max_days_excellent": 180,   # <180天 满分
        "max_days_good":       600,   # 180-600天 部分
        "max_days_acceptable": 1200,  # 600-1200天 低分
        "avg_days_bonus":       120,  # 平均<120天 额外+5
        "current_underwater_penalty_days": 180,  # 水下>180天 -5
    },

    # ── 基金经理维度 ──
    "manager": {
        "xirr_full": 25.0,          # ≥25% 满分
        "xirr_min":  0.0,           # ≤0% 零分
        "tenure_best":  5,          # ≥5年 满分
        "tenure_min":   1,          # ≤1年 零分
        "change_penalty": -3,       # 近2年换过经理扣分
        "multi_manager_penalty": -2, # 多人共管扣分
        "too_many_funds_threshold": 10,
        "too_many_funds_penalty": -2,
    },

    # ── 稳定性维度 ──
    "stability": {
        "sharpe_best":  1.2,       # ≥1.2 满分
        "sharpe_worst": 0.0,       # ≤0 零分
        "lose_ratio_best": 0.15,   # <15% 满分
        "lose_ratio_worst": 0.30,  # >30% 零分
    },

    # ── 等级划分 ──
    "grades": {
        "strong_buy": 70,   # 强烈推荐
        "satellite":  50,   # 可选(卫星)
        "watch":      35,   # 观察
        # <35 = 排除
    },
}
