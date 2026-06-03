# lib/ — 核心共享库

## 模块索引

| 文件 | 职责 |
|------|------|
| `data_fetcher.py` | 数据获取（akshare 多源 fallback） |
| `backtest_engine.py` | 通用回测引擎（月定投模拟） |
| `indicators.py` | 技术指标（夏普/最大回撤/Calmar/MACD/修复天数） |
| `signal_engine.py` | 实时买入/卖出信号（止盈止损/趋势/均线） |
| `scoring.py` | ETF 打分引擎（per_etf/cross/wrapped） |
| `portfolio_engine.py` | 组合再平衡引擎（walk-forward） |
| `fund_universe.py` | 全市场基金池管理（27K→2.3K 筛选） |
| `fund_scoring.py` | 多因子打分（拐点反转/趋势跟踪/横截面）+ 赛道分类 |
| `fund_rotation_engine.py` | 全市场基金轮动回测引擎（含卖出逻辑/赛道分散） |
| `utils.py` | 工具函数 |

## 核心数据流

1. `config.py` → 全局参数 + `QDII_CANDIDATE_POOL` + 三层次筛选 + 轮动参数
2. `data_fetcher.py` → akshare 多源 fallback 获取基金/指数数据
3. `fund_universe.py` → 全市场公募基金 → 份额过滤 → 类型过滤 → ETF过滤 → 规模/年限门槛 → 合格池
4. `fund_scoring.py` → 多因子打分（拐点反转: 6m/12m动量 + 24m/36m反转 + 主题加分）
5. `fund_rotation_engine.py` → 季度轮动 + 赛道分散 + 得分卖出 + 回撤断路器

## 三套打分/轮动系统

| 系统 | 打分引擎 | 回测引擎 | 周期 | 标的 |
|------|---------|---------|------|------|
| **ETF 轮动** | `scoring.py` | `portfolio_engine.py` | 周/月 | ~43 ETF |
| **ML ETF 周轮动** | `ml/model.py` | `ml/backtest.py` | 周 | ~547 ETF |
| **全市场基金轮动** | `fund_scoring.py` | `fund_rotation_engine.py` | 季 | ~2,300 公募基金 |
