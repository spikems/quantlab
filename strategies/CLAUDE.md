# strategies/ — 策略回测

## 全市场基金轮动（主力）

**入口**: `fund_rotation_backtest.py`
**引擎**: `lib/fund_rotation_engine.py`
**打分**: `lib/fund_scoring.py`（拐点反转: `ret_6m×0.7 + ret_12m×0.3 - ret_24m×0.1 - ret_36m×0.2`）

### 当前 V5 基线 (2026-05-23)

| 参数 | 值 |
|------|-----|
| 调仓频率 | 季度 |
| DD 过滤 | ≥ -40% |
| 主题加分 | 关闭 |
| 纳指核心 | 每期强制配置 1 只 |
| 候选池 | ~2,342 只 |
| 赛道分散 | 每赛道最多 1 只（纳指核心豁免） |
| 卖出机制 | 得分处于后 20% → 卖出 |

| 指标 | 结果 |
|------|------|
| 年化 IRR | 14.29% |
| 最大回撤 | -19.3% |
| 卡尔玛比率 | 0.741 |
| 夏普比率 | 0.551 |
| 季胜率 | 61.0% |

### 优化发现 (2026-05-23 网格搜索)

1. **加大短期动量权重最优**: w6=0.7, w12=0.3 (vs 原 0.5/0.3)
2. **降低长期反转权重**: w24=0.1, w36=0.2 (vs 原 0.2/0.3)
3. **主题加分无帮助**: 动态/静态赛道加分在所有网格组合中均未进入 Top-5
4. **DD 阈值 -40% vs -45%**: 对最优参数组合结果无差异
5. **卖出比例 10% vs 20%**: 对最优参数组合结果无差异
6. **Calmar 从 0.607 提升到 0.741** (提升 22%)

### 关键配置 (`FUND_ROTATION`)

- `top_n: 5` — 每期持有 5 只
- `scoring_mode: "inflection_reversion"` — 拐点反转
- `min_fund_max_dd: -0.40` — DD 过滤阈值
- `nasdaq_core_slots: 1` — 纳指强制仓位
- `rebalance_frequency: "quarterly"` — 季度调仓
- `sector_diversify: True` — 赛道硬约束
- `sell_min_score_percentile: 0.20` — 卖出阈值
- `force_eliminate_count: 0` — 纯得分驱动卖出
- `inflection_use_theme_bonus: False` — 主题加分已关闭

## 其他策略

| 文件 | 说明 |
|------|------|
| `top3_backtest.py` | ETF Top-3 月度轮动 |
| `combined_backtest.py` | 70% 纳指定投 + 30% 反转 |
| `pe_strategy.py` | PE 动态定投 |
| `drawdown_strategy.py` | 回撤加码 |
| `fixed_strategy.py` | 固定定投 |
| `param_optimize.py` | 70/30 策略参数寻优 |
| `top5_annual_backtest.py` | 五维打分年度轮动 |
| `nasdaq_backtest_basic.py` | 纳斯达克100 基础月定投回测 |
| `nasdaq_backtest_dynamic.py` | 纳斯达克动态定投（回撤加码） |
