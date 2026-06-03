# ml/ — ETF 周轮动 ML 管道

**目标**: 每周从全市场 ~547 只合格 ETF 中选 5 只等权持有，最大化年化收益，约束周胜率 > 50%、最大回撤 < 30%。

## 架构: Alpha 模型（排序）+ 风控层（约束）

| 层 | 职责 | 方法 |
|----|------|------|
| Alpha 模型 | 预测每只 ETF 下周收益排名 | LightGBM LambdaRank (`objective="lambdarank"`) |
| 风控层 | 确保周胜率 > 50%、回撤 < 30% | 回撤断路器 + 胜率守卫 + 行业分散 |

## 数据流

1. `universe.py` → akshare 全市场 ETF (1470 → 867 过滤) → `data/cache/ml_etf_universe.csv`
2. `data_loader.py` → 批量下载 OHLCV → `data/cache/etf_pool/{code}.csv`
3. `features.py` → ~53 维特征（动量/技术/风险/横截面/市场环境/行业哑变量）
4. `dataset.py` → 构建训练集 → `data/cache/ml_etf_features.csv`
5. `train.py` → LightGBM LambdaRank + Expanding Window CV → `ml/models/lgb_weekly_topn.txt`
6. `model.py` → `ETFMLScorer` 推理接口，兼容 cross 型打分
7. `backtest.py` → 自有回测引擎（DD 断路器 + 12 周胜率守卫）

## 关键设计决策

- **时间加权 unit curve**: 回撤和年化基于 `∏(1+r_i)`，不受定投稀释
- **离散化标签**: 连续 rank percentile → `pd.cut(bins=[0,0.1,0.25,0.5,0.75,1.0], labels=[4,3,2,1,0])`
- **label_gain**: `[0, 1, 3, 7, 15]`，顶部 ETF 更高权重
- **防御打分**: 市场不好时切为高夏普 + 低波动

## 当前基线 (2026-05-21)

| 指标 | 值 |
|------|-----|
| NDCG@3 (CV mean) | 0.44 |
| 年化收益 | 7.09% |
| 周胜率 | 92.79% |
| 最大回撤 | -0.07% |

## 依赖

需要 `brew install libomp` + `pip install lightgbm scikit-learn xgboost`
