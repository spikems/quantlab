# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

基于 PE 估值的纳指动态定投 + QDII 基金月度监控 + 全市场公募基金季度轮动策略。

## 目录

```
├── config.py                    # 全局参数（修改参数即可改变行为）
├── lib/CLAUDE.md                # 核心共享库（数据流/打分/轮动引擎）
├── strategies/CLAUDE.md         # 策略回测（V5 基线/结果/优化发现）
├── portfolio/CLAUDE.md          # 组合管理与五维打分
├── ml/CLAUDE.md                 # ML ETF 周轮动
├── tools/CLAUDE.md              # 日常工具脚本
├── web/                         # Flask 仪表盘（→ localhost:8080）
── lab/                         # 实验策略（PE 阶梯/择时/上升之星）
├── doc/                         # 策略文档
└── data/                        # cache/ 缓存 + results/ 输出
```

## 常用命令

```bash
python web/app.py                           # 启动 Web 仪表盘
python portfolio/optimizer/scoring_model.py <代码>  # 单基金五维打分 (0-100)
python -m portfolio.optimizer.monthly       # QDII 月度筛选
python strategies/fund_rotation_backtest.py # 全市场基金轮动回测 (季度)
python tools/quarterly_signals.py           # 季度调仓信号
python tools/nasdaq_current_pe.py           # 每日 PE 快速查询
python tools/optimize_params.py --mode quick  # 参数网格搜索 (~12min)
python ml/train.py                          # ML 模型训练 (LambdaRank)
python ml/backtest.py                       # ML 约束回测
```

首次运行轮动回测需拉取全市场数据（3-5 分钟）。所有脚本读取 `config.py`。

## Web 仪表盘路由

| 路由 | 说明 |
|------|------|
| `/` | 首页（PE 卡片 + Top-5 推荐 + 指数收益 + DCA 排名） |
| `/fund` | 单基金五维打分 |
| `/etf_premium` | 纳指 ETF 溢价率监控 |
| `/api/score/<code>` | 单基金打分 API |
| `/api/score/<code>/yearly` | 基金年度收益 API |
| `/api/pe` | 纳指 PE 数据 |
| `/api/etf_premium` | ETF 溢价数据 |
| `/api/returns` | 全球指数收益 |
| `/api/dca_ranking` | DCA 定投排名 |
| `/api/top5` | Top-5 推荐 |
| `/api/refresh` | 清除缓存并重算 |

## 架构概览

```
config.py → data_fetcher.py → fund_universe.py (27K→2.3K)
    → fund_scoring.py → fund_rotation_engine.py → strategies/fund_rotation_backtest.py
```

### 四套系统（详见各子目录 CLAUDE.md）

| 系统 | 打分 | 回测 | 周期 | 标的 |
|------|------|------|------|------|
| 五维基金打分 | `portfolio/optimizer/scoring_model.py` | — | 按需 | ~34 QDII |
| ETF 轮动 | `lib/scoring.py` | `lib/portfolio_engine.py` | 周/月 | ~43 ETF |
| ML ETF 周轮动 | `ml/model.py` (LightGBM) | `ml/backtest.py` | 周 | ~547 ETF |
| 全市场基金轮动 | `lib/fund_scoring.py` | `lib/fund_rotation_engine.py` | 季度 | ~2,300 公募 |

## 关键投资规则

- **PE 阶梯加仓**: PE < 26 时用债券储备加仓；当前 PE ~39.4，高位不动
- **类别权重**: 纳指核心 35-45%, QDII 卫星 25-35%, 债券 15-25%, A股 5-10%, 黄金 3-5%
- **真实持仓**: 以 `portfolio/optimizer/portfolio_state.py` 的 `HOLDINGS` 为准（~15 只，动态更新）

## 开发注意事项

- 运行脚本用 `python -u` 避免 stdout 缓冲
- `config.py` 中 `FUND_ROTATION` 控制轮动策略所有参数
- 首次拉取 akshare 数据需几分钟，后续秒级（CSV 缓存在 `data/cache/fund_nav/`）
- 无测试框架，无 linting
- 虚拟环境: `myenv/`

---

## 编码行为准则

**1. 先思考再动手** — 明确假设，不确定就问
**2. 简洁优先** — 不加"预防性"扩展，200 行能写成 50 行就重写
**3. 精准修改** — 只改必须改的，不顺手"改进"旁边代码
**4. 目标驱动** — 把任务转为可验证的目标
