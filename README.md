# 纳斯达克100定投策略分析工具集 (AI Native)

> AI-friendly 量化投资回测框架

## 目录

```
├── config.py           # 全局配置
├── lib/                # 核心共享库 → lib/CLAUDE.md
├── strategies/         # 策略回测（含纳指定投/ETF轮动/全市场基金轮动）→ strategies/CLAUDE.md
├── portfolio/          # 组合管理与优化 → portfolio/CLAUDE.md
├── ml/                 # ML ETF 周轮动 → ml/CLAUDE.md
├── tools/              # 日常工具脚本 + ETF 分析 → tools/CLAUDE.md
├── lab/                # 实验策略
├── doc/                # 策略文档
├── analysis/           # PE 分析
└── data/               # 缓存 + 回测结果
```

## 快速开始

```bash
pip install -r requirements.txt

# 常用命令
python strategies/fund_rotation_backtest.py    # ⭐ 全市场基金季度轮动回测
python -m portfolio.optimizer.monthly          # ⭐ QDII 月度筛选 + 调仓信号
python tools/may2026_picks.py                  # 当前 Top-5 推荐
python tools/nasdaq_current_pe.py              # 当前 PE 查询
python lab/discover_rising_stars.py            # 上升之星扫描
```

## AI Native 特性

- **统一配置**: 所有脚本读取 `config.py`，修改参数无需改代码
- **共享库**: 消除代码重复
- **模块化**: 每个脚本职责单一
- **CLAUDE.md**: 每个目录含 AI 上下文文档

## 免责声明

本工具仅用于学习和研究，不构成投资建议。过去表现不代表未来收益。
