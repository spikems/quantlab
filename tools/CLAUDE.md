# tools/ — 日常工具脚本 + ETF 分析

| 脚本 | 用途 |
|------|------|
| `daily_pe_calculator.py` | 每日 PE 估值 + 定投建议 |
| `nasdaq_current_pe.py` | 当前 PE 查询 + `--table` 历史PE分档统计 |
| `nasdaq100_pe_analysis.py` | PE 曲线 + 图表 |
| `nasdaq_pe_entry_analysis.py` | PE 入场时机分析 |
| `nasdaq_etf_compare.py` | 国内纳指 ETF 对比 |
| `nasdaq_etf_dca_backtest.py` | 纳指 ETF 定投回测 |
| `monthly_vs_weekly.py` | 月定投 vs 周定投对比 |
| `etf_signal.py` | ETF 买入/卖出信号 |
| `etf_premium_analysis.py` | 513100 溢价率 & 跟踪误差深度分析 |
| `etf_premium_daily.py` | 纳指ETF 每日溢价率对比（择时买入） |
| `may2026_picks.py` | V4 策略 Top-5 推荐 (指定日期分析) |
| `quarterly_signals.py` | **季度调仓信号生成器** (买入/卖出/持仓, 支持状态持久化) |
| `check_etf_quality.py` | ETF 数据质量检查 |
| `fetch_etf_pool.py` | ETF 候选池数据拉取与缓存 |
| `pe_analysis.py` | PE 曲线分析和统计（原 analysis/） |
| `all_etf_ranking.py` | 全市场 ETF 排名（原 etf/） |
| `compare_analysis.py` | ETF 和指数对比分析（原 etf/） |
| `fund_backtest.py` | ETF 基金回测（原 etf/） |
| `fund_ranking_final.py` | ETF 基金排名最终版（原 etf/） |
| `global_index_dca_compare.py` | 全球指数定投对比分析（输出 JSON 供 Web 使用） |
| `optimize_params.py` | 参数网格搜索（预计算因子, 34x 加速, --mode quick/full） |
