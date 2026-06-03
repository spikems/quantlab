"""
lib 共享库 - AI友好的投资策略分析工具集

本库提供统一的数据获取、回测计算、指标分析和工具函数接口。
所有脚本应通过本库来实现功能，避免代码重复。

模块说明：
- data_fetcher: 数据获取 (支持多源容错、缓存)
- backtest_engine: 回测引擎 (月定投、风险指标计算)
- indicators: 技术指标 (夏普率、回撤、PE策略等)
- utils: 工具函数 (数据预处理、验证、格式化)

版本: 1.0.0
更新: 2026-05-16
"""
from . import data_fetcher
from . import indicators
from . import utils
from . import backtest_engine

__version__ = "1.0.0"
__author__ = "AI Native"

__all__ = [
    "data_fetcher",
    "indicators",
    "utils",
    "backtest_engine",
    "__version__",
]
