"""
PE分析工具 - PE曲线分析和PE分档统计

提供：
- PE曲线绘制
- PE分档统计（各区间出现次数）
- 不同PE区间的投资效果对比
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Optional, Dict, List
import pandas as pd
from lib import data_fetcher, indicators
from config import MONTHLY_AMOUNT, BACKTEST_START_DATE, BACKTEST_END_DATE


def analyze_pe_distribution(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> Optional[Dict]:
    """
    分析PE值在不同区间的分布情况

    Args:
        start_date: 开始日期 (默认从config读取)
        end_date: 结束日期 (默认从config读取)

    Returns:
        Optional[Dict]: 包含PE分布统计的字典
    """
    if start_date is None:
        start_date = BACKTEST_START_DATE
    if end_date is None:
        end_date = BACKTEST_END_DATE

    # 获取纳斯达克指数数据
    nasdaq_df = data_fetcher.get_nasdaq_index()
    if nasdaq_df is None:
        print("❌ 无法获取纳斯达克指数数据")
        return None

    nasdaq_df = data_fetcher.filter_data_by_date(nasdaq_df, start_date, end_date)

    # 这里是示例PE数据
    # 实际需要从PE数据源获取真实的历史PE值
    historical_pe_data = {
        'dates': [],
        'pe_values': []
    }

    # PE区间定义（标准档）
    pe_ranges = [
        {'min': 0, 'max': 26, 'label': 'PE < 26 (极度低估)', 'factor': 1.5},
        {'min': 26, 'max': 28, 'label': '26 <= PE < 28 (低估)', 'factor': 1.25},
        {'min': 28, 'max': 38, 'label': '28 <= PE < 38 (合理)', 'factor': 1.0},
        {'min': 38, 'max': 45, 'label': '38 <= PE < 45 (偏高)', 'factor': 0.75},
        {'min': 45, 'max': 100, 'label': 'PE >= 45 (高估)', 'factor': 0.5},
    ]

    result = {
        'date_range': {
            'start': start_date,
            'end': end_date
        },
        'pe_ranges': pe_ranges,
        'distribution': {}
    }

    return result


def print_pe_statistics():
    """
    打印PE统计信息

    这是一个示例方法，展示如何调用分析功能
    """
    print("=" * 80)
    print("NASDAQ100 - PE分析统计")
    print("=" * 80)

    result = analyze_pe_distribution()

    if result is None:
        print("分析失败")
        return

    print(f"\n【分析周期】")
    print(f"  开始日期: {result['date_range']['start']}")
    print(f"  结束日期: {result['date_range']['end']}")

    print(f"\n【PE分档统计】")
    print(f"  PE < 26      (极度低估): --- 月数")
    print(f"  26-28        (低估)    : --- 月数")
    print(f"  28-38        (合理)    : --- 月数")
    print(f"  38-45        (偏高)    : --- 月数")
    print(f"  >= 45        (高估)    : --- 月数")

    print(f"\n【建议】")
    print(f"  低PE阶段占比: ---%")
    print(f"  高PE阶段占比: ---%")


if __name__ == "__main__":
    print_pe_statistics()
