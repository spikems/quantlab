"""
阶段一：ETF 数据质量检查

检查每只 ETF 的：
- 数据起止日期、覆盖年限
- 交易日覆盖率（预估每年 ~250 个交易日）
- 异常跳空（单日涨跌幅 > 20%，可能为拆分未处理）
- 连续缺失（超过 5 个交易日无数据）
- 综合评级：A/B/C/D
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from config import ETF_CANDIDATE_POOL

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache" / "etf_pool"
MIN_YEARS = 3            # 最少需要 3 年数据
EST_TRADING_DAYS = 245   # A股年交易日
HOLIDAY_GAP = 14         # >14天自然日无交易日才算异常（春节最长休市约11天）


def check_etf(code: str, name: str) -> dict:
    cache_file = CACHE_DIR / f"{code}.csv"
    if not cache_file.exists():
        return {"code": code, "name": name, "status": "MISSING"}

    df = pd.read_csv(cache_file, parse_dates=['日期'])
    df = df.sort_values('日期')
    r = {
        "code": code, "name": name, "status": "OK",
        "rows": len(df),
        "start": df['日期'].iloc[0],
        "end": df['日期'].iloc[-1],
    }

    # 年限
    years = (r['end'] - r['start']).days / 365.25
    r['years'] = round(years, 1)

    # 交易日覆盖率
    expected_days = years * EST_TRADING_DAYS
    r['coverage'] = round(len(df) / expected_days * 100, 1)

    # 异常跳空检测（单日涨跌幅 > 20%，可能是拆分/分红未调整）
    df['ret'] = df['收盘'].pct_change()
    jumps = df[df['ret'].abs() > 0.20]
    r['jumps'] = len(jumps)
    if len(jumps) > 0:
        jump_dates = jumps['日期'].dt.strftime('%Y-%m-%d').tolist()
        r['jump_detail'] = jump_dates[:3]  # 最多显示 3 个

    # 连续缺失检测（> 10 个自然日，排除节假日休市）
    df['gap'] = df['日期'].diff().dt.days
    big_gaps = df[df['gap'] > HOLIDAY_GAP]
    r['big_gaps'] = len(big_gaps)

    # 评级
    issues = []
    if years < MIN_YEARS:
        issues.append(f"年限不足{r['years']}年")
    if r['coverage'] < 80:
        issues.append(f"覆盖率低({r['coverage']}%)")
    if r['jumps'] > 3:
        issues.append(f"异常跳空{r['jumps']}次")
    if r['big_gaps'] > 0:
        issues.append(f"长间隙{r['big_gaps']}处")

    if not issues:
        r['grade'] = "A"
    elif len(issues) == 1 and years >= MIN_YEARS and r['coverage'] >= 85:
        r['grade'] = "B"
    elif years >= MIN_YEARS and r['coverage'] >= 80:
        r['grade'] = "C"
    else:
        r['grade'] = "D"
    r['issues'] = "; ".join(issues) if issues else "-"

    return r


def main():
    print("=" * 72)
    print("阶段一：ETF 数据质量报告")
    print("=" * 72)

    results = []
    for code, name in ETF_CANDIDATE_POOL.items():
        r = check_etf(code, name)
        results.append(r)

    # 打印全表
    header = f"{'代码':8s} {'名称':12s} {'数据':>6s} {'起':>10s} {'止':>10s} {'年限':>5s} {'覆盖':>5s} {'跳空':>3s} {'间断':>3s} {'评级':>3s}"
    print(header)
    print("-" * 72)

    grade_count = {}
    for r in sorted(results, key=lambda x: (x['grade'], -x['rows'])):
        line = (f"{r['code']:8s} {r['name']:12s} {r['rows']:>6d} "
                f"{str(r['start'])[:10]:>10s} {str(r['end'])[:10]:>10s} "
                f"{r['years']:>5.1f} {r['coverage']:>5.1f}% {r['jumps']:>3d} {r['big_gaps']:>3d} {r['grade']:>3s}")
        print(line)
        g = r['grade']
        grade_count[g] = grade_count.get(g, 0) + 1

    print("-" * 72)
    print(f"评级分布: A={grade_count.get('A',0)} B={grade_count.get('B',0)} C={grade_count.get('C',0)} D={grade_count.get('D',0)}")

    # 详细问题
    print(f"\n{'='*72}")
    print("问题详情（评级 C/D）：")
    for r in results:
        if r['grade'] in ('C', 'D'):
            print(f"  {r['code']} {r['name']}: {r['issues']}")
            if 'jump_detail' in r:
                print(f"    跳空日期: {r['jump_detail']}")

    # 总结
    print(f"\n{'='*72}")
    print(f"候选池: {len(results)} 只 │ A级(可用): {grade_count.get('A',0)} 只 │ "
          f"待处理: {grade_count.get('B',0)+grade_count.get('C',0)+grade_count.get('D',0)} 只")
    print("=" * 72)


if __name__ == "__main__":
    main()
