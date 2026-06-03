"""
ETF 月度操作信号 — 70/30 分配 + 动态买卖点

每月运行一次，输出：
  1. 现有持仓是否需要卖出（止盈/止损/趋势转变/时间到）
  2. 反转策略新买入信号（仅当条件满足时）
  3. 纳指定投 + 追加判断

规则：
  - 70% (¥21,000) → 纳指 ETF (513100) 每月定投
  - 30% (¥9,000)  → 反转策略，买入 3 只 ETF
  - 反转无信号 + 纳指 PE < 27 → 30% 转投纳指
  - 卖出不固定时间：止盈 +15%、止损 -8%、回撤止盈 -8%、趋势转变

用法: python daily_tools/etf_signal.py
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from tabulate import tabulate

from config import ETF_CANDIDATE_POOL
from lib.signal_engine import (
    scan_universe, check_exit,
    TAKE_PROFIT_PCT, STOP_LOSS_PCT, TRAILING_STOP_PCT, ENTRY_MIN_SCORE,
)
from lib.portfolio_engine import SECTOR_MAP

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache" / "etf_pool"
POSITIONS_FILE = Path(__file__).parent.parent / "data" / "positions.json"

CASH_NASDAQ = 21000    # 70% 纳指定投
CASH_REVERSAL = 9000   # 30% 反转策略
TOP_N = 3


def load_etf_data():
    etf_data = {}
    etf_names = {}
    for code, name in ETF_CANDIDATE_POOL.items():
        f = CACHE_DIR / f"{code}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, parse_dates=['日期'])
        df = df.sort_values('日期').reset_index(drop=True)
        etf_data[code] = df
        etf_names[code] = name
    return etf_data, etf_names


def load_positions():
    if POSITIONS_FILE.exists():
        with open(POSITIONS_FILE) as f:
            data = json.load(f)
        for pos in data.get("positions", {}).values():
            pos["entry_date"] = pd.Timestamp(pos["entry_date"])
        return data
    return {"positions": {}, "history": []}


def save_positions(data):
    out = {"positions": {}, "history": data.get("history", [])}
    for code, pos in data.get("positions", {}).items():
        out["positions"][code] = {
            "entry_date": str(pos["entry_date"].date()),
            "entry_price": pos["entry_price"],
            "highest": pos.get("highest", pos["entry_price"]),
            "name": pos.get("name", code),
        }
    POSITIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(POSITIONS_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def get_nasdaq_pe():
    """获取纳指 PE，优先用 akshare，失败返回 None"""
    try:
        import akshare as ak
        df = ak.index_value_name_funddb()
        row = df[df['名称'].str.contains('纳斯达克', na=False)]
        if len(row) > 0:
            return float(row.iloc[0]['PE'])
    except Exception:
        pass
    return None


def _recent_px(df, as_of):
    """as_of 当日或之前最近的收盘价"""
    sliced = df[df['日期'] <= as_of]
    if len(sliced) == 0:
        return None
    return float(sliced.iloc[-1]['收盘'])


def main():
    print("=" * 70)
    print("ETF 月度量产信号 — 70/30 分配 + 动态买卖")
    print("=" * 70)

    etf_data, etf_names = load_etf_data()
    print(f"已加载 {len(etf_data)} 只 ETF")

    latest_date = pd.Timestamp(max(df['日期'].max() for df in etf_data.values()))
    as_of = latest_date
    print(f"数据截止: {as_of.strftime('%Y-%m-%d')}")

    nasdaq_pe = get_nasdaq_pe()
    pe_str = f"PE={nasdaq_pe:.1f}" if nasdaq_pe else "PE=未知"
    print(f"纳指 {pe_str}")
    print(f"资金分配: 纳指定投 ¥{CASH_NASDAQ:,} (70%) + 反转 ¥{CASH_REVERSAL:,} (30%)")

    # ── 加载持仓 ────────────────────────────────────────
    pos_data = load_positions()
    positions = pos_data["positions"]

    # ── 1) 检查现有持仓是否需要卖出 ─────────────────────
    if positions:
        print(f"\n{'─' * 70}")
        print("📊 现有持仓诊断")
        print(f"{'─' * 70}")

        rows = []
        for code, pos in list(positions.items()):
            df = etf_data[code]
            entry_date = pos["entry_date"]
            entry_price = pos["entry_price"]
            highest = pos.get("highest", entry_price)

            current_px = _recent_px(df, as_of)
            if current_px is None:
                continue
            if current_px > highest:
                highest = current_px
                pos["highest"] = highest

            should_exit, reason, _ = check_exit(
                df, entry_date, entry_price, as_of, highest
            )
            ret = (current_px / entry_price - 1) * 100
            tp_price = entry_price * (1 + TAKE_PROFIT_PCT)
            sl_price = entry_price * (1 - STOP_LOSS_PCT)
            ts_price = highest * (1 - TRAILING_STOP_PCT)

            if should_exit:
                status = f"⚠️ {reason} → 建议卖出"
            else:
                status = (f"持有 | 止盈≥¥{tp_price:.3f} | "
                          f"止损≤¥{sl_price:.3f} | 回撤≤¥{ts_price:.3f}")

            rows.append([
                code, pos.get("name", code),
                f"¥{entry_price:.3f}", f"¥{current_px:.3f}",
                f"{ret:+.1f}%", f"¥{highest:.3f}",
                status,
            ])

        print(tabulate(rows, headers=[
            "代码", "名称", "买入价", "现价", "盈亏", "最高价", "状态"
        ], tablefmt="simple", colalign=("left", "left", "right", "right", "right", "right", "left")))

        # 执行卖出
        sold = {c for c, p in positions.items()
                if check_exit(etf_data[c], p["entry_date"], p["entry_price"],
                              as_of, p.get("highest", p["entry_price"]))[0]}
        for code in sold:
            pos_data.setdefault("history", []).append({
                "code": code,
                "name": positions[code].get("name", code),
                "entry_date": str(positions[code]["entry_date"].date()),
                "exit_date": str(as_of.date()),
                "entry_price": positions[code]["entry_price"],
                "exit_price": _recent_px(etf_data[code], as_of),
            })
            del positions[code]
    else:
        print("\n   (当前无反转策略持仓)")

    # ── 2) 扫描买入候选 ──────────────────────────────────
    print(f"\n{'─' * 70}")
    print("🔍 反转策略买入候选")
    print(f"{'─' * 70}")

    candidates = scan_universe(etf_data, as_of)
    print(f"   通过筛选: {len(candidates)}/{len(etf_data)} 只 ETF")
    print(f"   入场条件: 反转得分>{ENTRY_MIN_SCORE:.0%} | RSI<50 | 价<MA20 | 不放量")

    slots = TOP_N - len(positions)
    buys = []
    if slots <= 0:
        print(f"   已满仓 ({len(positions)}/{TOP_N} 只)，不买入")
    elif len(candidates) < slots:
        print(f"   候选不足 ({len(candidates)}/{slots} 只)，暂停买入")
    else:
        buys = candidates[:slots]
        per_etf = CASH_REVERSAL / slots
        buy_rows = []
        for code, score in buys:
            px = _recent_px(etf_data[code], as_of)
            if px is None:
                continue
            shares = int(per_etf / px / 100) * 100
            sector = SECTOR_MAP.get(code, "其他")
            buy_rows.append([
                code, etf_names.get(code, code), sector,
                f"¥{px:.3f}", f"{shares:,}股",
                f"¥{shares * px:,.0f}", f"{score:+.4f}",
            ])

        if buy_rows:
            print(tabulate(buy_rows, headers=[
                "代码", "名称", "行业", "买入价", "买入股数", "金额", "得分"
            ], tablefmt="simple", colalign=("left", "left", "left", "right", "right", "right", "right")))

    # ── 3) 纳指定投 ─────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("📈 纳指定投 (每月 ¥21,000)")
    print(f"{'─' * 70}")

    nasdaq_code = "513100"
    ndf = etf_data[nasdaq_code]
    nas_px = _recent_px(ndf, as_of)
    if nas_px:
        nas_shares = int(CASH_NASDAQ / nas_px / 100) * 100
        nas_actual = nas_shares * nas_px
        print(f"  {etf_names.get(nasdaq_code, '纳指ETF')} | "
              f"¥{nas_px:.3f} × {nas_shares:,}股 = ¥{nas_actual:,.0f}")

    # ── 4) 反转无信号 → 纳指 PE<27 时转投 ──────────────
    reversal_used = 0.0
    for code, _ in buys:
        px = _recent_px(etf_data[code], as_of)
        if px:
            shares = int((CASH_REVERSAL / slots) / px / 100) * 100
            reversal_used += shares * px
    reversal_idle = CASH_REVERSAL - reversal_used

    if reversal_idle > 100 and nasdaq_pe is not None and nasdaq_pe < 27:
        extra_px = nas_px
        extra_shares = int(reversal_idle / extra_px / 100) * 100 if extra_px else 0
        extra_amount = extra_shares * extra_px if extra_px else 0
        print(f"\n🔄 反转无信号 + 纳指 PE={nasdaq_pe:.1f} < 27")
        print(f"   ¥{reversal_idle:,.0f} 转投纳指: ¥{extra_px:.3f} × {extra_shares}股 = ¥{extra_amount:,.0f}")
    elif reversal_idle > 100:
        reason = f"纳指 PE={nasdaq_pe:.0f}≥27" if nasdaq_pe else "纳指 PE 未知"
        print(f"\n💰 反转闲置 ¥{reversal_idle:,.0f} ({reason}，不追加)")

    # ── 5) 汇总 ────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("📋 本次操作清单")
    print(f"{'=' * 70}")

    if any(check_exit(etf_data[c], p["entry_date"], p["entry_price"],
                      as_of, p.get("highest", p["entry_price"]))[0]
           for c, p in positions.items()):
        print("\n  ⚠️ 【卖出】触发卖出条件的持仓 → 立即平仓（见上方诊断）")
    else:
        print("\n  ✅ 【卖出】无触发，继续持有")

    if buys:
        names = ", ".join(f"{etf_names.get(c, c)}" for c, _ in buys)
        print(f"  📈 【买入-反转】{names}")
        for c, _ in buys:
            px = _recent_px(etf_data[c], as_of)
            if px:
                print(f"     止盈≥¥{px*(1+TAKE_PROFIT_PCT):.3f} | "
                      f"止损≤¥{px*(1-STOP_LOSS_PCT):.3f} | "
                      f"回撤≤¥{px*(1-TRAILING_STOP_PCT):.3f}")
    else:
        print(f"  📈 【买入-反转】无信号，跳过")

    print(f"  📈 【买入-纳指】¥{nas_actual if nas_px else CASH_NASDAQ:,.0f}")

    # ── 6) 保存持仓 ────────────────────────────────────
    # 更新最高价
    for code in positions:
        px = _recent_px(etf_data[code], as_of)
        if px and px > positions[code].get("highest", 0):
            positions[code]["highest"] = px
    # 添加新买入
    for code, _ in buys:
        px = _recent_px(etf_data[code], as_of)
        if px:
            positions[code] = {
                "entry_date": as_of,
                "entry_price": px,
                "highest": px,
                "name": etf_names.get(code, code),
            }
    pos_data["positions"] = positions
    save_positions(pos_data)
    print(f"\n  持仓已保存 → {POSITIONS_FILE}")

    print(f"\n{'=' * 70}")
    print("⚠️  信号基于历史数据回测，不构成投资建议。投资有风险。")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
