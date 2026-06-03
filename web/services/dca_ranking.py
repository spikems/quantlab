"""DCA ranking service — top funds for 5-year and 10-year monthly DCA."""
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import os
import pandas as pd
import numpy as np
import threading
import csv

from web.cache_manager import get_cache

ROOT = Path(__file__).parent.parent.parent
CACHE_DIR = ROOT / "data" / "cache" / "fund_nav"
FUND_NAME_FILE = ROOT / "data" / "cache" / "full_fund_list.csv"

CACHE_KEY = "dca_ranking"
CACHE_TTL = 24 * 3600

MONTHLY_AMOUNT = 1000  # normalized to ¥1,000/month


def _adjust_nav_for_splits(nav_series: pd.Series, threshold: float = 0.20) -> pd.Series:
    """Adjust NAV series for share splits/consolidations.

    Detects NAV jumps > threshold and adjusts historical NAV to current share terms.
    Example: NAV drops from 7.0 to 0.7 (split) → multiply pre-split NAV by 0.1.
    """
    nav = nav_series.copy()
    ratios = nav.pct_change().dropna()
    # Find jumps where |change| > threshold
    jumps = ratios[ratios.abs() > threshold]
    if len(jumps) == 0:
        return nav

    # Process jumps in chronological order, accumulating adjustment factor
    adj_factor = 1.0
    for jump_date in jumps.index:
        # NAV before and after the jump
        idx_before = nav.index.get_loc(jump_date) - 1
        if idx_before < 0:
            continue
        nav_before = nav.iloc[idx_before]
        nav_after = nav.loc[jump_date]
        if nav_before == 0:
            continue
        # Adjustment factor: new NAV / old NAV
        ratio = nav_after / nav_before
        # Apply to all NAV values before this jump date
        mask = nav.index < jump_date
        nav.loc[mask] = nav.loc[mask] * ratio

    return nav


def _xirr_npv(rate, cashflows, years):
    return np.sum(cashflows / (1 + rate) ** years)


def _xirr(cashflows, dates):
    """Binary search XIRR. Returns percentage (e.g. 12.5 means 12.5%)."""
    if len(cashflows) < 2:
        return float('nan')
    days = (dates - dates[0]).astype("timedelta64[D]").astype(np.float64)
    years = days / 365.0
    lo, hi = -0.99, 10.0
    npv_lo = _xirr_npv(lo, cashflows, years)
    npv_hi = _xirr_npv(hi, cashflows, years)
    if npv_lo * npv_hi > 0:
        return float('nan')
    for _ in range(200):
        mid = (lo + hi) / 2
        npv_mid = _xirr_npv(mid, cashflows, years)
        if abs(npv_mid) < 0.01:
            return float(mid * 100)
        if npv_mid > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-8:
            return float(mid * 100)
    return float(mid * 100)


def _monthly_dca_xirr(nav_series, months_ago):
    """Simulate monthly DCA on first trading day of each month, compute XIRR.

    Returns (xirr_pct, total_return_pct, max_dd, sharpe) or None if insufficient data.
    Requires the fund to have data covering the FULL period (not just partial).
    """
    now = datetime.now()
    cutoff = pd.Timestamp(now) - pd.DateOffset(months=months_ago)
    recent = nav_series[nav_series.index >= cutoff]
    if len(recent) < 12:
        return None

    # Adjust NAV for splits/consolidations using full history
    recent = _adjust_nav_for_splits(nav_series)[nav_series.index >= cutoff]

    # Group by month, take first day of each month
    monthly = recent.groupby(recent.index.to_period('M')).first()
    if len(monthly) < 12:
        return None

    # Verify the fund actually covers the FULL period
    # (fund must have existed before the cutoff, not just launched recently)
    span_months = (monthly.index[-1] - monthly.index[0]).n
    if span_months < months_ago - 2:  # allow 2 months tolerance
        return None

    dates = monthly.index.to_timestamp()
    prices = monthly.values

    # Monthly DCA: invest MONTHLY_AMOUNT on first trading day of each month
    amounts = np.full(len(dates), MONTHLY_AMOUNT, dtype=float)
    shares = amounts / prices
    cumulative_shares = np.cumsum(shares)
    final_value = cumulative_shares[-1] * prices[-1]

    # Cashflows for XIRR: negative = invest, final = redeem
    cashflows = np.concatenate([
        -MONTHLY_AMOUNT * np.ones(len(dates) - 1),
        [final_value]
    ])
    cf_dates = np.array(dates)

    xirr = _xirr(cashflows, cf_dates)

    # Total return
    total_invested = len(dates) * MONTHLY_AMOUNT
    total_return = (final_value / total_invested - 1) * 100

    # Max drawdown (on portfolio value curve)
    values = cumulative_shares * prices
    peak = np.maximum.accumulate(values)
    dd = (values / peak - 1).min() * 100

    # Annual win rate: for each year, compute the profit of that year alone
    # annual_profit = (value at year end - value at year start) - amount invested during year
    # If annual_profit > 0, that year is a "win"
    years_win, years_total = 0, 0
    for year in range(dates[0].year, dates[-1].year + 1):
        # Find index of first month in this year
        year_start_idx = None
        for i, d in enumerate(dates):
            if d.year == year:
                year_start_idx = i
                break
        if year_start_idx is None:
            continue

        # Find index of last month in this year
        year_end_idx = None
        for i, d in enumerate(dates):
            if d.year == year:
                year_end_idx = i
        if year_end_idx is None:
            continue

        # Portfolio value at start and end of year
        if year_start_idx > 0:
            cum_shares_start = cumulative_shares[year_start_idx - 1]
        else:
            cum_shares_start = 0
        value_start = cum_shares_start * prices[year_start_idx - 1] if year_start_idx > 0 else 0
        value_end = cumulative_shares[year_end_idx] * prices[year_end_idx]

        # Amount invested during this year
        invested_this_year = (year_end_idx - year_start_idx + 1) * MONTHLY_AMOUNT

        # Annual profit = change in value minus amount invested
        annual_profit = (value_end - value_start) - invested_this_year

        years_total += 1
        if annual_profit > 0:
            years_win += 1

    # Quarterly win rate: same logic per quarter
    quarters_win, quarters_total = 0, 0
    for year in range(dates[0].year, dates[-1].year + 1):
        for q in range(1, 5):
            # Find indices for this quarter
            q_months = [q * 3 - 2, q * 3 - 1, q * 3]  # e.g. Q1: Jan, Feb, Mar
            q_start_idx = None
            q_end_idx = None
            for i, d in enumerate(dates):
                if d.year == year and d.month in q_months:
                    if q_start_idx is None:
                        q_start_idx = i
                    q_end_idx = i
            if q_start_idx is None:
                continue

            if q_start_idx > 0:
                cum_shares_start = cumulative_shares[q_start_idx - 1]
                value_start = cum_shares_start * prices[q_start_idx - 1]
            else:
                value_start = 0
            value_end = cumulative_shares[q_end_idx] * prices[q_end_idx]

            invested_this_q = (q_end_idx - q_start_idx + 1) * MONTHLY_AMOUNT
            q_profit = (value_end - value_start) - invested_this_q

            quarters_total += 1
            if q_profit > 0:
                quarters_win += 1

    annual_win_rate = round(years_win / max(years_total, 1) * 100, 1) if years_total > 0 else 0
    quarterly_win_rate = round(quarters_win / max(quarters_total, 1) * 100, 1) if quarters_total > 0 else 0

    # Sharpe (approximate from monthly returns)
    monthly_returns = pd.Series(prices).pct_change().dropna()
    if len(monthly_returns) > 1:
        sharpe = (monthly_returns.mean() / (monthly_returns.std() + 1e-8)) * np.sqrt(12)
    else:
        sharpe = 0

    return {
        "xirr": round(xirr, 2) if not np.isnan(xirr) else 0,
        "total_return": round(total_return, 2),
        "max_dd": round(dd, 2),
        "sharpe": round(sharpe, 2),
        "annual_win_rate": annual_win_rate,
        "quarterly_win_rate": quarterly_win_rate,
    }


def _load_fund_names():
    """Load fund name map from cached CSV."""
    names = {}
    if FUND_NAME_FILE.exists():
        with open(FUND_NAME_FILE, encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                if len(row) >= 3:
                    code, _, name = row[0], row[1], row[2]
                    names[code] = name
    return names


def _compute_dca_ranking():
    """Compute DCA ranking for 5y and 10y periods. Returns top 10 for each."""
    name_map = _load_fund_names()

    # Load all NAV CSVs
    csv_files = sorted(CACHE_DIR.glob("*.csv"))

    results_5y = []
    results_10y = []

    for csv_file in csv_files:
        code = csv_file.stem
        try:
            df = pd.read_csv(csv_file, parse_dates=["净值日期"])
            if len(df) < 120:  # skip very short history
                continue
            df = df.set_index("净值日期").sort_index()
            nav = df["单位净值"].astype(float).dropna()

            # 5-year DCA
            r5 = _monthly_dca_xirr(nav, 60)
            if r5 and r5["xirr"] > -100:  # valid
                results_5y.append({
                    "code": code,
                    "name": name_map.get(code, ""),
                    "xirr": r5["xirr"],
                    "total_return": r5["total_return"],
                    "max_dd": r5["max_dd"],
                    "sharpe": r5["sharpe"],
                    "annual_win_rate": r5["annual_win_rate"],
                    "quarterly_win_rate": r5["quarterly_win_rate"],
                    "n_months": 60,
                })

            # 10-year DCA (need 120+ months of data)
            if len(nav) > 2400:  # roughly 10 years of daily data
                r10 = _monthly_dca_xirr(nav, 120)
                if r10 and r10["xirr"] > -100:
                    results_10y.append({
                        "code": code,
                        "name": name_map.get(code, ""),
                        "xirr": r10["xirr"],
                        "total_return": r10["total_return"],
                        "max_dd": r10["max_dd"],
                        "sharpe": r10["sharpe"],
                        "annual_win_rate": r10["annual_win_rate"],
                        "quarterly_win_rate": r10["quarterly_win_rate"],
                        "n_months": 120,
                    })

        except Exception:
            continue

    # Sort by total_return descending (more intuitive than XIRR for DCA)
    results_5y.sort(key=lambda x: x["total_return"], reverse=True)
    results_10y.sort(key=lambda x: x["total_return"], reverse=True)

    return {
        "as_of": datetime.now().strftime("%Y-%m-%d"),
        "top5_5y": results_5y[:10],
        "top5_10y": results_10y[:10],
        "stats": {
            "total_funds_5y": len(results_5y),
            "total_funds_10y": len(results_10y),
        },
    }


def get_dca_ranking():
    cache = get_cache()
    return cache.get(CACHE_KEY, CACHE_TTL, _compute_dca_ranking)
