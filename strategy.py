"""
strategy.py — Module 2: Strategy Signal Engine
==============================================
Two rule-based strategies, both returning:
    signals     : List[int]  ( 1 = BUY, -1 = SELL, 0 = HOLD ) — one per bar
    indicators  : Dict[str, pandas.Series]  — series to overlay on the chart

No machine learning is used anywhere: every rule is an explicit,
inspectable mathematical condition.
"""

from __future__ import annotations

import pandas as pd


# ----------------------------------------------------------------------
# Indicator primitives
# ----------------------------------------------------------------------
def simple_moving_average(series: pd.Series, period: int) -> pd.Series:
    """
    Arithmetic mean of the last `period` observations.

    Uses a rolling window with min_periods=period so the first
    (period - 1) values are NaN and therefore never generate a signal.
    """
    if period < 1:
        raise ValueError("SMA period must be a positive integer.")
    return series.rolling(window=period, min_periods=period).mean()


def rolling_vwap(df: pd.DataFrame, window: int) -> pd.Series:
    """
    Rolling Volume-Weighted Average Price.

        VWAP_t = SUM(TP_i * V_i) / SUM(V_i)   for i in [t-window+1, t]

    where TP (typical price) = (High + Low + Close) / 3.
    """
    if window < 1:
        raise ValueError("VWAP window must be a positive integer.")

    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    price_volume = typical_price * df["Volume"]

    pv_sum = price_volume.rolling(window=window, min_periods=window).sum()
    vol_sum = df["Volume"].rolling(window=window, min_periods=window).sum()

    vwap = pv_sum / vol_sum
    vwap[vol_sum == 0] = float("nan")     # guard against zero-volume windows
    return vwap


# ----------------------------------------------------------------------
# Strategy A — Moving Average Crossover
# ----------------------------------------------------------------------
def sma_crossover_signals(df: pd.DataFrame, fast_period: int = 10,
                          slow_period: int = 30):
    """
    Golden-cross / death-cross strategy.

    BUY  ( 1) when the fast SMA crosses ABOVE the slow SMA (uptrend begins).
    SELL (-1) when the fast SMA crosses BELOW the slow SMA (downtrend begins).

    A crossover is detected by comparing the ordering of the two SMAs on
    bar i-1 with their ordering on bar i — this prevents repeated signals
    while the fast SMA merely stays above the slow SMA.

    Returns
    -------
    (signals, indicators)
    """
    if fast_period < 1 or slow_period < 1:
        raise ValueError("SMA periods must be positive integers.")
    if fast_period >= slow_period:
        raise ValueError("Fast period must be strictly smaller than slow period.")
    if len(df) < slow_period + 1:
        raise ValueError(
            f"Need at least {slow_period + 1} rows for a {slow_period}-bar SMA; "
            f"dataset only has {len(df)}."
        )

    close = df["Close"]
    fast_sma = simple_moving_average(close, fast_period)
    slow_sma = simple_moving_average(close, slow_period)

    fast_list = fast_sma.tolist()
    slow_list = slow_sma.tolist()

    signals = [0] * len(df)

    for i in range(1, len(df)):
        f_prev, s_prev = fast_list[i - 1], slow_list[i - 1]
        f_now, s_now = fast_list[i], slow_list[i]

        # Skip bars where either SMA is still undefined (warm-up period).
        if pd.isna(f_prev) or pd.isna(s_prev) or pd.isna(f_now) or pd.isna(s_now):
            continue

        if f_prev <= s_prev and f_now > s_now:
            signals[i] = 1          # bullish crossover
        elif f_prev >= s_prev and f_now < s_now:
            signals[i] = -1         # bearish crossover

    indicators = {
        f"SMA({fast_period})": fast_sma,
        f"SMA({slow_period})": slow_sma,
    }
    return signals, indicators


# ----------------------------------------------------------------------
# Strategy B — VWAP Reclaim / Breakout
# ----------------------------------------------------------------------
def vwap_reclaim_signals(df: pd.DataFrame, vwap_window: int = 20,
                         volume_factor: float = 1.0):
    """
    VWAP reclaim with a volume confirmation filter.

    BUY  ( 1) when Close crosses from BELOW to ABOVE the rolling VWAP AND
              the bar's volume exceeds `volume_factor` x average volume.
    SELL (-1) when Close crosses from ABOVE to BELOW the rolling VWAP.

    Returns
    -------
    (signals, indicators)
    """
    if vwap_window < 2:
        raise ValueError("VWAP window must be at least 2.")
    if volume_factor <= 0:
        raise ValueError("Volume factor must be positive.")
    if len(df) < vwap_window + 2:
        raise ValueError(
            f"Need at least {vwap_window + 2} rows for a {vwap_window}-bar VWAP; "
            f"dataset only has {len(df)}."
        )

    vwap = rolling_vwap(df, vwap_window)
    avg_volume = df["Volume"].rolling(window=vwap_window,
                                      min_periods=vwap_window).mean()

    close_list = df["Close"].tolist()
    vwap_list = vwap.tolist()
    volume_list = df["Volume"].tolist()
    avg_vol_list = avg_volume.tolist()

    signals = [0] * len(df)

    for i in range(1, len(df)):
        c_prev, c_now = close_list[i - 1], close_list[i]
        v_prev, v_now = vwap_list[i - 1], vwap_list[i]

        if pd.isna(v_prev) or pd.isna(v_now) or pd.isna(avg_vol_list[i]):
            continue

        reclaimed = c_prev <= v_prev and c_now > v_now
        lost = c_prev >= v_prev and c_now < v_now

        volume_ok = (avg_vol_list[i] > 0 and
                     volume_list[i] > volume_factor * avg_vol_list[i])

        if reclaimed and volume_ok:
            signals[i] = 1
        elif lost:
            signals[i] = -1

    indicators = {f"VWAP({vwap_window})": vwap}
    return signals, indicators


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------
def count_signals(signals: list[int]) -> tuple[int, int]:
    """Return (number_of_buys, number_of_sells)."""
    return signals.count(1), signals.count(-1)


def describe_strategy(signals: list[int]) -> str:
    """Human-readable one-line summary of a signal vector."""
    buys, sells = count_signals(signals)
    return f"{buys} buy signal(s), {sells} sell signal(s), {signals.count(0)} hold bar(s)."