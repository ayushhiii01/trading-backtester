"""
data_loader.py — Module 1: Data Management & Validation
=======================================================
Responsibilities
----------------
* Fetch historical OHLCV data from Yahoo Finance (via `yfinance`).
* Load the same schema from a local CSV (offline / cached path).
* Validate structure, data types, missing values and date ordering.
* Persist appended rows and trade logs to CSV.

Schema everywhere is identical:
    Date, Open, High, Low, Close, Volume
"""

from __future__ import annotations

import csv
import os
from datetime import date, datetime, timedelta

import pandas as pd

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
NUMERIC_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

TRADE_LOG_COLUMNS = [
    "entry_date", "exit_date", "entry_price", "exit_price",
    "shares", "pnl", "return_pct", "holding_days", "exit_reason",
]

# Yahoo Finance supported intervals for our use-case.
YAHOO_INTERVALS = ("1d", "1wk", "1mo")


class DataValidationError(Exception):
    """Raised when a market-data file/response fails a structural check."""


# ----------------------------------------------------------------------
# Internal validation helpers (shared by CSV and Yahoo paths)
# ----------------------------------------------------------------------
def _check_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing)
            + ". Expected columns: " + ", ".join(REQUIRED_COLUMNS)
        )


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    try:
        df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    except Exception as exc:                      # noqa: BLE001
        raise DataValidationError(f"Invalid date value detected: {exc}") from exc
    # Strip timezone if the source provided one (Yahoo returns tz-aware dates).
    if getattr(df["Date"].dt, "tz", None) is not None:
        df["Date"] = df["Date"].dt.tz_localize(None)
    return df


def _clean_numeric(df: pd.DataFrame, verbose: bool) -> pd.DataFrame:
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=NUMERIC_COLUMNS)
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    df = df[df["Volume"] >= 0]

    dropped = before - len(df)
    if dropped and verbose:
        print(f"  [!] Dropped {dropped} invalid/incomplete row(s).")

    if df.empty:
        raise DataValidationError("No valid data rows remain after cleaning.")
    return df


def _enforce_date_order(df: pd.DataFrame, verbose: bool) -> pd.DataFrame:
    df = df.sort_values("Date")
    duplicates = int(df["Date"].duplicated().sum())
    if duplicates:
        if verbose:
            print(f"  [!] Removed {duplicates} duplicate date row(s).")
        df = df.drop_duplicates(subset="Date", keep="last")
    return df.reset_index(drop=True)


def _sanity_warn(df: pd.DataFrame, verbose: bool) -> None:
    bad_high = (df["High"] < df[["Open", "Close"]].max(axis=1)).sum()
    bad_low = (df["Low"] > df[["Open", "Close"]].min(axis=1)).sum()
    if verbose and (bad_high or bad_low):
        print(f"  [!] Warning: {bad_high + bad_low} row(s) have "
              f"inconsistent High/Low values.")


# ----------------------------------------------------------------------
# Yahoo Finance integration
# ----------------------------------------------------------------------
def fetch_from_yahoo(ticker: str,
                     start_date: str | date,
                     end_date: str | date,
                     interval: str = "1d",
                     auto_adjust: bool = True,
                     cache_path: str | None = None,
                     verbose: bool = True) -> pd.DataFrame:
    """
    Download OHLCV history from Yahoo Finance and return a clean DataFrame
    in the exact schema required by the rest of the pipeline.

    Parameters
    ----------
    ticker : str
        Yahoo ticker, e.g. 'AAPL', 'MSFT', 'RELIANCE.NS', 'BTC-USD', '^GSPC'.
    start_date, end_date : str or datetime.date
        Inclusive calendar range. Accepts 'YYYY-MM-DD' strings or date objects.
    interval : {'1d', '1wk', '1mo'}
        Bar size. Daily is the default for backtesting.
    auto_adjust : bool
        If True (recommended), Yahoo returns split- and dividend-adjusted OHLC.
        This is the academically honest choice for backtests — otherwise
        a 2-for-1 split looks like a -50% crash in the raw Close series.
    cache_path : str, optional
        If given, the raw download is also saved as a CSV at this path so
        subsequent runs can reuse it offline.
    verbose : bool
        Print progress / summary lines.

    Raises
    ------
    DataValidationError
        For empty tickers, network failures, or empty result sets.
    """
    # ---- late import so CSV-only workflows don't require yfinance ----
    try:
        import yfinance as yf
    except ImportError as exc:
        raise DataValidationError(
            "yfinance is not installed.  Run:  pip install yfinance"
        ) from exc

    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise DataValidationError("Ticker symbol cannot be empty.")

    if interval not in YAHOO_INTERVALS:
        raise DataValidationError(
            f"Unsupported interval '{interval}'. "
            f"Choose one of: {', '.join(YAHOO_INTERVALS)}."
        )

    start_dt = _coerce_date(start_date)
    end_dt = _coerce_date(end_date)
    if start_dt >= end_dt:
        raise DataValidationError("start_date must be strictly before end_date.")

    # Yahoo's `end` is exclusive; add one day so the user's "end" is inclusive.
    yahoo_end = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")

    if verbose:
        print(f"  [i] Requesting {ticker} from Yahoo Finance "
              f"({start_dt} -> {end_dt}, interval={interval})...")

    try:
        raw = yf.download(
            tickers=ticker,
            start=start_dt.strftime("%Y-%m-%d"),
            end=yahoo_end,
            interval=interval,
            auto_adjust=auto_adjust,
            progress=False,
            threads=False,
        )
    except Exception as exc:                      # noqa: BLE001
        raise DataValidationError(
            f"Yahoo Finance request failed: {exc}. "
            "Check your network connection and the ticker symbol."
        ) from exc

    if raw is None or raw.empty:
        raise DataValidationError(
            f"Yahoo Finance returned no data for '{ticker}' between "
            f"{start_dt} and {end_dt}. Verify the ticker and date range."
        )

    # yfinance sometimes returns MultiIndex columns even for one ticker.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.reset_index()
    # Daily bars use 'Date'; intraday bars use 'Datetime'.
    if "Date" not in raw.columns and "Datetime" in raw.columns:
        raw = raw.rename(columns={"Datetime": "Date"})

    # Optional cache write BEFORE cleaning so the raw download is preserved.
    if cache_path:
        parent = os.path.dirname(os.path.abspath(cache_path))
        os.makedirs(parent, exist_ok=True)
        raw.to_csv(cache_path, index=False)
        if verbose:
            print(f"  [i] Raw download cached at '{cache_path}'.")

    # Keep only our required schema, then run the same validation pipeline
    # used for local CSVs.
    keep = [c for c in REQUIRED_COLUMNS if c in raw.columns]
    df = raw[keep].copy()

    _check_columns(df)
    df = _parse_dates(df)
    df = _clean_numeric(df, verbose)
    df = _enforce_date_order(df, verbose)
    _sanity_warn(df, verbose)

    if verbose:
        print(f"  [OK] {ticker}: {len(df)} rows  "
              f"({df['Date'].iloc[0].date()} -> {df['Date'].iloc[-1].date()}).")
    return df


def _coerce_date(value) -> date:
    """Accept 'YYYY-MM-DD' string or date/datetime; return a plain date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").date()
    except ValueError as exc:
        raise DataValidationError(
            f"Invalid date '{value}'. Use YYYY-MM-DD (e.g. 2023-01-15)."
        ) from exc


# ----------------------------------------------------------------------
# CSV path (unchanged from before — kept for offline / cached use)
# ----------------------------------------------------------------------
def load_market_data(filepath: str, verbose: bool = True) -> pd.DataFrame:
    """Load and fully validate a local OHLCV CSV file."""
    if not os.path.isfile(filepath):
        raise DataValidationError(f"File not found: '{filepath}'")

    try:
        df = pd.read_csv(filepath)
    except Exception as exc:                      # noqa: BLE001
        raise DataValidationError(f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise DataValidationError("The CSV file contains no data rows.")

    _check_columns(df)
    df = df[REQUIRED_COLUMNS].copy()
    df = _parse_dates(df)
    df = _clean_numeric(df, verbose)
    df = _enforce_date_order(df, verbose)
    _sanity_warn(df, verbose)

    if verbose:
        print(f"  [OK] Loaded {len(df)} rows "
              f"({df['Date'].iloc[0].date()} -> {df['Date'].iloc[-1].date()}).")
    return df


def append_price_row(filepath: str, date_str: str, open_: float, high: float,
                     low: float, close: float, volume: float) -> None:
    """Append a single validated OHLCV row to a CSV (creates it if missing)."""
    try:
        values = [float(open_), float(high), float(low), float(close), float(volume)]
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Non-numeric price/volume value: {exc}") from exc

    if min(values[:4]) <= 0:
        raise DataValidationError("Prices must be strictly positive.")
    if values[1] < max(values[0], values[3]) or values[2] > min(values[0], values[3]):
        raise DataValidationError("High/Low are inconsistent with Open/Close.")
    if values[4] < 0:
        raise DataValidationError("Volume cannot be negative.")

    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if not file_exists:
            writer.writerow(REQUIRED_COLUMNS)
        writer.writerow([date_str] + values)
    print(f"  [OK] Appended row for {date_str} to '{filepath}'.")


def save_trades_to_csv(trades: list[dict], filepath: str) -> str:
    """Persist the transaction log; returns the absolute path written."""
    parent = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(parent, exist_ok=True)

    with open(filepath, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRADE_LOG_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        for trade in trades:
            writer.writerow(trade)
    return os.path.abspath(filepath)