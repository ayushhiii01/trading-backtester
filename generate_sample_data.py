"""
generate_sample_data.py — Synthetic Market Data Generator
=========================================================
Creates a realistic 100-trading-day OHLCV dataset using a seeded
geometric random walk with drift, so results are reproducible.

Usage
-----
    python generate_sample_data.py
    python generate_sample_data.py --days 250 --seed 7 --output data/my.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from datetime import date, timedelta

HEADER = ["Date", "Open", "High", "Low", "Close", "Volume"]


def generate_rows(n_days: int = 100, seed: int = 42,
                  start_price: float = 100.0,
                  start_date: date = date(2024, 1, 2)) -> list[list]:
    """
    Build `n_days` consecutive business-day OHLCV bars.

    The close follows a geometric random walk:
        Close_t = Close_{t-1} * (1 + N(drift, volatility))

    Open gaps slightly from the previous close, and High/Low are derived
    from the Open/Close range so that the OHLC relationships always hold.
    """
    random.seed(seed)                      # reproducible output

    rows: list[list] = []
    price = float(start_price)
    current = start_date
    drift = 0.0006                          # small upward bias per day
    volatility = 0.017                      # ~1.7% daily standard deviation

    for _ in range(n_days):
        # Skip weekends so the series looks like a real trading calendar.
        while current.weekday() >= 5:
            current += timedelta(days=1)

        open_price = price * (1.0 + random.gauss(0.0, 0.004))
        close_price = open_price * (1.0 + random.gauss(drift, volatility))
        close_price = max(close_price, 1.0)

        high_price = max(open_price, close_price) * (1.0 + abs(random.gauss(0.0, 0.006)))
        low_price = min(open_price, close_price) * (1.0 - abs(random.gauss(0.0, 0.006)))

        volume = int(random.gauss(1_500_000, 320_000))
        volume = max(150_000, volume)

        row = [
            current.strftime("%Y-%m-%d"),
            round(open_price, 2),
            round(high_price, 2),
            round(low_price, 2),
            round(close_price, 2),
            volume,
        ]

        # Re-assert OHLC integrity after rounding.
        row[2] = max(row[2], row[1], row[4])
        row[3] = min(row[3], row[1], row[4])

        rows.append(row)
        price = close_price
        current += timedelta(days=1)

    return rows


def write_csv(rows: list[list], filepath: str) -> str:
    """Write the generated rows to disk, creating parent folders as needed."""
    parent = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(parent, exist_ok=True)

    with open(filepath, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)

    return os.path.abspath(filepath)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic OHLCV dataset for the backtester."
    )
    parser.add_argument("--days", type=int, default=100,
                        help="number of trading days to generate (default 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed for reproducibility (default 42)")
    parser.add_argument("--start-price", type=float, default=100.0,
                        help="starting price level (default 100.0)")
    parser.add_argument("--output", type=str,
                        default=os.path.join("data", "historical_prices.csv"),
                        help="destination CSV path")
    args = parser.parse_args()

    if args.days < 5:
        parser.error("--days must be at least 5")

    rows = generate_rows(args.days, args.seed, args.start_price)
    path = write_csv(rows, args.output)

    prices = [row[4] for row in rows]
    print(f"[OK] Generated {len(rows)} rows -> {path}")
    print(f"     Period : {rows[0][0]} to {rows[-1][0]}")
    print(f"     Close  : min {min(prices):.2f} | max {max(prices):.2f} | "
          f"last {prices[-1]:.2f}")


if __name__ == "__main__":
    main()