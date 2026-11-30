

from __future__ import annotations

import pandas as pd


def run_backtest(df: pd.DataFrame, signals: list[int],
                 initial_capital: float = 100_000.0,
                 position_size_pct: float = 1.0,
                 fee_pct: float = 0.001) -> dict:
    """
    Simulate the strategy over the supplied price history.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned OHLCV data (must contain Date and Close).
    signals : list[int]
        Signal vector aligned 1:1 with `df` (1 buy / -1 sell / 0 hold).
    initial_capital : float
        Starting cash balance.
    position_size_pct : float
        Fraction of available cash deployed per entry, in (0, 1].
    fee_pct : float
        Proportional transaction fee, e.g. 0.001 = 0.1% per fill.

    Returns
    -------
    dict with keys:
        equity_curve, buy_hold_curve, trades, dates, initial_capital,
        final_equity, cash, shares, total_fees, num_bars
    """
    if len(df) != len(signals):
        raise ValueError("DataFrame and signal vector must have equal length.")
    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")
    if not 0 < position_size_pct <= 1:
        raise ValueError("position_size_pct must be in the interval (0, 1].")
    if fee_pct < 0:
        raise ValueError("Fee percentage cannot be negative.")

    dates = list(df["Date"])
    closes = [float(price) for price in df["Close"]]

    cash = float(initial_capital)
    shares = 0.0
    total_fees = 0.0
    equity_curve: list[float] = []
    trades: list[dict] = []
    open_trade: dict | None = None

    for i, signal in enumerate(signals):
        price = closes[i]

        # ---------------- ENTRY ----------------
        if signal == 1 and shares == 0.0:
            budget = cash * position_size_pct
            # Solve qty*price*(1+fee) = budget  ->  qty = budget / (price*(1+fee))
            quantity = budget / (price * (1.0 + fee_pct))

            if quantity > 1e-9:
                gross_cost = quantity * price
                fee = gross_cost * fee_pct
                cash -= (gross_cost + fee)
                total_fees += fee
                shares = quantity
                open_trade = {
                    "entry_date": dates[i],
                    "entry_price": price,
                    "shares": quantity,
                    "entry_fee": fee,
                }

        # ---------------- EXIT -----------------
        elif signal == -1 and shares > 0.0 and open_trade is not None:
            gross_proceeds = shares * price
            fee = gross_proceeds * fee_pct
            cash += gross_proceeds - fee
            total_fees += fee

            cost_basis = open_trade["shares"] * open_trade["entry_price"]
            total_cost = cost_basis + open_trade["entry_fee"]
            pnl = (gross_proceeds - fee) - total_cost

            trades.append({
                "entry_date": open_trade["entry_date"].strftime("%Y-%m-%d"),
                "exit_date": dates[i].strftime("%Y-%m-%d"),
                "entry_price": round(open_trade["entry_price"], 4),
                "exit_price": round(price, 4),
                "shares": round(open_trade["shares"], 4),
                "pnl": round(pnl, 2),
                "return_pct": round(pnl / total_cost * 100.0, 4) if total_cost else 0.0,
                "holding_days": (dates[i] - open_trade["entry_date"]).days,
                "exit_reason": "Sell Signal",
            })

            shares = 0.0
            open_trade = None

        # ---------------- MARK TO MARKET --------
        equity_curve.append(cash + shares * price)

    # ------------------------------------------------------------------
    # Force-report any position still open on the final bar.
    # The equity curve already reflects this mark-to-market value, so no
    # extra fee is charged — this entry exists purely for trade statistics.
    # ------------------------------------------------------------------
    if shares > 0.0 and open_trade is not None:
        price = closes[-1]
        cost_basis = open_trade["shares"] * open_trade["entry_price"]
        total_cost = cost_basis + open_trade["entry_fee"]
        pnl = (shares * price) - total_cost

        trades.append({
            "entry_date": open_trade["entry_date"].strftime("%Y-%m-%d"),
            "exit_date": dates[-1].strftime("%Y-%m-%d"),
            "entry_price": round(open_trade["entry_price"], 4),
            "exit_price": round(price, 4),
            "shares": round(shares, 4),
            "pnl": round(pnl, 2),
            "return_pct": round(pnl / total_cost * 100.0, 4) if total_cost else 0.0,
            "holding_days": (dates[-1] - open_trade["entry_date"]).days,
            "exit_reason": "End of Data (marked to market)",
        })

    # ------------------------------------------------------------------
    # Buy-and-Hold benchmark: invest all capital on bar 0 and never trade.
    # ------------------------------------------------------------------
    bh_shares = initial_capital / closes[0] if closes[0] > 0 else 0.0
    buy_hold_curve = [bh_shares * price for price in closes]

    return {
        "dates": dates,
        "equity_curve": equity_curve,
        "buy_hold_curve": buy_hold_curve,
        "trades": trades,
        "initial_capital": float(initial_capital),
        "final_equity": equity_curve[-1] if equity_curve else float(initial_capital),
        "cash": cash,
        "shares": shares,
        "total_fees": total_fees,
        "num_bars": len(df),
    }