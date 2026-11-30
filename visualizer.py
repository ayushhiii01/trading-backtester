"""
visualizer.py — Module 5: Data Visualization
============================================
Renders a two-panel figure:

  Panel 1 : Close price + indicator overlays + BUY/SELL markers
  Panel 2 : Strategy equity curve vs Buy-and-Hold benchmark
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

# Prefer a headless-safe backend when no interactive display is available.
if not matplotlib.get_backend().lower().startswith(("qt", "tk", "gtk", "wx", "macosx")):
    try:
        matplotlib.use("Agg")
    except Exception:                             # noqa: BLE001
        pass

INDICATOR_COLORS = ["#ff7f0e", "#9467bd", "#8c564b", "#e377c2"]


def plot_results(df, signals, indicators, result, strategy_name,
                 save_path: str | None = None, show: bool = True):
    """
    Draw the two-panel performance chart.

    Parameters
    ----------
    df : pandas.DataFrame
        OHLCV data used in the backtest.
    signals : list[int]
        Signal vector aligned with `df`.
    indicators : dict[str, pandas.Series]
        Named indicator series to overlay on the price panel.
    result : dict
        Output of backtester.run_backtest().
    strategy_name : str
        Used in the chart title.
    save_path : str, optional
        If given, the figure is written to this PNG path.
    show : bool
        If True, call plt.show(); otherwise close the figure.
    """
    dates = list(df["Date"])
    closes = list(df["Close"])
    equity = result["equity_curve"]
    benchmark = result["buy_hold_curve"]

    fig, (ax_price, ax_equity) = plt.subplots(2, 1, figsize=(14, 10))

    # ------------------------------------------------------------------
    # Panel 1 — Price, indicators and trade markers
    # ------------------------------------------------------------------
    ax_price.plot(dates, closes, color="#1f77b4", linewidth=1.5,
                  label="Close Price", zorder=2)

    for index, (name, series) in enumerate(indicators.items()):
        ax_price.plot(dates, series.tolist(), linewidth=1.2, linestyle="--",
                      color=INDICATOR_COLORS[index % len(INDICATOR_COLORS)],
                      label=name, zorder=3)

    buy_x = [dates[i] for i, s in enumerate(signals) if s == 1]
    buy_y = [closes[i] for i, s in enumerate(signals) if s == 1]
    sell_x = [dates[i] for i, s in enumerate(signals) if s == -1]
    sell_y = [closes[i] for i, s in enumerate(signals) if s == -1]

    if buy_x:
        ax_price.scatter(buy_x, buy_y, marker="^", s=110, color="#2ca02c",
                         edgecolors="black", linewidths=0.6,
                         label=f"BUY ({len(buy_x)})", zorder=5)
    if sell_x:
        ax_price.scatter(sell_x, sell_y, marker="v", s=110, color="#d62728",
                         edgecolors="black", linewidths=0.6,
                         label=f"SELL ({len(sell_x)})", zorder=5)

    ax_price.set_title(f"{strategy_name} — Price, Indicators & Trade Signals",
                       fontsize=13, fontweight="bold")
    ax_price.set_ylabel("Price")
    ax_price.legend(loc="best", fontsize=9)
    ax_price.grid(alpha=0.3)

    # ------------------------------------------------------------------
    # Panel 2 — Equity curve vs Buy-and-Hold
    # ------------------------------------------------------------------
    ax_equity.plot(dates, equity, color="#2ca02c", linewidth=1.8,
                   label="Strategy Equity")
    ax_equity.plot(dates, benchmark, color="#7f7f7f", linewidth=1.3,
                   linestyle="--", label="Buy & Hold Benchmark")
    ax_equity.axhline(result["initial_capital"], color="black", linewidth=0.9,
                      linestyle=":", label="Initial Capital")

    ax_equity.fill_between(dates, equity, result["initial_capital"],
                           where=[e >= result["initial_capital"] for e in equity],
                           color="#2ca02c", alpha=0.12)
    ax_equity.fill_between(dates, equity, result["initial_capital"],
                           where=[e < result["initial_capital"] for e in equity],
                           color="#d62728", alpha=0.12)

    ax_equity.set_title("Portfolio Equity Curve vs Buy-and-Hold Benchmark",
                        fontsize=13, fontweight="bold")
    ax_equity.set_xlabel("Date")
    ax_equity.set_ylabel("Portfolio Value")
    ax_equity.legend(loc="best", fontsize=9)
    ax_equity.grid(alpha=0.3)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"  [OK] Chart saved to '{save_path}'")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig