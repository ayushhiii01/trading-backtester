from __future__ import annotations

import math
import os
from datetime import datetime

TRADING_DAYS_PER_YEAR = 252


# ----------------------------------------------------------------------
# Individual metric functions
# ----------------------------------------------------------------------
def compute_total_return_pct(initial: float, final: float) -> float:
    """Percentage change from the starting to the ending portfolio value."""
    if initial <= 0:
        return 0.0
    return (final - initial) / initial * 100.0


def compute_max_drawdown_pct(equity_curve: list[float]) -> float:
    """
    Largest peak-to-trough decline of the equity curve, as a percentage.

    Walks the curve once, remembering the highest value seen so far
    (the "peak"). Every new low relative to that peak is a drawdown.
    """
    if not equity_curve:
        return 0.0

    peak = equity_curve[0]
    max_drawdown = 0.0

    for value in equity_curve:
        if value > peak:
            peak = value                     # new high-water mark
        if peak > 0:
            drawdown = (peak - value) / peak
            if drawdown > max_drawdown:
                max_drawdown = drawdown

    return max_drawdown * 100.0


def compute_sharpe_ratio(equity_curve: list[float],
                         risk_free_rate: float = 0.0,
                         periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """
    Annualised Sharpe ratio from periodic (daily) equity returns.

        R_t = (E_t - E_{t-1}) / E_{t-1}
        Sharpe = (mean(R) - Rf_period) / stdev(R) * sqrt(periods_per_year)

    The sample standard deviation (n-1 denominator) is used.
    Returns 0.0 when there are too few observations or zero volatility.
    """
    if len(equity_curve) < 3:
        return 0.0

    returns: list[float] = []
    for i in range(1, len(equity_curve)):
        previous = equity_curve[i - 1]
        if previous > 0:
            returns.append((equity_curve[i] - previous) / previous)

    if len(returns) < 2:
        return 0.0

    mean_return = sum(returns) / len(returns)
    variance = sum((r - mean_return) ** 2 for r in returns) / (len(returns) - 1)
    std_dev = math.sqrt(variance)

    if std_dev == 0:
        return 0.0

    rf_per_period = risk_free_rate / periods_per_year
    return (mean_return - rf_per_period) / std_dev * math.sqrt(periods_per_year)


def compute_trade_statistics(trades: list[dict]) -> dict:
    """Win rate, win/loss ratio, profit factor and per-trade extremes."""
    closed = len(trades)
    if closed == 0:
        return {
            "num_trades": 0, "num_wins": 0, "num_losses": 0, "num_breakeven": 0,
            "win_rate_pct": 0.0, "win_loss_ratio": None, "profit_factor": None,
            "avg_win_pct": 0.0, "avg_loss_pct": 0.0,
            "best_trade_pct": 0.0, "worst_trade_pct": 0.0,
            "avg_holding_days": 0.0,
        }

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] < 0]
    breakeven = closed - len(wins) - len(losses)

    gross_profit = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))

    win_pcts = [t["return_pct"] for t in wins]
    loss_pcts = [t["return_pct"] for t in losses]

    avg_win_pct = sum(win_pcts) / len(win_pcts) if win_pcts else 0.0
    avg_loss_pct = sum(loss_pcts) / len(loss_pcts) if loss_pcts else 0.0

    if wins and losses and gross_loss > 0:
        win_loss_ratio = (gross_profit / len(wins)) / (gross_loss / len(losses))
    else:
        win_loss_ratio = None                # undefined: no losses or no wins

    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None

    return {
        "num_trades": closed,
        "num_wins": len(wins),
        "num_losses": len(losses),
        "num_breakeven": breakeven,
        "win_rate_pct": len(wins) / closed * 100.0,
        "win_loss_ratio": win_loss_ratio,
        "profit_factor": profit_factor,
        "avg_win_pct": avg_win_pct,
        "avg_loss_pct": avg_loss_pct,
        "best_trade_pct": max((t["return_pct"] for t in trades), default=0.0),
        "worst_trade_pct": min((t["return_pct"] for t in trades), default=0.0),
        "avg_holding_days": sum(t["holding_days"] for t in trades) / closed,
    }


# ----------------------------------------------------------------------
# Aggregate metrics
# ----------------------------------------------------------------------
def compute_metrics(result: dict, risk_free_rate: float = 0.0) -> dict:
    """Combine all metric functions into one flat dictionary."""
    equity = result["equity_curve"]
    benchmark = result["buy_hold_curve"]
    initial = result["initial_capital"]
    final = result["final_equity"]

    metrics = {
        "initial_capital": initial,
        "final_equity": final,
        "net_profit": final - initial,
        "total_return_pct": compute_total_return_pct(initial, final),
        "buy_hold_return_pct": compute_total_return_pct(initial, benchmark[-1])
                               if benchmark else 0.0,
        "max_drawdown_pct": compute_max_drawdown_pct(equity),
        "sharpe_ratio": compute_sharpe_ratio(equity, risk_free_rate),
        "total_fees": result["total_fees"],
        "num_bars": result["num_bars"],
    }
    metrics.update(compute_trade_statistics(result["trades"]))
    return metrics


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def _fmt(value, pattern: str = "{:,.2f}", fallback: str = "N/A") -> str:
    """Format a number, or return `fallback` when it is None."""
    return fallback if value is None else pattern.format(value)


def format_report(metrics: dict, strategy_name: str,
                  strategy_params: dict, data_source: str = "N/A") -> str:
    """Build the human-readable performance report as a single string."""
    thick = "=" * 64
    thin = "-" * 64
    params_text = ", ".join(f"{k}={v}" for k, v in strategy_params.items()) or "default"

    lines = [
        thick,
        "        PERFORMANCE REPORT - RULE-BASED TRADING BACKTESTER".center(64),
        thick,
        f" Strategy          : {strategy_name}",
        f" Parameters        : {params_text}",
        f" Data source       : {data_source}",
        f" Bars simulated    : {metrics['num_bars']}",
        f" Generated at      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        thin,
        " CAPITAL & RETURNS",
        thin,
        f" Initial capital   : {_fmt(metrics['initial_capital']):>16}",
        f" Final equity      : {_fmt(metrics['final_equity']):>16}",
        f" Net profit        : {_fmt(metrics['net_profit']):>16}",
        f" Total return      : {_fmt(metrics['total_return_pct']):>15} %",
        f" Buy & Hold return : {_fmt(metrics['buy_hold_return_pct']):>15} %",
        f" Total fees paid   : {_fmt(metrics['total_fees']):>16}",
        thin,
        " RISK METRICS",
        thin,
        f" Maximum drawdown  : {_fmt(metrics['max_drawdown_pct']):>15} %",
        f" Sharpe ratio      : {_fmt(metrics['sharpe_ratio'], '{:,.4f}'):>16}",
        thin,
        " TRADE STATISTICS",
        thin,
        f" Closed trades     : {metrics['num_trades']:>16}",
        f" Winning trades    : {metrics['num_wins']:>16}",
        f" Losing trades     : {metrics['num_losses']:>16}",
        f" Break-even trades : {metrics['num_breakeven']:>16}",
        f" Win rate          : {_fmt(metrics['win_rate_pct']):>15} %",
        f" Win/Loss ratio    : {_fmt(metrics['win_loss_ratio'], '{:,.4f}'):>16}",
        f" Profit factor     : {_fmt(metrics['profit_factor'], '{:,.4f}'):>16}",
        f" Average win       : {_fmt(metrics['avg_win_pct']):>15} %",
        f" Average loss      : {_fmt(metrics['avg_loss_pct']):>15} %",
        f" Best trade        : {_fmt(metrics['best_trade_pct']):>15} %",
        f" Worst trade       : {_fmt(metrics['worst_trade_pct']):>15} %",
        f" Avg holding days  : {_fmt(metrics['avg_holding_days']):>16}",
        thick,
        " NOTE: Sharpe ratio assumes Rf = 0 and 252 trading days per year.",
        thick,
    ]
    return "\n".join(lines)


def export_report(report_text: str, filepath: str) -> str:
    """Write the performance report to a .txt file; returns the absolute path."""
    parent = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(parent, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as handle:
        handle.write(report_text + "\n")
    return os.path.abspath(filepath)