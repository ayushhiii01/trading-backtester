"""
main.py — Module 6: Interactive Command-Line Interface
======================================================
Menu-driven entry point. Now supports two data sources:

    (1) Yahoo Finance  — live download, optionally cached to data/<TICKER>.csv
    (2) Local CSV      — offline / reproducible / exam-safe path

Every numeric prompt is validated in a loop, so a mistyped value never
crashes the program.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta

import analytics
import backtester
import data_loader
import strategy as strat
import visualizer

DATA_DIR = "data"
OUTPUT_DIR = "output"
DEFAULT_CSV = os.path.join(DATA_DIR, "historical_prices.csv")
TRADES_CSV = os.path.join(OUTPUT_DIR, "trades.csv")
REPORT_TXT = os.path.join(OUTPUT_DIR, "performance_report.txt")
CHART_PNG = os.path.join(OUTPUT_DIR, "equity_curve.png")


# ======================================================================
# Input helpers (all loop until valid)
# ======================================================================
def safe_input(prompt: str) -> str:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print("\n[!] Input interrupted. Exiting.")
        raise SystemExit(0)


def prompt_str(prompt: str, default: str = "") -> str:
    raw = safe_input(prompt).strip()
    return raw if raw else default


def prompt_int(prompt: str, minimum: int | None = None,
               maximum: int | None = None, default: int | None = None) -> int:
    while True:
        raw = safe_input(prompt).strip()
        if raw == "" and default is not None:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("  [!] Please enter a whole number.")
            continue
        if minimum is not None and value < minimum:
            print(f"  [!] Value must be >= {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"  [!] Value must be <= {maximum}.")
            continue
        return value


def prompt_float(prompt: str, minimum: float | None = None,
                 maximum: float | None = None, default: float | None = None) -> float:
    while True:
        raw = safe_input(prompt).strip()
        if raw == "" and default is not None:
            return default
        try:
            value = float(raw)
        except ValueError:
            print("  [!] Please enter a number (e.g. 10000 or 0.1).")
            continue
        if minimum is not None and value < minimum:
            print(f"  [!] Value must be >= {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"  [!] Value must be <= {maximum}.")
            continue
        return value


def prompt_yes_no(prompt: str, default: bool = False) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    while True:
        raw = safe_input(prompt + suffix).strip().lower()
        if raw == "":
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("  [!] Please answer 'y' or 'n'.")


def prompt_date(prompt: str, default: date) -> date:
    default_str = default.strftime("%Y-%m-%d")
    while True:
        raw = safe_input(f"{prompt}[{default_str}]: ").strip()
        if raw == "":
            return default
        try:
            return datetime.strptime(raw, "%Y-%m-%d").date()
        except ValueError:
            print("  [!] Invalid date. Use YYYY-MM-DD (e.g. 2023-01-15).")


def pause() -> None:
    safe_input("\nPress ENTER to return to the main menu...")


def print_header(title: str) -> None:
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)


# ======================================================================
# Menu actions
# ======================================================================
def action_fetch_yahoo(state: dict) -> None:
    print_header("1. FETCH MARKET DATA FROM YAHOO FINANCE")
    print("  Examples:  AAPL   MSFT   GOOGL   TSLA   NVDA")
    print("             RELIANCE.NS   TCS.NS   ^GSPC   BTC-USD")

    ticker = prompt_str("  Ticker symbol: ").upper()
    if not ticker:
        print("  [!] Ticker cannot be empty.")
        return

    today = date.today()
    default_start = today - timedelta(days=730)     # ~2 years
    start = prompt_date("  Start date (YYYY-MM-DD) ", default_start)
    end = prompt_date("  End date   (YYYY-MM-DD) ", today)
    if start >= end:
        print("  [!] Start date must be before end date.")
        return

    print("  Interval options: 1d = daily (default), 1wk = weekly, 1mo = monthly")
    interval = prompt_str("  Interval [1d]: ", "1d").lower()
    if interval not in data_loader.YAHOO_INTERVALS:
        print("  [!] Unsupported interval. Using '1d'.")
        interval = "1d"

    cache_path = None
    if prompt_yes_no(f"  Cache raw download to 'data/{ticker}.csv'?", default=True):
        safe_ticker = ticker.replace(".", "_").replace("^", "_").replace("-", "_")
        cache_path = os.path.join(DATA_DIR, f"{safe_ticker}.csv")

    try:
        df = data_loader.fetch_from_yahoo(
            ticker=ticker, start_date=start, end_date=end,
            interval=interval, cache_path=cache_path,
        )
    except data_loader.DataValidationError as exc:
        print(f"  [X] Fetch failed: {exc}")
        return

    state.update({
        "df": df,
        "data_path": f"Yahoo Finance: {ticker} ({interval})",
        "signals": None, "indicators": {},
        "strategy_name": None, "strategy_params": {},
        "result": None, "metrics": None, "report_text": None,
    })

    print(f"  [OK] Dataset ready: {len(df)} bars.")
    print(f"       Close range: {df['Close'].min():.2f} - {df['Close'].max():.2f}")


def action_load_csv(state: dict) -> None:
    print_header("2. LOAD MARKET DATASET FROM LOCAL CSV")
    print(f"  Expected columns: {', '.join(data_loader.REQUIRED_COLUMNS)}")
    print("  Tip: run 'python generate_sample_data.py' to build a sample file.")

    filepath = prompt_str(f"  CSV path [{DEFAULT_CSV}]: ", DEFAULT_CSV)

    try:
        df = data_loader.load_market_data(filepath)
    except data_loader.DataValidationError as exc:
        print(f"  [X] Validation failed: {exc}")
        return

    state.update({
        "df": df, "data_path": filepath, "signals": None, "indicators": {},
        "strategy_name": None, "strategy_params": {}, "result": None,
        "metrics": None, "report_text": None,
    })
    print(f"  [OK] Dataset ready: {len(df)} bars from "
          f"{df['Date'].iloc[0].date()} to {df['Date'].iloc[-1].date()}.")


def action_configure_strategy(state: dict) -> None:
    print_header("3. SELECT TRADING STRATEGY & PARAMETERS")

    if state["df"] is None:
        print("  [!] Please load a dataset first (option 1 or 2).")
        return

    df = state["df"]
    print("  [1] SMA Crossover — fast SMA crossing a slow SMA")
    print("  [2] VWAP Reclaim  — close crossing rolling VWAP with volume filter")
    choice = prompt_int("  Choose strategy [1-2]: ", 1, 2)

    try:
        if choice == 1:
            fast = prompt_int("  Fast SMA period [10]: ", 2, 200, 10)
            slow_default = max(30, fast + 1)
            slow = prompt_int(f"  Slow SMA period [{slow_default}]: ",
                              fast + 1, 400, slow_default)
            signals, indicators = strat.sma_crossover_signals(df, fast, slow)
            name = "SMA Crossover"
            params = {"fast_period": fast, "slow_period": slow}
        else:
            window = prompt_int("  VWAP window (bars) [20]: ", 2, 200, 20)
            factor = prompt_float("  Volume confirmation multiplier [1.0]: ",
                                  0.1, 10.0, 1.0)
            signals, indicators = strat.vwap_reclaim_signals(df, window, factor)
            name = "VWAP Reclaim"
            params = {"vwap_window": window, "volume_factor": factor}
    except ValueError as exc:
        print(f"  [X] Strategy error: {exc}")
        return

    state.update({
        "signals": signals, "indicators": indicators, "strategy_name": name,
        "strategy_params": params, "result": None, "metrics": None,
        "report_text": None,
    })
    print(f"  [OK] {name} configured — {strat.describe_strategy(signals)}")
    if signals.count(1) == 0:
        print("  [!] Warning: no buy signals were generated. "
              "Try shorter periods or a smaller volume multiplier.")


def action_run_backtest(state: dict) -> None:
    print_header("4. RUN BACKTEST SIMULATION")
    if state["signals"] is None:
        print("  [!] Please configure a strategy first (option 3).")
        return

    capital = prompt_float("  Initial capital [100000]: ", 100.0, None, 100_000.0)
    size_pct = prompt_float("  Position size as % of cash (1-100) [100]: ",
                            1.0, 100.0, 100.0)
    fee_pct = prompt_float("  Transaction fee % per fill [0.10]: ",
                           0.0, 10.0, 0.10)

    try:
        result = backtester.run_backtest(
            df=state["df"], signals=state["signals"],
            initial_capital=capital,
            position_size_pct=size_pct / 100.0,
            fee_pct=fee_pct / 100.0,
        )
    except ValueError as exc:
        print(f"  [X] Backtest error: {exc}")
        return

    metrics = analytics.compute_metrics(result)
    report = analytics.format_report(
        metrics, state["strategy_name"], state["strategy_params"],
        state["data_path"] or "N/A",
    )
    state.update({"result": result, "metrics": metrics, "report_text": report})

    print(f"  [OK] Backtest complete over {result['num_bars']} bars.")
    print(f"       Final equity : {result['final_equity']:,.2f}")
    print(f"       Total return : {metrics['total_return_pct']:,.2f} %")
    print(f"       Trades closed: {metrics['num_trades']}")


def action_show_report(state: dict) -> None:
    print_header("5. PERFORMANCE SUMMARY REPORT")
    if state["report_text"] is None:
        print("  [!] Please run a backtest first (option 4).")
        return
    print(state["report_text"])


def action_plot(state: dict) -> None:
    print_header("6. PLOT CHART VISUALIZATIONS")
    if state["result"] is None:
        print("  [!] Please run a backtest first (option 4).")
        return

    save = prompt_yes_no(f"  Save chart to '{CHART_PNG}'?", default=True)
    save_path = CHART_PNG if save else None
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    try:
        visualizer.plot_results(
            df=state["df"], signals=state["signals"],
            indicators=state["indicators"], result=state["result"],
            strategy_name=state["strategy_name"],
            save_path=save_path,
            show=prompt_yes_no("  Display the chart window now?", default=False),
        )
    except Exception as exc:                      # noqa: BLE001
        print(f"  [X] Plotting failed: {exc}")


def action_export(state: dict) -> None:
    print_header("7. EXPORT BACKTEST LOG & REPORT")
    if state["result"] is None:
        print("  [!] Please run a backtest first (option 4).")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    trades_path = data_loader.save_trades_to_csv(state["result"]["trades"],
                                                 TRADES_CSV)
    print(f"  [OK] Transaction log  -> {trades_path} "
          f"({len(state['result']['trades'])} trade(s))")

    report_path = analytics.export_report(state["report_text"], REPORT_TXT)
    print(f"  [OK] Performance report -> {report_path}")

    if prompt_yes_no("  Also export the chart as PNG?", default=True):
        try:
            visualizer.plot_results(
                state["df"], state["signals"], state["indicators"],
                state["result"], state["strategy_name"],
                save_path=CHART_PNG, show=False,
            )
            print(f"  [OK] Chart            -> {os.path.abspath(CHART_PNG)}")
        except Exception as exc:                  # noqa: BLE001
            print(f"  [X] Chart export failed: {exc}")


# ======================================================================
# Menu loop
# ======================================================================
def print_menu(state: dict) -> None:
    data_status = (f"{len(state['df'])} bars" if state["df"] is not None
                   else "not loaded")
    strat_status = state["strategy_name"] or "not configured"
    bt_status = "complete" if state["result"] is not None else "not run"

    print("\n" + "-" * 64)
    print("  RULE-BASED ALGORITHMIC TRADING & STRATEGY BACKTESTER")
    print("  Course 2026CSAE100 — Computational Thinking and Programming")
    print("-" * 64)
    print(f"  Data: {data_status} | Strategy: {strat_status} | Backtest: {bt_status}")
    print(f"  Source: {state['data_path'] or '-'}")
    print("-" * 64)
    print("  1. Fetch market data from Yahoo Finance")
    print("  2. Load market dataset from local CSV")
    print("  3. Select trading strategy & configure parameters")
    print("  4. Run backtest simulation")
    print("  5. View performance summary report")
    print("  6. Plot chart visualizations")
    print("  7. Export backtest log & report")
    print("  8. Exit")
    print("-" * 64)


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    state = {
        "df": None, "data_path": None, "signals": None, "indicators": {},
        "strategy_name": None, "strategy_params": {}, "result": None,
        "metrics": None, "report_text": None,
    }

    print("\n" + "=" * 64)
    print("  Welcome to the Rule-Based Algorithmic Trading Backtester")
    print("=" * 64)

    while True:
        print_menu(state)
        choice = prompt_int("  Select an option [1-8]: ", 1, 8)

        if choice == 1:
            action_fetch_yahoo(state)
        elif choice == 2:
            action_load_csv(state)
        elif choice == 3:
            action_configure_strategy(state)
        elif choice == 4:
            action_run_backtest(state)
        elif choice == 5:
            action_show_report(state)
        elif choice == 6:
            action_plot(state)
        elif choice == 7:
            action_export(state)
        else:
            print("\n  Goodbye — happy backtesting!\n")
            break

        if choice != 5:
            pause()


if __name__ == "__main__":
    main()