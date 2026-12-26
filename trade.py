from datetime import datetime, time as dtime
import csv
import os
import time
import numpy as np
import pandas as pd

# hdfc_exact_ohlcv_{datetime.now().strftime('%Y%m%d')}.csv

csv_filename = f"hdfc_exact_ohlcv_{datetime.now().strftime('%Y%m%d')}.csv"

# Trading Simulation Parameters (all values in INR ₹)
VIRTUAL_CAPITAL = 100000.0        # Total Capital: ₹1,00,000 (all used in one trade)
FAST_WINDOW = 5                   # Fast EMA (in 1-minute bars)
SLOW_WINDOW = 20                  # Slow EMA (in 1-minute bars)
TREND_WINDOW = 50                 # Only used for the warm-up row count in the loop below
THRESHOLD_GAP = 0.40              # After a crossover, enter once |Fast EMA - Slow EMA| >= this many ₹ (tune this)
BAR_FREQ = "1min"                 # Resampling interval for second-level data

# Kalman filter tuning (on ₹ price scale of 1-minute closes)
KF_PROCESS_VAR = 0.01
KF_MEASURE_VAR = 0.10

# Per-trade exit rules (open PnL in ₹, before charges)
TARGET_PNL = 500.0                # Exit when open PnL reaches +₹500
STOP_LOSS_PNL = 400.0            # Exit when open PnL reaches -₹1,000
# Trailing ladder: (peak open PnL reached, exit if open PnL falls back to this)
TRAIL_LEVELS = [(400.0, 300.0), (300.0, 200.0), (200.0, 100.0)]
COOLDOWN_SECONDS = 60             # Wait after any exit before taking a new trade

# Intraday time rules
NO_NEW_ENTRY_AFTER = dtime(15, 0)
SQUARE_OFF_TIME = dtime(15, 15)

MIN_BARS = SLOW_WINDOW + 2        # Completed bars needed before trading

# Logging: every printed line is also saved to logs/<date>.csv
LOG_DIR = "logs"
log_filename = os.path.join(LOG_DIR, f"{datetime.now().strftime('%Y%m%d')}.csv")
LOG_COLUMNS = [
    "LogTime", "DataTime", "Event", "Position", "LTP", "Qty",
    "EntryPrice", "OpenPnL_INR", "TotalPnL_INR", "Message",
]

position = None
entry_price = 0.0
stop_loss_price = 0.0
target_price = 0.0
traded_qty = 0
total_realized_pnl = 0.0
trade_history = []
last_processed_row = -1
last_exit_time = None             # Timestamp of last exit (for cooldown)
peak_open_pnl = 0.0               # Highest open PnL of the current trade (for trailing SL)
pending_signal = None             # "BUY"/"SELL" set by an MA crossover, waiting for gap >= THRESHOLD_GAP
last_cross_bar = None             # Bar in which the last crossover was registered (avoids re-registering)


def init_log():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(log_filename) or os.path.getsize(log_filename) == 0:
        with open(log_filename, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(LOG_COLUMNS)


def write_log(event, message, data_time="", pos="", ltp="", qty="", entry="", open_pnl="", total_pnl=""):
    with open(log_filename, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"), data_time, event, pos,
            ltp, qty, entry, open_pnl, total_pnl, message.strip(),
        ])


class KalmanFilter1D:
    def __init__(self, process_variance=KF_PROCESS_VAR, measurement_variance=KF_MEASURE_VAR):
        self.q = process_variance
        self.r = measurement_variance
        self.x = None
        self.p = 1.0

    def update(self, measurement):
        if self.x is None:
            self.x = measurement
            self.p = 1.0
        else:
            # Prediction step
            pred_x = self.x
            pred_p = self.p + self.q

            # Update step
            k = pred_p / (pred_p + self.r)
            self.x = pred_x + k * (measurement - pred_x)
            self.p = (1 - k) * pred_p
        return self.x


def calculate_charges(buy_value, sell_value):
    """AngelOne Intraday Equity charges for one round trip (all in ₹)."""
    def brokerage_per_order(value):
        # Lower of ₹20 or 0.1% per executed order, minimum ₹5 per order
        return max(5.0, min(20.0, value * 0.001))

    turnover = buy_value + sell_value
    brokerage = brokerage_per_order(buy_value) + brokerage_per_order(sell_value)
    stt = sell_value * 0.00025                    # 0.025% on sell side
    exchange_txn = turnover * 0.0000325           # 0.00325% (NSE) on both sides
    gst = (brokerage + exchange_txn) * 0.18       # 18% on brokerage + transaction charges
    sebi = turnover * 0.000001                    # ₹10 per crore
    stamp = buy_value * 0.00003                   # 0.003% on buy side
    return brokerage + stt + exchange_txn + gst + sebi + stamp


def to_bars(sub_df):
    """Normalise per-second OHLCV rows into 1-minute OHLCV bars (reduces noise)."""
    tmp = sub_df.copy()
    tmp["Timestamp"] = pd.to_datetime(tmp["Timestamp"])
    tmp = tmp.set_index("Timestamp")
    bars = tmp.resample(BAR_FREQ).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    )
    return bars.dropna(subset=["Close"])


def run_full_sequential_simulation():
    global position, entry_price, stop_loss_price, target_price, traded_qty, total_realized_pnl, trade_history, last_processed_row, last_exit_time, peak_open_pnl, pending_signal, last_cross_bar

    init_log()
    header_lines = [
        "=== HDFC BANK KALMAN + QUANT STRATEGY STARTED ===",
        f"Capital: ₹{VIRTUAL_CAPITAL} | Target: ₹{TARGET_PNL} | Stop-Loss: ₹{STOP_LOSS_PNL}",
        f"Reading from: {csv_filename} | Logging to: {log_filename}",
    ]
    for line in header_lines:
        print(line, flush=True)
        write_log("INFO", line)
    print("", flush=True)

    while True:
        if not os.path.exists(csv_filename):
            time.sleep(1)
            continue

        try:
            df = pd.read_csv(csv_filename)
            min_req = max(TREND_WINDOW, SLOW_WINDOW) + 2
            if len(df) <= last_processed_row + 1 or len(df) < min_req:
                time.sleep(0.5)
                continue

            start_idx = max(min_req, last_processed_row + 1)

            for idx in range(start_idx, len(df)):
                sub_df = df.iloc[: idx + 1].copy()

                latest_row = sub_df.iloc[-1]
                ts = pd.to_datetime(latest_row["Timestamp"])
                timestamp = latest_row["Timestamp"]
                ltp = latest_row["Close"]

                # Normalise seconds -> 1-minute bars; signals use only COMPLETED bars
                all_bars = to_bars(sub_df)
                current_bar_start = ts.floor(BAR_FREQ)
                bars = all_bars[all_bars.index < current_bar_start].copy()

                if len(bars) < MIN_BARS:
                    last_processed_row = idx
                    continue

                # Apply Kalman filter on 1-minute closes
                filtered_prices = []
                temp_kf = KalmanFilter1D(process_variance=KF_PROCESS_VAR, measurement_variance=KF_MEASURE_VAR)
                for p in bars["Close"]:
                    filtered_prices.append(temp_kf.update(p))

                bars["Kalman_Close"] = filtered_prices

                # Exponential Moving Averages on the Kalman-filtered series
                bars["Fast_EMA"] = bars["Kalman_Close"].ewm(span=FAST_WINDOW, adjust=False).mean()
                bars["Slow_EMA"] = bars["Kalman_Close"].ewm(span=SLOW_WINDOW, adjust=False).mean()

                last_bar = bars.iloc[-1]
                last_bar_time = bars.index[-1]
                prev_bar = bars.iloc[-2]
                fast_ema = last_bar["Fast_EMA"]
                slow_ema = last_bar["Slow_EMA"]
                ma_gap = abs(fast_ema - slow_ema)

                if pd.isna(fast_ema) or pd.isna(slow_ema):
                    last_processed_row = idx
                    continue

                square_off_now = ts.time() >= SQUARE_OFF_TIME

                # Register a moving-average crossover (once per completed bar)
                if last_bar_time != last_cross_bar:
                    if prev_bar["Fast_EMA"] <= prev_bar["Slow_EMA"] and fast_ema > slow_ema:
                        pending_signal = "BUY"
                        last_cross_bar = last_bar_time
                    elif prev_bar["Fast_EMA"] >= prev_bar["Slow_EMA"] and fast_ema < slow_ema:
                        pending_signal = "SELL"
                        last_cross_bar = last_bar_time

                # Check Exit Conditions
                if position is not None:
                    if position == "BUY":
                        live_pnl = (ltp - entry_price) * traded_qty
                        trend_reversed = fast_ema < slow_ema
                    else:
                        live_pnl = (entry_price - ltp) * traded_qty
                        trend_reversed = fast_ema > slow_ema

                    # Trailing stop: lock profit as the trade's peak open PnL climbs
                    peak_open_pnl = max(peak_open_pnl, live_pnl)
                    trail_floor = None
                    for peak_level, floor_level in TRAIL_LEVELS:
                        if peak_open_pnl >= peak_level:
                            trail_floor = floor_level
                            break

                    exit_reason = None
                    if live_pnl >= TARGET_PNL:
                        exit_reason = "TARGET"
                    elif live_pnl <= -STOP_LOSS_PNL:
                        exit_reason = "STOP-LOSS"
                    elif trail_floor is not None and live_pnl <= trail_floor:
                        exit_reason = f"TRAILING SL (₹{trail_floor:.0f})"
                    elif trend_reversed:
                        exit_reason = "TREND REVERSAL"
                    elif square_off_now:
                        exit_reason = "SQUARE-OFF"

                    if exit_reason:
                        exit_p = ltp
                        gross_pnl = live_pnl
                        if position == "BUY":
                            buy_value, sell_value = entry_price * traded_qty, exit_p * traded_qty
                        else:
                            sell_value, buy_value = entry_price * traded_qty, exit_p * traded_qty
                        charges = calculate_charges(buy_value, sell_value)
                        net_pnl = gross_pnl - charges
                        total_realized_pnl += net_pnl

                        trade_history.append({"Type": position, "Net PnL": net_pnl})
                        msg = (
                            f"[EXITED {position}] Reason: {exit_reason} | Time: {timestamp} | Price: ₹{exit_p:.2f}"
                            f" | Qty: {traded_qty} | Gross PnL: ₹{gross_pnl:.2f} | Charges: ₹{charges:.2f}"
                            f" | Net PnL: ₹{net_pnl:.2f} | Total PnL: ₹{total_realized_pnl:.2f}"
                        )
                        print(f"\n{msg}")
                        write_log("EXIT", msg, timestamp, position, exit_p, traded_qty, entry_price,
                                  round(net_pnl, 2), round(total_realized_pnl, 2))
                        position = None
                        last_exit_time = ts

                # Check Entry Conditions: after an MA crossover, enter once the gap is above threshold
                cooldown_over = last_exit_time is None or (ts - last_exit_time).total_seconds() >= COOLDOWN_SECONDS
                if (
                    position is None
                    and pending_signal is not None
                    and ma_gap >= THRESHOLD_GAP
                    and ts.time() < NO_NEW_ENTRY_AFTER
                    and cooldown_over
                ):
                    is_bullish = pending_signal == "BUY" and fast_ema > slow_ema
                    is_bearish = pending_signal == "SELL" and fast_ema < slow_ema

                    if is_bullish or is_bearish:
                        entry_price = ltp

                        # All-in: use full ₹1,00,000 capital in one trade
                        traded_qty = int(VIRTUAL_CAPITAL / entry_price)
                        if traded_qty < 1:
                            traded_qty = 1

                        peak_open_pnl = 0.0
                        pending_signal = None  # One trade per crossover; wait for the next cross
                        sl_points = STOP_LOSS_PNL / traded_qty
                        target_points = TARGET_PNL / traded_qty

                        if is_bullish:
                            stop_loss_price = round(entry_price - sl_points, 2)
                            target_price = round(entry_price + target_points, 2)
                            position = "BUY"
                        else:
                            stop_loss_price = round(entry_price + sl_points, 2)
                            target_price = round(entry_price - target_points, 2)
                            position = "SELL"

                        msg = (
                            f"[ENTERED {position}] Time: {timestamp} | LTP: ₹{ltp:.2f} | Qty: {traded_qty}"
                            f" | SL: ₹{stop_loss_price:.2f} | Target: ₹{target_price:.2f}"
                            f" | MA Gap: ₹{ma_gap:.2f}"
                        )
                        print(f"\n{msg}")
                        write_log("ENTRY", msg, timestamp, position, ltp, traded_qty, entry_price,
                                  0.0, round(total_realized_pnl, 2))

                # Open PnL Calculation
                current_pnl = 0.0
                if position == "BUY":
                    current_pnl = (ltp - entry_price) * traded_qty
                elif position == "SELL":
                    current_pnl = (entry_price - ltp) * traded_qty

                status_line = (
                    f"\n[QUANT SIM] Time: {timestamp} | LTP: ₹{ltp:.2f} | Pos:"
                    f" {position or 'NONE'} | Open PnL: ₹{current_pnl:.2f} | Total PnL:"
                    f" ₹{total_realized_pnl:.2f}"
                )
                print(f"\r{status_line:<135}", end="", flush=True)
                write_log("STATUS", status_line, timestamp, position or "NONE", ltp,
                          traded_qty if position else 0, entry_price if position else "",
                          round(current_pnl, 2), round(total_realized_pnl, 2))

                last_processed_row = idx

            time.sleep(0.1)

        except Exception as e:
            time.sleep(0.5)


if __name__ == "__main__":
    try:
        run_full_sequential_simulation()
    except KeyboardInterrupt:
        msg = f"Simulation stopped by user. Final Total Realized PnL: ₹{total_realized_pnl:.2f}"
        print(f"\n\n{msg}")
        write_log("INFO", msg, total_pnl=round(total_realized_pnl, 2))
