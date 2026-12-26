from datetime import datetime, time as dtime
import csv
import os
import time
import numpy as np
import pandas as pd

csv_filename = f"hdfc_exact_ohlcv_{datetime.now().strftime('%Y%m%d')}.csv"

# --- Quant Simulation & Risk Parameters ---
VIRTUAL_CAPITAL = 100000.0        # Allocation per trade: ₹1,00,000
BAR_FREQ = "3min"                 # 3-minute bars filter micro-noise

# Bollinger Bands & Mean Reversion Parameters
BB_WINDOW = 20                    # 20-period Bollinger Bands
BB_STD = 2.0                      # 2 Standard Deviations
RSI_WINDOW = 14                   # RSI period
RSI_OVERSOLD = 40.0               # Oversold threshold for BUY
RSI_OVERBOUGHT = 60.0             # Overbought threshold for SELL

# Target / Risk Management & Profit Ladder
TARGET_PNL = 400.0                # Take profit target: +₹400
STOP_LOSS_PNL = 250.0             # Hard Stop Loss: -₹250
STAGE1_TRIGGER = 200.0            # When Peak Open PnL >= +₹200
STAGE1_FLOOR = 100.0              # Lock Floor at +₹100 (Covers charges + profit)
STAGE2_TRIGGER = 300.0            # When Peak Open PnL >= +₹300
STAGE2_FLOOR = 200.0              # Lock Floor at +₹200

# Circuit Breakers & Cooldown
MAX_TRADES_PER_DAY = 4            # Max trades to prevent fee bleed
MAX_DAILY_LOSS = -500.0           # Circuit breaker on daily drawdown
COOLDOWN_SECONDS = 90             # Cooldown after exit

# Intraday Execution Window
NO_NEW_ENTRY_AFTER = dtime(14, 45)
SQUARE_OFF_TIME = dtime(15, 15)

MIN_BARS = max(BB_WINDOW, RSI_WINDOW) + 2

LOG_DIR = "logs"
log_filename = os.path.join(LOG_DIR, f"{datetime.now().strftime('%Y%m%d')}.csv")
LOG_COLUMNS = [
    "LogTime", "DataTime", "Event", "Position", "LTP", "Qty",
    "EntryPrice", "OpenPnL_INR", "TotalPnL_INR", "Message",
]

position = None
entry_price = 0.0
traded_qty = 0
total_realized_pnl = 0.0
trade_history = []
last_processed_row = -1
last_exit_time = None
peak_open_pnl = 0.0
daily_trade_count = 0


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


def calculate_charges(buy_value, sell_value):
    """Exact AngelOne Intraday Equity charges in ₹."""
    def brokerage_per_order(value):
        return max(5.0, min(20.0, value * 0.001))

    turnover = buy_value + sell_value
    brokerage = brokerage_per_order(buy_value) + brokerage_per_order(sell_value)
    stt = sell_value * 0.00025
    exchange_txn = turnover * 0.0000325
    gst = (brokerage + exchange_txn) * 0.18
    sebi = turnover * 0.000001
    stamp = buy_value * 0.00003
    return brokerage + stt + exchange_txn + gst + sebi + stamp


def to_bars(sub_df):
    tmp = sub_df.copy()
    tmp["Timestamp"] = pd.to_datetime(tmp["Timestamp"])
    tmp = tmp.set_index("Timestamp")
    bars = tmp.resample(BAR_FREQ).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    )
    return bars.dropna(subset=["Close"])


def run_full_sequential_simulation():
    global position, entry_price, traded_qty, total_realized_pnl, trade_history
    global last_processed_row, last_exit_time, peak_open_pnl, daily_trade_count

    init_log()
    header_lines = [
        "=== QUANT MEAN-REVERSION STRATEGY (BB + VWAP + PROFIT LADDER) STARTED ===",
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
            if len(df) <= last_processed_row + 1 or len(df) < MIN_BARS:
                time.sleep(0.5)
                continue

            start_idx = max(MIN_BARS, last_processed_row + 1)

            for idx in range(start_idx, len(df)):
                sub_df = df.iloc[: idx + 1].copy()

                latest_row = sub_df.iloc[-1]
                ts = pd.to_datetime(latest_row["Timestamp"])
                timestamp = latest_row["Timestamp"]
                ltp = latest_row["Close"]

                all_bars = to_bars(sub_df)
                current_bar_start = ts.floor(BAR_FREQ)
                bars = all_bars[all_bars.index < current_bar_start].copy()

                if len(bars) < MIN_BARS:
                    last_processed_row = idx
                    continue

                # Bollinger Bands Calculation
                bars["BB_Mid"] = bars["Close"].rolling(BB_WINDOW).mean()
                bars["BB_Std"] = bars["Close"].rolling(BB_WINDOW).std()
                bars["BB_Upper"] = bars["BB_Mid"] + BB_STD * bars["BB_Std"]
                bars["BB_Lower"] = bars["BB_Mid"] - BB_STD * bars["BB_Std"]

                # VWAP Calculation
                cum_vol = bars["Volume"].cumsum()
                cum_vol_price = (bars["Close"] * bars["Volume"]).cumsum()
                bars["VWAP"] = np.where(cum_vol > 0, cum_vol_price / cum_vol, bars["Close"])

                # RSI (14) Calculation
                delta = bars["Close"].diff()
                gain = delta.clip(lower=0).ewm(alpha=1/RSI_WINDOW, adjust=False).mean()
                loss = (-delta.clip(upper=0)).ewm(alpha=1/RSI_WINDOW, adjust=False).mean()
                rs = gain / (loss + 1e-9)
                bars["RSI"] = 100 - (100 / (1 + rs))

                last_bar = bars.iloc[-1]
                bb_lower = last_bar["BB_Lower"]
                bb_upper = last_bar["BB_Upper"]
                vwap_val = last_bar["VWAP"]
                rsi_val = last_bar["RSI"]

                if pd.isna(bb_lower) or pd.isna(bb_upper) or pd.isna(rsi_val):
                    last_processed_row = idx
                    continue

                square_off_now = ts.time() >= SQUARE_OFF_TIME

                # Position Exit & Profit Ladder Logic
                if position is not None:
                    if position == "BUY":
                        live_pnl = (ltp - entry_price) * traded_qty
                        mean_reverted = ltp >= vwap_val
                    else:
                        live_pnl = (entry_price - ltp) * traded_qty
                        mean_reverted = ltp <= vwap_val

                    peak_open_pnl = max(peak_open_pnl, live_pnl)

                    # Profit Ladder Floor
                    trail_floor = None
                    if peak_open_pnl >= STAGE2_TRIGGER:
                        trail_floor = STAGE2_FLOOR
                    elif peak_open_pnl >= STAGE1_TRIGGER:
                        trail_floor = STAGE1_FLOOR

                    exit_reason = None
                    if live_pnl >= TARGET_PNL:
                        exit_reason = "TARGET"
                    elif live_pnl <= -STOP_LOSS_PNL:
                        exit_reason = "STOP-LOSS"
                    elif trail_floor is not None and live_pnl <= trail_floor:
                        exit_reason = f"PROFIT LOCK (₹{trail_floor:.0f})"
                    elif mean_reverted:
                        exit_reason = "VWAP MEAN REVERSION"
                    elif square_off_now:
                        exit_reason = "SQUARE-OFF"

                    if exit_reason:
                        exit_p = ltp
                        gross_pnl = live_pnl
                        if position == "BUY":
                            buy_val, sell_val = entry_price * traded_qty, exit_p * traded_qty
                        else:
                            sell_val, buy_val = entry_price * traded_qty, exit_p * traded_qty
                        charges = calculate_charges(buy_val, sell_val)
                        net_pnl = gross_pnl - charges
                        total_realized_pnl += net_pnl

                        msg = (
                            f"[EXITED {position}] Reason: {exit_reason} | Time: {timestamp} | Price: ₹{exit_p:.2f}"
                            f" | Qty: {traded_qty} | Gross PnL: ₹{gross_pnl:.2f} | Charges: ₹{charges:.2f}"
                            f" | Net PnL: ₹{net_pnl:.2f} | Total PnL: ₹{total_realized_pnl:.2f}"
                        )
                        print("\n" + msg)
                        write_log("EXIT", msg, timestamp, position, exit_p, traded_qty, entry_price,
                                  round(net_pnl, 2), round(total_realized_pnl, 2))
                        position = None
                        last_exit_time = ts

                # Position Entry Filters (Mean Reversion setup)
                cooldown_over = last_exit_time is None or (ts - last_exit_time).total_seconds() >= COOLDOWN_SECONDS
                within_trade_limit = daily_trade_count < MAX_TRADES_PER_DAY
                within_loss_limit = total_realized_pnl > MAX_DAILY_LOSS

                if (
                    position is None
                    and ts.time() < NO_NEW_ENTRY_AFTER
                    and cooldown_over
                    and within_trade_limit
                    and within_loss_limit
                ):
                    # BUY: Price stretched below lower Bollinger Band and RSI is oversold
                    is_bullish = (ltp <= bb_lower) and (rsi_val <= RSI_OVERSOLD)
                    # SELL: Price stretched above upper Bollinger Band and RSI is overbought
                    is_bearish = (ltp >= bb_upper) and (rsi_val >= RSI_OVERBOUGHT)

                    if is_bullish or is_bearish:
                        entry_price = ltp
                        traded_qty = int(VIRTUAL_CAPITAL / entry_price)
                        if traded_qty < 1:
                            traded_qty = 1

                        peak_open_pnl = 0.0
                        position = "BUY" if is_bullish else "SELL"
                        daily_trade_count += 1

                        msg = (
                            f"[ENTERED {position}] Time: {timestamp} | LTP: ₹{ltp:.2f} | Qty: {traded_qty}"
                            f" | BB Lower: ₹{bb_lower:.2f} | BB Upper: ₹{bb_upper:.2f} | RSI: {rsi_val:.1f}"
                        )
                        print("\n" + msg)
                        write_log("ENTRY", msg, timestamp, position, ltp, traded_qty, entry_price,
                                  0.0, round(total_realized_pnl, 2))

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
        print("\n\n" + msg)
        write_log("INFO", msg, total_pnl=round(total_realized_pnl, 2))
