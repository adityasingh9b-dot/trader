"""
Backtest harness + diagnostic + 3 strategies.
Run:  python backtest.py --data "hdfc_exact_ohlcv_*.csv" --bar 1min --strategy all
"""
from __future__ import annotations
import argparse, glob
from dataclasses import dataclass, field
from datetime import time as dtime
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================
#  CONFIG — thresholds loosened so trades actually fire
# ============================================================
@dataclass
class Config:
    capital: float = 100_000.0

    # time rules — chop window narrowed
    market_open: dtime = dtime(9, 30)
    market_close: dtime = dtime(15, 15)
    no_new_entry_after: dtime = dtime(15, 0)
    chop_start: dtime = dtime(12, 0)   # was 11:30
    chop_end:   dtime = dtime(13, 0)   # was 13:30

    # Kalman
    kf_q: float = 0.01
    kf_r: float = 0.10

    # ATR-based SL/TP — floors lowered
    atr_window: int = 14
    sl_atr_mult: float = 1.5           # was 2.0
    tp_atr_mult: float = 3.0           # was 4.0
    min_sl_points: float = 1.0         # was 2.0
    max_sl_points: float = 8.0         # was 15.0

    # trailing ladder
    trail_levels: List[Tuple[float, float]] = field(default_factory=lambda: [
        (50, 35), (100, 75), (200, 160),
        (400, 340), (700, 600), (1000, 880),
    ])

    cooldown_bars: int = 2

    # EMA crossover — gap drastically loosened
    ema_fast: int = 5
    ema_slow: int = 20
    ema_gap: float = 0.10              # was 0.50

    # VWAP mean reversion — z loosened
    vwap_lookback: int = 20            # was 30
    vwap_entry_z: float = 1.2          # was 2.0
    vwap_exit_z: float = 0.2           # was 0.3

    # ORB
    orb_minutes: int = 15
    orb_target_mult: float = 2.0


# ============================================================
#  CHARGES (AngelOne intraday equity, ₹)
# ============================================================
def charges(buy_value: float, sell_value: float) -> float:
    def brok(v):
        return max(5.0, min(20.0, v * 0.001))
    turnover = buy_value + sell_value
    brokerage = brok(buy_value) + brok(sell_value)
    stt = sell_value * 0.00025
    exch = turnover * 0.0000325
    gst = (brokerage + exch) * 0.18
    sebi = turnover * 0.000001
    stamp = buy_value * 0.00003
    return brokerage + stt + exch + gst + sebi + stamp


# ============================================================
#  TRADE RECORD
# ============================================================
@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    side: str
    entry: float
    exit: float
    qty: int
    gross: float
    charges: float
    net: float
    reason: str


# ============================================================
#  KALMAN 1-D
# ============================================================
class Kalman1D:
    def __init__(self, q, r):
        self.q, self.r = q, r
        self.x = None
        self.p = 1.0

    def update(self, m):
        if self.x is None:
            self.x, self.p = m, 1.0
        else:
            pp = self.p + self.q
            k = pp / (pp + self.r)
            self.x = self.x + k * (m - self.x)
            self.p = (1 - k) * pp
        return self.x


# ============================================================
#  DATA LOADING
# ============================================================
def load_bars(pattern: str, bar_freq: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files match: {pattern}")
    frames = []
    for fp in files:
        df = pd.read_csv(fp)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        frames.append(df)
    raw = (pd.concat(frames, ignore_index=True)
             .sort_values("Timestamp")
             .drop_duplicates("Timestamp")
             .set_index("Timestamp"))
    return raw.resample(bar_freq).agg(
        {"Open": "first", "High": "max", "Low": "min",
         "Close": "last", "Volume": "sum"}
    ).dropna(subset=["Close"])


# ============================================================
#  FEATURES
# ============================================================
def add_features(bars: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    b = bars.copy()

    kf = Kalman1D(cfg.kf_q, cfg.kf_r)
    b["KC"] = [kf.update(p) for p in b["Close"].values]

    b["EMA_F"] = b["KC"].ewm(span=cfg.ema_fast, adjust=False).mean()
    b["EMA_S"] = b["KC"].ewm(span=cfg.ema_slow, adjust=False).mean()

    h, l, pc = b["High"], b["Low"], b["Close"].shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    b["ATR"] = tr.ewm(alpha=1.0 / cfg.atr_window, adjust=False).mean()

    day = b.index.date
    tp = (b["High"] + b["Low"] + b["Close"]) / 3
    pv = (tp * b["Volume"]).groupby(day).cumsum()
    vv = b["Volume"].groupby(day).cumsum().replace(0, np.nan)
    b["VWAP"] = pv / vv
    b["VWAP_DEV"] = b["Close"] - b["VWAP"]
    b["VWAP_STD"] = (b.groupby(day)["VWAP_DEV"]
                       .transform(lambda s: s.rolling(cfg.vwap_lookback, min_periods=5).std()))

    b["ORB_H"] = np.nan
    b["ORB_L"] = np.nan
    b["ORB_DONE"] = False
    for d, grp in b.groupby(day):
        if len(grp) == 0:
            continue
        end = grp.index[0] + pd.Timedelta(minutes=cfg.orb_minutes)
        window = grp[grp.index < end]
        if len(window):
            b.loc[grp.index, "ORB_H"] = window["High"].max()
            b.loc[grp.index, "ORB_L"] = window["Low"].min()
            b.loc[grp.index, "ORB_DONE"] = grp.index >= end
    return b


# ============================================================
#  DIAGNOSTIC — prints why trades may or may not fire
# ============================================================
def diagnostic(bars: pd.DataFrame, feats: pd.DataFrame, cfg: Config) -> None:
    print("\n" + "=" * 72)
    print("  DIAGNOSTIC")
    print("=" * 72)
    days = sorted(set(bars.index.date))
    bpday = bars.groupby(bars.index.date).size()
    print(f"  Bars total         : {len(bars)}")
    print(f"  Days               : {len(days)}  ({days[0]} → {days[-1]})")
    print(f"  Bars/day (med/min) : {int(bpday.median())} / {bpday.min()}")

    warmup = max(cfg.ema_slow, cfg.vwap_lookback) + 2
    usable = max(0, int(bpday.median()) - warmup)
    print(f"  Warm-up required   : {warmup} bars  →  usable/median-day: {usable}")

    gap = (feats["EMA_F"] - feats["EMA_S"]).abs().dropna()
    print(f"\n  |EMA gap| p50/p90/p99/max : "
          f"{gap.quantile(.5):.2f} / {gap.quantile(.9):.2f} / "
          f"{gap.quantile(.99):.2f} / {gap.max():.2f}")
    print(f"  Bars with gap ≥ {cfg.ema_gap}      : "
          f"{(gap >= cfg.ema_gap).sum()} / {len(gap)}")

    z = (feats["VWAP_DEV"] / feats["VWAP_STD"]).replace([np.inf, -np.inf], np.nan).dropna()
    print(f"\n  |VWAP z| p50/p90/p99/max   : "
          f"{z.abs().quantile(.5):.2f} / {z.abs().quantile(.9):.2f} / "
          f"{z.abs().quantile(.99):.2f} / {z.abs().max():.2f}")
    print(f"  Bars with |z| ≥ {cfg.vwap_entry_z}     : "
          f"{(z.abs() >= cfg.vwap_entry_z).sum()} / {len(z)}")

    orw = (feats["ORB_H"] - feats["ORB_L"]).dropna()
    orw = orw[orw > 0]
    print(f"\n  ORB width p50/p90/max      : "
          f"{orw.quantile(.5):.2f} / {orw.quantile(.9):.2f} / {orw.max():.2f}")
    print(f"  Bars after ORB window      : "
          f"{int(feats['ORB_DONE'].sum())} / {len(feats)}")


# ============================================================
#  HELPERS
# ============================================================
def _size(price, cfg):
    return max(1, int(cfg.capital / price))


def _sl_tp(atr, cfg):
    atr = atr if np.isfinite(atr) and atr > 0 else cfg.min_sl_points / cfg.sl_atr_mult
    sl = max(cfg.min_sl_points, min(cfg.max_sl_points, cfg.sl_atr_mult * atr))
    tp = max(cfg.tp_atr_mult * atr, 2.0 * sl)
    return sl, tp


def _trail(peak, cfg):
    floor = None
    for pl, fl in cfg.trail_levels:
        if peak >= pl:
            floor = fl
    return floor


def _close(pos, entry, qty, exit_p, reason, t_in, t_out) -> Trade:
    if pos == "BUY":
        bv, sv = entry * qty, exit_p * qty
        gross = (exit_p - entry) * qty
    else:
        sv, bv = entry * qty, exit_p * qty
        gross = (entry - exit_p) * qty
    ch = charges(bv, sv)
    return Trade(t_in, t_out, pos, entry, exit_p, qty, gross, ch, gross - ch, reason)


# ============================================================
#  STRATEGY 1 — EMA CROSS
# ============================================================
def simulate_ema_cross(bars, cfg):
    trades = []
    pos = None; entry = qty = sl = tp = 0.0; peak = 0.0; t_in = None
    last_exit_i = -10**9; pending = None

    for i in range(1, len(bars)):
        row = bars.iloc[i]; prev = bars.iloc[i - 1]
        t = row.name; tm = t.time(); price = row["Close"]

        if prev["EMA_F"] <= prev["EMA_S"] and row["EMA_F"] > row["EMA_S"]:
            pending = "BUY"
        elif prev["EMA_F"] >= prev["EMA_S"] and row["EMA_F"] < row["EMA_S"]:
            pending = "SELL"

        if pos is not None:
            live = (price - entry) * qty if pos == "BUY" else (entry - price) * qty
            peak = max(peak, live); tf = _trail(peak, cfg)
            reason = None; exit_p = price
            if pos == "BUY" and price <= sl:   reason, exit_p = "SL", sl
            elif pos == "SELL" and price >= sl: reason, exit_p = "SL", sl
            elif pos == "BUY" and price >= tp:  reason, exit_p = "TP", tp
            elif pos == "SELL" and price <= tp: reason, exit_p = "TP", tp
            elif tf is not None and live <= tf: reason = f"TRAIL({tf})"
            elif pos == "BUY"  and row["EMA_F"] < row["EMA_S"]: reason = "TREND_REV"
            elif pos == "SELL" and row["EMA_F"] > row["EMA_S"]: reason = "TREND_REV"
            elif tm >= cfg.market_close: reason = "EOD"
            if reason:
                trades.append(_close(pos, entry, qty, exit_p, reason, t_in, t))
                pos = None; last_exit_i = i
                continue

        if pos is None and pending is not None:
            if i - last_exit_i < cfg.cooldown_bars: continue
            if tm < cfg.market_open or tm >= cfg.no_new_entry_after: continue
            if cfg.chop_start <= tm < cfg.chop_end: continue
            if abs(row["EMA_F"] - row["EMA_S"]) < cfg.ema_gap: continue
            if pending == "BUY"  and row["EMA_F"] > row["EMA_S"]: side = "BUY"
            elif pending == "SELL" and row["EMA_F"] < row["EMA_S"]: side = "SELL"
            else: continue
            qty = _size(price, cfg)
            slp, tpp = _sl_tp(row["ATR"], cfg)
            sl, tp = (price - slp, price + tpp) if side == "BUY" else (price + slp, price - tpp)
            entry, pos, peak, t_in = price, side, 0.0, t
            pending = None
    return trades


# ============================================================
#  STRATEGY 2 — VWAP MEAN REVERSION
# ============================================================
def simulate_vwap_mr(bars, cfg):
    trades = []
    pos = None; entry = qty = sl = tp = 0.0; peak = 0.0; t_in = None
    last_exit_i = -10**9

    for i in range(1, len(bars)):
        row = bars.iloc[i]; t = row.name; tm = t.time(); price = row["Close"]
        sd = row["VWAP_STD"]

        if pos is not None:
            live = (price - entry) * qty if pos == "BUY" else (entry - price) * qty
            peak = max(peak, live); tf = _trail(peak, cfg)
            z = row["VWAP_DEV"] / sd if sd and sd > 0 else 0.0
            reason = None; exit_p = price
            if pos == "BUY" and price <= sl:   reason, exit_p = "SL", sl
            elif pos == "SELL" and price >= sl: reason, exit_p = "SL", sl
            elif pos == "BUY" and price >= tp:  reason, exit_p = "TP", tp
            elif pos == "SELL" and price <= tp: reason, exit_p = "TP", tp
            elif tf is not None and live <= tf: reason = f"TRAIL({tf})"
            elif pos == "BUY"  and z >= -cfg.vwap_exit_z: reason = "VWAP_CONV"
            elif pos == "SELL" and z <=  cfg.vwap_exit_z: reason = "VWAP_CONV"
            elif tm >= cfg.market_close: reason = "EOD"
            if reason:
                trades.append(_close(pos, entry, qty, exit_p, reason, t_in, t))
                pos = None; last_exit_i = i
                continue

        if pos is None and sd and sd > 0 and np.isfinite(sd):
            if i - last_exit_i < cfg.cooldown_bars: continue
            if tm < cfg.market_open or tm >= cfg.no_new_entry_after: continue
            if cfg.chop_start <= tm < cfg.chop_end: continue
            z = row["VWAP_DEV"] / sd
            side = None
            if z <= -cfg.vwap_entry_z: side = "BUY"
            elif z >= cfg.vwap_entry_z: side = "SELL"
            if side:
                qty = _size(price, cfg)
                slp, tpp = _sl_tp(row["ATR"], cfg)
                sl, tp = (price - slp, price + tpp) if side == "BUY" else (price + slp, price - tpp)
                entry, pos, peak, t_in = price, side, 0.0, t
    return trades


# ============================================================
#  STRATEGY 3 — ORB
# ============================================================
def simulate_orb(bars, cfg):
    trades = []
    pos = None; entry = qty = sl = tp = 0.0; peak = 0.0; t_in = None
    last_exit_i = -10**9; last_break_day = None

    for i in range(1, len(bars)):
        row = bars.iloc[i]; t = row.name; tm = t.time(); day = t.date(); price = row["Close"]
        orh, orl = row["ORB_H"], row["ORB_L"]; done = bool(row["ORB_DONE"])

        if pos is not None:
            live = (price - entry) * qty if pos == "BUY" else (entry - price) * qty
            peak = max(peak, live); tf = _trail(peak, cfg)
            reason = None; exit_p = price
            if pos == "BUY" and price <= sl:   reason, exit_p = "SL", sl
            elif pos == "SELL" and price >= sl: reason, exit_p = "SL", sl
            elif pos == "BUY" and price >= tp:  reason, exit_p = "TP", tp
            elif pos == "SELL" and price <= tp: reason, exit_p = "TP", tp
            elif tf is not None and live <= tf: reason = f"TRAIL({tf})"
            elif tm >= cfg.market_close: reason = "EOD"
            if reason:
                trades.append(_close(pos, entry, qty, exit_p, reason, t_in, t))
                pos = None; last_exit_i = i
                continue

        if pos is None and done and last_break_day != day:
            if i - last_exit_i < cfg.cooldown_bars: continue
            if tm < cfg.market_open or tm >= cfg.no_new_entry_after: continue
            width = orh - orl
            if not (np.isfinite(width) and width > 0): continue
            side = None
            if price > orh: side = "BUY"
            elif price < orl: side = "SELL"
            if side:
                qty = _size(price, cfg)
                if side == "BUY":
                    sl = orl; tp = orh + cfg.orb_target_mult * width
                else:
                    sl = orh; tp = orl - cfg.orb_target_mult * width
                entry, pos, peak, t_in = price, side, 0.0, t
                last_break_day = day
    return trades


# ============================================================
#  METRICS
# ============================================================
def compute_metrics(trades, label):
    if not trades:
        return {"strategy": label, "trades": 0}
    net = np.array([t.net for t in trades])
    gross = np.array([t.gross for t in trades])
    ch = np.array([t.charges for t in trades])
    wins = net[net > 0]; losses = net[net < 0]
    wr = len(wins) / len(net)
    aw = wins.mean() if len(wins) else 0.0
    al = losses.mean() if len(losses) else 0.0
    expct = net.mean()
    pf = (wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf")
    eq = np.cumsum(net); peak = np.maximum.accumulate(eq)
    dd = float((peak - eq).max())
    df = pd.DataFrame({"t": [t.exit_time for t in trades], "net": net})
    daily = df.groupby(df["t"].dt.date)["net"].sum()
    shp = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0
    return {
        "strategy": label, "trades": len(net), "win_rate": wr,
        "avg_win": aw, "avg_loss": al, "avg_gross": gross.mean(),
        "avg_charges": ch.mean(), "expectancy": expct,
        "profit_factor": pf, "max_dd": dd, "sharpe_daily": shp,
        "total_net": net.sum(),
    }


def print_metrics(m):
    print("\n" + "=" * 72)
    print(f"  Strategy: {m['strategy']}")
    print("=" * 72)
    if m.get("trades", 0) == 0:
        print("  No trades generated.\n"); return
    print(f"  Trades             : {m['trades']}")
    print(f"  Win rate           : {m['win_rate']:.2%}")
    print(f"  Avg win (net)      : ₹{m['avg_win']:.2f}")
    print(f"  Avg loss (net)     : ₹{m['avg_loss']:.2f}")
    print(f"  Avg gross / trade  : ₹{m['avg_gross']:.2f}")
    print(f"  Avg charges / trade: ₹{m['avg_charges']:.2f}")
    print(f"  Expectancy / trade : ₹{m['expectancy']:.2f}   <-- THE number")
    print(f"  Profit factor      : {m['profit_factor']:.2f}")
    print(f"  Max drawdown       : ₹{m['max_dd']:.2f}")
    print(f"  Sharpe (daily)     : {m['sharpe_daily']:.2f}")
    print(f"  Total net PnL      : ₹{m['total_net']:.2f}")


STRATEGIES = {
    "ema_cross": simulate_ema_cross,
    "vwap_mr":   simulate_vwap_mr,
    "orb":       simulate_orb,
}


# ============================================================
#  CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--bar", default="1min", choices=["1min", "5min", "15min"])
    ap.add_argument("--strategy", default="all",
                    choices=list(STRATEGIES.keys()) + ["all"])
    ap.add_argument("--gap", type=float, default=None)
    ap.add_argument("--z", type=float, default=None)
    args = ap.parse_args()

    cfg = Config()
    if args.gap is not None: cfg.ema_gap = args.gap
    if args.z is not None:   cfg.vwap_entry_z = args.z

    print(f"Loading: {args.data}  @ {args.bar}")
    bars = load_bars(args.data, args.bar)
    feats = add_features(bars, cfg)

    diagnostic(bars, feats, cfg)

    chosen = list(STRATEGIES.keys()) if args.strategy == "all" else [args.strategy]
    results = []
    for name in chosen:
        t = STRATEGIES[name](feats, cfg)
        m = compute_metrics(t, name)
        print_metrics(m)
        results.append(m)

    if len(results) > 1:
        print("\n" + "=" * 72)
        print("  SUMMARY")
        print("=" * 72)
        print(f"{'strategy':<12}{'trades':>8}{'WR':>8}{'avg_win':>10}"
              f"{'avg_loss':>10}{'charges':>10}{'E[trade]':>10}{'total':>12}")
        for m in results:
            if m.get("trades", 0) == 0:
                print(f"{m['strategy']:<12}{'0':>8}")
                continue
            print(f"{m['strategy']:<12}{m['trades']:>8}"
                  f"{m['win_rate']:>8.2%}{m['avg_win']:>10.0f}"
                  f"{m['avg_loss']:>10.0f}{m['avg_charges']:>10.0f}"
                  f"{m['expectancy']:>10.1f}{m['total_net']:>12.0f}")


if __name__ == "__main__":
    main()
