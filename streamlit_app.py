import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import hashlib

st.set_page_config(page_title="BTC AI Trading Assistant V16", page_icon="₿", layout="wide")
st.title("₿ BTC AI Trading Assistant — V16")
st.caption("V9 strategy benchmark + walk-forward validation • Demo only • No live orders")


@st.cache_data(ttl=None)
def load_data(period):
    df = yf.download("BTC-USD", period=period, interval="1d",
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).title() for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    return df[needed].dropna().copy()


def add_indicators(df):
    x = df.copy()
    x["EMA20"] = x["Close"].ewm(span=20, adjust=False).mean()
    x["EMA50"] = x["Close"].ewm(span=50, adjust=False).mean()
    delta = x["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI"] = (100 - 100/(1+rs)).fillna(50)
    macd = (x["Close"].ewm(span=12, adjust=False).mean()
            - x["Close"].ewm(span=26, adjust=False).mean())
    x["MACDHist"] = macd - macd.ewm(span=9, adjust=False).mean()
    prev_close = x["Close"].shift(1)
    tr = pd.concat([x["High"]-x["Low"],
                    (x["High"]-prev_close).abs(),
                    (x["Low"]-prev_close).abs()], axis=1).max(axis=1)
    x["ATR"] = tr.rolling(14, min_periods=14).mean()

    # Optional V16 confirmation indicators.
    x["BB_MID"] = x["Close"].rolling(20).mean()
    bb_std = x["Close"].rolling(20).std()
    x["BB_UPPER"] = x["BB_MID"] + 2 * bb_std
    x["BB_LOWER"] = x["BB_MID"] - 2 * bb_std

    rsi_low = x["RSI"].rolling(14).min()
    rsi_high = x["RSI"].rolling(14).max()
    x["STOCH_RSI"] = ((x["RSI"] - rsi_low) /
                      (rsi_high - rsi_low).replace(0, np.nan) * 100)

    x["VOL_SMA20"] = x["Volume"].rolling(20).mean()
    tp = (x["High"] + x["Low"] + x["Close"]) / 3
    tp_sma = tp.rolling(20).mean()
    mean_dev = tp.rolling(20).apply(
        lambda a: np.mean(np.abs(a - np.mean(a))), raw=True)
    x["CCI"] = (tp - tp_sma) / (0.015 * mean_dev.replace(0, np.nan))

    # Classic ATR-based Supertrend direction.
    mid = (x["High"] + x["Low"]) / 2
    basic_upper = mid + 3 * x["ATR"]
    basic_lower = mid - 3 * x["ATR"]
    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    st_dir = pd.Series(index=x.index, dtype=float)
    for j in range(len(x)):
        if j == 0 or pd.isna(x["ATR"].iloc[j]):
            st_dir.iloc[j] = 1
            continue
        if basic_upper.iloc[j] < final_upper.iloc[j-1] or x["Close"].iloc[j-1] > final_upper.iloc[j-1]:
            final_upper.iloc[j] = basic_upper.iloc[j]
        else:
            final_upper.iloc[j] = final_upper.iloc[j-1]
        if basic_lower.iloc[j] > final_lower.iloc[j-1] or x["Close"].iloc[j-1] < final_lower.iloc[j-1]:
            final_lower.iloc[j] = basic_lower.iloc[j]
        else:
            final_lower.iloc[j] = final_lower.iloc[j-1]
        if st_dir.iloc[j-1] < 0 and x["Close"].iloc[j] > final_upper.iloc[j]:
            st_dir.iloc[j] = 1
        elif st_dir.iloc[j-1] > 0 and x["Close"].iloc[j] < final_lower.iloc[j]:
            st_dir.iloc[j] = -1
        else:
            st_dir.iloc[j] = st_dir.iloc[j-1]
    x["SUPERTREND_DIR"] = st_dir
    return x.dropna().copy()


def v16_filter_results(prev, filters=None):
    """Return the result of each V16 filter from one shared, explicit definition."""
    filters = filters or {}
    conditions = {
        "Bollinger breakout": lambda: float(prev["Close"]) > float(prev["BB_UPPER"]),
        "Stochastic RSI": lambda: float(prev["STOCH_RSI"]) > float(filters.get("Stoch RSI minimum", 60)),
        "Volume confirmation": lambda: float(prev["Volume"]) > float(prev["VOL_SMA20"]),
        "CCI confirmation": lambda: float(prev["CCI"]) > float(filters.get("CCI minimum", 0)),
        "Supertrend": lambda: float(prev["SUPERTREND_DIR"]) > 0,
    }
    results = {}
    for key, condition in conditions.items():
        if not filters.get(key, False):
            continue
        try:
            value = condition()
            results[key] = bool(pd.notna(value) and value)
        except (TypeError, ValueError, KeyError, ZeroDivisionError):
            results[key] = False
    return results


def entry_signal(prev, strategy, filters=None):
    trend = prev["EMA20"] > prev["EMA50"] and prev["Close"] > prev["EMA20"]
    if strategy == "V5 EMA 20/50 Trend":
        return bool(trend)
    if strategy == "V6 EMA + RSI + MACD + ATR":
        return bool(trend and prev["RSI"] >= 50 and prev["MACDHist"] > 0)
    if strategy == "V8 Smart Risk Controls":
        return bool(trend and prev["RSI"] >= 52 and prev["MACDHist"] > 0 and prev["ATR"] > 0)

    base = bool(trend and prev["ATR"] > 0)
    if strategy != "V16 Indicator Switchboard":
        return base

    # No enabled filters means V16 intentionally equals the V9 baseline.
    active_results = v16_filter_results(prev, filters)
    return bool(base and all(active_results.values()))


def backtest(data, strategy, initial_cash, risk_pct, rr, fee_pct, atr_mult,
             daily_loss_limit, drawdown_limit, loss_streak_limit, cooldown_days, filters=None):
    """Backtest with fee-aware sizing and conservative bar-based risk shutdowns.

    OHLC daily candles cannot reveal exact intrabar order/fill. If a daily or
    account drawdown guard is breached while a position is open, the simulation
    liquidates at that candle's close and blocks subsequent entries as specified.
    """
    cash = float(initial_cash)
    position = None
    trade_records = []
    equity_records = []
    peak_equity = float(initial_cash)
    daily_start_equity = float(initial_cash)
    current_day = None
    loss_streak = 0
    cooldown_until = None
    stopped_for_drawdown = False
    daily_stopped_day = None
    daily_shutdowns = 0
    drawdown_shutdowns = 0
    cooldown_triggers = 0
    smart_risk = strategy in ("V8 Smart Risk Controls", "V9 Trend + Smart Risk", "V16 Indicator Switchboard")
    fee_rate = max(float(fee_pct), 0.0) / 100.0

    def close_position(exit_price, date, exit_reason):
        nonlocal cash, position, loss_streak, cooldown_until, cooldown_triggers
        qty = position["qty"]
        exit_fee = exit_price * qty * fee_rate
        cash += exit_price * qty - exit_fee
        net_pnl = ((exit_price - position["entry"]) * qty
                   - position["entry_fee"] - exit_fee)
        trade_records.append({
            "Date": date, "Entry date": position["entry_date"],
            "Entry price": position["entry"], "Exit price": exit_price,
            "Quantity (BTC)": qty, "Net P/L (USD)": net_pnl,
            "Outcome": "Win" if net_pnl > 0 else "Loss",
            "Exit reason": exit_reason
        })
        loss_streak = 0 if net_pnl > 0 else loss_streak + 1
        if smart_risk and loss_streak >= loss_streak_limit:
            # A 1-day cooldown blocks the next calendar day after the loss day.
            cooldown_until = pd.Timestamp(date).normalize() + pd.Timedelta(days=int(cooldown_days) + 1)
            cooldown_triggers += 1
        position = None
        return net_pnl

    for i in range(1, len(data)):
        date = data.index[i]
        bar = data.iloc[i]
        prev = data.iloc[i-1]
        day_ts = pd.Timestamp(date).normalize()
        day = day_ts.date()
        exited_this_bar = False

        # Reset daily loss reference from prior-bar equity at the start of each day.
        prior_close_equity = cash if position is None else cash + position["qty"] * float(prev["Close"])
        if day != current_day:
            current_day = day
            daily_start_equity = prior_close_equity
            daily_stopped_day = None

        # Process protective stop / target. For gaps, use open when it is worse
        # than the stop (or better than target). If both are touched, stop wins.
        if position is not None:
            open_price = float(bar["Open"])
            low_price = float(bar["Low"])
            high_price = float(bar["High"])
            stop_price = float(position["stop"])
            target_price = float(position["target"])
            stop_hit = low_price <= stop_price
            target_hit = high_price >= target_price
            if stop_hit:
                exit_price = min(open_price, stop_price) if open_price < stop_price else stop_price
                close_position(exit_price, date, "Stop loss (gap-aware)")
                exited_this_bar = True
            elif target_hit:
                exit_price = max(open_price, target_price) if open_price > target_price else target_price
                close_position(exit_price, date, "Take profit (gap-aware)")
                exited_this_bar = True

        # Mark equity on current candle close and evaluate account-level guards.
        equity = cash if position is None else cash + position["qty"] * float(bar["Close"])
        peak_equity = max(peak_equity, equity)
        drawdown_pct = (equity / peak_equity - 1) * 100 if peak_equity else 0.0
        daily_change_pct = (equity / daily_start_equity - 1) * 100 if daily_start_equity else 0.0

        if smart_risk and drawdown_pct <= -float(drawdown_limit) and not stopped_for_drawdown:
            stopped_for_drawdown = True
            drawdown_shutdowns += 1
            if position is not None:
                close_position(float(bar["Close"]), date, "Drawdown shutdown (bar close)")
                exited_this_bar = True
                equity = cash
                peak_equity = max(peak_equity, equity)
                drawdown_pct = (equity / peak_equity - 1) * 100 if peak_equity else 0.0

        if smart_risk and daily_change_pct <= -float(daily_loss_limit) and daily_stopped_day != day:
            daily_stopped_day = day
            daily_shutdowns += 1
            if position is not None:
                close_position(float(bar["Close"]), date, "Daily loss shutdown (bar close)")
                exited_this_bar = True
                equity = cash
                peak_equity = max(peak_equity, equity)
                drawdown_pct = (equity / peak_equity - 1) * 100 if peak_equity else 0.0

        cooldown_active = cooldown_until is not None and day_ts < cooldown_until
        daily_limit_active = daily_stopped_day == day
        allowed = (not smart_risk or
                   (not stopped_for_drawdown and daily_change_pct > -float(daily_loss_limit)
                    and not daily_limit_active and not cooldown_active))

        # Entry signal is based only on previous completed candle. Prevent re-entry
        # on the same bar an exit or forced shutdown occurred.
        if position is None and allowed and not exited_this_bar and entry_signal(prev, strategy, filters):
            entry = float(bar["Open"])
            atr = float(prev["ATR"])
            stop_distance = max(atr * float(atr_mult), entry * 0.005)
            stop = entry - stop_distance
            target = entry + stop_distance * float(rr)
            effective_risk = float(risk_pct)
            if strategy in ("V9 Trend + Smart Risk", "V16 Indicator Switchboard"):
                if drawdown_pct <= -6:
                    effective_risk *= 0.25
                elif drawdown_pct <= -3:
                    effective_risk *= 0.50
            risk_budget = max(equity, 0.0) * effective_risk / 100.0
            # Include estimated entry + stop exit fees in risk budget.
            per_unit_risk = stop_distance + entry * fee_rate + stop * fee_rate
            qty_risk = risk_budget / per_unit_risk if per_unit_risk > 0 else 0.0
            # Respect cash balance, including entry fee.
            qty_cash = cash / (entry * (1.0 + fee_rate)) if entry > 0 else 0.0
            qty = min(qty_risk, qty_cash)
            if qty > 0:
                entry_fee = entry * qty * fee_rate
                cash -= entry * qty + entry_fee
                position = {"qty": qty, "entry": entry, "entry_date": date,
                            "stop": stop, "target": target, "entry_fee": entry_fee}

        equity = cash + position["qty"] * float(bar["Close"]) if position else cash
        peak_equity = max(peak_equity, equity)
        dd = (equity / peak_equity - 1) * 100 if peak_equity else 0.0
        equity_records.append({"Date": date, "Equity": equity, "Drawdown (%)": dd})

    # Close any remaining position at final close; fees are applied.
    if position is not None:
        last_date = data.index[-1]
        close_position(float(data.iloc[-1]["Close"]), last_date, "End of test")

    trades = pd.DataFrame(trade_records)
    curve = pd.DataFrame(equity_records)
    n = len(trades)
    wins = int((trades["Net P/L (USD)"] > 0).sum()) if n else 0
    losses = int((trades["Net P/L (USD)"] <= 0).sum()) if n else 0
    gross_profit = float(trades.loc[trades["Net P/L (USD)"] > 0, "Net P/L (USD)"].sum()) if n else 0.0
    gross_loss = abs(float(trades.loc[trades["Net P/L (USD)"] <= 0, "Net P/L (USD)"].sum())) if n else 0.0
    pf = gross_profit / gross_loss if gross_loss > 0 else (np.inf if gross_profit > 0 else 0.0)
    max_dd = float(curve["Drawdown (%)"].min()) if not curve.empty else 0.0
    return {
        "Final balance": float(cash), "Net P/L": float(cash-initial_cash),
        "Return (%)": (float(cash)/initial_cash-1)*100 if initial_cash else 0.0,
        "Closed trades": n, "Win rate (%)": wins/n*100 if n else 0.0,
        "Max drawdown (%)": max_dd, "Profit factor": pf,
        "Wins": wins, "Losses": losses, "Daily loss shutdowns": daily_shutdowns,
        "Drawdown shutdowns": drawdown_shutdowns, "Cooldown triggers": cooldown_triggers,
        "trades": trades, "equity": curve
    }


def signal_diagnostics(data, filters=None):
    """Count raw V9 entry setups and setups accepted by the selected V16 filters."""
    base_count = 0
    filtered_count = 0
    for i in range(1, len(data)):
        prev = data.iloc[i - 1]
        base = prev["EMA20"] > prev["EMA50"] and prev["Close"] > prev["EMA20"] and prev["ATR"] > 0
        if base:
            base_count += 1
            if entry_signal(prev, "V16 Indicator Switchboard", filters):
                filtered_count += 1
    return base_count, filtered_count


def per_filter_diagnostics(data, filters=None):
    """Count individual filter pass/fail results among baseline trend candidates."""
    filters = filters or {}
    names = {
        "Bollinger": "Bollinger breakout",
        "Stoch RSI": "Stochastic RSI",
        "Volume": "Volume confirmation",
        "CCI": "CCI confirmation",
        "Supertrend": "Supertrend",
    }
    counts = {label: {"Pass": 0, "Fail": 0} for label in names}
    candidates = 0
    for i in range(1, len(data)):
        row = data.iloc[i - 1]
        base = bool(row["EMA20"] > row["EMA50"] and row["Close"] > row["EMA20"] and row["ATR"] > 0)
        if not base:
            continue
        candidates += 1

        # Evaluate every indicator for transparent diagnostics, including OFF filters.
        all_filters = {
            "Bollinger breakout": lambda: float(row["Close"]) > float(row["BB_UPPER"]),
            "Stochastic RSI": lambda: float(row["STOCH_RSI"]) > float(filters.get("Stoch RSI minimum", 60)),
            "Volume confirmation": lambda: float(row["Volume"]) > float(row["VOL_SMA20"]),
            "CCI confirmation": lambda: float(row["CCI"]) > float(filters.get("CCI minimum", 0)),
            "Supertrend": lambda: float(row["SUPERTREND_DIR"]) > 0,
        }
        for label, filter_key in names.items():
            try:
                result = all_filters[filter_key]()
                passed = bool(pd.notna(result) and result)
            except (TypeError, ValueError, KeyError, ZeroDivisionError):
                passed = False
            counts[label]["Pass" if passed else "Fail"] += 1
    return candidates, counts


def walk_forward(data, initial_cash, risk_pct, rr, fee_pct, atr_mult,
                 daily_loss_limit, drawdown_limit, loss_streak_limit, cooldown_days,
                 strategy="V9 Trend + Smart Risk", filters=None):
    # Expanding training windows; each validation block is strictly later
    # than its training data. Parameters are fixed, not optimized on validation.
    n = len(data)
    folds = [(0.50, 0.65), (0.65, 0.80), (0.80, 1.00)]
    rows = []
    validation_curves = []
    for fold_no, (train_end_frac, val_end_frac) in enumerate(folds, start=1):
        train_end = int(n * train_end_frac)
        val_end = int(n * val_end_frac)
        if train_end < 120 or val_end - train_end < 45:
            continue
        train = data.iloc[:train_end].copy()
        # Include one pre-validation candle for the first next-open signal.
        validation = data.iloc[max(0, train_end-1):val_end].copy()
        train_result = backtest(
            train, strategy, initial_cash, risk_pct, rr, fee_pct,
            atr_mult, daily_loss_limit, drawdown_limit, loss_streak_limit, cooldown_days, filters)
        val_result = backtest(
            validation, strategy, initial_cash, risk_pct, rr, fee_pct,
            atr_mult, daily_loss_limit, drawdown_limit, loss_streak_limit, cooldown_days, filters)
        train_base_signals, train_filtered_signals = signal_diagnostics(train, filters)
        train_candidates, train_filter_counts = per_filter_diagnostics(train, filters)
        # Skip the first validation candle because it is the training boundary candle.
        val_for_diagnostics = validation.iloc[1:].copy()
        val_base_signals, val_filtered_signals = signal_diagnostics(val_for_diagnostics, filters)
        val_candidates, val_filter_counts = per_filter_diagnostics(val_for_diagnostics, filters)
        detail_columns = {}
        for filter_label in ("Bollinger", "Stoch RSI", "Volume", "CCI", "Supertrend"):
            detail_columns[f"Training {filter_label} pass"] = train_filter_counts[filter_label]["Pass"]
            detail_columns[f"Training {filter_label} fail"] = train_filter_counts[filter_label]["Fail"]
            detail_columns[f"Validation {filter_label} pass"] = val_filter_counts[filter_label]["Pass"]
            detail_columns[f"Validation {filter_label} fail"] = val_filter_counts[filter_label]["Fail"]
        rows.append({
            "Fold": f"Fold {fold_no}",
            "Training period": f"{train.index[0].date()} to {train.index[-1].date()}",
            "Training return (%)": train_result["Return (%)"],
            "Training base signals": train_base_signals,
            "Training filtered signals": train_filtered_signals,
            "Validation period": f"{validation.index[1].date()} to {validation.index[-1].date()}",
            "Validation return (%)": val_result["Return (%)"],
            "Validation base signals": val_base_signals,
            "Validation filtered signals": val_filtered_signals,
            "Validation max DD (%)": val_result["Max drawdown (%)"],
            "Validation profit factor": val_result["Profit factor"],
            "Validation trades": val_result["Closed trades"],
            "Validation win rate (%)": val_result["Win rate (%)"],
            **detail_columns
        })
        if not val_result["equity"].empty:
            c = val_result["equity"].copy()
            c["Date"] = pd.to_datetime(c["Date"])
            c = c.set_index("Date")["Equity"]
            c.name = f"Fold {fold_no}"
            validation_curves.append(c)
    return pd.DataFrame(rows), validation_curves


with st.sidebar:
    st.header("Backtest settings")
    period = st.selectbox("Historical period", ["1y", "2y", "5y", "max"], index=2)
    initial_cash = st.number_input("Starting balance (USD)", min_value=10.0,
                                   max_value=1000000.0, value=100.0, step=10.0)
    risk_pct = st.slider("Risk per trade (%)", 0.25, 3.0, 0.50, 0.25)
    atr_mult = st.slider("ATR stop multiplier", 1.0, 4.0, 2.0, 0.25)
    rr = st.slider("Take-profit risk/reward", 1.0, 4.0, 2.0, 0.25)
    fee_pct = st.number_input("Trading fee per side (%)", 0.0, 1.0, 0.1, 0.01)
    st.subheader("Smart risk controls")
    daily_loss_limit = st.slider("Daily loss limit (%)", 0.5, 10.0, 2.0, 0.5)
    drawdown_limit = st.slider("Drawdown shutdown (%)", 5.0, 40.0, 10.0, 1.0)
    loss_streak_limit = st.slider("Loss streak before cooldown", 2, 6, 3)
    cooldown_days = st.slider("Cooldown days", 1, 10, 1)
    st.subheader("V16 indicator switchboard")
    st.caption("Enable one filter at a time initially, then test combinations.")
    v16_filters = {
        "Bollinger breakout": st.checkbox("Bollinger confirmation", value=False, key="v16_bollinger_enabled"),
        "Stochastic RSI": st.checkbox("Stochastic RSI confirmation", value=False, key="v16_stoch_rsi_enabled"),
        "Volume confirmation": st.checkbox("Volume confirmation", value=False, key="v16_volume_enabled"),
        "CCI confirmation": st.checkbox("CCI confirmation", value=False, key="v16_cci_enabled"),
        "Supertrend": st.checkbox("Supertrend confirmation", value=False, key="v16_supertrend_enabled"),
        "Stoch RSI minimum": st.slider("Stoch RSI minimum", 20, 80, 60),
        "CCI minimum": st.slider("CCI minimum", -100, 100, 0, 10)
    }

# Historical candle snapshot stays cached for repeatable backtests.
# Refresh manually when the user wants newly available market data.
if st.sidebar.button("Refresh BTC historical data"):
    st.cache_data.clear()
    st.rerun()

raw = load_data(period)
if raw.empty:
    st.error("BTC historical data could not be loaded. Refresh the app and try again.")
    st.stop()

data = add_indicators(raw)

# Visible snapshot diagnostics: compare these between repeated backtest runs.
snapshot_hash = hashlib.sha256(
    pd.util.hash_pandas_object(raw, index=True).values.tobytes()
).hexdigest()[:12]
st.caption(
    f"Data snapshot: {raw.index[0].date()} → {raw.index[-1].date()} "
    f"• {len(raw)} daily candles • SHA-256 fingerprint: {snapshot_hash}"
)
if len(data) < 180:
    st.error("Not enough historical candles for walk-forward testing. Select a longer period.")
    st.stop()

latest = data.iloc[-1]
cols = st.columns(4)
cols[0].metric("BTC Price (USD)", f"${latest['Close']:,.2f}")
cols[1].metric("RSI 14", f"{latest['RSI']:.2f}")
cols[2].metric("EMA 20", f"${latest['EMA20']:,.2f}")
cols[3].metric("EMA 50", f"${latest['EMA50']:,.2f}")

signal = "HOLD"
if entry_signal(latest, "V9 Trend + Smart Risk"):
    signal = "BUY filter met (demo signal)"
elif latest["EMA20"] < latest["EMA50"]:
    signal = "SELL / AVOID LONG"
st.subheader("🤖 V9 benchmark signal")
st.info(f"**{signal}** — based on the latest completed daily candle. No orders are placed.")
v16_latest_signal = entry_signal(latest, "V16 Indicator Switchboard", v16_filters)
st.caption(f"V16 selected-filter signal: {'BUY filter met' if v16_latest_signal else 'HOLD / filters not met'}")

strategies = [
    "V5 EMA 20/50 Trend",
    "V6 EMA + RSI + MACD + ATR",
    "V8 Smart Risk Controls",
    "V9 Trend + Smart Risk",
    "V16 Indicator Switchboard"
]
results = {}
for strategy in strategies:
    results[strategy] = backtest(
        data, strategy, initial_cash, risk_pct, rr, fee_pct, atr_mult,
        daily_loss_limit, drawdown_limit, loss_streak_limit, cooldown_days,
        v16_filters if strategy == "V16 Indicator Switchboard" else None)

st.subheader("Strategy comparison")
summary = pd.DataFrame(
    [{k: v for k, v in result.items() if k not in ("trades", "equity")}
     for result in results.values()],
    index=strategies
)
summary.index.name = "Strategy"
st.dataframe(summary.style.format({
    "Final balance": "${:,.2f}", "Net P/L": "${:,.2f}",
    "Return (%)": "{:.2f}%", "Win rate (%)": "{:.2f}%",
    "Max drawdown (%)": "{:.2f}%", "Profit factor": "{:.2f}"
}), use_container_width=True)

st.subheader("Walk-forward validation — V9 benchmark")
st.write(
    "Each fold trains on an earlier expanding historical window and evaluates the "
    "same fixed V9 rules on the following unseen block. No parameters are tuned "
    "using the validation block. Each block starts with the selected demo balance."
)
folds, validation_curves = walk_forward(
    data, initial_cash, risk_pct, rr, fee_pct, atr_mult,
    daily_loss_limit, drawdown_limit, loss_streak_limit, cooldown_days
)
if folds.empty:
    st.warning("Not enough data for the selected walk-forward windows. Choose 5y or max.")
else:
    st.dataframe(folds.style.format({
        "Training return (%)": "{:.2f}%",
        "Validation return (%)": "{:.2f}%",
        "Validation max DD (%)": "{:.2f}%",
        "Validation profit factor": "{:.2f}",
        "Validation win rate (%)": "{:.2f}%"
    }), use_container_width=True)
    positive = int((folds["Validation return (%)"] > 0).sum())
    st.metric("Positive validation folds", f"{positive} / {len(folds)}")
    if positive == len(folds):
        st.success("All displayed validation windows were profitable in this historical test.")
    else:
        st.warning("At least one validation window was not profitable. Treat the strategy as not yet robust.")
    if validation_curves:
        st.subheader("Validation equity curves")
        st.line_chart(pd.concat(validation_curves, axis=1), use_container_width=True)

st.subheader("V16 walk-forward validation — selected filters")
enabled_v16 = [name for name in ("Bollinger breakout", "Stochastic RSI", "Volume confirmation", "CCI confirmation", "Supertrend") if v16_filters.get(name)]
st.write("Selected V16 filters: " + (", ".join(enabled_v16) if enabled_v16 else "None (V16 behaves like the V9 baseline)."))
st.caption("Signal diagnostic columns show how many baseline trend setups pass the selected V16 filters. If filters are enabled, filtered signal counts should be no greater than baseline counts.")
st.caption("V16 entries use the same shared filter evaluator as the diagnostic pass/fail counts. Missing or invalid indicator values fail an enabled filter.")
st.caption("Per-filter Pass/Fail columns count each indicator separately among baseline trend candidates, regardless of whether that filter is switched ON. Use these to see whether CCI, Stoch RSI, Volume, Bollinger, or Supertrend is actually selective.")
v16_folds, v16_validation_curves = walk_forward(
    data, initial_cash, risk_pct, rr, fee_pct, atr_mult,
    daily_loss_limit, drawdown_limit, loss_streak_limit, cooldown_days,
    strategy="V16 Indicator Switchboard", filters=v16_filters
)
if v16_folds.empty:
    st.warning("Not enough data for V16 walk-forward windows.")
else:
    st.dataframe(v16_folds.style.format({
        "Training return (%)": "{:.2f}%",
        "Validation return (%)": "{:.2f}%",
        "Validation max DD (%)": "{:.2f}%",
        "Validation profit factor": "{:.2f}",
        "Validation win rate (%)": "{:.2f}%"
    }), use_container_width=True)
    st.metric("V16 positive validation folds",
              f"{int((v16_folds['Validation return (%)'] > 0).sum())} / {len(v16_folds)}")

st.subheader("V9 monthly performance")
v9_trades = results["V9 Trend + Smart Risk"]["trades"]
if v9_trades.empty:
    st.info("No completed V9 trades in this selected period.")
else:
    monthly = v9_trades.copy()
    monthly["Date"] = pd.to_datetime(monthly["Date"])
    monthly["Month"] = monthly["Date"].dt.to_period("M").astype(str)
    monthly_summary = monthly.groupby("Month").agg(
        Trades=("Net P/L (USD)", "count"),
        Net_PnL_USD=("Net P/L (USD)", "sum"),
        Wins=("Net P/L (USD)", lambda s: int((s > 0).sum()))
    )
    monthly_summary["Win rate (%)"] = (
        monthly_summary["Wins"] / monthly_summary["Trades"] * 100
    )
    st.dataframe(monthly_summary.style.format({
        "Net_PnL_USD": "${:,.2f}", "Win rate (%)": "{:.1f}%"
    }), use_container_width=True)

selected = st.selectbox("Trade history", strategies, index=3)
selected_trades = results[selected]["trades"]
st.subheader(f"{selected} — closed trades")
if selected_trades.empty:
    st.warning("No closed trades under these settings.")
else:
    st.dataframe(selected_trades, use_container_width=True)
    st.download_button("Download trade history CSV",
                       selected_trades.to_csv(index=False),
                       "btc_v12_trade_history.csv", "text/csv")

st.subheader("BTC price and indicators")
st.line_chart(data[["Close", "EMA20", "EMA50"]], use_container_width=True)
st.line_chart(data[["RSI"]], use_container_width=True)
st.caption(
    "Assumptions: daily BTC-USD candles; signals use the prior completed candle "
    "and enter at the next open; if stop and target both touch in one daily candle, "
    "the stop is assumed first; entry and exit fees are included. Walk-forward "
    "validation uses fixed V9 rules, expanding training windows and later validation "
    "blocks. Each fold resets the demo balance and risk-control state. This is a "
    "historical simulation, not a prediction or live trading system."
)
