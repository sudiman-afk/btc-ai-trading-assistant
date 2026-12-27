# BTC AI Trading Assistant V16 — Signal Diagnostics Edition (MACD Momentum Filter)
# Educational backtesting app. Daily candles cannot enforce intraday risk limits.
# Fixed audit risk defaults: risk 0.5%, daily shutdown 2%, max DD 10%,
# ATR stop 2.0, target reward:risk 2.0.
#
# Experiment: when V16 MACD filter is ON, require MACD histogram > 0
# AND MACD histogram rising versus the previous candle.
# Other V16 filter defaults are OFF to match the selected test configuration.

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

st.set_page_config(page_title="BTC AI Trading Assistant V16", layout="wide")
st.title("BTC AI Trading Assistant V16")
st.caption("Risk-management audit build • Signal diagnostics • Educational use only")


@st.cache_data(ttl=3600)
def load_data(symbol="BTC-USD", period="5y", interval="1d"):
    data = yf.download(
        symbol, period=period, interval=interval,
        auto_adjust=True, progress=False
    )
    if data.empty:
        return data
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return data


def add_indicators(df):
    x = df.copy()
    close, high, low = x["Close"], x["High"], x["Low"]

    x["EMA20"] = close.ewm(span=20, adjust=False).mean()
    x["EMA50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(
        alpha=1 / 14, min_periods=14, adjust=False
    ).mean()
    loss = (-delta.clip(upper=0)).ewm(
        alpha=1 / 14, min_periods=14, adjust=False
    ).mean()

    # RSI edge handling.
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100.0)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0.0)
    rsi = rsi.mask((gain == 0) & (loss == 0), 50.0)
    x["RSI"] = rsi

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    x["MACD"] = ema12 - ema26
    x["MACDSignal"] = x["MACD"].ewm(span=9, adjust=False).mean()
    x["MACDHist"] = x["MACD"] - x["MACDSignal"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ],
        axis=1
    ).max(axis=1)
    x["ATR"] = tr.ewm(
        alpha=1 / 14, min_periods=14, adjust=False
    ).mean()

    x["BBMid"] = close.rolling(20).mean()
    sd = close.rolling(20).std()
    x["BBUpper"] = x["BBMid"] + 2 * sd
    x["BBLower"] = x["BBMid"] - 2 * sd
    x["BBPosition"] = (close - x["BBLower"]) / (
        (x["BBUpper"] - x["BBLower"]).replace(0, np.nan)
    )

    lo_rsi = x["RSI"].rolling(14).min()
    hi_rsi = x["RSI"].rolling(14).max()
    stoch = 100 * (x["RSI"] - lo_rsi) / (
        (hi_rsi - lo_rsi).replace(0, np.nan)
    )
    x["StochRSI"] = stoch
    x["StochRSIK"] = stoch.rolling(3).mean()
    x["StochRSID"] = x["StochRSIK"].rolling(3).mean()

    x["VolumeSMA"] = x["Volume"].rolling(20).mean()
    x["VolumeRatio"] = x["Volume"] / x["VolumeSMA"].replace(0, np.nan)

    tp = (high + low + close) / 3
    mean_tp = tp.rolling(20).mean()
    mean_dev = tp.rolling(20).apply(
        lambda a: np.mean(np.abs(a - np.mean(a))), raw=True
    )
    x["CCI"] = (tp - mean_tp) / (0.015 * mean_dev.replace(0, np.nan))

    # Supertrend calculation seeded at first valid ATR row.
    basic_upper = (high + low) / 2 + 3 * x["ATR"]
    basic_lower = (high + low) / 2 - 3 * x["ATR"]
    final_upper = pd.Series(np.nan, index=x.index, dtype=float)
    final_lower = pd.Series(np.nan, index=x.index, dtype=float)
    direction = pd.Series(np.nan, index=x.index, dtype=float)

    valid = x["ATR"].first_valid_index()
    if valid is not None:
        start = x.index.get_loc(valid)
        for i in range(start, len(x)):
            if i == start:
                final_upper.iloc[i] = basic_upper.iloc[i]
                final_lower.iloc[i] = basic_lower.iloc[i]
                direction.iloc[i] = 1
                continue

            prev_u = final_upper.iloc[i - 1]
            prev_l = final_lower.iloc[i - 1]
            prev_c = close.iloc[i - 1]

            final_upper.iloc[i] = (
                basic_upper.iloc[i]
                if (basic_upper.iloc[i] < prev_u or prev_c > prev_u)
                else prev_u
            )
            final_lower.iloc[i] = (
                basic_lower.iloc[i]
                if (basic_lower.iloc[i] > prev_l or prev_c < prev_l)
                else prev_l
            )

            prev_dir = direction.iloc[i - 1]
            if prev_dir == 1 and close.iloc[i] < final_lower.iloc[i]:
                direction.iloc[i] = -1
            elif prev_dir == -1 and close.iloc[i] > final_upper.iloc[i]:
                direction.iloc[i] = 1
            else:
                direction.iloc[i] = prev_dir

    x["SupertrendUpper"] = final_upper
    x["SupertrendLower"] = final_lower
    x["SupertrendDir"] = direction
    return x


def build_signal(row, prev_row, strategy, filters):
    # LONG-only while signal quality is being investigated.
    trend = row["EMA20"] > row["EMA50"]
    base = trend

    if strategy == "V5 EMA 20/50 Trend":
        return bool(base)

    if strategy in (
        "V6 EMA + RSI + MACD + ATR",
        "V8 Smart Risk Controls",
        "V9 Trend + Smart Risk"
    ):
        base = base and row["RSI"] > 50 and row["MACDHist"] > 0

    if strategy == "V16 Indicator Switchboard":
        if filters.get("RSI"):
            base = base and row["RSI"] > 50
        if filters.get("MACD"):
            # New test: MACD histogram must be positive and rising.
            base = (
                base
                and row["MACDHist"] > 0
                and row["MACDHist"] > prev_row["MACDHist"]
            )
        if filters.get("CCI"):
            base = base and row["CCI"] > 0
        if filters.get("Bollinger"):
            base = base and row["Close"] > row["BBMid"]
        if filters.get("Stoch RSI"):
            base = base and row["StochRSIK"] > row["StochRSID"]
        if filters.get("Volume"):
            base = base and row["Volume"] > row["VolumeSMA"]
        if filters.get("Supertrend"):
            base = base and row["SupertrendDir"] == 1

    return bool(base)


def indicator_snapshot(row):
    fields = [
        "Open", "High", "Low", "Close", "Volume",
        "EMA20", "EMA50", "RSI", "MACD", "MACDSignal", "MACDHist",
        "ATR", "BBMid", "BBUpper", "BBLower", "BBPosition",
        "StochRSI", "StochRSIK", "StochRSID", "CCI",
        "VolumeSMA", "VolumeRatio", "SupertrendDir"
    ]
    snapshot = {}
    for field in fields:
        value = row.get(field, np.nan)
        try:
            snapshot[f"Entry {field}"] = float(value) if pd.notna(value) else np.nan
        except (TypeError, ValueError):
            snapshot[f"Entry {field}"] = np.nan
    snapshot["Entry Direction"] = "LONG"
    snapshot["Entry EMA Trend"] = (
        "Bullish" if row["EMA20"] > row["EMA50"] else "Bearish"
    )
    snapshot["Entry RSI Above 50"] = bool(row["RSI"] > 50) if pd.notna(row["RSI"]) else False
    snapshot["Entry MACD Histogram Positive"] = bool(row["MACDHist"] > 0) if pd.notna(row["MACDHist"]) else False
    snapshot["Entry MACD Histogram Rising"] = False
    snapshot["Entry CCI Positive"] = bool(row["CCI"] > 0) if pd.notna(row["CCI"]) else False
    snapshot["Entry Close Above BB Mid"] = bool(row["Close"] > row["BBMid"]) if pd.notna(row["BBMid"]) else False
    snapshot["Entry Stoch K Above D"] = bool(row["StochRSIK"] > row["StochRSID"]) if pd.notna(row["StochRSIK"]) and pd.notna(row["StochRSID"]) else False
    snapshot["Entry Volume Above SMA"] = bool(row["Volume"] > row["VolumeSMA"]) if pd.notna(row["VolumeSMA"]) else False
    snapshot["Entry Supertrend Bullish"] = bool(row["SupertrendDir"] == 1) if pd.notna(row["SupertrendDir"]) else False
    return snapshot


def backtest(
    data,
    initial=100.0,
    risk_pct=0.5,
    fee_pct=0.1,
    stop_atr=2.0,
    target_r=2.0,
    daily_loss_pct=2.0,
    max_dd_pct=10.0,
    loss_streak_limit=2,
    cooldown_days=3,
    strategy="V16 Indicator Switchboard",
    filters=None,
    trade_start_date=None
):
    filters = filters or {}
    d = data.dropna(subset=["EMA20", "EMA50", "ATR"]).copy()

    if len(d) < 2:
        return {}, pd.DataFrame(), pd.DataFrame()

    fee = fee_pct / 100
    cash = float(initial)
    qty = 0.0
    entry = stop = target = 0.0
    entry_date = None
    entry_snapshot = {}

    trades = []
    curve = []

    peak_equity = initial
    day_start_equity = initial
    current_day = None
    daily_locked = False
    dd_locked = False
    loss_streak = 0
    cooldown_until = None

    daily_shutdowns = 0
    dd_shutdowns = 0
    cooldown_triggers = 0
    cooldown_blocked = 0

    def mark_equity(price):
        return cash + qty * price

    def close_position(exit_price, date, reason):
        nonlocal cash, qty, entry, stop, target, entry_date, loss_streak, entry_snapshot
        cash += qty * exit_price * (1 - fee)
        pnl = (
            (exit_price - entry) * qty
            - (entry * qty * fee)
            - (exit_price * qty * fee)
        )
        trade_record = {
            "Entry Date": entry_date,
            "Exit Date": date,
            "Entry": entry,
            "Exit": exit_price,
            "Quantity": qty,
            "PnL": pnl,
            "Return %": 100 * pnl / max(entry * qty, 1e-12),
            "Reason": reason
        }
        trade_record.update(entry_snapshot)
        trades.append(trade_record)

        loss_streak = loss_streak + 1 if pnl < 0 else 0
        qty = 0.0
        entry = stop = target = 0.0
        entry_date = None
        entry_snapshot = {}

    for i in range(1, len(d)):
        row = d.iloc[i]
        prev = d.iloc[i - 1]
        date = d.index[i]
        day = pd.Timestamp(date).normalize()

        if current_day != day:
            current_day = day
            day_start_equity = mark_equity(float(prev["Close"]))
            daily_locked = False

        # Exit logic: gap-aware; stop has conservative priority if both hit.
        if qty > 0:
            o = float(row["Open"])
            h = float(row["High"])
            l = float(row["Low"])
            exit_price = None
            reason = None

            if o <= stop:
                exit_price, reason = o, "Stop gap"
            elif o >= target:
                exit_price, reason = o, "Target gap"
            elif l <= stop:
                exit_price, reason = stop, "Stop"
            elif h >= target:
                exit_price, reason = target, "Target"

            if exit_price is not None:
                close_position(exit_price, date, reason)

        equity = mark_equity(float(row["Close"]))
        peak_equity = max(peak_equity, equity)
        dd_pct = 100 * (equity / peak_equity - 1) if peak_equity else 0
        daily_pct = (
            100 * (equity / day_start_equity - 1)
            if day_start_equity else 0
        )

        if not daily_locked and daily_pct <= -abs(daily_loss_pct):
            if qty > 0:
                close_position(float(row["Close"]), date, "Daily loss shutdown")
                equity = cash
                daily_pct = (
                    100 * (equity / day_start_equity - 1)
                    if day_start_equity else 0
                )
            daily_locked = True
            daily_shutdowns += 1

        if not dd_locked and dd_pct <= -abs(max_dd_pct):
            if qty > 0:
                close_position(float(row["Close"]), date, "Drawdown shutdown")
                equity = cash
            dd_locked = True
            dd_shutdowns += 1

        if (
            loss_streak >= max(1, int(loss_streak_limit))
            and (cooldown_until is None or day >= cooldown_until)
        ):
            cooldown_until = day + pd.Timedelta(days=max(1, int(cooldown_days)))
            cooldown_triggers += 1
            loss_streak = 0

        cooldown_active = cooldown_until is not None and day < cooldown_until
        trading_allowed = (
            (trade_start_date is None or pd.Timestamp(date) >= pd.Timestamp(trade_start_date))
            and not daily_locked
            and not dd_locked
        )
        signal = build_signal(row, prev, strategy, filters)

        if signal and qty == 0 and trading_allowed:
            if cooldown_active:
                cooldown_blocked += 1
            else:
                entry = float(row["Close"])
                atr = float(row["ATR"])
                stop_distance = max(atr * stop_atr, entry * 0.005)
                stop = max(entry - stop_distance, entry * 0.01)
                target = entry + stop_distance * target_r

                risk_cash = max(0.0, cash) * risk_pct / 100
                per_unit_risk = stop_distance + entry * fee + stop * fee
                qty = min(
                    risk_cash / max(per_unit_risk, 1e-12),
                    cash / (entry * (1 + fee))
                )

                if qty > 0:
                    cash -= qty * entry * (1 + fee)
                    entry_date = date
                    entry_snapshot = indicator_snapshot(row)
                    entry_snapshot["Entry MACD Histogram Rising"] = (
                        bool(row["MACDHist"] > prev["MACDHist"])
                        if pd.notna(row["MACDHist"]) and pd.notna(prev["MACDHist"])
                        else False
                    )

        curve.append({"Date": date, "Equity": mark_equity(float(row["Close"]))})

    if qty > 0:
        final_date = d.index[-1]
        px = float(d.iloc[-1]["Close"])
        close_position(px, final_date, "End of test")
        if curve:
            curve[-1]["Equity"] = cash

    c = pd.DataFrame(curve)
    t = pd.DataFrame(trades)

    if c.empty:
        return {}, t, c

    if trade_start_date is not None:
        start_ts = pd.Timestamp(trade_start_date)
        c = c[c["Date"] >= start_ts].copy()
        if c.empty:
            return {}, t, c

    eq = c["Equity"]
    peak = eq.cummax()
    maxdd = float((eq / peak - 1).min() * 100)

    if trade_start_date is not None and not t.empty:
        t_metrics = t[pd.to_datetime(t["Exit Date"]) >= pd.Timestamp(trade_start_date)]
    else:
        t_metrics = t

    wins = int((t_metrics["PnL"] > 0).sum()) if not t_metrics.empty else 0
    losses = int((t_metrics["PnL"] <= 0).sum()) if not t_metrics.empty else 0
    gross_profit = float(t_metrics.loc[t_metrics["PnL"] > 0, "PnL"].sum()) if not t_metrics.empty else 0
    gross_loss = abs(float(t_metrics.loc[t_metrics["PnL"] < 0, "PnL"].sum())) if not t_metrics.empty else 0

    final_balance = float(eq.iloc[-1])
    stats = {
        "Final balance": final_balance,
        "Net P/L": final_balance - initial,
        "Return (%)": 100 * (final_balance / initial - 1),
        "Closed trades": len(t_metrics),
        "Win rate (%)": 100 * wins / max(len(t_metrics), 1),
        "Max drawdown (%)": maxdd,
        "Profit factor": gross_profit / max(gross_loss, 1e-12),
        "Wins": wins,
        "Losses": losses,
        "Daily loss shutdowns": daily_shutdowns,
        "Drawdown shutdowns": dd_shutdowns,
        "Cooldown triggers": cooldown_triggers,
        "Cooldown blocked signals": cooldown_blocked
    }
    return stats, t_metrics, c


def walk_forward(data, folds=5, **kwargs):
    """Sequential validation; prior rows supply causal indicator continuity."""
    rows = []
    n = len(data)
    warm = max(100, int(n * 0.5))
    remain = n - warm

    if remain < folds * 10:
        return pd.DataFrame({
            "Error": [
                "Not enough data for the selected folds. "
                "Choose fewer folds or a longer history."
            ]
        })

    size = remain // folds

    for k in range(folds):
        start = warm + k * size
        end = n if k == folds - 1 else start + size
        if end - start < 10:
            continue

        validation_start = data.index[start]
        fold_data = data.iloc[:end].copy()
        fold_kwargs = dict(kwargs)
        fold_kwargs["trade_start_date"] = validation_start

        stats, _, _ = backtest(fold_data, **fold_kwargs)

        rows.append({
            "Fold": k + 1,
            "Validation period": f"{data.index[start].date()} to {data.index[end - 1].date()}",
            "Validation return (%)": stats.get("Return (%)", np.nan),
            "Validation max DD (%)": stats.get("Max drawdown (%)", np.nan),
            "Validation profit factor": stats.get("Profit factor", np.nan),
            "Validation trades": stats.get("Closed trades", 0),
            "Validation win rate (%)": stats.get("Win rate (%)", np.nan),
            "Daily loss shutdowns": stats.get("Daily loss shutdowns", 0),
            "Drawdown shutdowns": stats.get("Drawdown shutdowns", 0),
            "Cooldown triggers": stats.get("Cooldown triggers", 0),
            "Cooldown blocked signals": stats.get("Cooldown blocked signals", 0)
        })

    return pd.DataFrame(rows)


# ---------------- SIDEBAR CONTROLS ----------------
with st.sidebar:
    st.header("Data & controls")
    symbol = st.text_input("Ticker", "BTC-USD")
    period = st.selectbox("History", ["2y", "3y", "5y", "max"], index=2)
    initial = st.number_input("Initial balance ($)", min_value=10.0, value=100.0, step=10.0)

    risk_pct = st.slider("Risk per trade (%)", 0.1, 3.0, 0.5, 0.1)
    fee_pct = st.number_input("Fee per side (%)", min_value=0.0, value=0.1, step=0.01)
    stop_atr = st.slider("Stop ATR multiplier", 0.5, 5.0, 2.0, 0.1)
    target_r = st.slider("Target reward:risk", 0.5, 5.0, 2.0, 0.1)
    daily_loss_pct = st.slider("Daily loss shutdown (%)", 0.5, 10.0, 2.0, 0.5)
    max_dd_pct = st.slider("Max drawdown shutdown (%)", 2.0, 40.0, 10.0, 1.0)
    loss_streak_limit = st.slider("Loss streak before cooldown", 1, 10, 2)
    cooldown_days = st.slider("Cooldown days", 1, 14, 3)

    strategy = st.selectbox(
        "Strategy",
        [
            "V5 EMA 20/50 Trend",
            "V6 EMA + RSI + MACD + ATR",
            "V8 Smart Risk Controls",
            "V9 Trend + Smart Risk",
            "V16 Indicator Switchboard"
        ],
        index=4
    )

    st.subheader("V16 filters")
    filters = {
        key: st.checkbox(key, value=default)
        for key, default in [
            ("RSI", False),
            ("MACD", True),
            ("CCI", False),
            ("Bollinger", False),
            ("Stoch RSI", False),
            ("Volume", False),
            ("Supertrend", False)
        ]
    }
    run_backtest_button = st.button("Run backtest", type="primary")


# ---------------- RUN BACKTEST ----------------
if run_backtest_button:
    raw = load_data(symbol, period)
    if raw.empty:
        st.error("No market data returned. Check ticker/history and try again.")
    else:
        data = add_indicators(raw)
        params = dict(
            initial=initial,
            risk_pct=risk_pct,
            fee_pct=fee_pct,
            stop_atr=stop_atr,
            target_r=target_r,
            daily_loss_pct=daily_loss_pct,
            max_dd_pct=max_dd_pct,
            loss_streak_limit=loss_streak_limit,
            cooldown_days=cooldown_days,
            strategy=strategy,
            filters=filters
        )
        stats, trades, curve = backtest(data, **params)
        st.session_state["audit_result"] = {
            "data": data, "params": params, "stats": stats,
            "trades": trades, "curve": curve
        }
        st.session_state.pop("wf_result", None)


# ---------------- DISPLAY RESULTS ----------------
if "audit_result" not in st.session_state:
    st.info("Set parameters in the sidebar, then click Run backtest.")
else:
    result = st.session_state["audit_result"]
    stats = result["stats"]
    trades = result["trades"]
    curve = result["curve"]
    data = result["data"]
    params = result["params"]

    st.subheader("Performance")
    cols = st.columns(4)
    for col, key in zip(
        cols, ["Final balance", "Return (%)", "Max drawdown (%)", "Profit factor"]
    ):
        col.metric(key, f"{stats.get(key, 0):.2f}")
    st.dataframe(pd.DataFrame([stats]), use_container_width=True)

    st.subheader("Equity curve")
    if not curve.empty:
        st.line_chart(curve.set_index("Date")["Equity"])

    st.subheader("Closed trades — with entry diagnostics")
    st.dataframe(trades, use_container_width=True)
    st.download_button(
        "Download trades CSV",
        trades.to_csv(index=False),
        "trades_with_entry_diagnostics.csv",
        "text/csv",
        key="download_trades"
    )

    st.subheader("Walk-forward validation")
    folds = st.slider(
        "Validation folds", min_value=3, max_value=8, value=5, key="wf_folds"
    )
    run_wf_button = st.button("Run walk-forward", key="run_walk_forward")

    if run_wf_button:
        with st.spinner("Running walk-forward validation..."):
            wf = walk_forward(data, folds=folds, **params)
            st.session_state["wf_result"] = wf

    if "wf_result" in st.session_state:
        wf = st.session_state["wf_result"]
        st.markdown("### Walk-forward results")
        st.dataframe(wf, use_container_width=True)
        st.download_button(
            "Download walk-forward CSV",
            wf.to_csv(index=False),
            "walk_forward.csv",
            "text/csv",
            key="download_walk_forward"
        )

    st.warning(
        "Risk controls are evaluated at daily candle close. "
        "This is a historical simulation, not a live execution system. "
        "Test on paper/demo before risking funds."
    )
