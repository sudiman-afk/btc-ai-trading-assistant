import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(page_title="BTC AI Trading Assistant V11", page_icon="₿", layout="wide")
st.title("₿ BTC AI Trading Assistant — V11")
st.caption("V9 baseline + configurable ADX/RSI filters • Demo only • No live orders")

@st.cache_data(ttl=300)
def load_data(period):
    df = yf.download("BTC-USD", period=period, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).title() for c in df.columns]
    needed = ["Open", "High", "Low", "Close"]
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
    macd = x["Close"].ewm(span=12, adjust=False).mean() - x["Close"].ewm(span=26, adjust=False).mean()
    x["MACDHist"] = macd - macd.ewm(span=9, adjust=False).mean()
    prev_close = x["Close"].shift(1)
    tr = pd.concat([x["High"]-x["Low"], (x["High"]-prev_close).abs(),
                    (x["Low"]-prev_close).abs()], axis=1).max(axis=1)
    x["ATR"] = tr.rolling(14, min_periods=14).mean()

    # ADX (14): filter out weak/sideways trends.
    up_move = x["High"].diff()
    down_move = -x["Low"].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_adx = tr.rolling(14, min_periods=14).mean()
    plus_di = 100 * plus_dm.rolling(14, min_periods=14).mean() / atr_adx.replace(0, np.nan)
    minus_di = 100 * minus_dm.rolling(14, min_periods=14).mean() / atr_adx.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    x["ADX"] = dx.rolling(14, min_periods=14).mean()
    return x.dropna().copy()

def entry_signal(prev, strategy, adx_threshold=20, rsi_threshold=50):
    trend = prev["EMA20"] > prev["EMA50"] and prev["Close"] > prev["EMA20"]
    if strategy == "V5 EMA 20/50 Trend":
        return trend
    if strategy == "V6 EMA + RSI + MACD + ATR":
        return trend and prev["RSI"] >= 50 and prev["MACDHist"] > 0
    if strategy == "V8 Smart Risk Controls":
        return trend and prev["RSI"] >= 52 and prev["MACDHist"] > 0 and prev["ATR"] > 0
    if strategy == "V9 Trend + Smart Risk":
        # V9 keeps V5's simpler trend entry with smart risk controls.
        return trend and prev["ATR"] > 0
    if strategy == "V10 ADX + Adaptive Risk":
        # V10 fixed filter defaults.
        return (trend and prev["ADX"] >= 20 and prev["RSI"] >= 50 and
                prev["MACDHist"] > 0 and prev["ATR"] > 0)
    if strategy == "V11 ADX + RSI Optimizer":
        # User-configurable trend-strength and momentum thresholds.
        return (trend and prev["ADX"] >= adx_threshold and prev["RSI"] >= rsi_threshold and
                prev["MACDHist"] > 0 and prev["ATR"] > 0)
    return trend and prev["ATR"] > 0

def backtest(data, strategy, initial_cash, risk_pct, rr, fee_pct, atr_mult,
             daily_loss_limit, drawdown_limit, loss_streak_limit, cooldown_days,
             adx_threshold=20, rsi_threshold=50):
    cash = float(initial_cash)
    position = None
    trade_records = []
    equity_records = []
    peak_equity = initial_cash
    daily_start_equity = initial_cash
    current_day = None
    loss_streak = 0
    cooldown_until = None
    stopped_for_drawdown = False
    smart_risk_strategy = strategy in ("V8 Smart Risk Controls", "V9 Trend + Smart Risk",
                                       "V10 ADX + Adaptive Risk", "V11 ADX + RSI Optimizer")

    for i in range(1, len(data)):
        date = data.index[i]
        bar = data.iloc[i]
        prev = data.iloc[i-1]
        day = pd.Timestamp(date).date()

        # Snapshot equity at the start of each new daily bar.
        equity_before = cash if position is None else cash + position["qty"] * float(prev["Close"])
        if day != current_day:
            current_day = day
            daily_start_equity = equity_before

        # Exit evaluation first. If stop and target both touched on same bar,
        # assume stop is hit first (conservative daily OHLC assumption).
        if position is not None:
            stop_hit = float(bar["Low"]) <= position["stop"]
            target_hit = float(bar["High"]) >= position["target"]
            exit_price = None
            exit_reason = None
            if stop_hit:
                exit_price, exit_reason = position["stop"], "Stop loss"
            elif target_hit:
                exit_price, exit_reason = position["target"], "Take profit"

            if exit_price is not None:
                qty = position["qty"]
                gross_pnl = (exit_price - position["entry"]) * qty
                exit_fee = exit_price * qty * fee_pct / 100
                cash += exit_price * qty - exit_fee
                net_pnl = gross_pnl - position["entry_fee"] - exit_fee
                trade_records.append({
                    "Date": date, "Entry date": position["entry_date"],
                    "Entry price": position["entry"], "Exit price": exit_price,
                    "Quantity (BTC)": qty, "Net P/L (USD)": net_pnl,
                    "Outcome": "Win" if net_pnl > 0 else "Loss",
                    "Exit reason": exit_reason
                })
                loss_streak = 0 if net_pnl > 0 else loss_streak + 1
                if smart_risk_strategy and loss_streak >= loss_streak_limit:
                    cooldown_until = pd.Timestamp(date) + pd.Timedelta(days=cooldown_days)
                position = None

        equity = cash if position is None else cash + position["qty"] * float(bar["Close"])
        peak_equity = max(peak_equity, equity)
        drawdown_pct = (equity / peak_equity - 1) * 100 if peak_equity else 0
        daily_change_pct = (equity / daily_start_equity - 1) * 100 if daily_start_equity else 0

        if smart_risk_strategy and drawdown_pct <= -drawdown_limit:
            stopped_for_drawdown = True

        cooldown_active = cooldown_until is not None and pd.Timestamp(date) <= cooldown_until
        risk_controls_allow = (not smart_risk_strategy or
                               (not stopped_for_drawdown and daily_change_pct > -daily_loss_limit and
                                not cooldown_active))

        # Signals use yesterday's completed candle; entry occurs at today's open.
        if position is None and risk_controls_allow and entry_signal(
                prev, strategy, adx_threshold=adx_threshold, rsi_threshold=rsi_threshold):
            entry = float(bar["Open"])
            atr = float(prev["ATR"])
            stop_distance = max(atr * atr_mult, entry * 0.005)
            stop = entry - stop_distance
            target = entry + stop_distance * rr
            equity_for_risk = max(equity, 0)
            effective_risk_pct = risk_pct
            if strategy in ("V9 Trend + Smart Risk", "V10 ADX + Adaptive Risk"):
                # Reduce risk as equity falls from its peak.
                if drawdown_pct <= -6:
                    effective_risk_pct *= 0.25
                elif drawdown_pct <= -3:
                    effective_risk_pct *= 0.50
            if strategy in ("V10 ADX + Adaptive Risk", "V11 ADX + RSI Optimizer"):
                # Scale down exposure when BTC's daily ATR is unusually large.
                atr_pct = (atr / entry * 100) if entry > 0 else 0
                if atr_pct >= 5:
                    effective_risk_pct *= 0.50
                elif atr_pct >= 3.5:
                    effective_risk_pct *= 0.75
            risk_budget = equity_for_risk * effective_risk_pct / 100
            qty_risk = risk_budget / stop_distance if stop_distance > 0 else 0
            # Cap order size so the buy and entry fee can be funded by cash.
            qty_cash = cash / (entry * (1 + fee_pct/100)) if entry > 0 else 0
            qty = min(qty_risk, qty_cash)
            if qty > 0:
                entry_fee = entry * qty * fee_pct / 100
                cash -= entry * qty + entry_fee
                position = {"qty": qty, "entry": entry, "entry_date": date,
                            "stop": stop, "target": target, "entry_fee": entry_fee}
                equity = cash + entry * qty

        if position is not None:
            equity = cash + position["qty"] * float(bar["Close"])
        else:
            equity = cash
        peak_equity = max(peak_equity, equity)
        drawdown_pct = (equity / peak_equity - 1) * 100 if peak_equity else 0
        equity_records.append({"Date": date, "Equity": equity, "Drawdown (%)": drawdown_pct})

    # Close open position at final bar close; mark the trade as end-of-test.
    if position is not None:
        last_date = data.index[-1]
        exit_price = float(data.iloc[-1]["Close"])
        qty = position["qty"]
        gross_pnl = (exit_price - position["entry"]) * qty
        exit_fee = exit_price * qty * fee_pct / 100
        cash += exit_price * qty - exit_fee
        net_pnl = gross_pnl - position["entry_fee"] - exit_fee
        trade_records.append({
            "Date": last_date, "Entry date": position["entry_date"],
            "Entry price": position["entry"], "Exit price": exit_price,
            "Quantity (BTC)": qty, "Net P/L (USD)": net_pnl,
            "Outcome": "Win" if net_pnl > 0 else "Loss",
            "Exit reason": "End of test"
        })

    trades = pd.DataFrame(trade_records)
    curve = pd.DataFrame(equity_records)
    final_equity = float(cash)
    n = len(trades)
    wins = int((trades["Net P/L (USD)"] > 0).sum()) if n else 0
    losses = int((trades["Net P/L (USD)"] <= 0).sum()) if n else 0
    gross_profit = float(trades.loc[trades["Net P/L (USD)"] > 0, "Net P/L (USD)"].sum()) if n else 0.0
    gross_loss = abs(float(trades.loc[trades["Net P/L (USD)"] <= 0, "Net P/L (USD)"].sum())) if n else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (np.inf if gross_profit > 0 else 0.0)
    max_dd = float(curve["Drawdown (%)"].min()) if not curve.empty else 0.0

    return {
        "Final balance": final_equity, "Net P/L": final_equity-initial_cash,
        "Return (%)": (final_equity/initial_cash-1)*100 if initial_cash else 0,
        "Closed trades": n, "Win rate (%)": wins/n*100 if n else 0,
        "Max drawdown (%)": max_dd, "Profit factor": profit_factor,
        "Wins": wins, "Losses": losses, "trades": trades, "equity": curve
    }

with st.sidebar:
    st.header("Backtest settings")
    period = st.selectbox("Historical period", ["1y", "2y", "5y", "max"], index=2)
    initial_cash = st.number_input("Starting balance (USD)", min_value=10.0, max_value=1000000.0, value=100.0, step=10.0)
    risk_pct = st.slider("Risk per trade (%)", 0.25, 3.0, 1.0, 0.25)
    atr_mult = st.slider("ATR stop multiplier", 1.0, 4.0, 2.0, 0.25)
    rr = st.slider("Take-profit risk/reward", 1.0, 4.0, 2.0, 0.25)
    fee_pct = st.number_input("Trading fee per side (%)", 0.0, 1.0, 0.1, 0.01)
    st.subheader("V8 / V9 / V10 risk controls")
    daily_loss_limit = st.slider("Daily loss limit (%)", 0.5, 10.0, 3.0, 0.5)
    drawdown_limit = st.slider("Drawdown shutdown (%)", 5.0, 40.0, 15.0, 1.0)
    loss_streak_limit = st.slider("Loss streak before cooldown", 2, 6, 3)
    cooldown_days = st.slider("Cooldown days", 1, 10, 3)
    st.subheader("V11 signal filters")
    adx_threshold = st.slider("V11 ADX threshold", 10, 35, 20, 1)
    rsi_threshold = st.slider("V11 RSI confirmation", 45, 60, 50, 1)

raw = load_data(period)
if raw.empty:
    st.error("BTC historical data could not be loaded. Refresh the app and try again.")
    st.stop()

data = add_indicators(raw)
latest = data.iloc[-1]
cols = st.columns(4)
cols[0].metric("BTC Price (USD)", f"${latest['Close']:,.2f}")
cols[1].metric("RSI 14", f"{latest['RSI']:.2f}")
cols[2].metric("EMA 20", f"${latest['EMA20']:,.2f}")
cols[3].metric("EMA 50", f"${latest['EMA50']:,.2f}")

latest_signal = "HOLD"
if entry_signal(latest, "V11 ADX + RSI Optimizer",
                adx_threshold=adx_threshold, rsi_threshold=rsi_threshold):
    latest_signal = "BUY filter met (demo signal)"
elif latest["EMA20"] < latest["EMA50"] and latest["RSI"] < 48 and latest["MACDHist"] < 0:
    latest_signal = "SELL / AVOID LONG"
st.subheader("🤖 Current V10 signal")
st.info(f"**{latest_signal}** — uses the latest completed daily candle; does not place orders.")

strategies = ["V5 EMA 20/50 Trend", "V6 EMA + RSI + MACD + ATR",
               "V8 Smart Risk Controls", "V9 Trend + Smart Risk",
               "V10 ADX + Adaptive Risk", "V11 ADX + RSI Optimizer"]
results = {}
for strategy in strategies:
    results[strategy] = backtest(data, strategy, initial_cash, risk_pct, rr, fee_pct,
                                 atr_mult, daily_loss_limit, drawdown_limit,
                                 loss_streak_limit, cooldown_days,
                                 adx_threshold=adx_threshold, rsi_threshold=rsi_threshold)

st.subheader("Strategy comparison")
summary = pd.DataFrame([{k: v for k, v in result.items() if k not in ("trades", "equity")}
                        for result in results.values()], index=strategies)
summary.index.name = "Strategy"
st.dataframe(summary.style.format({
    "Final balance": "${:,.2f}", "Net P/L": "${:,.2f}",
    "Return (%)": "{:.2f}%", "Win rate (%)": "{:.2f}%",
    "Max drawdown (%)": "{:.2f}%", "Profit factor": "{:.2f}"
}), use_container_width=True)

st.subheader("Equity curve")
curve_series = {}
for name, result in results.items():
    if not result["equity"].empty:
        curve_series[name] = result["equity"].set_index("Date")["Equity"]
st.line_chart(pd.DataFrame(curve_series), use_container_width=True)

selected = st.selectbox("Trade history", strategies, index=5)
selected_trades = results[selected]["trades"]
st.subheader(f"{selected} — closed trades")
if selected_trades.empty:
    st.warning("No closed trades under these settings.")
else:
    st.dataframe(selected_trades, use_container_width=True)
    st.download_button("Download trade history CSV", selected_trades.to_csv(index=False),
                       "btc_v11_trade_history.csv", "text/csv")

st.subheader("BTC price and indicators")
st.line_chart(data[["Close", "EMA20", "EMA50"]], use_container_width=True)
st.line_chart(data[["RSI"]], use_container_width=True)
st.caption("Backtest assumptions: indicators from prior completed candle, entry at next open, intraday stop/target via daily High/Low; when both touch, stop is assumed first. Fees included at entry and exit. V8/V9/V10/V11 controls are simulated. V9 onward reduces risk after 3%/6% drawdown thresholds; V10/V11 apply ATR volatility scaling. V11 uses configurable ADX and RSI thresholds. No future profit is guaranteed.")
