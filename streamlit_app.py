import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="BTC AI Trading Assistant V3", page_icon="₿", layout="wide")

# Demo state
defaults = {"demo_balance": 100.0, "demo_position": None, "demo_history": []}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.title("₿ BTC AI Trading Assistant — Version 3")
st.caption("Expanded technical analysis and virtual trading. Demo only — no exchange orders.")

with st.sidebar:
    st.header("Dashboard Controls")
    refresh = st.button("🔄 Refresh market data", use_container_width=True)
    st.caption("Provider: Yahoo Finance (BTC-USD)")
    st.caption("Daily prices can be delayed.")
    st.divider()
    st.subheader("Signal settings")
    rsi_period = st.selectbox("RSI period", [14, 21], index=0)
    sr_period = st.slider("Support/resistance lookback (days)", 10, 60, 30)

@st.cache_data(ttl=60)
def load_market_data():
    return yf.download("BTC-USD", period="1y", interval="1d",
                       auto_adjust=True, multi_level_index=False)

try:
    data = load_market_data()
    if refresh:
        load_market_data.clear()
        data = load_market_data()
except Exception as exc:
    st.error(f"Market data error: {exc}")
    st.stop()

if data.empty:
    st.error("No market data returned. Please refresh later.")
    st.stop()

close = data["Close"]
if isinstance(close, pd.DataFrame):
    close = close.iloc[:, 0]
close = pd.to_numeric(close.squeeze(), errors="coerce").dropna()
high = data["High"]
low = data["Low"]
if isinstance(high, pd.DataFrame): high = high.iloc[:, 0]
if isinstance(low, pd.DataFrame): low = low.iloc[:, 0]
high = pd.to_numeric(high.squeeze(), errors="coerce").reindex(close.index)
low = pd.to_numeric(low.squeeze(), errors="coerce").reindex(close.index)

if len(close) < 60:
    st.error("Not enough daily data for analysis.")
    st.stop()

ema20 = close.ewm(span=20, adjust=False).mean()
ema50 = close.ewm(span=50, adjust=False).mean()

delta = close.diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.ewm(alpha=1/rsi_period, min_periods=rsi_period, adjust=False).mean()
avg_loss = loss.ewm(alpha=1/rsi_period, min_periods=rsi_period, adjust=False).mean()
rs = avg_gain / avg_loss.replace(0, float("nan"))
rsi = (100 - (100 / (1 + rs))).fillna(50)

macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
macd_signal = macd_line.ewm(span=9, adjust=False).mean()
macd_hist = macd_line - macd_signal

price = float(close.iloc[-1])
rsi_now = float(rsi.iloc[-1])
ema20_now = float(ema20.iloc[-1])
ema50_now = float(ema50.iloc[-1])
macd_now = float(macd_line.iloc[-1])
macd_sig_now = float(macd_signal.iloc[-1])
hist_now = float(macd_hist.iloc[-1])

support = float(low.tail(sr_period).min())
resistance = float(high.tail(sr_period).max())

# Transparent weighted rule-based signal (not machine-learning AI)
score = 0
reasons = []
if ema20_now > ema50_now:
    score += 1
    reasons.append("EMA20 is above EMA50 (bullish trend)")
else:
    score -= 1
    reasons.append("EMA20 is below EMA50 (bearish trend)")
if rsi_now >= 55:
    score += 1
    reasons.append(f"RSI {rsi_now:.1f} is above 55 (positive momentum)")
elif rsi_now <= 45:
    score -= 1
    reasons.append(f"RSI {rsi_now:.1f} is below 45 (negative momentum)")
else:
    reasons.append(f"RSI {rsi_now:.1f} is in the neutral zone")
if hist_now > 0:
    score += 1
    reasons.append("MACD histogram is positive")
else:
    score -= 1
    reasons.append("MACD histogram is negative")

if score >= 2:
    signal = "BUY"
    signal_note = "Several indicators lean bullish."
elif score <= -2:
    signal = "SELL"
    signal_note = "Several indicators lean bearish."
else:
    signal = "HOLD"
    signal_note = "Indicators are mixed; wait for clearer alignment."

st.subheader("Market Dashboard")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("BTC latest daily close", f"${price:,.2f}")
c2.metric(f"RSI {rsi_period}", f"{rsi_now:.2f}")
c3.metric("EMA 20", f"${ema20_now:,.2f}")
c4.metric("EMA 50", f"${ema50_now:,.2f}")
c5.metric("MACD histogram", f"${hist_now:,.2f}")

st.subheader("🤖 Trading Signal")
if signal == "BUY":
    st.success(f"Signal: {signal} — {signal_note}")
elif signal == "SELL":
    st.error(f"Signal: {signal} — {signal_note}")
else:
    st.warning(f"Signal: {signal} — {signal_note}")
st.write("**Analysis reasons**")
for reason in reasons:
    st.write(f"• {reason}")
st.caption("This is a transparent rule-based indicator, not predictive AI or financial advice.")

st.subheader("BTC Price, EMA 20 & EMA 50")
fig = go.Figure()
fig.add_trace(go.Scatter(x=close.index, y=close, name="BTC Price"))
fig.add_trace(go.Scatter(x=ema20.index, y=ema20, name="EMA 20"))
fig.add_trace(go.Scatter(x=ema50.index, y=ema50, name="EMA 50"))
fig.add_hline(y=support, line_dash="dot", annotation_text="Support (lookback low)")
fig.add_hline(y=resistance, line_dash="dot", annotation_text="Resistance (lookback high)")
fig.update_layout(height=430, hovermode="x unified", yaxis_tickprefix="$")
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader(f"RSI {rsi_period}")
    rf = go.Figure()
    rf.add_trace(go.Scatter(x=rsi.index, y=rsi, name="RSI"))
    rf.add_hline(y=70, line_dash="dash", annotation_text="Overbought 70")
    rf.add_hline(y=30, line_dash="dash", annotation_text="Oversold 30")
    rf.update_layout(height=280, yaxis_range=[0, 100])
    st.plotly_chart(rf, use_container_width=True)
with right:
    st.subheader("MACD")
    mf = go.Figure()
    mf.add_trace(go.Scatter(x=macd_line.index, y=macd_line, name="MACD"))
    mf.add_trace(go.Scatter(x=macd_signal.index, y=macd_signal, name="Signal"))
    mf.add_trace(go.Bar(x=macd_hist.index, y=macd_hist, name="Histogram"))
    mf.update_layout(height=280, hovermode="x unified")
    st.plotly_chart(mf, use_container_width=True)

st.subheader("📍 Support & Resistance")
s1, s2, s3 = st.columns(3)
s1.metric("Support estimate", f"${support:,.2f}")
s2.metric("Latest close", f"${price:,.2f}")
s3.metric("Resistance estimate", f"${resistance:,.2f}")
st.caption(f"Levels use the lowest low and highest high over the last {sr_period} daily candles; they are estimates.")

st.header("💰 Virtual Trading Simulator")
st.info("Demo only. This app does not connect to Binance or place real orders.")
position = st.session_state.demo_position

# Evaluate stop loss/take profit only at latest daily close
if position is not None:
    exit_reason = None
    if price <= position["stop_loss"]:
        exit_reason = "Stop Loss"
    elif price >= position["take_profit"]:
        exit_reason = "Take Profit"
    if exit_reason:
        proceeds = position["quantity"] * price
        pnl = proceeds - position["invested"]
        st.session_state.demo_balance += proceeds
        st.session_state.demo_history.append({
            "Type": "AUTO SELL", "Entry Price": position["entry_price"],
            "Exit Price": price, "Quantity BTC": position["quantity"],
            "Invested USD": position["invested"], "Profit/Loss USD": pnl,
            "Reason": exit_reason, "Date": str(close.index[-1])
        })
        st.session_state.demo_position = None
        st.warning(f"{exit_reason} was triggered at the latest daily close. Demo P/L: ${pnl:.2f}")
        st.rerun()

position = st.session_state.demo_position
if position is None:
    equity = float(st.session_state.demo_balance)
    unrealized = 0.0
else:
    market_value = position["quantity"] * price
    equity = float(st.session_state.demo_balance) + market_value
    unrealized = market_value - position["invested"]

m1, m2, m3 = st.columns(3)
m1.metric("Demo Cash Balance", f"${st.session_state.demo_balance:.2f}")
m2.metric("Account Equity", f"${equity:.2f}")
m3.metric("Unrealized P/L", f"${unrealized:.2f}")

history = pd.DataFrame(st.session_state.demo_history)
count = len(history)
wins = int((history["Profit/Loss USD"] > 0).sum()) if count else 0
losses = int((history["Profit/Loss USD"] < 0).sum()) if count else 0
win_rate = (wins / count * 100) if count else 0.0
realized = float(history["Profit/Loss USD"].sum()) if count else 0.0
stats = st.columns(4)
stats[0].metric("Closed Trades", count)
stats[1].metric("Winning Trades", wins)
stats[2].metric("Losing Trades", losses)
stats[3].metric("Win Rate", f"{win_rate:.1f}%")
st.metric("Total Realized Demo P/L", f"${realized:.2f}")

if position is None:
    max_amount = max(1.0, float(st.session_state.demo_balance))
    amount = st.number_input("Amount to invest (USD)", min_value=1.0,
                             max_value=max_amount, value=min(10.0, max_amount), step=1.0)
    stop_pct = st.slider("Stop Loss (%)", 1, 20, 5)
    target_pct = st.slider("Take Profit (%)", 1, 50, 10)
    st.caption(f"Estimated stop: ${price*(1-stop_pct/100):,.2f} | Take profit: ${price*(1+target_pct/100):,.2f}")
    if st.button("🟢 BUY BTC (Virtual)", disabled=amount > st.session_state.demo_balance):
        qty = amount / price
        st.session_state.demo_balance -= amount
        st.session_state.demo_position = {
            "entry_price": price, "quantity": qty, "invested": amount,
            "stop_loss": price*(1-stop_pct/100), "take_profit": price*(1+target_pct/100)
        }
        st.success(f"Virtual position opened: {qty:.8f} BTC.")
        st.rerun()
else:
    st.write(f"**Open virtual position** | Entry: ${position['entry_price']:,.2f} | Quantity: {position['quantity']:.8f} BTC | Invested: ${position['invested']:.2f}")
    st.write(f"Stop Loss: ${position['stop_loss']:,.2f} | Take Profit: ${position['take_profit']:,.2f}")
    st.write(f"Estimated current P/L: ${unrealized:.2f}")
    if st.button("🔴 SELL BTC (Virtual) — Close Position"):
        proceeds = position["quantity"] * price
        pnl = proceeds - position["invested"]
        st.session_state.demo_balance += proceeds
        st.session_state.demo_history.append({
            "Type": "MANUAL SELL", "Entry Price": position["entry_price"],
            "Exit Price": price, "Quantity BTC": position["quantity"],
            "Invested USD": position["invested"], "Profit/Loss USD": pnl,
            "Reason": "Manual close", "Date": str(close.index[-1])
        })
        st.session_state.demo_position = None
        st.success(f"Virtual position closed. Demo P/L: ${pnl:.2f}")
        st.rerun()

st.subheader("📊 Virtual Trade History")
if not history.empty:
    st.dataframe(history, use_container_width=True)
    st.download_button("Download trade history CSV", history.to_csv(index=False),
                       file_name="btc_virtual_trade_history.csv", mime="text/csv")
    equity_curve = [100.0]
    for pnl in history["Profit/Loss USD"].tolist():
        equity_curve.append(equity_curve[-1] + float(pnl))
    ec = go.Figure()
    ec.add_trace(go.Scatter(x=list(range(len(equity_curve))), y=equity_curve,
                            mode="lines+markers", name="Demo equity from closed trades"))
    ec.update_layout(title="Demo Equity Curve", xaxis_title="Closed trade count",
                     yaxis_title="USD", height=300)
    st.plotly_chart(ec, use_container_width=True)
else:
    st.write("No virtual trades completed yet.")

st.warning("Simulator checks stop-loss/take-profit only against the latest daily close when the app refreshes. No tick-level execution. Session history may reset after app restart.")
