import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="BTC AI Trading Assistant V2", page_icon="₿", layout="wide")

# Session state
defaults = {
    "demo_balance": 100.0,
    "demo_position": None,
    "demo_history": [],
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.title("₿ BTC AI Trading Assistant — Version 2")
st.caption("Technical indicators and demo-only virtual trading. No real exchange orders.")

with st.sidebar:
    st.header("Dashboard Controls")
    refresh = st.button("🔄 Refresh market data", use_container_width=True)
    st.caption("Data provider: Yahoo Finance (BTC-USD)")
    st.caption("Prices may be delayed; refresh manually.")

@st.cache_data(ttl=60)
def load_market_data():
    return yf.download(
        "BTC-USD", period="6mo", interval="1d",
        auto_adjust=True, multi_level_index=False
    )

try:
    data = load_market_data()
    if refresh:
        load_market_data.clear()
        data = load_market_data()
except Exception as exc:
    st.error(f"Market data error: {exc}")
    st.stop()

if data.empty:
    st.error("Unable to retrieve Bitcoin market data. Please refresh later.")
    st.stop()

close_prices = data["Close"]
if isinstance(close_prices, pd.DataFrame):
    close_prices = close_prices.iloc[:, 0]
close_prices = pd.to_numeric(close_prices.squeeze(), errors="coerce").dropna()

if close_prices.empty or len(close_prices) < 50:
    st.error("Not enough market data to calculate the indicators.")
    st.stop()

ema20 = close_prices.ewm(span=20, adjust=False).mean()
ema50 = close_prices.ewm(span=50, adjust=False).mean()
delta = close_prices.diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
rs = avg_gain / avg_loss.replace(0, pd.NA)
rsi = 100 - (100 / (1 + rs))
rsi = rsi.fillna(50)

price = float(close_prices.iloc[-1])
current_rsi = float(rsi.iloc[-1])
current_ema20 = float(ema20.iloc[-1])
current_ema50 = float(ema50.iloc[-1])

# Rule-based signal, not machine-learning AI
if current_ema20 > current_ema50 and 50 <= current_rsi < 70:
    signal = "BUY"
    signal_note = "EMA20 is above EMA50 and RSI is in a positive range."
elif current_ema20 < current_ema50 and current_rsi < 50:
    signal = "SELL"
    signal_note = "EMA20 is below EMA50 and RSI is below 50."
else:
    signal = "HOLD"
    signal_note = "The indicator conditions do not agree on a clear entry."

st.subheader("Market Dashboard")
m1, m2, m3, m4 = st.columns(4)
m1.metric("BTC Price (latest daily close)", f"${price:,.2f}")
m2.metric("RSI 14", f"{current_rsi:.2f}")
m3.metric("EMA 20", f"${current_ema20:,.2f}")
m4.metric("EMA 50", f"${current_ema50:,.2f}")

st.subheader("🤖 Trading Signal")
if signal == "BUY":
    st.success(f"Signal: {signal} — {signal_note}")
elif signal == "SELL":
    st.error(f"Signal: {signal} — {signal_note}")
else:
    st.warning(f"Signal: {signal} — {signal_note}")
st.caption("Signals are rule-based indicators and are not financial advice.")

# Price plot
st.subheader("Bitcoin Price + EMA")
price_fig = go.Figure()
price_fig.add_trace(go.Scatter(x=close_prices.index, y=close_prices, name="BTC Price", mode="lines"))
price_fig.add_trace(go.Scatter(x=ema20.index, y=ema20, name="EMA 20", mode="lines"))
price_fig.add_trace(go.Scatter(x=ema50.index, y=ema50, name="EMA 50", mode="lines"))
price_fig.update_layout(height=420, hovermode="x unified", yaxis_tickprefix="$")
st.plotly_chart(price_fig, use_container_width=True)

st.subheader("RSI 14")
rsi_fig = go.Figure()
rsi_fig.add_trace(go.Scatter(x=rsi.index, y=rsi, name="RSI 14", mode="lines"))
rsi_fig.add_hline(y=70, line_dash="dash", annotation_text="Overbought 70")
rsi_fig.add_hline(y=30, line_dash="dash", annotation_text="Oversold 30")
rsi_fig.update_layout(height=260, yaxis_range=[0, 100], hovermode="x unified")
st.plotly_chart(rsi_fig, use_container_width=True)

# Simulator and automatic SL/TP checks
st.header("💰 Virtual Trading Simulator")
st.info("Demo account only. This does not connect to Binance and uses no real money.")

position = st.session_state.demo_position
if position is not None:
    exit_reason = None
    if price <= position["stop_loss"]:
        exit_reason = "Stop Loss"
    elif price >= position["take_profit"]:
        exit_reason = "Take Profit"

    if exit_reason:
        proceeds = position["quantity"] * price
        profit = proceeds - position["invested"]
        st.session_state.demo_balance += proceeds
        st.session_state.demo_history.append({
            "Type": "AUTO SELL", "Entry Price": position["entry_price"],
            "Exit Price": price, "Quantity BTC": position["quantity"],
            "Invested USD": position["invested"], "Profit/Loss USD": profit,
            "Reason": exit_reason
        })
        st.session_state.demo_position = None
        st.success(f"{exit_reason} triggered. Demo P/L: ${profit:.2f}")
        st.rerun()

position = st.session_state.demo_position
if position is None:
    equity = st.session_state.demo_balance
    unrealized = 0.0
else:
    market_value = position["quantity"] * price
    equity = st.session_state.demo_balance + market_value
    unrealized = market_value - position["invested"]

a, b, c = st.columns(3)
a.metric("Demo Cash Balance", f"${st.session_state.demo_balance:.2f}")
b.metric("Account Equity", f"${equity:.2f}")
c.metric("Unrealized P/L", f"${unrealized:.2f}")

# Win rate and statistics
history = pd.DataFrame(st.session_state.demo_history)
total_trades = len(history)
wins = int((history["Profit/Loss USD"] > 0).sum()) if total_trades else 0
losses = int((history["Profit/Loss USD"] < 0).sum()) if total_trades else 0
win_rate = (wins / total_trades * 100) if total_trades else 0.0
realized_total = float(history["Profit/Loss USD"].sum()) if total_trades else 0.0

s1, s2, s3, s4 = st.columns(4)
s1.metric("Closed Trades", total_trades)
s2.metric("Winning Trades", wins)
s3.metric("Losing Trades", losses)
s4.metric("Win Rate", f"{win_rate:.1f}%")

st.subheader("Virtual Buy / Sell")
if position is None:
    balance_limit = max(1.0, float(st.session_state.demo_balance))
    trade_amount = st.number_input(
        "Amount to invest (USD)", min_value=1.0,
        max_value=balance_limit, value=min(10.0, balance_limit), step=1.0
    )
    stop_pct = st.slider("Stop Loss (%)", 1, 20, 5)
    target_pct = st.slider("Take Profit (%)", 1, 50, 10)

    st.caption(
        f"At this price, estimated stop level: ${price * (1-stop_pct/100):,.2f}; "
        f"take-profit level: ${price * (1+target_pct/100):,.2f}."
    )

    if st.button("🟢 BUY BTC (Virtual)", type="primary"):
        if trade_amount <= st.session_state.demo_balance:
            qty = trade_amount / price
            st.session_state.demo_position = {
                "entry_price": price,
                "quantity": qty,
                "invested": trade_amount,
                "stop_loss": price * (1 - stop_pct / 100),
                "take_profit": price * (1 + target_pct / 100),
            }
            st.session_state.demo_balance -= trade_amount
            st.success(f"Virtual BUY opened at ${price:,.2f}. Quantity: {qty:.8f} BTC")
            st.rerun()
        else:
            st.error("Insufficient demo balance.")
else:
    st.markdown("### Open Virtual Position")
    st.write(f"Entry price: **${position['entry_price']:,.2f}**")
    st.write(f"BTC quantity: **{position['quantity']:.8f} BTC**")
    st.write(f"Invested: **${position['invested']:.2f}**")
    st.write(f"Stop Loss: **${position['stop_loss']:,.2f}**")
    st.write(f"Take Profit: **${position['take_profit']:,.2f}**")
    st.write(f"Current estimated P/L: **${unrealized:.2f}**")
    if st.button("🔴 SELL BTC (Virtual)"):
        proceeds = position["quantity"] * price
        profit = proceeds - position["invested"]
        st.session_state.demo_balance += proceeds
        st.session_state.demo_history.append({
            "Type": "MANUAL SELL", "Entry Price": position["entry_price"],
            "Exit Price": price, "Quantity BTC": position["quantity"],
            "Invested USD": position["invested"], "Profit/Loss USD": profit,
            "Reason": "Manual"
        })
        st.session_state.demo_position = None
        st.success(f"Virtual position closed. Demo P/L: ${profit:.2f}")
        st.rerun()

st.subheader("📊 Virtual Trade History")
history = pd.DataFrame(st.session_state.demo_history)
if not history.empty:
    st.dataframe(history, use_container_width=True)
    st.metric("Total Realized Demo P/L", f"${history['Profit/Loss USD'].sum():.2f}")

    # Cumulative realized P/L chart
    history["Trade Number"] = range(1, len(history) + 1)
    history["Cumulative P/L"] = history["Profit/Loss USD"].cumsum()
    pnl_fig = go.Figure()
    pnl_fig.add_trace(go.Scatter(
        x=history["Trade Number"], y=history["Cumulative P/L"],
        name="Cumulative P/L", mode="lines+markers"
    ))
    pnl_fig.add_hline(y=0, line_dash="dash")
    pnl_fig.update_layout(height=300, xaxis_title="Closed Trade", yaxis_title="Cumulative P/L (USD)")
    st.plotly_chart(pnl_fig, use_container_width=True)
else:
    st.write("No virtual trades completed yet.")

st.warning(
    "Simulation notes: Yahoo Finance daily data may be delayed. Stop Loss/Take Profit "
    "checks run only when the app refreshes and only against the latest daily close. "
    "They are not tick-level automatic orders. Demo session history can reset on app restart."
)

st.subheader("Market Information")
st.dataframe(data.tail(5), use_container_width=True)
