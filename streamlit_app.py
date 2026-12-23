import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(page_title="BTC AI Trading Assistant V4", page_icon="₿", layout="wide")
st.title("₿ BTC AI Trading Assistant — Version 4")
st.caption("Historical backtesting • Risk-based position sizing • Trade report • Demo-only")

st.warning(
    "This is an educational, rule-based backtest using historical BTC-USD data. "
    "It is not a prediction, financial advice, or connected to Binance. "
    "Trades are simulated at daily closing prices; real execution, slippage, and intraday stop/target fills may differ."
)

with st.sidebar:
    st.header("Backtest settings")
    period = st.selectbox("Historical period", ["1y", "2y", "5y", "max"], index=1)
    starting_cash = st.number_input("Starting balance (USD)", min_value=10.0, max_value=1000000.0, value=100.0, step=10.0)
    risk_pct = st.slider("Risk per trade (%)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
    stop_pct = st.slider("Stop-loss distance (%)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
    reward_risk = st.slider("Take-profit risk/reward", min_value=1.0, max_value=5.0, value=2.0, step=0.5)
    fee_pct = st.number_input("Trading fee per side (%)", min_value=0.0, max_value=2.0, value=0.1, step=0.05)
    rsi_period = st.selectbox("RSI period", [14, 21], index=0)
    fetch = st.button("Load data and run backtest", type="primary")

@st.cache_data(ttl=900)
def load_data(period_value):
    data = yf.download("BTC-USD", period=period_value, interval="1d", auto_adjust=True, progress=False)
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    required = ["Close", "High", "Low"]
    if not all(c in data.columns for c in required):
        return pd.DataFrame()
    data = data[required].dropna().copy()
    data["EMA20"] = data["Close"].ewm(span=20, adjust=False).mean()
    data["EMA50"] = data["Close"].ewm(span=50, adjust=False).mean()
    delta = data["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/rsi_period, min_periods=rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/rsi_period, min_periods=rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))
    data["RSI"] = data["RSI"].fillna(50)
    exp12 = data["Close"].ewm(span=12, adjust=False).mean()
    exp26 = data["Close"].ewm(span=26, adjust=False).mean()
    data["MACD"] = exp12 - exp26
    data["MACD_signal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACD_hist"] = data["MACD"] - data["MACD_signal"]
    # Signals formed from each day's close; the simulator uses them on the following day's close.
    data["Entry_signal"] = (
        (data["EMA20"] > data["EMA50"]) &
        (data["RSI"].between(40, 70)) &
        (data["MACD_hist"] > 0)
    )
    data["Exit_signal"] = (
        (data["EMA20"] < data["EMA50"]) |
        (data["RSI"] >= 75) |
        (data["MACD_hist"] < 0)
    )
    return data

def run_backtest(data, cash_start, risk_percent, stop_percent, rr, fee_percent):
    cash = float(cash_start)
    units = 0.0
    entry_price = 0.0
    stop_price = 0.0
    target_price = 0.0
    entry_date = None
    entry_fee = 0.0
    risk_dollars = 0.0
    trades = []
    curve = []
    fee_rate = fee_percent / 100.0
    stop_rate = stop_percent / 100.0

    for i in range(1, len(data)):
        row = data.iloc[i]
        prior = data.iloc[i-1]
        price = float(row["Close"])
        date = data.index[i]

        # Existing position: close on a prior-day exit signal or close-based stop/target.
        if units > 0:
            exit_reason = None
            if price <= stop_price:
                exit_reason = "Stop-loss (daily close)"
            elif price >= target_price:
                exit_reason = "Take-profit (daily close)"
            elif bool(prior["Exit_signal"]):
                exit_reason = "Strategy exit"

            if exit_reason:
                gross = units * price
                exit_fee = gross * fee_rate
                cash += gross - exit_fee
                net_pnl = (price - entry_price) * units - entry_fee - exit_fee
                trades.append({
                    "Entry date": entry_date, "Exit date": date,
                    "Entry price": entry_price, "Exit price": price,
                    "Units (BTC)": units, "Stop price": stop_price,
                    "Target price": target_price, "Exit reason": exit_reason,
                    "Net P&L (USD)": net_pnl,
                    "Return (%)": (net_pnl / max(risk_dollars, 0.000001)) * 100
                })
                units = 0.0
                entry_price = 0.0
                entry_fee = 0.0
                risk_dollars = 0.0

        # Entry at today's close based on yesterday's completed signal.
        if units == 0 and bool(prior["Entry_signal"]):
            stop_price = price * (1 - stop_rate)
            target_price = price * (1 + stop_rate * rr)
            risk_cash = cash * (risk_percent / 100.0)
            risk_per_unit = price - stop_price
            sized_units = risk_cash / risk_per_unit if risk_per_unit > 0 else 0.0
            # Keep position affordable, reserving enough cash for buy fee.
            max_units = cash / (price * (1 + fee_rate))
            units = min(sized_units, max_units)
            if units > 0:
                entry_price = price
                entry_date = date
                gross_buy = units * price
                entry_fee = gross_buy * fee_rate
                cash -= gross_buy + entry_fee
                risk_dollars = risk_cash
            else:
                units = 0.0

        equity = cash + units * price
        curve.append({"Date": date, "Equity": equity, "BTC close": price})

    # Close any open position at the last available close for a complete report.
    if units > 0:
        last_price = float(data.iloc[-1]["Close"])
        last_date = data.index[-1]
        gross = units * last_price
        exit_fee = gross * fee_rate
        cash += gross - exit_fee
        net_pnl = (last_price - entry_price) * units - entry_fee - exit_fee
        trades.append({
            "Entry date": entry_date, "Exit date": last_date,
            "Entry price": entry_price, "Exit price": last_price,
            "Units (BTC)": units, "Stop price": stop_price,
            "Target price": target_price, "Exit reason": "End of test",
            "Net P&L (USD)": net_pnl,
            "Return (%)": (net_pnl / max(risk_dollars, 0.000001)) * 100
        })
        if curve:
            curve[-1]["Equity"] = cash

    trades_df = pd.DataFrame(trades)
    curve_df = pd.DataFrame(curve)
    if not curve_df.empty:
        curve_df["Date"] = pd.to_datetime(curve_df["Date"])
        curve_df = curve_df.set_index("Date")
        curve_df["Peak"] = curve_df["Equity"].cummax()
        curve_df["Drawdown (%)"] = (curve_df["Equity"] / curve_df["Peak"] - 1) * 100
    return cash, trades_df, curve_df

if fetch or "bt_data" not in st.session_state:
    with st.spinner("Downloading Bitcoin historical data and calculating indicators..."):
        st.session_state.bt_data = load_data(period)

data = st.session_state.get("bt_data", pd.DataFrame())
if data.empty:
    st.error("Could not load Bitcoin data. Check your internet connection and tap the button again.")
    st.stop()

st.subheader("Market dashboard")
latest = data.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest BTC close", f"${latest['Close']:,.2f}")
c2.metric(f"RSI {rsi_period}", f"{latest['RSI']:.2f}")
c3.metric("EMA 20", f"${latest['EMA20']:,.2f}")
c4.metric("EMA 50", f"${latest['EMA50']:,.2f}")

st.line_chart(data[["Close", "EMA20", "EMA50"]], use_container_width=True)
with st.expander("Strategy rules used"):
    st.markdown("""
    **Entry:** EMA 20 above EMA 50, RSI between 40 and 70, and MACD histogram positive.

    **Exit:** EMA 20 below EMA 50, RSI at least 75, or MACD histogram negative.

    **Risk sizing:** quantity is calculated so the planned stop distance risks the selected percentage of the current cash balance, subject to available cash.

    Signals are calculated after a daily candle closes and used on the next daily close. Stop-loss and take-profit are checked against closing prices only.
    """)

final_balance, trades_df, curve_df = run_backtest(data, starting_cash, risk_pct, stop_pct, reward_risk, fee_pct)
total_return = (final_balance / starting_cash - 1) * 100
n_trades = len(trades_df)
wins = int((trades_df["Net P&L (USD)"] > 0).sum()) if n_trades else 0
losses = int((trades_df["Net P&L (USD)"] <= 0).sum()) if n_trades else 0
win_rate = wins / n_trades * 100 if n_trades else 0.0
max_drawdown = float(curve_df["Drawdown (%)"].min()) if not curve_df.empty else 0.0
net_profit = final_balance - starting_cash

st.subheader("Historical backtest results")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Final balance", f"${final_balance:,.2f}")
m2.metric("Net profit/loss", f"${net_profit:,.2f}", f"{total_return:.2f}%")
m3.metric("Closed trades", str(n_trades))
m4.metric("Win rate", f"{win_rate:.1f}%")
m5.metric("Max drawdown", f"{max_drawdown:.2f}%")

st.write("**Equity curve**")
if not curve_df.empty:
    st.line_chart(curve_df[["Equity"]], use_container_width=True)
    st.write("**Drawdown**")
    st.line_chart(curve_df[["Drawdown (%)"]], use_container_width=True)

if n_trades:
    avg_win = trades_df.loc[trades_df["Net P&L (USD)"] > 0, "Net P&L (USD)"].mean()
    avg_loss = trades_df.loc[trades_df["Net P&L (USD)"] <= 0, "Net P&L (USD)"].mean()
    profit_factor = (
        trades_df.loc[trades_df["Net P&L (USD)"] > 0, "Net P&L (USD)"].sum() /
        abs(trades_df.loc[trades_df["Net P&L (USD)"] <= 0, "Net P&L (USD)"].sum())
        if (trades_df["Net P&L (USD)"] <= 0).any() and
        abs(trades_df.loc[trades_df["Net P&L (USD)"] <= 0, "Net P&L (USD)"].sum()) > 0
        else np.nan
    )
    a, b, c = st.columns(3)
    a.metric("Average winning trade", f"${avg_win:,.2f}" if pd.notna(avg_win) else "—")
    b.metric("Average losing trade", f"${avg_loss:,.2f}" if pd.notna(avg_loss) else "—")
    c.metric("Profit factor", f"{profit_factor:.2f}" if pd.notna(profit_factor) else "—")
    st.write("**Trade history**")
    st.dataframe(trades_df, use_container_width=True, hide_index=True)
    csv = trades_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download trade history CSV", data=csv, file_name="btc_backtest_trades_v4.csv", mime="text/csv")
else:
    st.info("No trades were triggered for these settings and historical data. Try another period or settings; don't change settings only to chase a positive result.")

st.caption("V4 uses a transparent indicator strategy for learning. Backtest results do not guarantee future performance. Review fees, market risk, and strategy limitations before any real-money decision.")
