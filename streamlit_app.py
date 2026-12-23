import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(page_title="BTC AI Trading Assistant V5", page_icon="₿", layout="wide")
st.title("₿ BTC AI Trading Assistant — Version 5")
st.caption("Strategy comparison • Correct equity/drawdown charts • Buy-and-hold benchmark • Demo only")
st.warning("Educational backtesting only. Not financial advice, not predictive, and not connected to Binance. Daily-close simulation may differ from live fills.")

with st.sidebar:
    st.header("Backtest settings")
    period = st.selectbox("Historical period", ["1 year", "2 years", "5 years", "Maximum"], index=2)
    period_map = {"1 year":"1y", "2 years":"2y", "5 years":"5y", "Maximum":"max"}
    starting_balance = st.number_input("Starting balance (USD)", min_value=10.0, max_value=1_000_000.0, value=100.0, step=10.0)
    risk_pct = st.slider("Risk per trade (%)", 0.5, 5.0, 1.0, 0.5)
    stop_pct = st.slider("Stop-loss distance (%)", 1.0, 10.0, 3.0, 0.5)
    rr = st.slider("Take-profit risk/reward", 1.0, 5.0, 2.0, 0.25)
    fee_pct = st.number_input("Trading fee per side (%)", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
    rsi_period = st.selectbox("RSI period", [14, 21], index=0)

@st.cache_data(ttl=900)
def load_data(period_code):
    df = yf.download("BTC-USD", period=period_code, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    needed = ["Close"]
    if "Low" in df.columns and "High" in df.columns:
        needed += ["Low", "High"]
    df = df[needed].dropna().copy()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(rsi_period).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACDSignal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACDHist"] = df["MACD"] - df["MACDSignal"]
    return df

df = load_data(period_map[period])
if df.empty or len(df) < 60:
    st.error("Historical data could not be loaded or is insufficient. Refresh and try again.")
    st.stop()

last = df.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest BTC close", f"${last['Close']:,.2f}")
c2.metric(f"RSI {rsi_period}", f"{last['RSI']:.2f}")
c3.metric("EMA 20", f"${last['EMA20']:,.2f}")
c4.metric("EMA 50", f"${last['EMA50']:,.2f}")

# Signals are calculated from each day's indicators, then acted on at the next day's close.
# This avoids using a signal and price from the same bar as if known beforehand.
df["ema_signal"] = (df["EMA20"] > df["EMA50"]).astype(int)
df["rsi_signal"] = ((df["RSI"] < 35) | ((df["RSI"] > 50) & (df["RSI"].shift(1) <= 50))).astype(int)
df["combo_signal"] = ((df["EMA20"] > df["EMA50"]) & (df["RSI"] > 50) & (df["MACDHist"] > 0)).astype(int)

strategies = {
    "EMA 20/50 trend": df["ema_signal"].shift(1).fillna(0),
    "RSI momentum": df["rsi_signal"].shift(1).fillna(0),
    "Combined EMA + RSI + MACD": df["combo_signal"].shift(1).fillna(0)
}
fee = fee_pct / 100
risk_fraction = risk_pct / 100
stop_fraction = stop_pct / 100
target_fraction = stop_fraction * rr

def backtest(signal, label):
    cash = float(starting_balance)
    units = 0.0
    entry = 0.0
    stop = 0.0
    target = 0.0
    equity_values, trade_records = [], []
    in_trade = False
    prices = df["Close"].values
    dates = df.index
    sigs = signal.values.astype(float)

    for i, price in enumerate(prices):
        date = dates[i]
        # Daily close only: exit checks use close, not intraday highs/lows.
        if in_trade and (price <= stop or price >= target or sigs[i] <= 0):
            exit_price = float(price)
            gross = units * (exit_price - entry)
            exit_fee = units * exit_price * fee
            net = gross - exit_fee
            cash += units * exit_price - exit_fee
            trade_records.append({"Strategy":label, "Entry date":entry_date, "Exit date":date,
                                 "Entry price":entry, "Exit price":exit_price, "Units":units,
                                 "Net P/L (USD)":net, "Return (%)":(net / max(entry*units, 1e-12))*100,
                                 "Exit reason":"Stop-loss" if price <= stop else ("Take-profit" if price >= target else "Signal exit")})
            units, in_trade = 0.0, False
        if (not in_trade) and sigs[i] > 0:
            risk_cash = cash * risk_fraction
            risk_per_unit = float(price) * stop_fraction
            qty_by_risk = risk_cash / max(risk_per_unit, 1e-12)
            qty_by_cash = cash / (float(price) * (1 + fee))
            units = min(qty_by_risk, qty_by_cash)
            if units > 0:
                entry = float(price)
                entry_fee = units * entry * fee
                cash -= units * entry + entry_fee
                stop = entry * (1 - stop_fraction)
                target = entry * (1 + target_fraction)
                entry_date = date
                in_trade = True
        equity = cash + (units * float(price) if in_trade else 0.0)
        equity_values.append(equity)

    if in_trade:
        price = float(prices[-1]); date = dates[-1]
        gross = units * (price - entry)
        exit_fee = units * price * fee
        net = gross - exit_fee
        cash += units * price - exit_fee
        trade_records.append({"Strategy":label, "Entry date":entry_date, "Exit date":date,
                             "Entry price":entry, "Exit price":price, "Units":units,
                             "Net P/L (USD)":net, "Return (%)":(net / max(entry*units, 1e-12))*100,
                             "Exit reason":"End of period"})
        equity_values[-1] = cash

    equity = pd.Series(equity_values, index=dates, name=label)
    trades = pd.DataFrame(trade_records)
    peak = equity.cummax()
    drawdown = ((equity / peak) - 1) * 100
    final_balance = float(equity.iloc[-1])
    net_profit = final_balance - starting_balance
    wins = int((trades["Net P/L (USD)"] > 0).sum()) if not trades.empty else 0
    losses = int((trades["Net P/L (USD)"] <= 0).sum()) if not trades.empty else 0
    gross_wins = trades.loc[trades["Net P/L (USD)"] > 0, "Net P/L (USD)"].sum() if not trades.empty else 0
    gross_losses = abs(trades.loc[trades["Net P/L (USD)"] <= 0, "Net P/L (USD)"].sum()) if not trades.empty else 0
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else (np.inf if gross_wins > 0 else 0)
    stats = {"Strategy":label, "Final balance":final_balance, "Net P/L":net_profit,
             "Return (%)":net_profit / starting_balance * 100, "Closed trades":len(trades),
             "Win rate (%)":wins / len(trades) * 100 if len(trades) else 0,
             "Max drawdown (%)":float(drawdown.min()), "Profit factor":profit_factor,
             "Wins":wins, "Losses":losses}
    return equity, drawdown, trades, stats

results = {}
for name, sig in strategies.items():
    results[name] = backtest(sig, name)

# Buy-and-hold benchmark includes fees on buy and sell.
prices = df["Close"]
units_bh = starting_balance / (float(prices.iloc[0]) * (1 + fee))
bh_equity = units_bh * prices * (1 - fee)
bh_equity.iloc[0] = starting_balance
bh_dd = ((bh_equity / bh_equity.cummax()) - 1) * 100
bh_stats = {"Strategy":"Buy & hold BTC", "Final balance":float(bh_equity.iloc[-1]),
            "Net P/L":float(bh_equity.iloc[-1] - starting_balance),
            "Return (%)":float((bh_equity.iloc[-1] / starting_balance - 1)*100),
            "Closed trades":1, "Win rate (%)":100 if bh_equity.iloc[-1] > starting_balance else 0,
            "Max drawdown (%)":float(bh_dd.min()), "Profit factor":np.nan, "Wins":1, "Losses":0}
stats_df = pd.DataFrame([r[3] for r in results.values()] + [bh_stats])

st.subheader("Strategy comparison")
display_stats = stats_df.copy()
display_stats["Final balance"] = display_stats["Final balance"].map(lambda x:f"${x:,.2f}")
display_stats["Net P/L"] = display_stats["Net P/L"].map(lambda x:f"${x:,.2f}")
display_stats["Return (%)"] = display_stats["Return (%)"].map(lambda x:f"{x:.2f}%")
display_stats["Win rate (%)"] = display_stats["Win rate (%)"].map(lambda x:f"{x:.1f}%")
display_stats["Max drawdown (%)"] = display_stats["Max drawdown (%)"].map(lambda x:f"{x:.2f}%")
display_stats["Profit factor"] = display_stats["Profit factor"].map(lambda x:"—" if pd.isna(x) else ("∞" if np.isinf(x) else f"{x:.2f}"))
st.dataframe(display_stats, use_container_width=True, hide_index=True)

st.subheader("Equity curve")
equity_df = pd.DataFrame({name: r[0] for name, r in results.items()})
equity_df["Buy & hold BTC"] = bh_equity
st.line_chart(equity_df, y_label="Account value (USD)", use_container_width=True)

st.subheader("Drawdown")
dd_df = pd.DataFrame({name: r[1] for name, r in results.items()})
dd_df["Buy & hold BTC"] = bh_dd
st.line_chart(dd_df, y_label="Drawdown (%)", use_container_width=True)

st.subheader("Trade history")
chosen = st.selectbox("Choose strategy trade history", list(results.keys()))
trade_df = results[chosen][2]
if trade_df.empty:
    st.info("No closed trades for this strategy in the selected period.")
else:
    st.dataframe(trade_df, use_container_width=True, hide_index=True)
    st.download_button("Download trade history CSV", trade_df.to_csv(index=False).encode("utf-8"), file_name="btc_v5_trade_history.csv", mime="text/csv")

st.subheader("BTC price and indicators")
st.line_chart(df[["Close", "EMA20", "EMA50"]], y_label="Price (USD)", use_container_width=True)
st.line_chart(df[["RSI"]], y_label="RSI", use_container_width=True)
st.caption("Signals are shifted to the following day to reduce look-ahead bias. This is a simplified close-to-close model; position exposure, fees, and fill assumptions remain imperfect. Historical performance is not a guarantee of future results.")
