import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(page_title="BTC AI Trading Assistant V7", page_icon="₿", layout="wide")
st.title("₿ BTC AI Trading Assistant — V7")
st.caption("Smart Risk Management Edition • Historical backtest and demo signals only")

@st.cache_data(ttl=300)
def load_data(period):
    df = yf.download("BTC-USD", period=period, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    needed = ["Open", "High", "Low", "Close", "Volume"]
    df = df[[c for c in needed if c in df.columns]].dropna().copy()
    return df

def indicators(df, rsi_period=14):
    x = df.copy()
    x["EMA20"] = x["Close"].ewm(span=20, adjust=False).mean()
    x["EMA50"] = x["Close"].ewm(span=50, adjust=False).mean()
    delta = x["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI"] = (100 - 100/(1+rs)).fillna(50)
    x["MACD"] = x["Close"].ewm(span=12, adjust=False).mean() - x["Close"].ewm(span=26, adjust=False).mean()
    x["MACDSignal"] = x["MACD"].ewm(span=9, adjust=False).mean()
    x["MACDHist"] = x["MACD"] - x["MACDSignal"]
    prev_close = x["Close"].shift(1)
    tr = pd.concat([(x["High"]-x["Low"]), (x["High"]-prev_close).abs(), (x["Low"]-prev_close).abs()], axis=1).max(axis=1)
    x["ATR"] = tr.rolling(14).mean().bfill()
    return x.dropna().copy()

def run_backtest(data, strategy, start_balance, risk_pct, rr, fee_pct,
                 atr_mult=2.0, daily_limit_pct=3.0, max_dd_pct=15.0,
                 loss_streak_limit=3, cooldown_days=3):
    x = data.copy()
    cash = float(start_balance)
    peak = cash
    equity = cash
    position = None
    trades = []
    equity_rows = []
    day_start_equity = cash
    current_day = None
    loss_streak = 0
    cooldown_until = None
    halted = False

    # Signal calculated on the prior completed daily candle, then executed on current day's open.
    for i in range(1, len(x)):
        date = x.index[i]
        row = x.iloc[i]
        prev = x.iloc[i-1]
        day = pd.Timestamp(date).date()

        if day != current_day:
            current_day = day
            day_start_equity = equity
        if position:
            # Conservative daily-bar execution: test intraday low/high against stops.
            exit_price = None
            exit_reason = None
            if position["side"] == "long":
                if row["Low"] <= position["stop"]:
                    exit_price, exit_reason = position["stop"], "Stop loss"
                elif row["High"] >= position["target"]:
                    exit_price, exit_reason = position["target"], "Take profit"
            if exit_price is not None:
                qty = position["qty"]
                gross = (exit_price - position["entry"]) * qty
                exit_fee = exit_price * qty * fee_pct / 100
                net = gross - position["entry_fee"] - exit_fee
                cash += gross - exit_fee
                trades.append({"Date": date, "Side": "BUY", "Entry": position["entry"], "Exit": exit_price,
                               "Qty": qty, "Net P/L": net, "Result": "Win" if net > 0 else "Loss",
                               "Exit reason": exit_reason})
                loss_streak = 0 if net > 0 else loss_streak + 1
                if loss_streak >= loss_streak_limit:
                    cooldown_until = pd.Timestamp(date) + pd.Timedelta(days=cooldown_days)
                position = None
                equity = cash

        equity = cash if position is None else cash + (row["Close"] - position["entry"]) * position["qty"]
        peak = max(peak, equity)
        drawdown = (equity / peak - 1) * 100 if peak else 0
        if drawdown <= -max_dd_pct:
            halted = True

        # V7 daily loss safeguard: stop opening trades once the day's loss reaches limit.
        daily_loss = ((equity / day_start_equity) - 1) * 100 if day_start_equity else 0
        in_cooldown = cooldown_until is not None and pd.Timestamp(date) <= cooldown_until

        if position is None and not halted and daily_loss > -daily_limit_pct and not in_cooldown:
            # Signal based on prior day's indicators, order starts at today's open.
            if strategy == "V5 EMA 20/50 Trend":
                buy_signal = prev["EMA20"] > prev["EMA50"] and prev["Close"] > prev["EMA20"]
            elif strategy == "V6 EMA + RSI + MACD + ATR":
                buy_signal = (prev["EMA20"] > prev["EMA50"] and prev["RSI"] >= 50 and prev["MACDHist"] > 0)
            else:  # V7 adds safeguards around the V6 entry filter
                buy_signal = (prev["EMA20"] > prev["EMA50"] and prev["RSI"] >= 52 and
                              prev["MACDHist"] > 0 and prev["Close"] > prev["EMA20"] and
                              prev["ATR"] > 0)
            if buy_signal:
                entry = float(row["Open"])
                atr = float(prev["ATR"])
                stop_distance = max(atr * atr_mult, entry * 0.005)
                stop = entry - stop_distance
                target = entry + stop_distance * rr
                risk_cash = max(equity, 0) * risk_pct / 100
                qty_by_risk = risk_cash / stop_distance if stop_distance > 0 else 0
                qty_by_cash = cash / (entry * (1 + fee_pct/100)) if entry > 0 else 0
                qty = min(qty_by_risk, qty_by_cash)
                if qty > 0:
                    entry_fee = entry * qty * fee_pct / 100
                    cash -= entry * qty + entry_fee
                    position = {"side": "long", "entry": entry, "qty": qty, "stop": stop,
                                "target": target, "entry_fee": entry_fee}
                    equity = cash + entry * qty

        if position:
            equity = cash + (row["Close"] - position["entry"]) * position["qty"]
        else:
            equity = cash
        peak = max(peak, equity)
        dd = (equity / peak - 1) * 100 if peak else 0
        equity_rows.append({"Date": date, "Equity": equity, "Drawdown (%)": dd})

    # Close any open position at final close to report realized balance.
    if position:
        last = x.iloc[-1]
        exit_price = float(last["Close"])
        qty = position["qty"]
        gross = (exit_price - position["entry"]) * qty
        exit_fee = exit_price * qty * fee_pct / 100
        net = gross - position["entry_fee"] - exit_fee
        cash += gross - exit_fee
        trades.append({"Date": x.index[-1], "Side": "BUY", "Entry": position["entry"], "Exit": exit_price,
                       "Qty": qty, "Net P/L": net, "Result": "Win" if net > 0 else "Loss",
                       "Exit reason": "End of test"})
        equity = cash
    else:
        equity = cash

    trade_df = pd.DataFrame(trades)
    eq_df = pd.DataFrame(equity_rows)
    wins = int((trade_df["Net P/L"] > 0).sum()) if not trade_df.empty else 0
    losses = int((trade_df["Net P/L"] <= 0).sum()) if not trade_df.empty else 0
    gross_profit = float(trade_df.loc[trade_df["Net P/L"] > 0, "Net P/L"].sum()) if not trade_df.empty else 0
    gross_loss = abs(float(trade_df.loc[trade_df["Net P/L"] <= 0, "Net P/L"].sum())) if not trade_df.empty else 0
    pf = gross_profit / gross_loss if gross_loss else (float("inf") if gross_profit else 0)
    max_dd = float(eq_df["Drawdown (%)"].min()) if not eq_df.empty else 0
    return {"Final balance": equity, "Net P/L": equity-start_balance,
            "Return (%)": (equity/start_balance-1)*100 if start_balance else 0,
            "Closed trades": len(trade_df), "Win rate (%)": wins/len(trade_df)*100 if len(trade_df) else 0,
            "Max drawdown (%)": max_dd, "Profit factor": pf, "Wins": wins, "Losses": losses,
            "trades": trade_df, "equity": eq_df}

with st.sidebar:
    st.header("Backtest settings")
    period = st.selectbox("Historical period", ["1y", "2y", "5y", "max"], index=2)
    start_balance = st.number_input("Starting balance (USD)", min_value=10.0, max_value=1000000.0, value=100.0, step=10.0)
    risk_pct = st.slider("Risk per trade (%)", min_value=0.25, max_value=3.0, value=1.0, step=0.25)
    atr_mult = st.slider("ATR stop multiplier", min_value=1.0, max_value=4.0, value=2.0, step=0.25)
    rr = st.slider("Take-profit risk/reward", min_value=1.0, max_value=4.0, value=2.0, step=0.25)
    fee_pct = st.number_input("Trading fee per side (%)", min_value=0.0, max_value=1.0, value=0.1, step=0.01)
    st.subheader("V7 protection controls")
    daily_limit_pct = st.slider("Daily loss limit (%)", 0.5, 10.0, 3.0, 0.5)
    max_dd_pct = st.slider("Maximum drawdown shutdown (%)", 5.0, 40.0, 15.0, 1.0)
    loss_streak_limit = st.slider("Consecutive losses before cooldown", 2, 6, 3)
    cooldown_days = st.slider("Cooldown days", 1, 10, 3)

raw = load_data(period)
if raw.empty:
    st.error("Market data could not be loaded. Please refresh and try again.")
    st.stop()

data = indicators(raw)
latest = data.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("BTC Price (USD)", f"${latest['Close']:,.2f}")
c2.metric("RSI 14", f"{latest['RSI']:.2f}")
c3.metric("EMA 20", f"${latest['EMA20']:,.2f}")
c4.metric("EMA 50", f"${latest['EMA50']:,.2f}")

signal = "HOLD"
if latest["EMA20"] > latest["EMA50"] and latest["RSI"] >= 52 and latest["MACDHist"] > 0 and latest["Close"] > latest["EMA20"]:
    signal = "BUY (V7 filter)"
elif latest["EMA20"] < latest["EMA50"] and latest["RSI"] < 48 and latest["MACDHist"] < 0:
    signal = "SELL / AVOID LONG"
st.subheader("🤖 Current V7 signal")
st.info(f"Signal: **{signal}**  |  Signal uses completed daily candle indicators; this is not an order.")

strategies = ["V5 EMA 20/50 Trend", "V6 EMA + RSI + MACD + ATR", "V7 Smart Risk Management"]
results = {}
for s in strategies:
    results[s] = run_backtest(data, s, start_balance, risk_pct, rr, fee_pct, atr_mult,
                               daily_limit_pct, max_dd_pct, loss_streak_limit, cooldown_days)

st.subheader("V5 vs V6 vs V7 comparison")
summary = pd.DataFrame([{k: v for k, v in res.items() if k not in ("trades", "equity")} for res in results.values()],
                       index=strategies)
summary.index.name = "Strategy"
st.dataframe(summary.style.format({"Final balance":"${:,.2f}", "Net P/L":"${:,.2f}",
                                   "Return (%)":"{:.2f}%", "Win rate (%)":"{:.2f}%",
                                   "Max drawdown (%)":"{:.2f}%", "Profit factor":"{:.2f}"}), use_container_width=True)

st.subheader("Equity curve")
equity_chart = pd.DataFrame({s: res["equity"].set_index("Date")["Equity"] for s, res in results.items()})
st.line_chart(equity_chart, use_container_width=True)

selected = st.selectbox("View trade history", strategies, index=2)
chosen = results[selected]
st.subheader(f"{selected} — trade history")
if chosen["trades"].empty:
    st.warning("No completed trades in this period with the current settings.")
else:
    st.dataframe(chosen["trades"], use_container_width=True)
    st.download_button("Download trade history CSV", chosen["trades"].to_csv(index=False),
                      file_name="btc_v7_trade_history.csv", mime="text/csv")

st.subheader("BTC price and indicators")
st.line_chart(data[["Close", "EMA20", "EMA50"]], use_container_width=True)
st.line_chart(data[["RSI"]], use_container_width=True)
st.caption("Important: Historical backtests simplify execution, and stop/target checks use daily candle High/Low. A stop and target touched on the same candle is treated as stop first. This app does not connect to Binance or place real orders. Backtest results do not predict future profits.")
