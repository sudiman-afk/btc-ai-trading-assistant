import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(page_title="BTC AI Trading Assistant V6", page_icon="₿", layout="wide")
st.title("₿ BTC AI Trading Assistant — Version 6")
st.caption("EMA filter • ATR risk management • V5 comparison • Demo only")
st.warning("Educational simulation only. Not financial advice and not connected to Binance. Historical results do not predict future performance.")

with st.sidebar:
    st.header("Backtest settings")
    period_label = st.selectbox("Historical period", ["1 year", "2 years", "5 years", "Maximum"], index=2)
    period_code = {"1 year":"1y", "2 years":"2y", "5 years":"5y", "Maximum":"max"}[period_label]
    starting_balance = st.number_input("Starting balance (USD)", min_value=10.0, max_value=1_000_000.0, value=100.0, step=10.0)
    risk_pct = st.slider("Risk per trade (%)", 0.25, 3.0, 1.0, 0.25)
    atr_mult = st.slider("ATR stop multiplier", 1.0, 4.0, 2.0, 0.25)
    rr = st.slider("Take-profit risk/reward", 1.0, 4.0, 2.0, 0.25)
    fee_pct = st.number_input("Trading fee per side (%)", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
    rsi_period = st.selectbox("RSI period", [14, 21], index=0)
    trailing_enabled = st.checkbox("Enable trailing stop", value=True)

@st.cache_data(ttl=900)
def load_data(period, rsi_n):
    raw = yf.download("BTC-USD", period=period, interval="1d", auto_adjust=True, progress=False)
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [str(c).title() for c in raw.columns]
    if not all(c in raw.columns for c in ["Close", "High", "Low"]):
        return pd.DataFrame()
    d = raw[["Close", "High", "Low"]].dropna().copy()
    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(rsi_n).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_n).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = (100 - 100/(1+rs)).fillna(50)
    prev = d["Close"].shift(1)
    tr = pd.concat([d["High"]-d["Low"], (d["High"]-prev).abs(), (d["Low"]-prev).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean().bfill()
    ema12 = d["Close"].ewm(span=12, adjust=False).mean()
    ema26 = d["Close"].ewm(span=26, adjust=False).mean()
    d["MACDHist"] = (ema12-ema26) - (ema12-ema26).ewm(span=9, adjust=False).mean()
    return d

df = load_data(period_code, rsi_period)
if df.empty or len(df) < 60:
    st.error("Historical data could not be loaded or is insufficient. Refresh and try again.")
    st.stop()

latest = df.iloc[-1]
a,b,c,dcol = st.columns(4)
a.metric("Latest BTC close", f"${latest['Close']:,.2f}")
b.metric(f"RSI {rsi_period}", f"{latest['RSI']:.2f}")
c.metric("EMA 20", f"${latest['EMA20']:,.2f}")
dcol.metric("EMA 50", f"${latest['EMA50']:,.2f}")

# V5 signal: EMA trend. V6 requires EMA trend, RSI confirmation and positive MACD histogram.
df["v5_signal"] = (df["EMA20"] > df["EMA50"]).astype(int).shift(1).fillna(0)
df["v6_signal"] = ((df["EMA20"] > df["EMA50"]) & (df["RSI"] >= 50) & (df["MACDHist"] > 0)).astype(int).shift(1).fillna(0)

fee = fee_pct/100
risk_fraction = risk_pct/100

def simulate(signal, name, adaptive):
    cash = float(starting_balance)
    qty = 0.0
    entry = stop = target = peak_price = 0.0
    entry_date = None
    in_pos = False
    trades, equity_values = [], []
    for i, (date, row) in enumerate(df.iterrows()):
        price = float(row["Close"])
        if in_pos:
            peak_price = max(peak_price, price)
            if adaptive and trailing_enabled:
                stop = max(stop, peak_price - max(float(row["ATR"])*atr_mult, entry*0.005))
            reason = None
            if price <= stop:
                reason = "Stop/trailing stop"
            elif price >= target:
                reason = "Take-profit"
            elif float(signal.iloc[i]) <= 0:
                reason = "Signal exit"
            if reason:
                proceeds = qty*price
                exit_fee = proceeds*fee
                net = qty*(price-entry) - qty*entry*fee - exit_fee
                cash += proceeds-exit_fee
                trades.append({"Strategy":name, "Entry date":entry_date, "Exit date":date,
                               "Entry price":entry, "Exit price":price, "Units":qty,
                               "Net P/L (USD)":net, "Return (%)":net/max(qty*entry,1e-9)*100,
                               "Exit reason":reason})
                qty=0.0; in_pos=False
        if not in_pos and float(signal.iloc[i]) > 0:
            atr_val = max(float(row["ATR"]), price*0.005)
            stop_dist = max(atr_val*atr_mult, price*0.005) if adaptive else price*0.03
            risk_cash = max(cash,0)*risk_fraction
            qty_risk = risk_cash/stop_dist
            qty_cash = cash/(price*(1+fee))
            qty = min(qty_risk,qty_cash)
            if qty>0:
                entry=price
                cash -= qty*entry + qty*entry*fee
                stop=entry-stop_dist
                target=entry+stop_dist*rr
                peak_price=entry; entry_date=date; in_pos=True
        equity_values.append(cash + qty*price if in_pos else cash)
    if in_pos:
        price=float(df["Close"].iloc[-1]); date=df.index[-1]
        proceeds=qty*price; exit_fee=proceeds*fee
        net=qty*(price-entry)-qty*entry*fee-exit_fee
        cash += proceeds-exit_fee
        trades.append({"Strategy":name,"Entry date":entry_date,"Exit date":date,"Entry price":entry,
                       "Exit price":price,"Units":qty,"Net P/L (USD)":net,
                       "Return (%)":net/max(qty*entry,1e-9)*100,"Exit reason":"End of period"})
        equity_values[-1]=cash
    equity=pd.Series(equity_values,index=df.index,name=name)
    dd=(equity/equity.cummax()-1)*100
    t=pd.DataFrame(trades)
    wins=int((t["Net P/L (USD)"]>0).sum()) if not t.empty else 0
    losses=int((t["Net P/L (USD)"]<=0).sum()) if not t.empty else 0
    gw=t.loc[t["Net P/L (USD)"]>0,"Net P/L (USD)"].sum() if not t.empty else 0
    gl=abs(t.loc[t["Net P/L (USD)"]<=0,"Net P/L (USD)"].sum()) if not t.empty else 0
    pf=gw/gl if gl else (np.inf if gw>0 else 0)
    final=float(equity.iloc[-1])
    stats={"Strategy":name,"Final balance":final,"Net P/L":final-starting_balance,
           "Return (%)":(final/starting_balance-1)*100,"Closed trades":len(t),
           "Win rate (%)":wins/len(t)*100 if len(t) else 0,"Max drawdown (%)":float(dd.min()),
           "Profit factor":pf,"Wins":wins,"Losses":losses}
    return equity,dd,t,stats

v5=simulate(df["v5_signal"],"V5 EMA 20/50 Trend",False)
v6=simulate(df["v6_signal"],"V6 EMA + RSI + MACD + ATR",True)
prices=df["Close"]
bh_qty=starting_balance/(float(prices.iloc[0])*(1+fee))
bh=bh_qty*prices*(1-fee)
bh.iloc[0]=starting_balance
bh_dd=(bh/bh.cummax()-1)*100
bh_final=float(bh.iloc[-1])
bh_stats={"Strategy":"Buy & hold BTC","Final balance":bh_final,"Net P/L":bh_final-starting_balance,
          "Return (%)":(bh_final/starting_balance-1)*100,"Closed trades":1,
          "Win rate (%)":100 if bh_final>starting_balance else 0,"Max drawdown (%)":float(bh_dd.min()),
          "Profit factor":np.nan,"Wins":1,"Losses":0}

st.subheader("V5 vs V6 comparison")
table=pd.DataFrame([v5[3],v6[3],bh_stats])
pretty=table.copy()
for col in ["Final balance","Net P/L"]:
    pretty[col]=pretty[col].map(lambda x:f"${x:,.2f}")
for col in ["Return (%)","Win rate (%)","Max drawdown (%)"]:
    pretty[col]=pretty[col].map(lambda x:f"{x:.2f}%")
pretty["Profit factor"]=pretty["Profit factor"].map(lambda x:"—" if pd.isna(x) else ("∞" if np.isinf(x) else f"{x:.2f}"))
st.dataframe(pretty,use_container_width=True,hide_index=True)

st.subheader("Equity curve")
st.line_chart(pd.DataFrame({v5[0].name:v5[0],v6[0].name:v6[0],"Buy & hold BTC":bh}),y_label="Equity (USD)",use_container_width=True)
st.subheader("Drawdown")
st.line_chart(pd.DataFrame({v5[1].name:v5[1],v6[1].name:v6[1],"Buy & hold BTC":bh_dd}),y_label="Drawdown (%)",use_container_width=True)

st.subheader("V6 trade history")
if v6[2].empty:
    st.info("No closed V6 trades in this period.")
else:
    st.dataframe(v6[2],use_container_width=True,hide_index=True)
    st.download_button("Download V6 trade history CSV",v6[2].to_csv(index=False).encode("utf-8"),"btc_v6_trade_history.csv","text/csv")
st.subheader("BTC price and indicators")
st.line_chart(df[["Close","EMA20","EMA50"]],y_label="Price (USD)",use_container_width=True)
st.line_chart(df[["RSI","MACDHist"]],y_label="Indicator values",use_container_width=True)
st.caption("V6 is an experimental strategy, not guaranteed to outperform. Signals are shifted one day to reduce look-ahead bias. Close-only modeling simplifies execution and cannot reproduce intraday stop/target fills.")
