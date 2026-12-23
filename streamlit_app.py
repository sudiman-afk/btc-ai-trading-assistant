
import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="BTC AI Trading Assistant",
    page_icon="₿",
    layout="wide"
)

st.title("₿ BTC AI Trading Assistant")
st.write("Welcome to your Bitcoin trading dashboard.")

symbol = "BTC-USD"

data = yf.download(
    symbol,
    period="3mo",
    interval="1d",
    auto_adjust=True,
    multi_level_index=False
)

if not data.empty:

    close_prices = data["Close"]

    if isinstance(close_prices, pd.DataFrame):
        close_prices = close_prices.iloc[:, 0]

    close_prices = pd.to_numeric(
        close_prices.squeeze(),
        errors="coerce"
    ).dropna()

    if not close_prices.empty:

        # Calculate EMA indicators
        ema20 = close_prices.ewm(span=20, adjust=False).mean()
        ema50 = close_prices.ewm(span=50, adjust=False).mean()

        price = float(close_prices.iloc[-1])

        st.metric(
            label="Bitcoin Current Price (USD)",
            value=f"${price:,.2f}"
        )

        st.subheader("Bitcoin Price Chart with EMA")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=close_prices.index,
            y=close_prices,
            mode="lines",
            name="BTC Price"
        ))

        fig.add_trace(go.Scatter(
            x=ema20.index,
            y=ema20,
            mode="lines",
            name="EMA 20"
        ))

        fig.add_trace(go.Scatter(
            x=ema50.index,
            y=ema50,
            mode="lines",
            name="EMA 50"
        ))

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Bitcoin Price (USD)",
            hovermode="x unified"
        )

        fig.update_yaxes(tickprefix="$")

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("EMA Market Signal")

        if ema20.iloc[-1] > ema50.iloc[-1]:
            st.success("Bullish trend: EMA 20 is above EMA 50.")
        elif ema20.iloc[-1] < ema50.iloc[-1]:
            st.warning("Bearish trend: EMA 20 is below EMA 50.")
        else:
            st.info("Neutral trend: EMA 20 and EMA 50 are equal.")

        st.subheader("Market Information")
        st.dataframe(data.tail(5), use_container_width=True)

    else:
        st.error("Bitcoin closing prices are unavailable.")

else:
    st.error("Unable to retrieve Bitcoin market data.")
