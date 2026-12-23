
import streamlit as st
import yfinance as yf
import pandas as pd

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
    period="1mo",
    interval="1d",
    auto_adjust=True,
    multi_level_index=False
)

if not data.empty:
    price = float(data["Close"].iloc[-1])

    st.metric(
        label="Bitcoin Current Price (USD)",
        value=f"${price:,.2f}"
    )

    
st.subheader("Bitcoin Price Chart")

close_prices = data["Close"]


if not data.empty:
    price = float(data["Close"].iloc[-1])

    st.metric(
        label="Bitcoin Current Price (USD)",
        value=f"${price:,.2f}"
    )

    st.subheader("Bitcoin Price Chart")

    close_prices = data["Close"]

    if isinstance(close_prices, pd.DataFrame):
        close_prices = close_prices.iloc[:, 0]

    close_prices = close_prices.squeeze()

    st.line_chart(close_prices)

    st.subheader("Market Information")
    st.write(data.tail(5))

else:
    st.error("Unable to retrieve Bitcoin market data.")

