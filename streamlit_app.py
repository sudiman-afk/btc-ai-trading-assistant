
import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.express as px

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

    close_prices = data["Close"]

    if isinstance(close_prices, pd.DataFrame):
        close_prices = close_prices.iloc[:, 0]

    close_prices = pd.to_numeric(
        close_prices.squeeze(),
        errors="coerce"
    ).dropna()

    if not close_prices.empty:

        price = float(close_prices.iloc[-1])

        st.metric(
            label="Bitcoin Current Price (USD)",
            value=f"${price:,.2f}"
        )

        st.subheader("Bitcoin Price Chart")

        chart_data = pd.DataFrame({
            "Date": close_prices.index,
            "Price": close_prices.values
        })

        fig = px.line(
            chart_data,
            x="Date",
            y="Price",
            title="BTC/USD Closing Price"
        )

        fig.update_yaxes(
            tickprefix="$",
            tickformat=",.0f",
            range=[
                float(close_prices.min()) * 0.98,
                float(close_prices.max()) * 1.02
            ]
        )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Bitcoin Price (USD)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Market Information")

        st.dataframe(data.tail(5), use_container_width=True)

    else:
        st.error("Bitcoin closing prices are unavailable.")

else:
    st.error("Unable to retrieve Bitcoin market data.")
