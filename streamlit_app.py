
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

        # Calculate RSI 14
        delta = close_prices.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(
            alpha=1/14,
            min_periods=14,
            adjust=False
        ).mean()

        avg_loss = loss.ewm(
            alpha=1/14,
            min_periods=14,
            adjust=False
        ).mean()

        rs = avg_gain / avg_loss

        rsi = 100 - (100 / (1 + rs))

        price = float(close_prices.iloc[-1])
        current_rsi = float(rsi.iloc[-1])

        st.metric(
            label="Bitcoin Current Price (USD)",
            value=f"${price:,.2f}"
        )

        st.metric(
            label="RSI 14",
            value=f"{current_rsi:.2f}"
        )

        # Bitcoin chart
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

        # RSI chart
        st.subheader("RSI 14 Indicator")

        rsi_fig = go.Figure()

        rsi_fig.add_trace(go.Scatter(
            x=rsi.index,
            y=rsi,
            mode="lines",
            name="RSI 14"
        ))

        rsi_fig.add_hline(
            y=70,
            line_dash="dash",
            annotation_text="Overbought 70"
        )

        rsi_fig.add_hline(
            y=30,
            line_dash="dash",
            annotation_text="Oversold 30"
        )

        rsi_fig.update_layout(
            yaxis_title="RSI",
            xaxis_title="Date"
        )

        rsi_fig.update_yaxes(range=[0, 100])

        st.plotly_chart(rsi_fig, use_container_width=True)

        # EMA trend signal
        st.subheader("EMA Market Signal")

        if ema20.iloc[-1] > ema50.iloc[-1]:
            st.success("Bullish trend: EMA 20 is above EMA 50.")
        elif ema20.iloc[-1] < ema50.iloc[-1]:
            st.warning("Bearish trend: EMA 20 is below EMA 50.")
        else:
            st.info("Neutral trend: EMA 20 and EMA 50 are equal.")

        # RSI interpretation
        st.subheader("RSI Market Signal")

        if current_rsi < 30:
            st.success("Oversold condition: RSI is below 30.")
        elif current_rsi > 70:
            st.warning("Overbought condition: RSI is above 70.")
        else:
            st.info("Neutral RSI condition: RSI is between 30 and 70.")

        st.subheader("Market Information")

        st.dataframe(
            data.tail(5),
            use_container_width=True
        )

    else:
        st.error("Bitcoin closing prices are unavailable.")

else:
    st.error("Unable to retrieve Bitcoin market data.")
