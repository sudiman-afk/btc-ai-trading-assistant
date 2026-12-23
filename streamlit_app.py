
import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="BTC AI Trading Assistant",
    page_icon="₿",
    layout="wide"
)

# Initialize demo trading account
if "demo_balance" not in st.session_state:
    st.session_state.demo_balance = 100.0

if "demo_position" not in st.session_state:
    st.session_state.demo_position = None

if "demo_history" not in st.session_state:
    st.session_state.demo_history = []

st.title("₿ BTC AI Trading Assistant")
st.write("Bitcoin dashboard with indicators and virtual trading.")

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

        # Indicators
        ema20 = close_prices.ewm(
            span=20, adjust=False
        ).mean()

        ema50 = close_prices.ewm(
            span=50, adjust=False
        ).mean()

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
        current_ema20 = float(ema20.iloc[-1])
        current_ema50 = float(ema50.iloc[-1])

        # Trading signal
        if current_ema20 > current_ema50 and 50 <= current_rsi < 70:
            signal = "BUY"
        elif current_ema20 < current_ema50 and current_rsi < 50:
            signal = "SELL"
        else:
            signal = "HOLD"

        # Main dashboard
        st.subheader("Market Dashboard")

        col1, col2, col3 = st.columns(3)

        col1.metric("BTC Price", f"${price:,.2f}")
        col2.metric("RSI 14", f"{current_rsi:.2f}")
        col3.metric("EMA 20", f"${current_ema20:,.2f}")

        st.metric("EMA 50", f"${current_ema50:,.2f}")

        st.subheader("🤖 AI Trading Signal")
        st.write(f"Current signal: **{signal}**")

        # Price chart
        st.subheader("Bitcoin Price Chart")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=close_prices.index,
            y=close_prices,
            name="BTC Price",
            mode="lines"
        ))

        fig.add_trace(go.Scatter(
            x=ema20.index,
            y=ema20,
            name="EMA 20",
            mode="lines"
        ))

        fig.add_trace(go.Scatter(
            x=ema50.index,
            y=ema50,
            name="EMA 50",
            mode="lines"
        ))

        fig.update_yaxes(tickprefix="$")

        st.plotly_chart(fig, use_container_width=True)

        # RSI chart
        st.subheader("RSI 14 Indicator")

        rsi_fig = go.Figure()

        rsi_fig.add_trace(go.Scatter(
            x=rsi.index,
            y=rsi,
            name="RSI 14",
            mode="lines"
        ))

        rsi_fig.add_hline(y=70, line_dash="dash")
        rsi_fig.add_hline(y=30, line_dash="dash")

        rsi_fig.update_yaxes(range=[0, 100])

        st.plotly_chart(rsi_fig, use_container_width=True)

        # ==================================
        # VIRTUAL TRADING SIMULATOR
        # ==================================

        st.header("💰 Virtual Trading Simulator")

        st.info(
            "Demo account only. No real money or Binance orders are used."
        )

        position = st.session_state.demo_position

        # Check automatic stop loss and take profit
        if position is not None:

            if price <= position["stop_loss"]:
                exit_reason = "Stop Loss"

            elif price >= position["take_profit"]:
                exit_reason = "Take Profit"

            else:
                exit_reason = None

            if exit_reason is not None:

                quantity = position["quantity"]
                invested = position["invested"]

                proceeds = quantity * price
                profit = proceeds - invested

                st.session_state.demo_balance += proceeds

                st.session_state.demo_history.append({
                    "Type": "AUTO SELL",
                    "Entry Price": position["entry_price"],
                    "Exit Price": price,
                    "Quantity BTC": quantity,
                    "Profit/Loss USD": profit,
                    "Reason": exit_reason
                })

                st.session_state.demo_position = None

                st.success(
                    f"{exit_reason} triggered. "
                    f"Demo profit/loss: ${profit:.2f}"
                )

                st.rerun()

        # Account information
        position = st.session_state.demo_position

        if position is None:
            equity = st.session_state.demo_balance
            unrealized_pnl = 0.0
        else:
            current_value = position["quantity"] * price
            equity = st.session_state.demo_balance + current_value
            unrealized_pnl = current_value - position["invested"]

        account_col1, account_col2, account_col3 = st.columns(3)

        account_col1.metric(
            "Demo Cash Balance",
            f"${st.session_state.demo_balance:.2f}"
        )

        account_col2.metric(
            "Account Equity",
            f"${equity:.2f}"
        )

        account_col3.metric(
            "Unrealized P/L",
            f"${unrealized_pnl:.2f}"
        )

        st.subheader("Virtual Buy / Sell")

        if position is None:

            trade_amount = st.number_input(
                "Amount to invest (USD)",
                min_value=1.0,
                max_value=float(
                    max(1, int(st.session_state.demo_balance))
                ),
                value=min(
                    10.0,
                    float(st.session_state.demo_balance)
                ),
                step=1.0
            )

            stop_loss_percent = st.slider(
                "Stop Loss (%)",
                min_value=1,
                max_value=20,
                value=5
            )

            take_profit_percent = st.slider(
                "Take Profit (%)",
                min_value=1,
                max_value=50,
                value=10
            )

            if st.button("🟢 BUY BTC (Virtual)"):

                if trade_amount <= st.session_state.demo_balance:

                    quantity = trade_amount / price

                    st.session_state.demo_position = {
                        "entry_price": price,
                        "quantity": quantity,
                        "invested": trade_amount,
                        "stop_loss": price * (
                            1 - stop_loss_percent / 100
                        ),
                        "take_profit": price * (
                            1 + take_profit_percent / 100
                        )
                    }

                    st.session_state.demo_balance -= trade_amount

                    st.success(
                        f"Virtual BUY completed at ${price:,.2f}"
                    )

                    st.rerun()

                else:
                    st.error("Insufficient demo balance.")

        else:

            st.write("### Open Virtual Position")

            st.write(
                f"Entry Price: ${position['entry_price']:,.2f}"
            )

            st.write(
                f"BTC Quantity: {position['quantity']:.8f}"
            )

            st.write(
                f"Invested: ${position['invested']:.2f}"
            )

            st.write(
                f"Stop Loss: ${position['stop_loss']:,.2f}"
            )

            st.write(
                f"Take Profit: ${position['take_profit']:,.2f}"
            )

            if st.button("🔴 SELL BTC (Virtual)"):

                proceeds = position["quantity"] * price

                profit = proceeds - position["invested"]

                st.session_state.demo_balance += proceeds

                st.session_state.demo_history.append({
                    "Type": "MANUAL SELL",
                    "Entry Price": position["entry_price"],
                    "Exit Price": price,
                    "Quantity BTC": position["quantity"],
                    "Profit/Loss USD": profit,
                    "Reason": "Manual"
                })

                st.session_state.demo_position = None

                st.success(
                    f"Virtual trade closed. "
                    f"Profit/Loss: ${profit:.2f}"
                )

                st.rerun()

        # Trade history
        st.subheader("📊 Virtual Trade History")

        if st.session_state.demo_history:

            history = pd.DataFrame(
                st.session_state.demo_history
            )

            st.dataframe(
                history,
                use_container_width=True
            )

            total_profit = history["Profit/Loss USD"].sum()

            st.metric(
                "Total Realized Demo P/L",
                f"${total_profit:.2f}"
            )

        else:
            st.write("No virtual trades completed yet.")

        st.warning(
            "Demo trades are simulated using the latest daily BTC price. "
            "This is not a live exchange execution system. "
            "Session data may reset when the app restarts."
        )

        # Market data
        st.subheader("Market Information")

        st.dataframe(
            data.tail(5),
            use_container_width=True
        )

else:
    st.error("Unable to retrieve Bitcoin market data.")
