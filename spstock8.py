import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objs as go
from statsmodels.tsa.arima.model import ARIMA

# Fetch stock data from NSE
stock = input("Enter an NSE stock symbol (e.g., RELIANCE.NS): ")
period = input("Enter the period (e.g., '1d', '5d', '1mo', '1y'): ")  # Allow user to specify period
interval = input("Enter the interval (e.g., '1m', '5m', '1h', '1d'): ")  # Allow user to specify interval
start_time = input("Enter the start time (HH:MM, e.g., 09:00): ")  # User input for start time
end_time = input("Enter the end time (HH:MM, e.g., 15:30): ")  # User input for end time

print(f"Fetching data for: {stock} for period: {period} at interval: {interval}")

# Downloading stock data based on user inputs
df = yf.download(tickers=stock, period=period, interval=interval)

# Check if the DataFrame is empty
if df.empty:
    print("No data fetched. Please check the stock symbol and try again.")
else:
    # Ensure index is a proper datetime index
    df.index = pd.to_datetime(df.index)

    # Filter data based on user-specified time range
    filtered_df = df.between_time(start_time, end_time)

    if filtered_df.empty:
        print(f"No data available between {start_time} and {end_time}. Please check your input.")
    else:
        # Visualization with candlestick chart
        hover_text = [
            f"Time: {filtered_df.index[i]}<br>"
            f"Open: {filtered_df['Open'].iloc[i]:.2f}<br>"
            f"High: {filtered_df['High'].iloc[i]:.2f}<br>"
            f"Low: {filtered_df['Low'].iloc[i]:.2f}<br>"
            f"Close: {filtered_df['Close'].iloc[i]:.2f}"
            for i in range(len(filtered_df))
        ]

        fig = go.Figure(data=[go.Candlestick(
            x=filtered_df.index,
            open=filtered_df['Open'],
            high=filtered_df['High'],
            low=filtered_df['Low'],
            close=filtered_df['Close'],
            text=hover_text,
            hoverinfo='text'
        )])

        # Update layout for filtered data only
        fig.update_layout(
            title=f'Stock price data for {stock} (From {start_time} to {end_time})',
            xaxis=dict(rangeslider=dict(visible=False)),  # Disable range slider as only the interval is shown
            yaxis_title='Price (INR)',
            xaxis_title='Time'
        )

        # Display the chart
        fig.show()
