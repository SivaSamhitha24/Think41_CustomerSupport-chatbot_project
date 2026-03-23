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
        # Predicting next 5 candles using ARIMA
        def predict_next_candles(filtered_df, num_predictions=5):
            close_prices = filtered_df['Close']
            model = ARIMA(close_prices, order=(5, 1, 0))  # ARIMA model configuration
            model_fit = model.fit()
            predictions = model_fit.forecast(steps=num_predictions)

            predicted_candles = []
            last_close = filtered_df['Close'].iloc[-1]
            last_high = filtered_df['High'].iloc[-1]
            last_low = filtered_df['Low'].iloc[-1]

            for pred_close in predictions:
                volatility = last_high - last_low
                pred_high = pred_close + volatility * 0.1
                pred_low = pred_close - volatility * 0.1
                pred_open = last_close
                predicted_candles.append({
                    'Open': pred_open,
                    'High': pred_high,
                    'Low': pred_low,
                    'Close': pred_close
                })
                last_close = pred_close

            return predicted_candles

        # Generate the next 5 candles
        predicted_candles = predict_next_candles(filtered_df, num_predictions=5)

        # Create future timestamps for the next 5 intervals (e.g., 15:05, 15:10, 15:15, etc.)
        future_dates = pd.date_range(start=filtered_df.index[-1], periods=6, freq=interval)[1:]

        # Create a DataFrame for predicted candles
        predicted_df = pd.DataFrame(predicted_candles, index=future_dates)

        # Concatenate the filtered_df with predicted_df to create a continuous series
        combined_df = pd.concat([filtered_df, predicted_df])

        # Visualization with candlestick chart
        hover_text = [
            f"Time: {combined_df.index[i]}<br>"
            f"Open: {combined_df['Open'].iloc[i]:.2f}<br>"
            f"High: {combined_df['High'].iloc[i]:.2f}<br>"
            f"Low: {combined_df['Low'].iloc[i]:.2f}<br>"
            f"Close: {combined_df['Close'].iloc[i]:.2f}"
            for i in range(len(combined_df))
        ]

        fig = go.Figure(data=[go.Candlestick(
            x=combined_df.index,
            open=combined_df['Open'],
            high=combined_df['High'],
            low=combined_df['Low'],
            close=combined_df['Close'],
            text=hover_text,
            hoverinfo='text',
            name="Actual Candles"
        )])

        # Add predicted candles as separate markers with a different color
        predicted_candles_trace = go.Candlestick(
            x=predicted_df.index,
            open=predicted_df['Open'],
            high=predicted_df['High'],
            low=predicted_df['Low'],
            close=predicted_df['Close'],
            name="Predicted Candles",
            increasing_line_color='blue',  # Color for increasing candles
            decreasing_line_color='orange',  # Color for decreasing candles
            opacity=0.7
        )

        fig.add_trace(predicted_candles_trace)

        # Update layout for the combined data
        fig.update_layout(
            title=f'Stock price data for {stock} (From {start_time} to {end_time}) with Predictions',
            xaxis=dict(rangeslider=dict(visible=True)),  # Enable range slider for continuous view
            yaxis_title='Price (INR)',
            xaxis_title='Time'
        )

        # Display the chart
        fig.show()
