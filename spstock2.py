# Raw Package 
import numpy as np 
import pandas as pd
import yfinance as yf  # No need to use pdr from pandas_datareader
import plotly.graph_objs as go 

# Directly using yfinance without pdr_override
stock = input("Enter a stock symbol: ")
print(f"Fetching data for: {stock}")

# Downloading 1-day data at 1-minute intervals
df = yf.download(tickers=stock, period='1d', interval='1m')

# Print the downloaded data
print(df)

# Visualization (optional)
fig = go.Figure(data=[go.Candlestick(x=df.index,
                                     open=df['Open'],
                                     high=df['High'],
                                     low=df['Low'],
                                     close=df['Close'])])

fig.update_layout(title=f'Stock price data for {stock}',
                  xaxis_title='Time',
                  yaxis_title='Price (INR)',
                  xaxis_rangeslider_visible=False)

fig.show()
# Raw Package 
import numpy as np 
import pandas as pd
import yfinance as yf  # No need to use pdr from pandas_datareader
import plotly.graph_objs as go 

# Directly using yfinance without pdr_override
stock = input("Enter a stock symbol: ")
print(f"Fetching data for: {stock}")

# Downloading 1-day data at 1-minute intervals
df = yf.download(tickers=stock, period='1d', interval='1m')

# Print the downloaded data
print(df)

# Visualization (optional)
fig = go.Figure(data=[go.Candlestick(x=df.index,
                                     open=df['Open'],
                                     high=df['High'],
                                     low=df['Low'],
                                     close=df['Close'])])

fig.update_layout(title=f'Stock price data for {stock}',
                  xaxis_title='Time',
                  yaxis_title='Price (INR)',
                  xaxis_rangeslider_visible=False)

fig.show()
