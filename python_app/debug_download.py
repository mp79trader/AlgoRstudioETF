
import yfinance as yf
import pandas_datareader.data as web
import pandas as pd
from datetime import datetime

start = "2023-01-01"
end = "2023-12-31"
tickers = ["SPY", "AGG"]

print("--- TESTING YFINANCE ---")
try:
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    print("Batch shape:", df.shape)
    print("Head:\n", df.head())
except Exception as e:
    print("YF Batch failed:", e)

print("\n--- TESTING STOOQ ---")
for t in tickers:
    try:
        df = web.DataReader(f"{t}.US", 'stooq', start=start, end=end)
        print(f"{t} Stooq shape:", df.shape)
        print("Index type:", df.index.dtype)
        print("Head:\n", df.head())
    except Exception as e:
        print(f"{t} Stooq failed:", e)
