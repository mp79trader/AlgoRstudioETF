
import sys
import pandas as pd
import yfinance as yf
from datetime import datetime

print(f"Python: {sys.version}")
print(f"Pandas: {pd.__version__}")
print(f"yfinance: {yf.__version__}")

try:
    import pandas_datareader.data as web
    print(f"pandas_datareader: {web.__name__} (Imported successfully)")
except ImportError as e:
    print(f"pandas_datareader: FAILED to import ({e})")
    web = None

tickers = ['SPY', 'GLD']
start = "2023-01-01"
end = "2023-01-10"

print("\n--- TEST 1: yfinance batch ---")
try:
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    print("Columns:", df.columns)
    print("Shape:", df.shape)
    if df.empty:
        print("RESULT: EMPTY")
    else:
        print("RESULT: SUCCESS")
        print(df.head())
except Exception as e:
    print(f"RESULT: FAILED ({e})")

print("\n--- TEST 2: yfinance single ---")
try:
    df = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
    print("Shape:", df.shape)
    if df.empty:
        print("RESULT: EMPTY")
    else:
        print("RESULT: SUCCESS")
except Exception as e:
    print(f"RESULT: FAILED ({e})")

print("\n--- TEST 3: Stooq ---")
if web:
    try:
        df = web.DataReader("SPY.US", "stooq", start=start, end=end)
        print("Shape:", df.shape)
        if df.empty:
            print("RESULT: EMPTY")
        else:
            print("RESULT: SUCCESS")
            print(df.head())
    except Exception as e:
        print(f"RESULT: FAILED ({e})")
else:
    print("SKIPPED (pandas_datareader not available)")

print("\n--- TEST 4: Ticker History ---")
try:
    t = yf.Ticker("SPY")
    df = t.history(period="1mo")
    print("Shape:", df.shape)
    if df.empty:
        print("RESULT: EMPTY")
    else:
        print("RESULT: SUCCESS")
except Exception as e:
    print(f"RESULT: FAILED ({e})")
