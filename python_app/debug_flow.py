
import pandas as pd
import numpy as np
from services.llamaETFPro import run_backtest as run_pro
from services.strategy import _download_prices

print("--- DEBUG STRATEGY FLOW ---")

# Mock configuration from UI
cfg = {
    'tickers': ['SPY', 'TLT', 'GLD'],
    'benchmark': 'SPY',
    'start': '2023-01-01',
    'end': '2023-12-31',
    'capital': 10000,
    'engine': 'pro'
}

print(f"Config: {cfg}")

# 1. Test Downloader directly
print("\n[1] Testing _download_prices...")
try:
    df = _download_prices(cfg['tickers'], cfg['start'], cfg['end'])
    print(f"Download result type: {type(df)}")
    print(f"Download result shape: {df.shape}")
    print("Head:\n", df.head())
    print("Tail:\n", df.tail())
    print("Columns:", df.columns)
    print("Index dtype:", df.index.dtype)
    
    if df.empty:
        print("!!! DOWNLOAD RETURNED EMPTY DATAFRAME !!!")
    elif df.isna().all().all():
         print("!!! DOWNLOAD RETURNED ALL NANS !!!")
except Exception as e:
    print(f"!!! DOWNLOADER FAILED: {e}")

# 2. Test Pro Strategy Wrapper
print("\n[2] Testing llamaETFPro.run_backtest...")
try:
    result = run_pro(cfg)
    print("Result keys:", result.keys())
    if "error" in result:
        print(f"!!! STRATEGY RETURNED ERROR: {result['error']}")
    else:
        print("KPIs:", result.get('kpis'))
        print("Plan:", result.get('plan'))
        print("Equity Values (first 5):", result.get('equity_values')[:5])
        
        # Check for NaNs in KPIs
        kpis = result.get('kpis', [])
        for k in kpis:
            print(f"KPI {k['Metric']}: Strategy={k['Strategy']}, Benchmark={k['Benchmark']}")
            
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"!!! STRATEGY WRAPPER FAILED: {e}")
