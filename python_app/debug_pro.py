
import logging
import pandas as pd
import numpy as np
from services.llamaETFPro import run_backtest
import sys

# Configure logging to stdout
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)

print("--- DIAGNOSTIC START ---")

cfg = {
    'tickers': ['SPY', 'TLT', 'IEF', 'GLD', 'DBC'], # All Weather
    'benchmark': 'SPY',
    'start': '2020-01-01',
    'end': '2023-12-30',
    'capital': 10000,
    'engine': 'pro',
    'rebalance': 'M'
}

print(f"Running backtest with config: {cfg}")

try:
    result = run_backtest(cfg)
    print("\n--- RESULT ---")
    if "error" in result:
        print(f"ERROR: {result['error']}")
    else:
        kpis = result.get('kpis', [])
        print("KPIs:")
        for k in kpis:
            print(f"  {k['Metric']}: {k['Strategy']}")
            
        plan = result.get('plan', [])
        print(f"Plan items: {len(plan)}")
        
        eq_vals = result.get('equity_values', [])
        print(f"Equity points: {len(eq_vals)}")
        if len(eq_vals) > 0:
            print(f"Start Equity: {eq_vals[0]}")
            print(f"End Equity: {eq_vals[-1]}")
            
except Exception as e:
    print(f"CRITICAL FAILURE: {e}")
    import traceback
    traceback.print_exc()

print("--- DIAGNOSTIC END ---")
