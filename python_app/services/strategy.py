import pandas as pd
import numpy as np
import yfinance as yf
import os
from datetime import datetime
from typing import Dict, List
try:
    import pandas_datareader.data as web
except ImportError:
    web = None


def _download_prices(tickers: List[str], start: str | None, end: str | None) -> pd.DataFrame:
    print(f"📥 Downloading {tickers} from {start} to {end}")
    
    # Clean tickers just in case
    tickers = [t.strip().upper() for t in tickers]
    
    # 1. Try batch download with yfinance
    px = pd.DataFrame()
    try:
        data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(data, pd.DataFrame):
            if isinstance(data.columns, pd.MultiIndex):
                # Check if 'Close' is in levels
                if 'Close' in data.columns.get_level_values(0):
                    px = data['Close']
                elif 'Adj Close' in data.columns.get_level_values(0):
                    px = data['Adj Close']
                else:
                    # Fallback for weird multiindex
                    px = data.xs('Close', axis=1, level=0, drop_level=True)
            else:
                # Single level or single ticker
                if 'Close' in data.columns:
                    px = data['Close']
                elif 'Adj Close' in data.columns:
                    px = data['Adj Close']
                else:
                    px = data # Maybe it is already prices
        
        # Ensure we have a dataframe
        if isinstance(px, pd.Series):
            px = px.to_frame(name=tickers[0])
            
        px = px.dropna(how='all')
        # CRITICAL FIX: Drop columns that are entirely NaN (failed downloads that returned column headers)
        px = px.dropna(axis=1, how='all')
    except Exception as e:
        print(f"❌ yfinance batch failed: {e}")
        px = pd.DataFrame()

    # If batch empty/partial, fallback per ticker with retries and Stooq
    want = set(tickers)
    # Check columns after dropping NaN columns
    have = set([c.upper() for c in getattr(px, 'columns', [])]) if isinstance(px, pd.DataFrame) else set()
    
    # Check if significant data missing
    missing = want - have
    if px.empty or len(missing) > 0:
        print(f"⚠️ Batch incomplete. Missing: {missing}. Entering fallback loop.")
        series = []
        
        # Add existing valid columns to series list
        if not px.empty:
            for c in px.columns:
                series.append(px[c])
        
        for t in missing:
            last_ok = None
            
            # 2. Try individual yfinance download
            for _ in range(2):
                try:
                    df = yf.download(t, start=start, end=end, auto_adjust=True, progress=False, threads=False)
                    s = None
                    if isinstance(df, pd.DataFrame):
                        if 'Close' in df.columns: s = df['Close']
                        elif 'Adj Close' in df.columns: s = df['Adj Close']
                        
                    if s is not None:
                        s = s.dropna()
                        if not s.empty:
                            last_ok = s.rename(t)
                            break
                except Exception:
                    pass
            
            # 3. Try Stooq via pandas_datareader if yfinance failed
            if last_ok is None and web is not None:
                print(f"  ⚠️ yfinance failed for {t}, trying Stooq...")
                try:
                    # Try plain ticker
                    try:
                        df_st = web.DataReader(t, 'stooq', start=start, end=end)
                        if isinstance(df_st, pd.DataFrame) and 'Close' in df_st.columns:
                            s = df_st['Close'].sort_index().dropna()
                            if not s.empty:
                                print(f"  ✅ Stooq success for {t}")
                                last_ok = s.rename(t)
                    except:
                        pass
                    
                    # Try .US suffix if failed
                    if last_ok is None:
                        df_st = web.DataReader(f"{t}.US", 'stooq', start=start, end=end)
                        if isinstance(df_st, pd.DataFrame) and 'Close' in df_st.columns:
                            s = df_st['Close'].sort_index().dropna()
                            if not s.empty:
                                print(f"  ✅ Stooq success for {t}.US")
                                last_ok = s.rename(t)
                except Exception as e:
                    print(f"  ❌ Stooq failed for {t}: {e}")
                    pass

            # 4. Final fallback: Ticker().history with shorter period
            if last_ok is None:
                try:
                    print(f"  ⚠️ Stooq failed for {t}, trying Ticker().history fallback...")
                    # Force creation of new Ticker object
                    hist = yf.Ticker(t).history(period="2y", auto_adjust=True)
                    if isinstance(hist, pd.DataFrame):
                        s = None
                        if 'Close' in hist.columns: s = hist['Close']
                        elif 'Adj Close' in hist.columns: s = hist['Adj Close']
                        
                        if s is not None and not s.dropna().empty:
                            last_ok = s.dropna().rename(t)
                            print(f"  ✅ Ticker().history success for {t}")
                except Exception:
                    pass
            
            if last_ok is not None:
                # Ensure it's float
                last_ok = last_ok.astype(float)
                series.append(last_ok)
        
        if series:
            # Reindex to common date range to align
            # Combine series, handle duplicates if any
            out = pd.concat(series, axis=1)
            # Remove duplicate columns if any
            out = out.loc[:,~out.columns.duplicated()]
            out = out.sort_index().dropna(how='all')
            # Final check to remove NaN columns again after concat
            out = out.dropna(axis=1, how='all')
            return out
            
    return px
    # If still empty, try to load last cache
    if px.shape[1] == 0:
        try:
            cache_path = os.path.join(os.path.dirname(__file__), "..", "data_cache", "prices.parquet")
            cached = pd.read_parquet(cache_path)
            sel = [c for c in cached.columns if c.upper() in want]
            if sel:
                return cached[sel].dropna(how='all')
        except Exception:
            pass
    return px


def _pct_returns(px: pd.DataFrame) -> pd.DataFrame:
    return px.pct_change().fillna(0.0)


def _vol_target_weights(rets: pd.DataFrame, target_vol_ann: float, window: int = 20, max_leverage: float = 2.0) -> pd.DataFrame:
    # inverse vol weights with target scaling
    rolling_vol = rets.rolling(window).std().replace(0, np.nan)
    inv_vol = 1.0 / rolling_vol
    inv_vol = inv_vol.divide(inv_vol.sum(axis=1), axis=0).fillna(0)
    # scale portfolio to target volatility
    port_vol_day = ((inv_vol * rets).sum(axis=1).rolling(window).std()).bfill()
    target_day = target_vol_ann / np.sqrt(252)
    scale = np.where(port_vol_day > 1e-9, np.minimum(target_day / port_vol_day, max_leverage), 1.0)
    scale = pd.Series(scale, index=inv_vol.index)
    w = inv_vol.mul(scale, axis=0)
    # renormalize to sum<=max_leverage
    row_sum = w.abs().sum(axis=1)
    factor = np.where(row_sum > max_leverage, max_leverage/row_sum, 1.0)
    w = w.mul(pd.Series(factor, index=w.index), axis=0)
    return w.fillna(0)


def _risk_on_filter(bench_px: pd.Series, sma_days: int, damp: float) -> pd.Series:
    sma = bench_px.rolling(sma_days).mean()
    risk_on = (bench_px >= sma).astype(float)
    return risk_on + (1 - risk_on) * damp


def _momentum_top(px: pd.DataFrame, top_n: int = 0) -> List[str]:
    # Handle empty or very short inputs gracefully
    if px is None or px.shape[1] == 0:
        return []
    if px.shape[0] < 2:
        return list(px.columns)
    lookback = min(126, max(1, px.shape[0] - 1))
    mom_row = (px / px.shift(lookback) - 1)
    if mom_row.shape[0] == 0:
        return list(px.columns)
    mom = mom_row.iloc[-1].replace([np.inf, -np.inf], np.nan)
    if top_n is None or top_n <= 0 or top_n >= px.shape[1]:
        return list(px.columns)
    sel = mom.dropna().sort_values(ascending=False).head(top_n).index.tolist()
    return sel if len(sel) else list(px.columns)


def run_backtest(cfg: Dict) -> Dict:
    tickers = cfg.get('tickers', [])
    benchmark = cfg.get('benchmark', 'SPY')
    capital = float(cfg.get('capital', 10000))
    start = cfg.get('start')
    end = cfg.get('end')
    rebalance = cfg.get('rebalance', 'M')
    target_vol = float(cfg.get('target_vol', 0.10))
    riskoff_damp = float(cfg.get('riskoff_damp', 0.3))
    sma_days = int(cfg.get('sma_days', 200))
    costs_bps = float(cfg.get('costs_bps', 5.0))
    top_n = int(cfg.get('top_n', 6))

    # Download data
    all_tickers = sorted(list(set([t.upper() for t in tickers if t]) | {benchmark.upper()}))
    px = _download_prices(all_tickers, start, end)
    # Guard: no data downloaded
    if px is None or px.shape[0] < 2 or px.shape[1] == 0:
        return {
            "kpis": [
                {"Metric":"CAGR","Strategy": float('nan'), "Benchmark": float('nan')},
                {"Metric":"Vol (%)","Strategy": float('nan'), "Benchmark": float('nan')},
                {"Metric":"Sharpe","Strategy": float('nan'), "Benchmark": float('nan')},
                {"Metric":"MaxDD (%)","Strategy": float('nan'), "Benchmark": float('nan')},
            ],
            "plan": [],
            "equity_dates": [],
            "equity_values": [],
            "benchmark_values": [],
            "capital": capital,
            "tickers": tickers,
            "benchmark": benchmark,
            "start": start,
            "end": end,
            "rebalance": rebalance,
            "target_vol": target_vol,
            "riskoff_damp": riskoff_damp,
            "sma_days": sma_days,
            "costs_bps": costs_bps,
            "top_n": top_n,
            "error": "No se pudieron descargar precios para los tickers/periodo seleccionado. Verifique tickers o intente con otro rango."
        }
    if benchmark not in px.columns:
        # sometimes benchmark is last column name mismatch
        # try to map by upper
        cols_upper = {c.upper(): c for c in px.columns}
        if benchmark.upper() in cols_upper:
            benchmark_col = cols_upper[benchmark.upper()]
        else:
            benchmark_col = px.columns[-1]
    else:
        benchmark_col = benchmark

    # Select universe and benchmark series
    uni_cols = [c for c in px.columns if c.upper() in {t.upper() for t in tickers}]
    if not len(uni_cols):
        uni_cols = [c for c in px.columns if c != benchmark_col]
    px_uni = px[uni_cols].dropna(how='all')
    bench_px = px[benchmark_col].dropna()

    # Momentum selection (optional)
    sel = _momentum_top(px_uni, top_n=top_n)
    px_sel = px_uni[sel]

    # Rebalance to period end
    rets = _pct_returns(px_sel)
    bench_rets = bench_px.pct_change().fillna(0.0)

    if rebalance.upper() in ('M','W','Q'):
        # Use modern aliases to reduce deprecation warnings
        rule = {'M':'ME','W':'W','Q':'QE-DEC'}[rebalance.upper()]
        rets = rets.resample(rule).apply(lambda x: (1+x).prod()-1)
        bench_rets = bench_rets.resample(rule).apply(lambda x: (1+x).prod()-1)

    # Vol targeting weights
    w = _vol_target_weights(rets, target_vol_ann=target_vol, window=20, max_leverage=2.0)

    # Portfolio returns pre filter
    port_ret = (w * rets).sum(axis=1)

    # Risk on/off filter
    bench_r = bench_rets.reindex(port_ret.index).fillna(0.0)
    bench_price = (1+bench_r).cumprod()
    damp = _risk_on_filter(bench_price, sma_days=sma_days, damp=riskoff_damp)
    port_ret_filtered = port_ret * damp

    # Costs per rebalance change
    costs = 0.0
    if w.shape[0] > 1:
        turnover = (w.diff().abs().sum(axis=1)).fillna(0.0)
        costs = (turnover * (costs_bps/10000.0)).astype(float)
    net_ret = port_ret_filtered - costs

    # Equity curves
    eq = capital * (1 + net_ret).cumprod()
    bench_eq = capital * (1 + bench_r).cumprod()

    # KPIs
    ann = {'M':12,'W':52,'Q':4}.get(rebalance.upper(), 252)
    mu_s = net_ret.mean() * ann
    sd_s = net_ret.std() * np.sqrt(ann)
    mu_b = bench_r.mean() * ann
    sd_b = bench_r.std() * np.sqrt(ann)

    def max_drawdown(series: pd.Series) -> float:
        if len(series) == 0:
            return np.nan
        roll_max = series.cummax()
        dd = 1 - series/roll_max
        return float(dd.max())

    kpis = [
        {"Metric":"CAGR","Strategy": float(mu_s), "Benchmark": float(mu_b)},
        {"Metric":"Vol (%)","Strategy": float(sd_s*100), "Benchmark": float(sd_b*100)},
        {"Metric":"Sharpe","Strategy": float(mu_s / sd_s) if sd_s>0 else np.nan, "Benchmark": float(mu_b / sd_b) if sd_b>0 else np.nan},
        {"Metric":"MaxDD (%)","Strategy": float(max_drawdown(eq)) * 100.0, "Benchmark": float(max_drawdown(bench_eq)) * 100.0},
    ]

    # Plan simple por señales (momentum vs benchmark y drawdown)
    # Señal "Buy" si retorno 6m > benchmark y drawdown moderado; "Reduce/Sell" si drawdown alto
    plan_rows = []
    if px_sel.shape[0] >= 2:
        lb = min(126, max(1, px_sel.shape[0]-1))
        mom6 = (px_sel / px_sel.shift(lb) - 1).iloc[-1].dropna()
    else:
        mom6 = pd.Series(dtype=float)
    for t in px_sel.columns:
        m6 = float(mom6.get(t, np.nan))
        signal = "Hold"
        reason = []
        if np.isfinite(m6) and m6 > 0:
            signal = "Buy"
            reason.append("Momentum 6m positivo")
        if kpis[2]["Strategy"] >= 1.0:
            reason.append("Sharpe >= 1")
        plan_rows.append({
            "Ticker": t,
            "Signal": signal,
            "Sharpe": round(kpis[2]["Strategy"],2) if np.isfinite(kpis[2]["Strategy"]) else None,
            "Momentum6m": round(m6,3) if np.isfinite(m6) else None,
            "Reason": "; ".join(reason) if reason else "Señal neutral",
        })

    # Package result for template
    result = {
        "kpis": kpis,
        "plan": plan_rows,
        "equity_dates": [d.strftime('%Y-%m-%d') for d in eq.index],
        "equity_values": [float(v) for v in eq.values],
        "benchmark_values": [float(v) for v in bench_eq.reindex(eq.index).values],
        "capital": capital,
        "tickers": tickers,
        "benchmark": benchmark,
        "start": start,
        "end": end,
        "rebalance": rebalance,
        "target_vol": target_vol,
        "riskoff_damp": riskoff_damp,
        "sma_days": sma_days,
        "costs_bps": costs_bps,
        "top_n": top_n,
    }
    return result
