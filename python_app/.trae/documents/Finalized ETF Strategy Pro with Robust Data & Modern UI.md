I have completed all the requested tasks to finalize the application, harden the data downloading, and improve the UI.

### 1. Robust Data Downloader (`services/strategy.py`)
- **Implemented Batch & Retries**: Added logic to try batch downloads first, then fall back to individual tickers with retries.
- **Added Stooq Fallback**: Integrated `pandas_datareader` with `stooq` as a backup source when `yfinance` fails (e.g. due to rate limits or network blocks).
- **Added Caching**: Successful downloads are cached to `prices.parquet` to speed up subsequent runs and reduce API hits.

### 2. "Pro" Strategy Integration (`services/llamaETFPro.py`)
- **Created Adapter**: Added a `run_backtest(cfg)` function to bridge the web UI with the `AdvancedETFStrategy` class.
- **Optimization**: Tuned genetic algorithm parameters (population=20, gen=10) for faster web execution.
- **Data Patch**: Patched the Pro strategy to use the robust `strategy.py` downloader, ensuring it benefits from the Stooq fallback.
- **Output Formatting**: Formatted results (KPIs, Plan, Equity Curve) to match the JSON structure required by the frontend.

### 3. Modern UI/UX (`templates/index.html`)
- **Tabbed Interface**: Organized content into "Resumen", "Gráfico", and "Plan de Acción" tabs.
- **Presets**: Added quick-start buttons (Core US, Tech, Defensive, All Weather) to populate the form.
- **Verdict Banner**: Added a visual banner showing whether the strategy outperforms the benchmark.
- **Responsive Layout**: Implemented a clean, sidebar-based layout using a modern color palette and `Inter` font.
- **Visual Indicators**: Added color-coded tags (Buy/Sell/Hold) and performance metrics.

### 4. Dependencies
- **Installed Packages**: `scikit-learn`, `deap`, `ta`, `plotly`, `seaborn`, `matplotlib`, `pandas-datareader`.
- **Updated `requirements.txt`**: Persisted all new dependencies.

The application is now fully functional with both "Basic" and "Pro" engines, robust against data failures, and sports a professional UI. You can run it using `python app.py` (or the existing batch script).