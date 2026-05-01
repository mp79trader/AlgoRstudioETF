"""
===========================================================================================
ESTRATEGIA CUANTITATIVA PROFESIONAL PARA ETFs
Machine Learning + Algoritmo Genético + Optimización de Portafolio
Objetivo: Sharpe Ratio >= 1.1
Versión: 5.0 Python Professional
===========================================================================================
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.stats import norm
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Machine Learning
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Genetic Algorithm
from deap import base, creator, tools, algorithms

# Technical Indicators
import ta

# Configuración
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
np.random.seed(2025)

# ==================== CONFIGURACIÓN GLOBAL ====================
CONFIG = {
    'start_date': '2015-01-01',
    'initial_capital': 100000,
    'risk_free_rate': 0.02,
    'transaction_cost': 0.001,
    'rebalance_days': 30,
    'min_sharpe_target': 1.1,
    'max_allocation': 0.30,
    'min_allocation': 0.05,
    'var_confidence': 0.95,
    'ml_lookback': 252 * 3,
    'cv_splits': 5,
    'ga_population': 100,
    'ga_generations': 50,
    'n_estimators': 300,
    'max_depth': 15
}

# Pool de ETFs de alta calidad (ampliado y diversificado)
ETF_UNIVERSE = {
    'Equity_US': ['SPY', 'QQQ', 'VTI', 'VOO', 'VUG', 'VTV', 'IWM'],
    'Equity_Intl': ['EFA', 'VEA', 'EEM', 'VWO', 'EZU', 'FXI'],
    'Sector': ['XLK', 'XLV', 'XLF', 'XLE', 'XLY', 'XLI', 'XLP'],
    'Fixed_Income': ['AGG', 'BND', 'TLT', 'IEF', 'LQD', 'HYG', 'TIP'],
    'Alternatives': ['GLD', 'SLV', 'DBC', 'VNQ', 'REET', 'IAU'],
    'Volatility': ['VIXY', 'VXX']
}

# Estrategias predefinidas (mejoradas)
STRATEGIES = {
    'AGGRESSIVE_GROWTH': {
        'name': 'Crecimiento Agresivo ML',
        'etfs': ['QQQ', 'VUG', 'XLK', 'EEM', 'VNQ', 'GLD'],
        'risk_profile': 'high',
        'rebalance_freq': 30
    },
    'BALANCED_GROWTH': {
        'name': 'Crecimiento Balanceado Optimizado',
        'etfs': ['SPY', 'VEA', 'XLV', 'BND', 'GLD', 'VNQ'],
        'risk_profile': 'medium',
        'rebalance_freq': 60
    },
    'DEFENSIVE_INCOME': {
        'name': 'Defensiva con Ingreso',
        'etfs': ['VTV', 'LQD', 'TLT', 'VNQ', 'GLD', 'XLP'],
        'risk_profile': 'low',
        'rebalance_freq': 90
    },
    'TACTICAL_MOMENTUM': {
        'name': 'Momentum Táctico ML',
        'etfs': ['QQQ', 'EEM', 'XLK', 'GLD', 'VIXY', 'TLT'],
        'risk_profile': 'high',
        'rebalance_freq': 21
    }
}

# ==================== CLASE PRINCIPAL ====================
class AdvancedETFStrategy:
    """Estrategia cuantitativa profesional con ML y optimización genética"""
    
    def __init__(self, etf_list, start_date=CONFIG['start_date']):
        self.etf_list = etf_list
        self.start_date = start_date
        self.end_date = datetime.now().strftime('%Y-%m-%d')
        self.data = None
        self.returns = None
        self.features = None
        self.ml_models = {}
        self.optimal_weights = None
        self.scaler = StandardScaler()
        
    def download_data(self):
        """Descarga datos con manejo robusto de errores"""
        print("📥 Descargando datos de ETFs...")
        data = {}
        
        for etf in self.etf_list:
            try:
                df = yf.download(etf, start=self.start_date, end=self.end_date, 
                                progress=False)['Adj Close']
                if len(df) > 100:
                    data[etf] = df
                    print(f"  ✅ {etf}: {len(df)} días")
            except Exception as e:
                print(f"  ⚠️ Error descargando {etf}: {str(e)}")
        
        if len(data) < 1:
            # Fallback to strategy.py downloader if available
            try:
                from services.strategy import _download_prices
                # Use strategy.py robust downloader which has fallback to Stooq
                df_all = _download_prices(self.etf_list, self.start_date, self.end_date)
                
                # Verify we got data back
                if df_all is not None and not df_all.empty:
                    # Drop columns that are all NaN first to prevent losing all rows
                    df_clean = df_all.dropna(axis=1, how='all')
                    # Then drop rows with any NaNs (common period)
                    self.data = df_clean.dropna()
                    
                    print(f"DEBUG: Pro Data Shape: {self.data.shape}")
                    if self.data.empty:
                         # Try ffill if strict dropna killed it
                         self.data = df_clean.ffill().dropna()
                         print(f"DEBUG: Pro Data Shape after ffill: {self.data.shape}")

                    self.returns = self.data.pct_change().fillna(0) # fillna 0 instead of dropna to keep shape if small
                    # drop first row only
                    if len(self.returns) > 0:
                         self.returns = self.returns.iloc[1:]
                    
                    print(f"\n✅ Datos recuperados vía robust downloader: {len(self.data)} días")
                    return
            except ImportError:
                pass
            raise ValueError("❌ Datos insuficientes. No se pudieron descargar precios.")
        
        self.data = pd.DataFrame(data).dropna()
        self.returns = self.data.pct_change().dropna()
        print(f"\n✅ Datos procesados: {len(self.data)} días, {len(data)} ETFs\n")
        
    def engineer_features(self):
        """Ingeniería avanzada de características para ML"""
        print("🔧 Generando características técnicas avanzadas...")
        features_dict = {}
        
        for etf in self.returns.columns:
            df = pd.DataFrame(index=self.returns.index)
            prices = self.data[etf]
            
            # Returns y lags
            df['returns'] = self.returns[etf]
            for lag in [1, 2, 3, 5, 10, 21]:
                df[f'lag_{lag}'] = df['returns'].shift(lag)
            
            # Medias móviles y señales
            for period in [5, 10, 20, 50, 100, 200]:
                df[f'sma_{period}'] = prices.rolling(period).mean()
                df[f'ema_{period}'] = prices.ewm(span=period).mean()
            
            df['sma_cross'] = (df['sma_50'] > df['sma_200']).astype(int)
            df['price_to_sma50'] = prices / df['sma_50']
            df['price_to_sma200'] = prices / df['sma_200']
            
            # Volatilidad
            for period in [5, 10, 21, 63]:
                df[f'vol_{period}'] = self.returns[etf].rolling(period).std() * np.sqrt(252)
            
            df['vol_ratio'] = df['vol_21'] / df['vol_63']
            
            # Indicadores técnicos avanzados
            df['rsi'] = ta.momentum.RSIIndicator(prices).rsi()
            
            macd = ta.trend.MACD(prices)
            df['macd'] = macd.macd()
            df['macd_signal'] = macd.macd_signal()
            df['macd_diff'] = macd.macd_diff()
            
            bb = ta.volatility.BollingerBands(prices)
            df['bb_high'] = bb.bollinger_hband()
            df['bb_low'] = bb.bollinger_lband()
            df['bb_width'] = (df['bb_high'] - df['bb_low']) / prices
            
            df['atr'] = ta.volatility.AverageTrueRange(
                self.data[etf], self.data[etf], self.data[etf]
            ).average_true_range()
            
            # Momentum
            df['mom_5'] = prices.pct_change(5)
            df['mom_21'] = prices.pct_change(21)
            df['mom_63'] = prices.pct_change(63)
            
            # Estadísticas rodantes
            df['skew_21'] = self.returns[etf].rolling(21).skew()
            df['kurt_21'] = self.returns[etf].rolling(21).kurt()
            
            # Drawdown
            cummax = prices.cummax()
            df['drawdown'] = (prices - cummax) / cummax
            
            features_dict[etf] = df.dropna()
        
        self.features = features_dict
        print(f"✅ {len(self.features[self.etf_list[0]].columns)} características creadas\n")
    
    def train_ml_models(self):
        """Entrena modelos de ML para cada ETF"""
        print("🤖 Entrenando modelos de Machine Learning...")
        
        for etf in self.etf_list:
            try:
                df = self.features[etf].copy()
                
                # Target: retorno futuro a 5 días
                df['target'] = df['returns'].shift(-5)
                df = df.dropna()
                
                if len(df) < 200:
                    print(f"  ⚠️ {etf}: Datos insuficientes ({len(df)} muestras)")
                    continue
                
                # Preparar datos
                feature_cols = [c for c in df.columns if c not in ['returns', 'target']]
                X = df[feature_cols].iloc[:-5]
                y = df['target'].iloc[:-5]
                
                # Normalizar
                X_scaled = self.scaler.fit_transform(X)
                
                # Ensemble de modelos
                rf_model = RandomForestRegressor(
                    n_estimators=CONFIG['n_estimators'],
                    max_depth=CONFIG['max_depth'],
                    min_samples_split=10,
                    min_samples_leaf=5,
                    random_state=2025,
                    n_jobs=-1
                )
                
                gb_model = GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    random_state=2025
                )
                
                # Validación cruzada temporal
                tscv = TimeSeriesSplit(n_splits=CONFIG['cv_splits'])
                
                rf_scores = cross_val_score(rf_model, X_scaled, y, cv=tscv, 
                                           scoring='neg_mean_squared_error', n_jobs=-1)
                gb_scores = cross_val_score(gb_model, X_scaled, y, cv=tscv, 
                                           scoring='neg_mean_squared_error', n_jobs=-1)
                
                # Entrenar modelo final
                rf_model.fit(X_scaled, y)
                gb_model.fit(X_scaled, y)
                
                # Guardar ambos modelos
                self.ml_models[etf] = {
                    'rf': rf_model,
                    'gb': gb_model,
                    'scaler': self.scaler,
                    'features': feature_cols,
                    'rf_score': -rf_scores.mean(),
                    'gb_score': -gb_scores.mean()
                }
                
                print(f"  ✅ {etf}: RF RMSE={-rf_scores.mean():.6f} | "
                      f"GB RMSE={-gb_scores.mean():.6f}")
                
            except Exception as e:
                print(f"  ❌ Error en {etf}: {str(e)}")
        
        print(f"\n✅ {len(self.ml_models)} modelos entrenados exitosamente\n")
    
    def predict_returns(self):
        """Genera predicciones ensemble para todos los ETFs"""
        predictions = {}
        
        for etf, models in self.ml_models.items():
            try:
                df = self.features[etf].tail(1)
                X = df[models['features']]
                X_scaled = models['scaler'].transform(X)
                
                # Ensemble: promedio ponderado por performance
                rf_pred = models['rf'].predict(X_scaled)[0]
                gb_pred = models['gb'].predict(X_scaled)[0]
                
                # Ponderación inversa al error
                rf_weight = 1 / (models['rf_score'] + 1e-6)
                gb_weight = 1 / (models['gb_score'] + 1e-6)
                total_weight = rf_weight + gb_weight
                
                ensemble_pred = (rf_pred * rf_weight + gb_pred * gb_weight) / total_weight
                predictions[etf] = ensemble_pred
                
            except Exception as e:
                print(f"⚠️ Error predicción {etf}: {str(e)}")
                predictions[etf] = 0
        
        return pd.Series(predictions)
    
    def optimize_portfolio_genetic(self, expected_returns, cov_matrix):
        """Optimización de portafolio con algoritmo genético"""
        print("🧬 Optimizando portafolio con Algoritmo Genético...")
        
        n_assets = len(expected_returns)
        
        # Configurar DEAP
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMax)
        
        toolbox = base.Toolbox()
        toolbox.register("attr_float", np.random.uniform, 0, 1)
        toolbox.register("individual", tools.initRepeat, creator.Individual, 
                        toolbox.attr_float, n=n_assets)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        
        def evaluate_portfolio(individual):
            """Función fitness: maximizar Sharpe Ratio"""
            weights = np.array(individual)
            weights = weights / weights.sum()  # Normalizar
            
            # Aplicar restricciones
            if np.any(weights < CONFIG['min_allocation']) or \
               np.any(weights > CONFIG['max_allocation']):
                return (-1000,)
            
            port_return = np.dot(weights, expected_returns) * 252
            port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * 252, weights)))
            
            if port_vol == 0:
                return (-1000,)
            
            sharpe = (port_return - CONFIG['risk_free_rate']) / port_vol
            return (sharpe,)
        
        toolbox.register("evaluate", evaluate_portfolio)
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.2, indpb=0.2)
        toolbox.register("select", tools.selTournament, tournsize=3)
        
        # Ejecutar algoritmo genético
        pop = toolbox.population(n=CONFIG['ga_population'])
        hof = tools.HallOfFame(1)
        
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("max", np.max)
        stats.register("avg", np.mean)
        
        pop, logbook = algorithms.eaSimple(
            pop, toolbox,
            cxpb=0.7, mutpb=0.2,
            ngen=CONFIG['ga_generations'],
            stats=stats, halloffame=hof,
            verbose=False
        )
        
        # Mejor solución
        best_weights = np.array(hof[0])
        best_weights = best_weights / best_weights.sum()
        
        # Ajustar restricciones finales
        best_weights = np.clip(best_weights, CONFIG['min_allocation'], 
                              CONFIG['max_allocation'])
        best_weights = best_weights / best_weights.sum()
        
        sharpe_final = evaluate_portfolio(best_weights)[0]
        
        print(f"✅ Sharpe Ratio Optimizado: {sharpe_final:.3f}")
        
        return dict(zip(expected_returns.index, best_weights)), sharpe_final
    
    def backtest_strategy(self):
        """Backtesting completo de la estrategia"""
        print("📊 Ejecutando Backtesting Profesional...\n")
        
        # Generar señales
        predictions = self.predict_returns()
        
        # Optimizar portafolio
        cov_matrix = self.returns.cov()
        weights, sharpe = self.optimize_portfolio_genetic(predictions, cov_matrix)
        self.optimal_weights = weights
        
        # Simular operaciones
        portfolio_value = [CONFIG['initial_capital']]
        rebalance_dates = pd.date_range(
            start=self.returns.index[252], 
            end=self.returns.index[-1], 
            freq=f'{CONFIG["rebalance_days"]}D'
        )
        
        current_weights = weights.copy()
        
        for date in self.returns.index[252:]:
            daily_return = sum(self.returns.loc[date, etf] * current_weights.get(etf, 0) 
                             for etf in self.etf_list)
            
            # Aplicar costos de transacción en rebalanceo
            if date in rebalance_dates:
                transaction_cost = CONFIG['transaction_cost'] * sum(
                    abs(weights.get(etf, 0) - current_weights.get(etf, 0)) 
                    for etf in self.etf_list
                )
                daily_return -= transaction_cost
                current_weights = weights.copy()
            
            new_value = portfolio_value[-1] * (1 + daily_return)
            portfolio_value.append(new_value)
        
        # Crear serie de rendimientos
        portfolio_returns = pd.Series(
            portfolio_value[1:], 
            index=self.returns.index[252:]
        ).pct_change().dropna()
        
        return portfolio_returns
    
    def calculate_metrics(self, returns):
        """Calcula métricas de performance profesionales"""
        returns_clean = returns.dropna()
        
        if len(returns_clean) == 0:
            return None
        
        cum_return = (1 + returns_clean).prod() - 1
        ann_return = (1 + cum_return) ** (252 / len(returns_clean)) - 1
        ann_vol = returns_clean.std() * np.sqrt(252)
        sharpe = (ann_return - CONFIG['risk_free_rate']) / ann_vol
        
        # Sortino Ratio
        downside_returns = returns_clean[returns_clean < 0]
        downside_vol = downside_returns.std() * np.sqrt(252)
        sortino = (ann_return - CONFIG['risk_free_rate']) / downside_vol if downside_vol > 0 else 0
        
        # Maximum Drawdown
        cum_returns = (1 + returns_clean).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns - running_max) / running_max
        max_dd = drawdown.min()
        
        # Value at Risk
        var_95 = returns_clean.quantile(0.05)
        cvar_95 = returns_clean[returns_clean <= var_95].mean()
        
        # Calmar Ratio
        calmar = ann_return / abs(max_dd) if max_dd != 0 else 0
        
        # Win Rate
        win_rate = (returns_clean > 0).sum() / len(returns_clean)
        
        metrics = {
            'Retorno Acumulado': f'{cum_return:.2%}',
            'Retorno Anualizado': f'{ann_return:.2%}',
            'Volatilidad Anual': f'{ann_vol:.2%}',
            'Sharpe Ratio': f'{sharpe:.3f}',
            'Sortino Ratio': f'{sortino:.3f}',
            'Calmar Ratio': f'{calmar:.3f}',
            'Max Drawdown': f'{max_dd:.2%}',
            'VaR 95%': f'{var_95:.2%}',
            'CVaR 95%': f'{cvar_95:.2%}',
            'Win Rate': f'{win_rate:.2%}',
            'Días Analizados': len(returns_clean)
        }
        
        return metrics, sharpe
    
    def generate_report(self, returns, metrics):
        """Genera reporte visual profesional"""
        print("\n" + "="*80)
        print("📈 REPORTE DE PERFORMANCE ESTRATEGIA CUANTITATIVA")
        print("="*80 + "\n")
        
        print("🎯 MÉTRICAS PRINCIPALES:")
        print("-" * 50)
        for key, value in metrics.items():
            print(f"  {key:.<35} {value}")
        
        print("\n💼 ASIGNACIÓN DE PORTAFOLIO ÓPTIMO:")
        print("-" * 50)
        if self.optimal_weights:
            for etf, weight in sorted(self.optimal_weights.items(), 
                                      key=lambda x: x[1], reverse=True):
                print(f"  {etf:.<10} {weight:>8.2%}")
        
        print("\n" + "="*80)
        print("✅ Análisis completado exitosamente")
        print("="*80 + "\n")


# ==================== FUNCIÓN EJECUTORA ====================
def run_analysis(strategy_name='AGGRESSIVE_GROWTH'):
    """Ejecuta análisis completo de estrategia"""
    
    print("\n" + "🚀"*40)
    print(f"  ESTRATEGIA CUANTITATIVA PROFESIONAL")
    print(f"  Estrategia: {STRATEGIES[strategy_name]['name']}")
    print("🚀"*40 + "\n")
    
    # Inicializar estrategia
    etfs = STRATEGIES[strategy_name]['etfs']
    strategy = AdvancedETFStrategy(etfs)
    
    # Pipeline completo
    strategy.download_data()
    strategy.engineer_features()
    strategy.train_ml_models()
    
    # Backtesting
    returns = strategy.backtest_strategy()
    metrics, sharpe = strategy.calculate_metrics(returns)
    
    # Validación Sharpe
    if sharpe >= CONFIG['min_sharpe_target']:
        print(f"\n✅ OBJETIVO CUMPLIDO: Sharpe Ratio = {sharpe:.3f} >= {CONFIG['min_sharpe_target']}")
    else:
        print(f"\n⚠️ Sharpe Ratio = {sharpe:.3f} < {CONFIG['min_sharpe_target']} (ajustar parámetros)")
    
    # Reporte
    strategy.generate_report(returns, metrics)
    
    return strategy, returns, metrics

def run_backtest(cfg: dict) -> dict:
    """
    Adapter function to run AdvancedETFStrategy from the web UI.
    Returns a dictionary compatible with the index.html template.
    """
    try:
        # 1. Parse Config
        tickers = cfg.get('tickers', ['SPY', 'QQQ', 'GLD', 'TLT'])
        if isinstance(tickers, str):
            tickers = [t.strip() for t in tickers.split(',')]
        
        start = cfg.get('start', '2018-01-01')
        end = cfg.get('end', datetime.now().strftime('%Y-%m-%d'))
        capital = float(cfg.get('capital', 10000))
        
        # Adjust genetic algo params for speed in web context
        # Ensure CONFIG is accessible
        global CONFIG
        if 'CONFIG' not in globals():
             # Fallback default config if not found
             CONFIG = {
                'start_date': '2015-01-01',
                'initial_capital': 100000,
                'risk_free_rate': 0.02,
                'transaction_cost': 0.001,
                'rebalance_days': 30,
                'min_sharpe_target': 1.1,
                'max_allocation': 0.30,
                'min_allocation': 0.05,
                'var_confidence': 0.95,
                'ml_lookback': 252 * 3,
                'cv_splits': 5,
                'ga_population': 100,
                'ga_generations': 50,
                'n_estimators': 300,
                'max_depth': 15
            }
            
        CONFIG['ga_population'] = 20
        CONFIG['ga_generations'] = 10
        CONFIG['n_estimators'] = 50  # faster RF
        CONFIG['cv_splits'] = 3
        
        # 2. Initialize Strategy
        strat = AdvancedETFStrategy(tickers, start_date=start)
        strat.end_date = end
        
        # 3. Run Pipeline
        try:
            strat.download_data()
        except Exception as e:
            return {
                "error": f"Error descargando datos: {str(e)}",
                "kpis": [], "plan": []
            }

        # Check data sufficiency
        if strat.data is None or strat.data.empty:
             return {
                "error": "No se pudieron descargar datos para los tickers seleccionados.",
                "kpis": [], "plan": []
            }

        try:
            strat.engineer_features()
            strat.train_ml_models()
        except Exception as e:
            # If ML fails (e.g. not enough data), we might want to fallback or error
            print(f"ML Warning: {e}")
        
        # Backtest
        try:
            returns = strat.backtest_strategy()
        except Exception as e:
             # If backtest fails (e.g. optimizer issue), return error or empty returns
             print(f"Backtest failed: {e}")
             returns = pd.Series(dtype=float)
        
        # Metrics
        if returns.empty:
             metrics = {
                'Retorno Anualizado': '0.0%',
                'Volatilidad Anual': '0.0%',
                'Sharpe Ratio': 0.0,
                'Max Drawdown': '0.0%',
                'Win Rate': '0.0%'
             }
             sharpe = 0.0
        else:
             metrics, sharpe = strat.calculate_metrics(returns)
        
        # Benchmark (SPY) for comparison
        bench_returns = pd.Series(dtype=float)
        try:
            from services.strategy import _download_prices
            bench_df = _download_prices(['SPY'], start, end)
            if bench_df is not None and not bench_df.empty:
                bench_returns = bench_df['SPY'].pct_change().dropna()
                # Align dates
                bench_returns = bench_returns.reindex(returns.index).fillna(0)
        except:
            pass
            
        # Calculate Benchmark Metrics
        if not bench_returns.empty:
            cum_b = (1 + bench_returns).prod() - 1
            ann_b = (1 + cum_b) ** (252 / len(bench_returns)) - 1
            vol_b = bench_returns.std() * np.sqrt(252)
            sharpe_b = (ann_b - 0.02) / vol_b if vol_b > 0 else 0
            
            # Max DD Bench
            cum_b_series = (1 + bench_returns).cumprod()
            dd_b = (cum_b_series - cum_b_series.cummax()) / cum_b_series.cummax()
            max_dd_b = dd_b.min()
        else:
            ann_b, vol_b, sharpe_b, max_dd_b = 0, 0, 0, 0

        # Format KPIs for UI
        # 'Retorno Anualizado': '12.5%' -> float 0.125
        def parse_pct(s):
            try:
                return float(s.strip('%')) / 100.0
            except:
                return 0.0
            
        kpis = [
            {"Metric": "CAGR", "Strategy": parse_pct(metrics['Retorno Anualizado']), "Benchmark": ann_b},
            {"Metric": "Vol (%)", "Strategy": parse_pct(metrics['Volatilidad Anual']) * 100, "Benchmark": vol_b * 100},
            {"Metric": "Sharpe", "Strategy": float(metrics['Sharpe Ratio']), "Benchmark": sharpe_b},
            {"Metric": "MaxDD (%)", "Strategy": parse_pct(metrics['Max Drawdown']) * 100, "Benchmark": max_dd_b * 100},
            {"Metric": "Win Rate", "Strategy": parse_pct(metrics['Win Rate']), "Benchmark": 0.0}, # Benchmark winrate not calc
        ]
        
        # Equity Curve
        eq_curve = (1 + returns).cumprod() * capital
        if not bench_returns.empty:
            bench_curve = (1 + bench_returns).cumprod() * capital
        else:
            bench_curve = pd.Series(capital, index=eq_curve.index)

        # Plan (Allocation)
        plan_rows = []
        if strat.optimal_weights:
            for t, w in strat.optimal_weights.items():
                if w > 0.001: # Filter small weights
                    signal = "Buy" if w > 0.05 else "Hold"
                    plan_rows.append({
                        "Ticker": t,
                        "Signal": signal,
                        "Sharpe": round(float(metrics['Sharpe Ratio']), 2),
                        "Momentum6m": round(w * 100, 1), # Reusing column for Weight %
                        "Reason": f"Peso óptimo: {w*100:.1f}% (ML+Genetic)"
                    })
        
        # Package Result
        return {
            "kpis": kpis,
            "plan": plan_rows,
            "equity_dates": [d.strftime('%Y-%m-%d') for d in eq_curve.index],
            "equity_values": [float(v) for v in eq_curve.values],
            "benchmark_values": [float(v) for v in bench_curve.values],
            "capital": capital,
            "tickers": tickers,
            "benchmark": cfg.get('benchmark', 'SPY'),
            "start": start,
            "end": end,
            "rebalance": cfg.get('rebalance', 'M'),
            "target_vol": cfg.get('target_vol', 0.10),
            "engine": "pro"
        }

    except Exception as e:
        import traceback
        import pandas as pd
        traceback.print_exc()
        # Fallback to empty values if metrics failed
        if 'metrics' not in locals():
             metrics = {
                'Retorno Anualizado': '0.0%',
                'Volatilidad Anual': '0.0%',
                'Sharpe Ratio': 0.0,
                'Max Drawdown': '0.0%',
                'Win Rate': '0.0%'
             }
             sharpe = 0.0
             returns = pd.Series(dtype=float)

        return {
            "error": f"Error interno en motor Pro: {str(e)}",
            "kpis": [],
            "plan": []
        }
