# AlgoRstudioETF 📈

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**AlgoRstudioETF** es una plataforma avanzada de trading algorítmico y backtesting diseñada específicamente para carteras de ETFs. Combina análisis técnico robusto, optimización mediante algoritmos genéticos y una interfaz web moderna para ofrecer una experiencia de inversión profesional.

## 🚀 Características Principales

### 1. Robustez en Datos
- **Batch & Retries**: Lógica de descarga optimizada con reintentos automáticos.
- **Stooq Fallback**: Integración con Stooq como respaldo cuando fallan otras fuentes (como yfinance).
- **Caching**: Almacenamiento local en formato Parquet para reducir latencia y consumo de APIs.

### 2. Motor de Estrategia "Pro"
- **Algoritmos Genéticos**: Optimización de parámetros utilizando la librería `deap`.
- **KPIs Avanzados**: Cálculo de Sharpe Ratio, Drawdown máximo, y comparación contra benchmarks.
- **Plan de Acción**: Generación automática de señales de Compra/Venta/Mantenimiento.

### 3. Interfaz de Usuario Moderna
- **Dashboard Interactivo**: Visualización de curvas de equidad y métricas clave con Plotly.
- **Presets de Estrategia**: Configuraciones rápidas para carteras tecnológicas, defensivas, "All Weather", etc.
- **Diseño Responsive**: Interfaz limpia y funcional basada en pestañas.

## 🛠️ Instalación

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/mp79trader/AlgoRstudioETF.git
   cd AlgoRstudioETF
   ```

2. **Configurar el entorno virtual:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # En Windows: .venv\Scripts\activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install -r python_app/requirements.txt
   ```

## 📖 Uso

Para iniciar la aplicación web:

```bash
cd python_app
python app.py
```

Luego, abre tu navegador en `http://localhost:5000`.

## 📂 Estructura del Proyecto

- `python_app/app.py`: Punto de entrada de la aplicación Flask.
- `python_app/services/`: Lógica central de descarga de datos y motores de estrategia.
- `python_app/templates/`: Plantillas HTML para la interfaz web.
- `python_app/static/`: Archivos CSS/JS estáticos.

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo [LICENSE](LICENSE) para más detalles.

---
Desarrollado con ❤️ para la comunidad de trading algorítmico.
