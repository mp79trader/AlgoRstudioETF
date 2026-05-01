import os
from datetime import datetime, timedelta
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Optional

from services.strategy import run_backtest
try:
    # optional pro engine
    from services.llamaETFPro import run_backtest as run_backtest_pro  # type: ignore
    print("✅ Pro Engine imported successfully")
except Exception as e:
    print(f"❌ Failed to import Pro Engine: {e}")
    import traceback
    traceback.print_exc()
    run_backtest_pro = None  # type: ignore

app = FastAPI(title="ETF Strategy Pro", version="1.0.0")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

# Mount static and templates
if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATE_DIR)


class RunRequest(BaseModel):
    tickers: List[str]
    benchmark: str = "SPY"
    capital: float = 10000.0
    start: Optional[str] = None  # YYYY-MM-DD
    end: Optional[str] = None
    rebalance: str = "M"  # M: monthly, W: weekly
    target_vol: float = 0.10  # annual target volatility
    riskoff_damp: float = 0.3
    sma_days: int = 200
    costs_bps: float = 5.0  # per transaction
    top_n: int = 6  # optional momentum top selection
    engine: Optional[str] = "basic"


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    default = {
        "tickers": "VOO,XLK,GLD,TLT",
        "benchmark": "SPY",
        "capital": 10000,
        "start": (datetime.utcnow() - timedelta(days=365*5)).date().isoformat(),
        "end": datetime.utcnow().date().isoformat(),
        "rebalance": "M",
        "target_vol": 0.10,
        "riskoff_damp": 0.3,
        "sma_days": 200,
        "costs_bps": 5.0,
        "top_n": 6,
        "engine": "basic",
    }
    return templates.TemplateResponse("index.html", {"request": request, **default, "form": default})


@app.post("/run", response_class=HTMLResponse)
async def run_form(
    request: Request,
    tickers: str = Form(...),
    benchmark: str = Form("SPY"),
    capital: float = Form(10000.0),
    start: str = Form(None),
    end: str = Form(None),
    rebalance: str = Form("M"),
    target_vol: float = Form(0.10),
    riskoff_damp: float = Form(0.3),
    sma_days: int = Form(200),
    costs_bps: float = Form(5.0),
    top_n: int = Form(6),
    engine: str = Form("basic"),
):
    print(f"--- RUN REQUEST: Engine={engine} Tickers={tickers} ---")
    tickers_clean = tickers.replace('[','').replace(']','').replace('"','').replace("'",'')
    rr = RunRequest(
        tickers=[t.strip().upper() for t in tickers_clean.split(',') if t.strip()],
        benchmark=benchmark.strip().upper(),
        capital=capital,
        start=start or None,
        end=end or None,
        rebalance=rebalance,
        target_vol=target_vol,
        riskoff_damp=riskoff_damp,
        sma_days=sma_days,
        costs_bps=costs_bps,
        top_n=top_n,
        engine=engine,
    )
    engine_use = (engine or "basic").strip().lower()
    if engine_use == "pro" and run_backtest_pro is not None:
        result = run_backtest_pro(rr.model_dump())  # type: ignore
    else:
        result = run_backtest(rr.model_dump())
    ctx = {"request": request, **result, "form": rr.model_dump(), "engine": engine_use}
    return templates.TemplateResponse("index.html", ctx)


@app.post("/api/run")
async def run_api(payload: RunRequest):
    result = run_backtest(payload.model_dump())
    return JSONResponse(result)


@app.post("/export")
async def export_csv(
    tickers: str = Form(...),
    benchmark: str = Form("SPY"),
    capital: float = Form(10000.0),
    start: str = Form(None),
    end: str = Form(None),
    rebalance: str = Form("M"),
    target_vol: float = Form(0.10),
    riskoff_damp: float = Form(0.3),
    sma_days: int = Form(200),
    costs_bps: float = Form(5.0),
    top_n: int = Form(6),
    engine: str = Form("basic"),
):
    rr = RunRequest(
        tickers=[t.strip().upper() for t in tickers.split(',') if t.strip()],
        benchmark=benchmark.strip().upper(),
        capital=capital,
        start=start or None,
        end=end or None,
        rebalance=rebalance,
        target_vol=target_vol,
        riskoff_damp=riskoff_damp,
        sma_days=sma_days,
        costs_bps=costs_bps,
        top_n=top_n,
        engine=engine,
    )
    engine_use = (engine or "basic").strip().lower()
    if engine_use == "pro" and run_backtest_pro is not None:
        result = run_backtest_pro(rr.model_dump())  # type: ignore
    else:
        result = run_backtest(rr.model_dump())

    import io, csv
    from fastapi.responses import StreamingResponse
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["Ticker","Signal","Sharpe","Momentum6m","Reason"], extrasaction='ignore')
    writer.writeheader()
    for row in result.get("plan", []):
        writer.writerow(row)
    output.seek(0)
    return StreamingResponse(iter([output.read()]), media_type="text/csv", headers={"Content-Disposition":"attachment; filename=plan.csv"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)), reload=True)
