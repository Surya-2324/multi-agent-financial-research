# ================================================================
# ATLAS — Multi-Agent Financial Research Dashboard
# Polygon.io (price/history/news/52W) + Alpha Vantage (P/E/fundamentals)
# ================================================================

import os
import re
import time
import requests
import traceback
from datetime import datetime, timedelta
from typing import TypedDict, List

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from bs4 import BeautifulSoup

from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from dotenv import load_dotenv
import mlflow
import warnings
warnings.filterwarnings("ignore")

# ── SETUP ────────────────────────────────────────────────────────
load_dotenv()
HEADERS      = {"User-Agent": "Surya Prakash Gautam sprkashgautam.2002@gmail.com"}
POLYGON_KEY  = os.getenv("POLYGON_API_KEY",   "TrcZU06aAEQ5en6FIGLbnHgjnAfvWSr0")
AV_KEY       = os.getenv("ALPHA_VANTAGE_KEY", "L08WGK471ADL7BIH")
POLYGON_BASE = "https://api.polygon.io"
AV_BASE      = "https://www.alphavantage.co/query"
FINNHUB_KEY  = os.getenv("FINNHUB_API_KEY", "d0oj3bhr01qt9tic0b90d0oj3bhr01qt9tic0b9g")
FINNHUB_BASE = "https://finnhub.io/api/v1"

# In-memory cache — each ticker fetched once per session
_av_cache  = {}
_pg_cache  = {}

def finnhub_price(ticker: str):
    """Get real-time price from Finnhub (free, 60 calls/min).
    Falls back to previous close when markets are closed.
    Supports both US (AAPL) and UK (HSBA.L) tickers."""
    try:
        # Finnhub uses different format for UK: HSBA.L -> LSE:HSBA
        fh_symbol = ticker
        is_uk = ticker.upper().endswith(".L")
        if is_uk:
            fh_symbol = "LSE:" + ticker[:-2].upper()

        r = requests.get(
            f"{FINNHUB_BASE}/quote",
            params={"symbol": fh_symbol, "token": FINNHUB_KEY},
            timeout=10
        )
        data = r.json()
        price = data.get("c")      # current price (0 when market closed)
        prev  = data.get("pc")     # previous close (always available)
        # Use previous close as fallback when market is closed
        live_price = price if (price and float(price) > 0) else prev
        if live_price and float(live_price) > 0:
            live_price = round(float(live_price), 2)
            prev_price = round(float(prev or live_price), 2)
            # UK prices from Finnhub via LSE are in GBX (pence) — keep as pence
            # e.g. HSBC returns 672.5 meaning 672.5p — correct, display as "672p"
            return live_price, prev_price
    except Exception:
        pass
    return None, None

# MLflow governance
MLFLOW_ENABLED = bool(os.getenv("MLFLOW_TRACKING_URI"))
if MLFLOW_ENABLED:
    os.environ["MLFLOW_TRACKING_USERNAME"] = os.getenv("MLFLOW_TRACKING_USERNAME", "")
    os.environ["MLFLOW_TRACKING_PASSWORD"] = os.getenv("MLFLOW_TRACKING_PASSWORD", "")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
    try:
        mlflow.set_experiment("financial-research-agents")
    except Exception:
        MLFLOW_ENABLED = False

# ── LLM — Groq ───────────────────────────────────────────────────
print("🔧 Initialising Groq LLM...")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)

def groq_config_error():
    if not GROQ_API_KEY or not GROQ_API_KEY.strip():
        return "Groq API key missing. Set GROQ_API_KEY in HuggingFace Space secrets."
    return None

def is_groq_auth_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(x in msg for x in ["invalid api key", "invalid_api_key", "authentication", "401"])

print("✅ Groq LLM ready")

# ── Embeddings ────────────────────────────────────────────────────
print("🔧 Loading embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("✅ Embeddings ready")

# ── FASTAPI + CORS ────────────────────────────────────────────────
app = FastAPI(title="Atlas — Financial Research Dashboard")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=3600,
)

@app.options("/{rest_of_path:path}")
async def preflight_handler(rest_of_path: str):
    """Handle CORS preflight OPTIONS requests explicitly."""
    from fastapi.responses import Response
    return Response(
        status_code=200,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "*",
        }
    )

_company_list = None

def load_company_list():
    global _company_list
    if _company_list is None:
        data = requests.get("https://www.sec.gov/files/company_tickers.json", headers=HEADERS).json()
        _company_list = [{"ticker": e["ticker"], "name": e["title"]} for e in data.values()]
    return _company_list

# ── UK COMPANIES (LSE) ──────────────────────────────────────────
UK_COMPANIES = [
    {"ticker": "HSBA.L",  "name": "HSBC Holdings"},
    {"ticker": "BP.L",    "name": "BP plc"},
    {"ticker": "AZN.L",   "name": "AstraZeneca"},
    {"ticker": "SHEL.L",  "name": "Shell plc"},
    {"ticker": "ULVR.L",  "name": "Unilever"},
    {"ticker": "GSK.L",   "name": "GSK plc"},
    {"ticker": "RIO.L",   "name": "Rio Tinto"},
    {"ticker": "DGE.L",   "name": "Diageo"},
    {"ticker": "BATS.L",  "name": "British American Tobacco"},
    {"ticker": "VOD.L",   "name": "Vodafone Group"},
    {"ticker": "LLOY.L",  "name": "Lloyds Banking Group"},
    {"ticker": "BARC.L",  "name": "Barclays"},
    {"ticker": "RR.L",    "name": "Rolls-Royce Holdings"},
    {"ticker": "IAG.L",   "name": "International Airlines Group"},
    {"ticker": "TSCO.L",  "name": "Tesco"},
    {"ticker": "LGEN.L",  "name": "Legal & General"},
    {"ticker": "PRU.L",   "name": "Prudential"},
    {"ticker": "NG.L",    "name": "National Grid"},
    {"ticker": "BT-A.L",  "name": "BT Group"},
    {"ticker": "MKS.L",   "name": "Marks & Spencer"},
    {"ticker": "STAN.L",  "name": "Standard Chartered"},
    {"ticker": "NWG.L",   "name": "NatWest Group"},
    {"ticker": "AAL.L",   "name": "Anglo American"},
    {"ticker": "EXPN.L",  "name": "Experian"},
    {"ticker": "SBRY.L",  "name": "Sainsbury's"},
    {"ticker": "JD.L",    "name": "JD Sports Fashion"},
    {"ticker": "AUTO.L",  "name": "Auto Trader Group"},
    {"ticker": "OCDO.L",  "name": "Ocado Group"},
    {"ticker": "WPP.L",   "name": "WPP"},
    {"ticker": "REL.L",   "name": "RELX"},
]

def is_uk_ticker(ticker: str) -> bool:
    return ticker.upper().endswith(".L")

def get_combined_company_list():
    """Returns US + UK companies combined."""
    us = load_company_list()
    return us + UK_COMPANIES

# ════════════════════════════════════════════════════════════════
# POLYGON.IO — price, 52W, volume, history, news
# ════════════════════════════════════════════════════════════════
def pg_get(path: str, params: dict = {}):
    p = dict(params)
    p["apiKey"] = POLYGON_KEY
    r = requests.get(f"{POLYGON_BASE}{path}", params=p, timeout=15)
    return r.json()

def _uk_snapshot(ticker: str):
    """Get UK stock data via Alpha Vantage + Finnhub."""
    fh_price, fh_prev = finnhub_price(ticker)

    # Alpha Vantage overview for fundamentals
    ov = av_overview(ticker.replace(".L", ".LON"))
    if not ov:
        ov = av_overview(ticker)

    # Alpha Vantage quote for price fallback
    price = fh_price
    prev  = fh_prev
    if not price:
        try:
            av_q = requests.get(AV_BASE, params={
                "function": "GLOBAL_QUOTE", "symbol": ticker, "apikey": AV_KEY
            }, timeout=10).json()
            q = av_q.get("Global Quote", {})
            price = float(q.get("05. price", 0)) or None
            prev  = float(q.get("08. previous close", 0)) or price
        except Exception:
            pass

    result = {
        "price":          round(float(price), 2) if price else "N/A",
        "previous_close": round(float(prev), 2) if prev else "N/A",
        "volume":         "N/A",
        "52w_high":       float(ov.get("52WeekHigh", 0)) or "N/A",
        "52w_low":        float(ov.get("52WeekLow", 0)) or "N/A",
        "company":        ov.get("Name", ticker),
        "sector":         ov.get("Sector", "N/A"),
        "industry":       ov.get("Industry", "N/A"),
        "employees":      ov.get("FullTimeEmployees", "N/A"),
        "summary":        ov.get("Description", "No description available."),
        "website":        "",
        "market_cap":     ov.get("MarketCapitalization", "N/A"),
        "currency":       "GBP",
    }
    _pg_cache[ticker] = result
    return result


def polygon_snapshot(ticker: str):
    """Full snapshot — price, 52W high/low, volume, prev close.
    For UK tickers (.L), uses Alpha Vantage + Finnhub instead of Polygon."""
    if ticker in _pg_cache:
        return _pg_cache[ticker]

    # UK tickers — use Alpha Vantage for details + Finnhub for price
    if is_uk_ticker(ticker):
        return _uk_snapshot(ticker)

    snap = pg_get(f"/v2/snapshot/locale/us/markets/stocks/tickers/{ticker}")
    ts   = snap.get("ticker", {})
    day  = ts.get("day", {})
    prev = ts.get("prevDay", {})
    last = ts.get("lastTrade", {})
    min_ = ts.get("min", {})

    # 52W high/low from Polygon details endpoint
    det  = pg_get(f"/v3/reference/tickers/{ticker}")
    res  = det.get("results", {})

    # 1. Try Finnhub for real-time price (free, reliable)
    fh_price, fh_prev = finnhub_price(ticker)
    
    # 2. Fallback to Polygon snapshot
    snap_price = day.get("c") or min_.get("c") or last.get("p") or prev.get("c")
    
    # 3. Fallback to latest daily agg
    if not snap_price and not fh_price:
        today = datetime.now().strftime("%Y-%m-%d")
        week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
        agg_recent = pg_get(
            f"/v2/aggs/ticker/{ticker}/range/1/day/{week_ago}/{today}",
            {"adjusted": "true", "sort": "desc", "limit": "1"}
        )
        agg_res = agg_recent.get("results", [])
        if agg_res:
            snap_price = agg_res[0].get("c")

    price      = fh_price or snap_price or 0
    prev_close = fh_prev or prev.get("c") or price
    volume     = day.get("v") or prev.get("v", "N/A")

    # 52W via aggs
    date_from = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    date_to   = datetime.now().strftime("%Y-%m-%d")
    agg = pg_get(
        f"/v2/aggs/ticker/{ticker}/range/1/day/{date_from}/{date_to}",
        {"adjusted": "true", "sort": "asc", "limit": "365"}
    )
    agg_results = agg.get("results", [])
    if agg_results:
        _daily_cache[ticker.upper()] = (time.time(), agg_results)  # reused by /api/history
    w52_high =round(max(r["h"] for r in agg_results), 2) if agg_results else "N/A"
    w52_low  = round(min(r["l"] for r in agg_results), 2) if agg_results else "N/A"

    result = {
        "price":          round(float(price), 2) if price else "N/A",
        "previous_close": round(float(prev_close), 2) if prev_close else "N/A",
        "volume":         int(volume) if volume != "N/A" else "N/A",
        "52w_high":       w52_high,
        "52w_low":        w52_low,
        "company":        res.get("name", ticker.upper()),
        "sector":         res.get("sic_description", "N/A"),
        "industry":       res.get("sic_description", "N/A"),
        "employees":      res.get("total_employees", "N/A"),
        "summary":        res.get("description", "No description available."),
        "website":        res.get("homepage_url", ""),
        "market_cap":     res.get("market_cap", "N/A"),
        "currency":       res.get("currency_name", "usd").upper(),
    }
    _pg_cache[ticker] = result
    return result

PERIOD_DAYS   = {"1mo": 30, "6mo": 180, "1y": 365, "5y": 1825}
HIST_TTL_S    = 3600          # daily bars barely change intraday
_hist_cache   = {}            # (ticker, period) -> (fetched_at, data)
_daily_cache  = {}            # ticker -> (fetched_at, 1y of Polygon daily bars from polygon_snapshot)


class RateLimited(Exception):
    """Upstream provider refused the call because of its per-minute quota."""


def polygon_history(ticker: str, period: str = "6mo"):
    days      = PERIOD_DAYS.get(period, 180)
    date_from = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

    # The quote endpoint already fetched a year of bars: slice them instead of
    # spending another call from Polygon's 5/min free quota.
    daily = _daily_cache.get(ticker.upper())
    if daily and days <= 365 and time.time() - daily[0] < HIST_TTL_S:
        cutoff_ms = (datetime.now() - timedelta(days=days)).timestamp() * 1000
        results = [r for r in daily[1] if r["t"] >= cutoff_ms]
        if results:
            return _bars_to_history(results)

    date_to   = datetime.now().strftime("%Y-%m-%d")
    data      = pg_get(
        f"/v2/aggs/ticker/{ticker}/range/1/day/{date_from}/{date_to}",
        {"adjusted": "true", "sort": "asc", "limit": "5000"}
    )
    if data.get("status") == "ERROR" and "exceeded" in str(data.get("error", "")).lower():
        raise RateLimited(data.get("error"))
    results = data.get("results", [])
    if not results:
        return None
    return _bars_to_history(results)


def _bars_to_history(results):
    return {
        "dates":   [datetime.fromtimestamp(r["t"]/1000).strftime("%Y-%m-%d") for r in results],
        "prices":  [round(r["c"], 2) for r in results],
        "highs":   [round(r["h"], 2) for r in results],
        "lows":    [round(r["l"], 2) for r in results],
        "volumes": [int(r["v"]) for r in results],
    }

def polygon_news(ticker: str):
    data = pg_get("/v2/reference/news", {"ticker": ticker, "limit": "8", "order": "desc"})
    return [
        {
            "title":     n.get("title", "Untitled"),
            "publisher": n.get("publisher", {}).get("name", "News"),
            "link":      n.get("article_url", "#"),
        }
        for n in data.get("results", [])
    ]

# ════════════════════════════════════════════════════════════════
# ALPHA VANTAGE — P/E, Forward P/E, dividend, analyst target
# ════════════════════════════════════════════════════════════════
def av_overview(ticker: str):
    if ticker in _av_cache:
        return _av_cache[ticker]
    try:
        r    = requests.get(AV_BASE, params={"function": "OVERVIEW", "symbol": ticker, "apikey": AV_KEY}, timeout=15)
        data = r.json()
        if "Symbol" in data:
            _av_cache[ticker] = data
            return data
    except Exception:
        pass
    return {}

# ════════════════════════════════════════════════════════════════
# SEC 10-K HELPERS
# ════════════════════════════════════════════════════════════════
def get_cik(ticker: str):
    companies = requests.get("https://www.sec.gov/files/company_tickers.json", headers=HEADERS).json()
    for e in companies.values():
        if e["ticker"].upper() == ticker.upper():
            return str(e["cik_str"]).zfill(10)
    return None

def download_10k(cik: str, ticker: str):
    path = f"/tmp/{ticker}_10k.txt"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    url  = f"https://data.sec.gov/submissions/CIK{cik}.json"
    data = requests.get(url, headers=HEADERS).json()
    for i, form in enumerate(data["filings"]["recent"]["form"]):
        if form == "10-K":
            acc  = data["filings"]["recent"]["accessionNumber"][i].replace("-", "")
            doc  = data["filings"]["recent"]["primaryDocument"][i]
            durl = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{doc}"
            r    = requests.get(durl, headers=HEADERS)
            soup = BeautifulSoup(r.content, "lxml")
            for t in soup(["script", "style"]):
                t.decompose()
            clean = "\n".join(l.strip() for l in soup.get_text(" ").splitlines() if l.strip())
            with open(path, "w", encoding="utf-8") as f:
                f.write(clean)
            return clean
    return None

def retrieve_10k_context(ticker: str, question: str, k: int = 4):
    cik  = get_cik(ticker)
    if not cik:
        return None
    text = download_10k(cik, ticker)
    if not text:
        return None
    terms = {
        t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9]{2,}", question.lower())
        if t not in {"the","and","for","with","that","this","from","what","how","are"}
    }
    chunks = [text[i:i+1600] for i in range(0, len(text), 1200)]
    scored = sorted(
        [(sum(c.lower().count(t) for t in terms), i, c)
         for i, c in enumerate(chunks) if any(t in c.lower() for t in terms)],
        key=lambda x: (-x[0], x[1])
    )
    return "\n\n".join(c for _, _, c in scored[:k]) if scored else "\n\n".join(chunks[:k])

def get_live_data(ticker: str):
    try:
        pg = polygon_snapshot(ticker)
        ov = av_overview(ticker)
        return {
            "company":        pg.get("company", ticker),
            "current_price":  pg.get("price", "N/A"),
            "market_cap":     pg.get("market_cap", "N/A"),
            "pe_ratio":       ov.get("TrailingPE", "N/A"),
            "forward_pe":     ov.get("ForwardPE", "N/A"),
            "52w_high":       pg.get("52w_high", "N/A"),
            "52w_low":        pg.get("52w_low", "N/A"),
            "recommendation": "N/A",
        }
    except Exception:
        return {
            "company": ticker, "current_price": "N/A", "market_cap": "N/A",
            "pe_ratio": "N/A", "forward_pe": "N/A",
            "52w_high": "N/A", "52w_low": "N/A", "recommendation": "N/A",
        }

# ════════════════════════════════════════════════════════════════
# 4-AGENT PIPELINE
# ════════════════════════════════════════════════════════════════
class State(TypedDict):
    question: str; ticker: str; plan: List[str]
    rag_results: str; live_data: dict; final_report: str; timings: dict

def run_lightweight_analysis(ticker: str, question: str):
    timings = {}

    t0   = time.time()
    plan = [l.strip() for l in llm.invoke(
        f"Question: {question}\nBreak into 3 research tasks. Numbered list only."
    ).content.split("\n") if l.strip() and l[0].isdigit()]
    timings["planner"] = round(time.time()-t0, 2)

    t0      = time.time()
    context = retrieve_10k_context(ticker, question)
    if not context:
        return None
    rag_out = llm.invoke(
        f"Use ONLY this 10-K context. Cite specific numbers.\n"
        f"CONTEXT:\n{context}\nQUESTION: {question}\nKey findings:"
    ).content
    timings["rag"] = round(time.time()-t0, 2)

    t0        = time.time()
    live_data = get_live_data(ticker)
    timings["data"] = round(time.time()-t0, 2)

    t0   = time.time()
    live = (f"Company: {live_data['company']}  Price: ${live_data['current_price']}\n"
            f"Market Cap: {live_data['market_cap']}  P/E: {live_data['pe_ratio']}\n"
            f"52w: ${live_data['52w_low']} – ${live_data['52w_high']}")
    report = llm.invoke(
        f"Senior investment analyst. Question: {question}\n"
        f"PLAN: {plan}\n10-K FINDINGS: {rag_out}\nLIVE DATA: {live}\n"
        f"Write: 1. Summary 2. Key Strengths 3. Valuation 4. Recommendation"
    ).content
    timings["analyst"] = round(time.time()-t0, 2)

    return {"final_report": report, "timings": timings, "live_data": live_data}

# ════════════════════════════════════════════════════════════════
# API ROUTES
# ════════════════════════════════════════════════════════════════
@app.get("/api/search")
def api_search(q: str = ""):
    if not q:
        return {"results": []}
    companies = get_combined_company_list()
    ql = q.lower()
    tm = [c for c in companies if c["ticker"].lower().startswith(ql)]
    nm = [c for c in companies if ql in c["name"].lower() and c not in tm]
    return {"results": (tm + nm)[:12]}


def _analyst_label(ov: dict) -> str:
    """Convert Alpha Vantage analyst counts to a Buy/Hold/Sell label."""
    try:
        strong_buy = int(ov.get("AnalystRatingStrongBuy", 0) or 0)
        buy        = int(ov.get("AnalystRatingBuy", 0) or 0)
        hold       = int(ov.get("AnalystRatingHold", 0) or 0)
        sell       = int(ov.get("AnalystRatingSell", 0) or 0)
        strong_sell= int(ov.get("AnalystRatingStrongSell", 0) or 0)
        bullish = strong_buy + buy
        bearish = sell + strong_sell
        if bullish > hold and bullish > bearish:
            return "Buy"
        elif bearish > hold and bearish > bullish:
            return "Sell"
        elif hold > 0:
            return "Hold"
    except Exception:
        pass
    return "N/A"

@app.get("/api/quote/{ticker}")
def api_quote(ticker: str):
    try:
        pg = polygon_snapshot(ticker)
        ov = av_overview(ticker)
        return {
            "ticker":         ticker.upper(),
            "company":        pg.get("company", ticker.upper()),
            "price":          pg.get("price", "N/A"),
            "previous_close": pg.get("previous_close", "N/A"),
            "currency":       pg.get("currency", "USD"),
            "market_cap":     pg.get("market_cap", "N/A"),
            "pe_ratio":       ov.get("TrailingPE", "N/A"),
            "forward_pe":     ov.get("ForwardPE", "N/A"),
            "dividend_yield": ov.get("DividendYield", "N/A"),
            "52w_high":       pg.get("52w_high", "N/A"),
            "52w_low":        pg.get("52w_low", "N/A"),
            "volume":         pg.get("volume") or ov.get("AverageDailyVolume10Day", "N/A"),
            "avg_volume":     ov.get("50DayMovingAverage", "N/A"),
            "sector":         pg.get("sector", ov.get("Sector", "N/A")),
            "industry":       pg.get("industry", ov.get("Industry", "N/A")),
            "employees":      pg.get("employees", ov.get("FullTimeEmployees", "N/A")),
            "recommendation": _analyst_label(ov),
            "target_price":   ov.get("AnalystTargetPrice", "N/A"),
            "summary":        pg.get("summary", ov.get("Description", "No description available.")),
            "website":        pg.get("website", ""),
        }
    except Exception as e:
        return {"error": str(e)}

def av_history(ticker: str, period: str = "6mo"):
    """Daily bars from Alpha Vantage. Used for UK tickers and as the US fallback."""
    av_period = "full" if period in ("1y", "5y") else "compact"
    r = requests.get(AV_BASE, params={
        "function": "TIME_SERIES_DAILY",
        "symbol": ticker,
        "outputsize": av_period,
        "apikey": AV_KEY
    }, timeout=15)
    ts = r.json().get("Time Series (Daily)", {})
    if not ts:
        return None
    cutoff = (datetime.now() - timedelta(days=PERIOD_DAYS.get(period, 180))).strftime("%Y-%m-%d")
    dates, prices, highs, lows, volumes = [], [], [], [], []
    for date_str in sorted(ts.keys()):
        if date_str < cutoff:
            continue
        bar = ts[date_str]
        dates.append(date_str)
        prices.append(round(float(bar["4. close"]), 2))
        highs.append(round(float(bar["2. high"]), 2))
        lows.append(round(float(bar["3. low"]), 2))
        volumes.append(int(float(bar["5. volume"])))
    if not dates:
        return None
    return {"dates": dates, "prices": prices, "highs": highs, "lows": lows, "volumes": volumes}


@app.get("/api/history/{ticker}")
def api_history(ticker: str, period: str = "6mo"):
    key = (ticker.upper(), period)
    cached = _hist_cache.get(key)
    if cached and time.time() - cached[0] < HIST_TTL_S:
        return cached[1]

    rate_limited = False
    hist = None
    try:
        if is_uk_ticker(ticker):
            hist = av_history(ticker, period)
        else:
            try:
                hist = polygon_history(ticker, period)
            except RateLimited:
                rate_limited = True
            if not hist:
                hist = av_history(ticker, period)  # Polygon free tier is 5 calls/min
    except Exception as e:
        if cached:
            return cached[1]
        return {"error": str(e)}

    if hist:
        _hist_cache[key] = (time.time(), hist)
        return hist
    if cached:  # stale data beats an empty chart
        return cached[1]
    if rate_limited:
        return {"error": f"Price history for {ticker} is rate-limited by the data provider. Try again in a minute."}
    return {"error": f"No history for {ticker}"}

@app.get("/api/news/{ticker}")
def api_news(ticker: str):
    try:
        return {"news": polygon_news(ticker)}
    except Exception as e:
        return {"news": [], "error": str(e)}

class AnalyseRequest(BaseModel):
    ticker: str
    question: str

@app.post("/api/analyse")
def api_analyse(req: AnalyseRequest):
    ticker = req.ticker.upper()
    try:
        err = groq_config_error()
        if err:
            return {"error": err}
        t0     = time.time()
        result = run_lightweight_analysis(ticker, req.question)
        if not result:
            return {"error": f"Could not load 10-K for {ticker}."}
        total  = round(time.time()-t0, 2)
        if MLFLOW_ENABLED:
            try:
                with mlflow.start_run(run_name=f"{ticker}-dashboard"):
                    mlflow.log_param("ticker", ticker)
                    mlflow.log_param("question", req.question)
                    [mlflow.log_metric(f"{k}_time", v) for k, v in result["timings"].items()]
                    mlflow.log_metric("total_time", total)
            except Exception:
                pass
        return {
            "report":     result["final_report"],
            "timings":    result["timings"],
            "total_time": total,
            "live_data":  result["live_data"],
        }
    except Exception as e:
        traceback.print_exc()
        if is_groq_auth_error(e):
            return {"error": "Groq rejected the API key. Update GROQ_API_KEY in Space secrets."}
        return {"error": str(e)}

# ════════════════════════════════════════════════════════════════
# DASHBOARD
# ════════════════════════════════════════════════════════════════
with open("dashboard.html", encoding="utf-8") as f:
    DASHBOARD_HTML = f.read()

@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML
