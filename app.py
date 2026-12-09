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

from retrieval import BM25, make_chunks, round_robin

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
# SEC asks for a contact in the User-Agent: set SEC_USER_AGENT="Name you@example.com" as a secret
HEADERS      = {"User-Agent": os.getenv("SEC_USER_AGENT", "atlas-financial-research admin@example.com")}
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

# Groq retires models without notice (llama-3.3-70b-versatile now returns 404), so pick
# from what the account can actually use. GROQ_MODEL in the environment wins if available.
GROQ_PREFERRED = [
    "openai/gpt-oss-120b",
    "moonshotai/kimi-k2-instruct-0905",
    "moonshotai/kimi-k2-instruct",
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]


def resolve_groq_model() -> str:
    wanted = [m for m in [os.getenv("GROQ_MODEL")] if m] + GROQ_PREFERRED
    try:
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {GROQ_API_KEY}"}, timeout=10)
        available = {m["id"] for m in r.json().get("data", []) if m.get("active", True)}
    except Exception:
        available = set()
    if not available:
        return wanted[0]
    for m in wanted:
        if m in available:
            return m
    chat = sorted(m for m in available if not any(x in m for x in ("whisper", "guard", "tts", "embed")))
    return chat[0] if chat else wanted[0]


GROQ_MODEL = resolve_groq_model()
print(f"✅ Groq model: {GROQ_MODEL}")
llm = ChatGroq(model=GROQ_MODEL, temperature=0.2, api_key=GROQ_API_KEY)


def ask_llm(prompt: str) -> str:
    """LLM call with any <think>...</think> reasoning stripped (Qwen-style models emit it)."""
    out = llm.invoke(prompt).content
    return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()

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
    _pg_cache[ticker] = (time.time(), SNAP_TTL_S if price else 30, result)
    return result


def polygon_snapshot(ticker: str):
    """Full snapshot — price, 52W high/low, volume, prev close.
    For UK tickers (.L), uses Alpha Vantage + Finnhub instead of Polygon."""
    hit = _pg_cache.get(ticker)
    if hit and time.time() - hit[0] < hit[1]:
        return hit[2]

    # UK tickers — use Alpha Vantage for details + Finnhub for price
    if is_uk_ticker(ticker):
        return _uk_snapshot(ticker)

    # Polygon free plan: no /v2/snapshot (403), 5 calls/min. Two calls cover everything:
    # reference details (cached 24h) and one year of daily bars (shared with /api/history).
    res = _ticker_details(ticker)
    try:
        bars = year_bars(ticker)
    except RateLimited:
        bars = []
    last     = bars[-1] if bars else {}
    prev_bar = bars[-2] if len(bars) > 1 else {}

    # Finnhub gives the live price; otherwise fall back to the latest daily close
    fh_price, fh_prev = finnhub_price(ticker)
    price      = fh_price or last.get("c") or 0
    prev_close = fh_prev or prev_bar.get("c") or price
    volume     = last.get("v", "N/A")
    w52_high = round(max(r["h"] for r in bars), 2) if bars else "N/A"
    w52_low  = round(min(r["l"] for r in bars), 2) if bars else "N/A"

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
    # Complete results live 5 min; partial ones (rate-limited) only 30s so they get retried
    _pg_cache[ticker] = (time.time(), SNAP_TTL_S if bars and res else 30, result)
    return result

PERIOD_DAYS   = {"1mo": 30, "6mo": 180, "1y": 365, "5y": 1825}
HIST_TTL_S    = 3600          # daily bars barely change intraday
SNAP_TTL_S    = 300           # quote snapshot freshness
_hist_cache   = {}            # (ticker, period) -> (fetched_at, data)
_daily_cache  = {}            # ticker -> (fetched_at, 1y of Polygon daily bars)
_details_cache = {}           # ticker -> (fetched_at, Polygon reference details)


class RateLimited(Exception):
    """Upstream provider refused the call because of its per-minute quota."""


def _rate_limited(data: dict) -> bool:
    return data.get("status") == "ERROR" and "exceeded" in str(data.get("error", "")).lower()


def _ticker_details(ticker: str) -> dict:
    hit = _details_cache.get(ticker.upper())
    if hit and time.time() - hit[0] < 86400:
        return hit[1]
    res = pg_get(f"/v3/reference/tickers/{ticker}").get("results") or {}
    if res:
        _details_cache[ticker.upper()] = (time.time(), res)
        return res
    return hit[1] if hit else {}


def year_bars(ticker: str):
    """One year of daily bars, cached 1h. Serves the 52-week range, volume and every history period up to 1y."""
    hit = _daily_cache.get(ticker.upper())
    if hit and time.time() - hit[0] < HIST_TTL_S:
        return hit[1]
    date_from = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    date_to   = datetime.now().strftime("%Y-%m-%d")
    data = pg_get(f"/v2/aggs/ticker/{ticker}/range/1/day/{date_from}/{date_to}",
                  {"adjusted": "true", "sort": "asc", "limit": "5000"})
    bars = data.get("results", [])
    if bars:
        _daily_cache[ticker.upper()] = (time.time(), bars)
        return bars
    if hit:  # stale beats nothing
        return hit[1]
    if _rate_limited(data):
        raise RateLimited(data.get("error"))
    return []


def polygon_history(ticker: str, period: str = "6mo"):
    days      = PERIOD_DAYS.get(period, 180)
    date_from = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

    if days <= 365:
        cutoff_ms = (datetime.now() - timedelta(days=days)).timestamp() * 1000
        results = [r for r in year_bars(ticker) if r["t"] >= cutoff_ms]
        return _bars_to_history(results) if results else None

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

_news_cache = {}  # ticker -> (fetched_at, items); 15 min, saves Polygon's 5/min quota


def polygon_news(ticker: str):
    hit = _news_cache.get(ticker.upper())
    if hit and time.time() - hit[0] < 900:
        return hit[1]
    data = pg_get("/v2/reference/news", {"ticker": ticker, "limit": "10", "order": "desc", "sort": "published_utc"})
    items = []
    for n in data.get("results", []):
        sentiment = next((i.get("sentiment") for i in n.get("insights") or []
                          if i.get("ticker", "").upper() == ticker.upper()), None)
        items.append({
            "title":       n.get("title", "Untitled"),
            "publisher":   n.get("publisher", {}).get("name", "News"),
            "link":        n.get("article_url", "#"),
            "published":   (n.get("published_utc") or "")[:10],
            "description": (n.get("description") or "")[:400],
            "sentiment":   sentiment,
        })
    if items:
        _news_cache[ticker.upper()] = (time.time(), items)
    elif hit:
        return hit[1]
    return items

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
        if "premium" in str(data.get("Information", "")).lower():
            _av_cache[ticker] = {}  # paid-only endpoint: stop spending the 25/day free quota on it
    except Exception:
        pass
    return {}

# ════════════════════════════════════════════════════════════════
# SEC 10-K HELPERS
# ════════════════════════════════════════════════════════════════
_cik_map = {}

def get_cik(ticker: str):
    if not _cik_map:
        companies = requests.get("https://www.sec.gov/files/company_tickers.json", headers=HEADERS, timeout=30).json()
        _cik_map.update({e["ticker"].upper(): str(e["cik_str"]).zfill(10) for e in companies.values()})
    return _cik_map.get(ticker.upper())


_eps_cache = {}  # ticker -> (fetched_at, ttm diluted EPS or None)


def _days(a: str, b: str) -> int:
    return (datetime.strptime(b, "%Y-%m-%d") - datetime.strptime(a, "%Y-%m-%d")).days


def ttm_eps(ticker: str):
    """Trailing-12-month diluted EPS from SEC XBRL: last fiscal year + current YTD - prior-year YTD."""
    hit = _eps_cache.get(ticker.upper())
    if hit and time.time() - hit[0] < 86400:
        return hit[1]
    eps = None
    try:
        cik = get_cik(ticker)
        rows = []
        for concept in (("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted") if cik else ()):
            r = requests.get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{concept}.json",
                             headers=HEADERS, timeout=15)
            if r.status_code == 200:
                rows = [x for x in r.json().get("units", {}).get("USD/shares", [])
                        if x.get("form") in ("10-K", "10-Q") and x.get("start")]
                if rows:
                    break
        annual = [x for x in rows if 350 <= _days(x["start"], x["end"]) <= 380]
        if annual:
            fy = max(annual, key=lambda x: x["end"])
            eps = fy["val"]
            ytd = [x for x in rows if 0 < _days(fy["end"], x["start"]) <= 7 and _days(x["start"], x["end"]) > 80]
            if ytd:
                cur = max(ytd, key=lambda x: x["end"])
                span = _days(cur["start"], cur["end"])
                prior = [x for x in rows if abs(_days(fy["start"], x["start"])) <= 7
                         and abs(_days(x["start"], x["end"]) - span) <= 10]
                if prior:
                    eps = round(fy["val"] + cur["val"] - prior[0]["val"], 4)
    except Exception:
        eps = None
    _eps_cache[ticker.upper()] = (time.time(), eps)
    return eps


def trailing_pe(ticker: str, price):
    """P/E from live price and SEC TTM EPS; N/A for losses or missing data."""
    try:
        eps = ttm_eps(ticker)
        if eps and eps > 0 and float(price) > 0:
            return round(float(price) / eps, 2)
    except (TypeError, ValueError):
        pass
    return "N/A"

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

_bm25_index = {}  # ticker -> (chunks, BM25 index); built once per process


def retrieve_10k_context(ticker: str, question: str, k: int = 4, extra_queries=()):
    cik  = get_cik(ticker)
    if not cik:
        return None
    if ticker.upper() not in _bm25_index:
        text = download_10k(cik, ticker)
        if not text:
            return None
        chunks = make_chunks(text)
        label = f"10-K for the fiscal year ended {fiscal_year_end(text)}"
        _bm25_index[ticker.upper()] = (chunks, BM25(chunks), label)
    chunks, bm25, label = _bm25_index[ticker.upper()]
    # BM25 (see retrieval.py; measured against golden_set.json by eval_rag.py).
    # Planner sub-questions are searched too, taking each one's top hits in turn,
    # so one narrow wording doesn't decide everything the analyst sees.
    rankings = [bm25.rank(q) for q in (question, *extra_queries) if q]
    top = round_robin(rankings, k)
    return f"[Source: {label}]\n\n" + "\n\n".join(chunks[i] for i in sorted(top))


def fiscal_year_end(text: str) -> str:
    """Period end of a 10-K. EDGAR's inline-XBRL text starts with e.g. 'nvda-20260125'."""
    m = re.match(r"\W*[a-z]+-(\d{8})\b", text[:200])
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y%m%d").strftime("%B %d, %Y")
        except ValueError:
            pass
    flat = " ".join(text[:300000].split())
    m = re.search(r"(?i)for the fiscal year ended:? ([A-Za-z]+ \d{1,2}, \d{4})", flat)
    return m.group(1) if m else "(date not found)"

def get_live_data(ticker: str):
    try:
        pg = polygon_snapshot(ticker)
        ov = av_overview(ticker)
        return {
            "company":        pg.get("company", ticker),
            "current_price":  pg.get("price", "N/A"),
            "market_cap":     pg.get("market_cap", "N/A"),
            "pe_ratio":       ov.get("TrailingPE") or trailing_pe(ticker, pg.get("price")),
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

    today = datetime.now().strftime("%Y-%m-%d")

    t0   = time.time()
    plan = [l.strip() for l in ask_llm(
        f"Question about {ticker}: {question}\nBreak into 3 research tasks. Numbered list only."
    ).split("\n") if l.strip() and l.strip()[0].isdigit()]
    timings["planner"] = round(time.time()-t0, 2)

    # 10-K: durable facts (may be up to a year old). Optional: UK tickers have none.
    t0      = time.time()
    try:
        context = retrieve_10k_context(ticker, question, k=8,
                                       extra_queries=[re.sub(r"^\d+[.)]\s*", "", p) for p in plan[:3]])
    except Exception:
        context = None
    rag_out = ask_llm(
        "Use ONLY this context from the company's latest annual 10-K filing. Quote specific numbers "
        "and the fiscal year they refer to. If the context does not answer the question, say so.\n"
        f"CONTEXT:\n{context}\nQUESTION: {question}\nKey findings:"
    ) if context else "No 10-K filing available for this ticker."
    timings["rag"] = round(time.time()-t0, 2)

    # Latest news: what changed since the filing
    t0 = time.time()
    try:
        news = polygon_news(ticker)[:8]
    except Exception:
        news = []
    news_block = "\n".join(
        f"- [{n['published']}] {n['title']} ({n['publisher']}"
        + (f", sentiment: {n['sentiment']}" if n.get("sentiment") else "") + ")"
        + (f": {n['description']}" if n.get("description") else "")
        for n in news
    ) or "No recent news retrieved."
    timings["news"] = round(time.time()-t0, 2)

    t0        = time.time()
    live_data = get_live_data(ticker)
    timings["data"] = round(time.time()-t0, 2)

    t0   = time.time()
    live = (f"Company: {live_data['company']}  Price: ${live_data['current_price']}\n"
            f"Market Cap: {live_data['market_cap']}  P/E (TTM): {live_data['pe_ratio']}\n"
            f"52w range: ${live_data['52w_low']} – ${live_data['52w_high']}")
    report = ask_llm(
        f"You are a senior equity research analyst. Today is {today}.\n"
        f"QUESTION about {ticker}: {question}\n\n"
        f"RESEARCH PLAN: {plan}\n\n"
        f"LATEST NEWS (newest first; most current information):\n{news_block}\n\n"
        f"10-K FINDINGS (annual filing, can be months old):\n{rag_out}\n\n"
        f"LIVE MARKET DATA (as of {today}):\n{live}\n\n"
        "Write a concise report in markdown with these sections:\n"
        "1. **Answer** - answer the question directly in 2-3 sentences.\n"
        "2. **Recent developments** - what the latest news says, citing dates and publishers.\n"
        "3. **Fundamentals** - key facts from the 10-K, with the fiscal year.\n"
        "4. **Valuation** - use the live price, P/E and 52-week range.\n"
        "5. **Risks**\n"
        "6. **View** - a balanced conclusion, not personal financial advice.\n"
        f"Rules: use only the information above; never invent numbers, dates or events. "
        f"Live market data is as of {today}; do not attach any other date to it. "
        "When news and the 10-K disagree, prefer the newer source and say so. "
        "If something needed to answer is missing, say what is missing."
    )
    timings["analyst"] = round(time.time()-t0, 2)

    return {"final_report": report, "timings": timings, "live_data": live_data,
            "news_used": [{"title": n["title"], "published": n["published"], "link": n["link"]} for n in news],
            "model": GROQ_MODEL}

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
            "pe_ratio":       ov.get("TrailingPE") or trailing_pe(ticker, pg.get("price")),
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

@app.get("/api/health")
def api_health():
    return {"status": "ok", "llm_model": GROQ_MODEL, "groq_key_set": bool(GROQ_API_KEY)}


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
            "news_used":  result["news_used"],
            "model":      result["model"],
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
