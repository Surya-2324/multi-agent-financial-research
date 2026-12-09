# Atlas: Multi-Agent Financial Research

A prototype multi-agent research assistant for US and LSE equities. It combines live market data, SEC 10-K retrieval and an LLM analyst, served from a FastAPI backend with a static dashboard.

> **Prototype.** Limited searches (free-tier APIs), not financial advice.

- Dashboard: https://atlasagent-omega.vercel.app/
- API: https://Surya2324-atlas-financial-research.hf.space
- Governance logs (MLflow): https://dagshub.com/Surya-2324/multi-agent-financial-research.mlflow

## Architecture

```mermaid
flowchart LR
  U[Vercel dashboard] --> A[FastAPI on HF Space]
  A --> F[Finnhub: live price]
  A --> P[Polygon: details, history, news]
  A --> V[Alpha Vantage: fundamentals]
  A --> R[10-K retriever] --> S[(SEC EDGAR)]
  A --> L[Groq llama-3.3-70b] --> M[MLflow / DagsHub]
```

Agents (LangGraph): Planner, RAG, Data, Analyst. Production uses a lightweight path (`run_lightweight_analysis`).

## Evaluation

All numbers below are produced by `eval_rag.py`. Nothing is hand-written. The block is overwritten automatically when you run the harness with `--write-readme`.

<!-- EVAL:START -->
_Run on 2026-12-09 · chunk=1600 chars, stride=1200_

**Retrieval** — 40 questions across 6 10-K filings

| Retriever | Recall@1 | Recall@3 | Recall@5 | Precision@1 | Precision@3 | Precision@5 | MRR |
|---|---|---|---|---|---|---|---|
| Term frequency (previous production) | 0.125 | 0.350 | 0.425 | 0.125 | 0.133 | 0.095 | 0.234 |
| BM25 (production) | 0.200 | 0.400 | 0.613 | 0.200 | 0.175 | 0.150 | 0.346 |
| Dense (all-MiniLM-L6-v2) | 0.163 | 0.388 | 0.463 | 0.175 | 0.133 | 0.095 | 0.282 |
| Hybrid BM25 + dense (RRF) | 0.250 | 0.487 | 0.575 | 0.250 | 0.167 | 0.120 | 0.384 |

**Live API** — `https://Surya2324-atlas-financial-research.hf.space` · cold-start/warm-up 0.7s

| Endpoint | Requests | Success | p50 | p95 | Field coverage |
|---|---|---|---|---|---|
| /api/quote | 15 | 100% | 0.60s | 1.47s | 88% |
| /api/history | 15 | 100% | 0.57s | 0.69s | — |
| /api/news | 15 | 100% | 0.66s | 0.75s | — |

<!-- EVAL:END -->

### Metrics

| Metric | Definition |
|---|---|
| Recall@k | Fraction of a question's golden evidence phrases found in the top-k chunks |
| Precision@k | Fraction of the top-k chunks containing at least one evidence phrase |
| Hit@k | 1 if any top-k chunk contains evidence, else 0 |
| MRR | Mean of 1/rank of the first relevant chunk |
| p50 / p95 latency | Median and 95th percentile response time per endpoint, warm |
| Success rate | Share of API calls returning HTTP 200 with valid JSON |
| Field coverage | Share of `/api/quote` fields (price, previous close, market cap, P/E, 52w high/low, target, volume) that are non-null |

### Method

- **Golden set:** hand-written questions per ticker. Evidence is copied verbatim from the filing. A chunk is relevant if it contains any evidence phrase (case and whitespace ignored).
- **Chunks:** 1600 characters, stride 1200, identical to production.
- **Retrievers compared:** `bm25` (production, from `retrieval.py`, which `app.py` and the harness both import), `keyword` (the previous term-frequency scorer, kept as a baseline), `embedding` (`all-MiniLM-L6-v2`, cosine) and `hybrid` (BM25 + dense, reciprocal rank fusion).
- **Corpus:** the six 10-Ks cached in `.eval_cache/` (AAPL, MSFT, NVDA, JPM, AMZN, BA). `golden_set.json` records each filing's fiscal year.
- Questions whose evidence is not found in any chunk are skipped and reported, not scored.
- **Ablation:** a hand-made finance synonym list for query expansion lowered BM25 Recall@5 from 0.613 to 0.525, so it is off.
- Cold start on the free Space is measured once and reported separately from warm latency.

### Reproduce

```bash
pip install -r requirements.txt sentence-transformers
export SEC_USER_AGENT="Your Name your@email.com"
python eval_rag.py --golden golden_set.json --k 1 3 5 \
  --retrievers keyword bm25 embedding hybrid \
  --api https://Surya2324-atlas-financial-research.hf.space \
  --tickers AAPL MSFT NVDA JPM TSLA --repeats 3 \
  --write-readme README.md
```

Use `--skip-api` or `--skip-retrieval` to run half of it. Raw results land in `eval_results.json`.

### Limitations

- Production runs **BM25**, not the hybrid, even though the hybrid scores higher: embedding one large 10-K (JPM, ~1,200 chunks) took 57 s on an 8-core laptop, too slow on the free Space's CPU. Precomputing embeddings per filing would make it viable.
- The golden set was written by the same person who tuned the retriever, so the numbers are optimistic. A held-out question set would be a fairer test.
- MiniLM truncates input at about 256 tokens, shorter than a 1600-character chunk, which can understate dense retrieval.
- The golden set is small and hand-built, so confidence intervals are wide. Report the question count with every number.
- Relevance by phrase containment is strict: a correct chunk that words the fact differently counts as a miss.
- Retrieval metrics do not measure answer quality. LLM answer faithfulness is not yet evaluated.
- Free-tier rate limits and cold starts affect latency and success rate.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/search?q=` | Company search (US + 30 LSE tickers) |
| `GET /api/quote/{ticker}` | Price, fundamentals, analyst target |
| `GET /api/history/{ticker}?period=6mo` | Price history |
| `GET /api/news/{ticker}` | Recent news |
| `POST /api/analyse` | 10-K retrieval + LLM analysis |

LSE prices are quoted in pence (GBX) and shown with a `p` suffix.

## Tech stack

Python, FastAPI, LangGraph, Groq (llama-3.3-70b-versatile), Finnhub, Polygon.io, Alpha Vantage, SEC EDGAR, MLflow, DagsHub, Docker, GitHub Actions, pytest, HuggingFace Spaces, Vercel.

## Setup

```bash
cp .env.example .env   # add FINNHUB_API_KEY, POLYGON_API_KEY, ALPHAVANTAGE_API_KEY, GROQ_API_KEY
pip install -r requirements.txt
uvicorn app:app --port 7860
```

Never commit keys. Rotate any key that has appeared in source.
