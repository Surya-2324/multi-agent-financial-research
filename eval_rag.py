"""
Atlas evaluation harness
------------------------
Measures two things with real data:

1. RETRIEVAL QUALITY on SEC 10-K filings (Recall@k, Precision@k, Hit@k, MRR)
   for the production retriever (BM25, imported from retrieval.py exactly as
   app.py uses it), the previous term-frequency scorer, a dense retriever
   (all-MiniLM-L6-v2) and a BM25 + dense hybrid.
2. LIVE API HEALTH (success rate, p50/p95 latency, field coverage) against the
   deployed backend.

Relevance is judged against a hand-built golden set: for every question you
record exact phrases copied from the 10-K that a correct answer depends on.
A chunk counts as relevant if it contains any of those phrases.

Usage
-----
  python eval_rag.py --golden golden_set.json --k 1 3 5 --retrievers keyword bm25 embedding hybrid
  python eval_rag.py --skip-retrieval --api https://Surya2324-atlas-financial-research.hf.space
  python eval_rag.py --golden golden_set.json --write-readme README.md
"""
import argparse
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone

import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# SEC requires a contact in the User-Agent; set SEC_USER_AGENT="Your Name you@example.com" in .env
SEC_HEADERS = {"User-Agent": os.getenv("SEC_USER_AGENT") or "atlas-financial-research admin@example.com"}
CACHE_DIR = ".eval_cache"
from retrieval import BM25, CHUNK_SIZE, STRIDE, make_chunks, rrf  # same code app.py runs

STOP = {"the", "and", "for", "with", "that", "this", "from", "what", "how", "are"}  # legacy scorer only
LABELS = {
    "keyword": "Term frequency (previous production)",
    "bm25": "BM25 (production)",
    "embedding": "Dense (all-MiniLM-L6-v2)",
    "hybrid": "Hybrid BM25 + dense (RRF)",
}
PLACEHOLDER = "REPLACE_WITH_EXACT_PHRASE"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ───────────────────────── 10-K loading & chunking ─────────────────────────
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def get_cik(ticker: str):
    data = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=30).json()
    for e in data.values():
        if e["ticker"].upper() == ticker.upper():
            return str(e["cik_str"]).zfill(10)
    return None


def load_10k(ticker: str, url: str = None) -> str:
    """10-K text, cached. `url` pins the exact filing; without it the latest 10-K is used."""

    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{ticker}_10k.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    text = fetch_filing(url or latest_10k_url(ticker))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def latest_10k_url(ticker: str) -> str:
    cik = get_cik(ticker)
    if not cik:
        raise RuntimeError(f"No CIK for {ticker}")
    sub = requests.get(f"https://data.sec.gov/submissions/CIK{cik}.json", headers=SEC_HEADERS, timeout=30).json()
    recent = sub["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            acc = recent["accessionNumber"][i].replace("-", "")
            doc = recent["primaryDocument"][i]
            return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{doc}"
    raise RuntimeError(f"No 10-K found for {ticker}")


def fetch_filing(url: str) -> str:
    from bs4 import BeautifulSoup

    r = requests.get(url, headers=SEC_HEADERS, timeout=60)
    r.raise_for_status()  # never cache an SEC error page as if it were the filing
    soup = BeautifulSoup(r.content, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    return "\n".join(l.strip() for l in soup.get_text(" ").splitlines() if l.strip())


# ───────────────────────────── Retrievers ──────────────────────────────────
def keyword_rank(chunks, question):
    """Full ranking of the original term-frequency retriever, kept as a baseline."""
    terms = {t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9]{2,}", question.lower()) if t not in STOP}
    scored = [(sum(c.lower().count(t) for t in terms), i) for i, c in enumerate(chunks)]
    scored = sorted([s for s in scored if s[0] > 0], key=lambda x: (-x[0], x[1]))
    ranking = [i for _, i in scored]
    return ranking or list(range(len(chunks)))  # app falls back to the first chunks


class EmbeddingRetriever:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(EMBED_MODEL)
        self._cache = {}

    def rank(self, ticker, chunks, question):
        if ticker not in self._cache:
            self._cache[ticker] = self.model.encode(chunks, batch_size=32, normalize_embeddings=True,
                                                    show_progress_bar=False)
        q = self.model.encode([question], normalize_embeddings=True)[0]
        sims = self._cache[ticker] @ q
        return list(sims.argsort()[::-1])


# ──────────────────────────────── Metrics ──────────────────────────────────
def score_ranking(ranking, chunks_norm, evidence_norm, ks):
    top = ranking[:max(ks)]
    rel = [any(ev in chunks_norm[i] for ev in evidence_norm) for i in top]
    out = {}
    for k in ks:
        window = top[:k]
        covered = sum(any(ev in chunks_norm[i] for i in window) for ev in evidence_norm)
        out[f"recall@{k}"] = covered / len(evidence_norm)
        out[f"precision@{k}"] = sum(rel[:k]) / k
        out[f"hit@{k}"] = float(any(rel[:k]))
    first = next((r + 1 for r, flag in enumerate(rel) if flag), None)
    out["mrr"] = 1 / first if first else 0.0
    return out


def mean_metrics(rows):
    keys = rows[0].keys()
    return {k: statistics.mean(r[k] for r in rows) for k in keys}


def run_retrieval_eval(golden, ks, retrievers, filings=None):
    by_ticker = {}
    for item in golden:
        by_ticker.setdefault(item["ticker"].upper(), []).append(item)

    dense = EmbeddingRetriever() if {"embedding", "hybrid"} & set(retrievers) else None
    per_question = {r: [] for r in retrievers}
    skipped = []

    for ticker, items in by_ticker.items():
        print(f"[retrieval] {ticker}: loading 10-K ...", flush=True)
        chunks = make_chunks(load_10k(ticker, (filings or {}).get(ticker)))
        chunks_norm = [norm(c) for c in chunks]
        bm25 = BM25(chunks)
        for item in items:
            q = item["question"]
            ev = [norm(e) for e in item["evidence"]]
            if not any(e in c for e in ev for c in chunks_norm):
                skipped.append((ticker, q, "evidence not found in any chunk"))
                continue
            rankings = {}
            if "keyword" in retrievers:
                rankings["keyword"] = keyword_rank(chunks, q)
            if {"bm25", "hybrid"} & set(retrievers):
                rankings["bm25"] = bm25.rank(q)
            if dense:
                rankings["embedding"] = dense.rank(ticker, chunks, q)
            if "hybrid" in retrievers:
                rankings["hybrid"] = rrf(rankings["bm25"], rankings["embedding"])
            for name in retrievers:
                per_question[name].append(score_ranking(rankings[name], chunks_norm, ev, ks))
    summary = {name: mean_metrics(rows) for name, rows in per_question.items() if rows}
    n = len(next(iter(per_question.values()))) if per_question else 0
    return summary, n, skipped, len(by_ticker)


# ────────────────────────────── Live API health ────────────────────────────
QUOTE_FIELDS = ["price", "previous_close", "market_cap", "pe_ratio", "52w_high", "52w_low", "target_price", "volume"]


def pct(values, p):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]


def bench_api(api, tickers, repeats):
    api = api.rstrip("/")
    endpoints = {"quote": "/api/quote/{t}", "history": "/api/history/{t}?period=6mo", "news": "/api/news/{t}"}
    t0 = time.time()
    try:
        requests.get(f"{api}/api/search?q=AAPL", timeout=120)  # wake a sleeping Space; reported separately
    except requests.RequestException:
        pass
    warmup = time.time() - t0

    stats = {}
    for name, path in endpoints.items():
        lat, ok, coverage = [], 0, []
        total = 0
        for t in tickers:
            for _ in range(repeats):
                total += 1
                start = time.time()
                try:
                    r = requests.get(api + path.format(t=t), timeout=60)
                    elapsed = time.time() - start
                    body = r.json()
                    good = r.status_code == 200 and "error" not in body
                    if name == "history":
                        good = good and bool(body.get("prices"))
                    if name == "news":
                        good = r.status_code == 200
                    lat.append(elapsed)
                    ok += int(good)
                    if name == "quote" and good:
                        filled = sum(body.get(f) not in (None, "N/A", "") for f in QUOTE_FIELDS)
                        coverage.append(filled / len(QUOTE_FIELDS))
                except Exception:
                    pass
        stats[name] = {
            "success_rate": ok / total if total else 0.0,
            "p50_s": pct(lat, 50), "p95_s": pct(lat, 95),
            "field_coverage": statistics.mean(coverage) if coverage else None,
            "requests": total,
        }
    return stats, warmup


# ───────────────────────────── Report rendering ────────────────────────────
def render_markdown(meta, retrieval, api_stats):
    lines = [f"_Run on {meta['date']} · chunk={CHUNK_SIZE} chars, stride={STRIDE}_", ""]
    if retrieval:
        summary, n, skipped, n_tickers = retrieval
        ks = meta["ks"]
        lines += [f"**Retrieval** — {n} questions across {n_tickers} 10-K filings"
                  + (f" ({len(skipped)} skipped: evidence not found)" if skipped else ""), ""]
        header = ["Retriever"] + [f"Recall@{k}" for k in ks] + [f"Precision@{k}" for k in ks] + ["MRR"]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for name, m in summary.items():
            label = LABELS[name]
            row = [label] + [f"{m[f'recall@{k}']:.3f}" for k in ks] + [f"{m[f'precision@{k}']:.3f}" for k in ks] + [f"{m['mrr']:.3f}"]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    if api_stats:
        stats, warmup = api_stats
        lines += [f"**Live API** — `{meta['api']}` · cold-start/warm-up {warmup:.1f}s", "",
                  "| Endpoint | Requests | Success | p50 | p95 | Field coverage |", "|---|---|---|---|---|---|"]
        for name, s in stats.items():
            cov = f"{s['field_coverage']:.0%}" if s["field_coverage"] is not None else "—"
            lines.append(f"| /api/{name} | {s['requests']} | {s['success_rate']:.0%} | {s['p50_s']:.2f}s | {s['p95_s']:.2f}s | {cov} |")
        lines.append("")
    return "\n".join(lines)


def patch_readme(path, block):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    pattern = re.compile(r"(<!-- EVAL:START -->).*?(<!-- EVAL:END -->)", re.S)
    if not pattern.search(text):
        sys.exit(f"Markers <!-- EVAL:START --> / <!-- EVAL:END --> not found in {path}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(pattern.sub(lambda m: f"{m.group(1)}\n{block}\n{m.group(2)}", text))
    print(f"README results block updated: {path}")


# ──────────────────────────────────── CLI ──────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="golden_set.json")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--retrievers", nargs="+", default=["keyword", "bm25"],
                    choices=["keyword", "bm25", "embedding", "hybrid"])
    ap.add_argument("--api", default="https://Surya2324-atlas-financial-research.hf.space")
    ap.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "NVDA", "JPM", "TSLA"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-retrieval", action="store_true")
    ap.add_argument("--skip-api", action="store_true")
    ap.add_argument("--write-readme")
    args = ap.parse_args()

    retrieval = api_stats = None
    if not args.skip_retrieval:
        with open(args.golden, encoding="utf-8") as f:
            golden_file = json.load(f)
        golden = golden_file["questions"]
        bad = [g for g in golden if any(PLACEHOLDER in e for e in g["evidence"])]
        if bad:
            sys.exit(f"{len(bad)} golden questions still contain '{PLACEHOLDER}'. "
                     "Copy exact phrases from the 10-K into 'evidence' first.")
        retrieval = run_retrieval_eval(golden, args.k, args.retrievers, golden_file.get("filings"))
        for ticker, q, why in retrieval[2]:
            print(f"[skipped] {ticker}: {q!r} — {why}")
    if not args.skip_api:
        api_stats = bench_api(args.api, args.tickers, args.repeats)

    meta = {"date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "ks": args.k, "api": args.api}
    block = render_markdown(meta, retrieval, api_stats)
    print("\n" + block)
    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta,
                   "retrieval": {"summary": retrieval[0], "n_questions": retrieval[1],
                                 "skipped": retrieval[2]} if retrieval else None,
                   "api": {"endpoints": api_stats[0], "warmup_s": api_stats[1]} if api_stats else None},
                  f, indent=2, default=str)
    if args.write_readme:
        patch_readme(args.write_readme, block)


if __name__ == "__main__":
    main()
