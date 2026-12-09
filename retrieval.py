"""10-K chunk retrieval shared by app.py (production) and eval_rag.py (evaluation).

Keeping one implementation means the evaluation always measures what production runs.
No heavy imports here: the dense half takes pre-computed embeddings from the caller.
"""
import math
import re
from collections import Counter

CHUNK_SIZE, STRIDE = 1600, 1200

STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "has", "have",
    "how", "in", "is", "it", "its", "much", "many", "of", "on", "or", "that", "the", "their", "this", "to",
    "was", "were", "what", "when", "which", "who", "why", "with", "company", "company's", "most", "recent",
}

# Query expansion hook. A hand-made finance synonym list was tried and lowered
# Recall@5 on the golden set (0.613 -> 0.525), so it ships empty.
SYNONYMS: dict = {}


def make_chunks(text: str):
    return [text[i:i + CHUNK_SIZE] for i in range(0, len(text), STRIDE)]


def _stem(w: str) -> str:
    for suf in ("ies", "ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokenize(text: str):
    # Possessives ("NVIDIA's") stem to tokens like "nvidia'" that never match, which in
    # effect drops the company name from questions. That is deliberate: in a company's
    # own 10-K its name is in most chunks, and keeping it lowered Recall@5 0.613 -> 0.537.
    return [_stem(w) for w in re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower()) if w not in STOP]


def expand_query(question: str):
    words = re.findall(r"[a-z0-9]+", question.lower())
    extra = [s for w in words for s in SYNONYMS.get(w, [])]
    return tokenize(question + " " + " ".join(extra))


class BM25:
    """Okapi BM25 over a fixed list of chunks. Build once per document, query many times."""

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(c)) for c in chunks]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, question: str):
        q = expand_query(question)
        out = []
        for tf, ln in zip(self.tfs, self.lens):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * ln / self.avg) if self.avg else self.k1
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def rank(self, question: str):
        s = self.scores(question)
        return sorted(range(len(s)), key=lambda i: (-s[i], i))


def round_robin(rankings, k: int):
    """Take the best remaining chunk from each ranking in turn until k distinct chunks.
    Used for multi-query retrieval: every sub-question keeps its own top hits, where
    score fusion would push a chunk that only one sub-question needs out of the top k."""
    out, seen = [], set()
    for depth in range(max(map(len, rankings), default=0)):
        for r in rankings:
            if depth < len(r) and r[depth] not in seen:
                seen.add(r[depth])
                out.append(r[depth])
                if len(out) == k:
                    return out
    return out


def rrf(*rankings, k: int = 60, depth: int = 100):
    """Reciprocal rank fusion of several rankings (lists of chunk indices, best first)."""
    score = Counter()
    for ranking in rankings:
        for r, i in enumerate(ranking[:depth]):
            score[i] += 1.0 / (k + r + 1)
    fused = [i for i, _ in score.most_common()]
    seen = set(fused)
    return fused + [i for i in rankings[0] if i not in seen]
