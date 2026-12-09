"""Pure-Python BM25 + TF-IDF hybrid chunk retriever.

This module powers the controlled 64K-token RAG baseline. It uses the exact
same packed corpus that the full-stack Savant run sees, so the only variable in
the comparison is how much context the model gets. No external search engine,
no network, deterministic rankings.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable

TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./:-]{1,}")


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    char_start: int
    char_end: int
    approx_tokens: int
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "approx_tokens": self.approx_tokens,
            "meta": self.meta,
        }


def chunk_text(
    text: str,
    *,
    source: str = "corpus",
    chunk_chars: int = 6000,
    overlap_chars: int = 600,
) -> list[Chunk]:
    """Split *text* into overlapping line-aligned chunks.

    Chunks are slices of the original text, so the ``=== FILE:`` headers and
    ``L0001:`` prefixes survive intact and every retrieved citation can still be
    mechanically verified against the real repository files.
    """
    if not text:
        return []
    chunks: list[Chunk] = []
    n = len(text)
    pos = 0
    idx = 0
    step = max(1, chunk_chars - overlap_chars)
    while pos < n:
        end = min(n, pos + chunk_chars)
        if end < n:
            newline = text.rfind("\n", pos + step // 2, end)
            if newline != -1 and newline > pos:
                end = newline + 1
        segment = text[pos:end]
        chunks.append(
            Chunk(
                chunk_id=f"{source}#c{idx:05d}",
                source=source,
                text=segment,
                char_start=pos,
                char_end=end,
                approx_tokens=max(1, len(segment) // 4),
            )
        )
        idx += 1
        if end >= n:
            break
        pos = max(pos + 1, end - overlap_chars)
    return chunks


class HybridRetriever:
    """BM25 + TF-IDF cosine hybrid scorer over chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

        for chunk in chunks:
            toks = tokenize(chunk.text)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                self.df[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self.df.items()
        }
        self.doc_norms: list[float] = []
        for tf in self.doc_tfs:
            sq = 0.0
            for term, cnt in tf.items():
                weight = (1.0 + math.log(cnt)) * self.idf.get(term, 0.0)
                sq += weight * weight
            self.doc_norms.append(math.sqrt(sq) if sq > 0 else 1.0)

    def score_query(self, query: str) -> list[float]:
        q_toks = tokenize(query)
        if not q_toks or not self.chunks:
            return [0.0] * len(self.chunks)
        q_tf = Counter(q_toks)
        q_weights: dict[str, float] = {}
        q_sq = 0.0
        for term, cnt in q_tf.items():
            idf = self.idf.get(term, 0.0)
            if idf <= 0:
                continue
            weight = (1.0 + math.log(cnt)) * idf
            q_weights[term] = weight
            q_sq += weight * weight
        q_norm = math.sqrt(q_sq) if q_sq > 0 else 1.0

        bm25_scores = [0.0] * self.n_docs
        cos_scores = [0.0] * self.n_docs

        for i, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[i]
            bm25 = 0.0
            dot = 0.0
            for term, qw in q_weights.items():
                cnt = tf.get(term, 0)
                if cnt <= 0:
                    continue
                idf = self.idf[term]
                denom = cnt + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                bm25 += idf * (cnt * (self.k1 + 1.0)) / denom
                dw = (1.0 + math.log(cnt)) * idf
                dot += qw * dw
            bm25_scores[i] = bm25
            cos_scores[i] = dot / (q_norm * self.doc_norms[i])

        max_bm25 = max(bm25_scores) or 1.0
        max_cos = max(cos_scores) or 1.0
        return [
            0.65 * (bm25_scores[i] / max_bm25) + 0.35 * (cos_scores[i] / max_cos)
            for i in range(self.n_docs)
        ]

    def rank(self, queries: Iterable[str]) -> list[tuple[int, float]]:
        """Return ``(chunk_index, score)`` sorted by descending relevance.

        For each chunk the best score over all boundary queries is used. Ties
        are broken by chunk index for deterministic output.
        """
        combined = [0.0] * self.n_docs
        any_query = False
        for query in queries:
            any_query = True
            scores = self.score_query(query)
            for i, score in enumerate(scores):
                if score > combined[i]:
                    combined[i] = score
        if not any_query:
            return []
        order = sorted(
            range(self.n_docs), key=lambda i: (-combined[i], i)
        )
        return [(i, combined[i]) for i in order]

    def retrieve_budget(
        self,
        queries: list[str],
        *,
        budget_tokens: int = 64_000,
        count_tokens: Callable[[str], int] | None = None,
        max_candidates: int = 4000,
    ) -> list[tuple[Chunk, float]]:
        """Rank chunks across audit queries and pack up to *budget_tokens*.

        ``count_tokens`` defaults to the cheap ``chars / 4`` estimate. Pass
        :func:`seam_xray.savant.count_o200k_tokens` for an exact budget.
        """
        if not self.chunks:
            return []
        count = count_tokens or (lambda text: max(1, len(text) // 4))
        ranked = self.rank(queries)
        selected: list[tuple[int, Chunk, float, int]] = []
        used_tokens = 0
        for idx, score in ranked[:max_candidates]:
            chunk = self.chunks[idx]
            chunk_tokens = count(chunk.text)
            if used_tokens + chunk_tokens > budget_tokens:
                continue
            selected.append((idx, chunk, score, chunk_tokens))
            used_tokens += chunk_tokens
            if used_tokens >= budget_tokens:
                break

        # Restore chronological order so the model reads the stack coherently.
        selected.sort(key=lambda item: item[0])
        for _, chunk, _, chunk_tokens in selected:
            chunk.meta["retrieval_tokens"] = chunk_tokens
        return [(chunk, score) for _, chunk, score, _ in selected]
