"""Controlled 64K BM25 + TF-IDF RAG baseline and mechanical comparison.

The baseline sees the exact same packed corpus and the exact same audit
instructions as the full-stack Savant run. The only difference is context:
about 64,000 retrieved tokens instead of the whole stack in one request. Both
sides are verified with the same two-stage verifier, so the comparison is
apples-to-apples.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .errors import SeamXrayError
from .packer import StackManifest
from .prompts import build_audit_prompt
from .rag import HybridRetriever, chunk_text, tokenize
from .savant import SavantResponse, call_savant, count_o200k_tokens, extract_json_payload
from .verify import (
    STATUS_CONFIRMED,
    STATUS_POSSIBLE,
    VerificationReport,
    verify_findings,
)

DEFAULT_RAG_BUDGET = 64_000

BOUNDARY_QUERIES: tuple[str, ...] = (
    "middleware request response contract boundary",
    "routing route path operation dispatch",
    "websocket connection handshake disconnect",
    "dependency injection override provider",
    "validation validator field constraint",
    "alias serialization field name",
    "exception error handler raise",
    "uploadfile multipart form file",
    "streaming stream response iterator",
    "background task execution",
    "schema model field type",
    "response serialization return value",
)

_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "is",
    "are",
    "be",
    "by",
    "from",
    "that",
    "this",
    "it",
    "as",
    "at",
    "not",
    "no",
    "but",
    "into",
    "when",
    "which",
    "while",
}


@dataclass
class RagContext:
    text: str
    tokens: int
    corpus_tokens: int
    chunks_total: int
    chunks_selected: int
    queries: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    char_ranges: list[list[int]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    budget_tokens: int = DEFAULT_RAG_BUDGET

    @property
    def coverage(self) -> float:
        if self.corpus_tokens <= 0:
            return 0.0
        return min(1.0, self.tokens / self.corpus_tokens)

    def to_dict(self) -> dict:
        return {
            "tokens": self.tokens,
            "corpus_tokens": self.corpus_tokens,
            "coverage": self.coverage,
            "chunks_total": self.chunks_total,
            "chunks_selected": self.chunks_selected,
            "queries": self.queries,
            "chunk_ids": self.chunk_ids,
            "char_ranges": self.char_ranges,
            "scores": self.scores,
            "budget_tokens": self.budget_tokens,
        }


def retrieve_rag_context(
    corpus: str,
    *,
    budget_tokens: int = DEFAULT_RAG_BUDGET,
    queries: Sequence[str] | None = None,
    chunk_chars: int = 6000,
    overlap_chars: int = 600,
    corpus_tokens: int | None = None,
    count_tokens: Callable[[str], int] = count_o200k_tokens,
) -> RagContext:
    """Retrieve a deterministic, exactly-budgeted 64K context slice.

    Chunks are merged before concatenation so overlapping windows are not sent
    twice, and every retained byte is copied verbatim from the packed corpus -
    the ``=== FILE:`` headers and ``Lxxxx:`` prefixes therefore survive.
    """
    if budget_tokens < 1:
        raise SeamXrayError("budget_tokens must be positive")
    query_list = list(queries) if queries is not None else list(BOUNDARY_QUERIES)
    chunks = chunk_text(
        corpus, chunk_chars=chunk_chars, overlap_chars=overlap_chars
    )
    if not chunks:
        return RagContext(
            text="",
            tokens=0,
            corpus_tokens=corpus_tokens or 0,
            chunks_total=0,
            chunks_selected=0,
            queries=query_list,
            budget_tokens=budget_tokens,
        )

    retriever = HybridRetriever(chunks)
    ranked = retriever.rank(query_list)
    selected: list[tuple[int, float, int]] = []
    used = 0
    for index, score in ranked:
        chunk = chunks[index]
        chunk_tokens = count_tokens(chunk.text)
        if used + chunk_tokens > budget_tokens:
            continue
        selected.append((index, score, chunk_tokens))
        used += chunk_tokens
        if used >= budget_tokens:
            break

    selected.sort(key=lambda item: item[0])
    # Merge overlapping char intervals so duplicated overlap text is not sent.
    intervals: list[list[int]] = []
    chosen: list[tuple[int, float]] = []
    for index, score, _ in selected:
        chunk = chunks[index]
        if intervals and chunk.char_start <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], chunk.char_end)
        else:
            intervals.append([chunk.char_start, chunk.char_end])
        chosen.append((index, score))

    text = "\n".join(corpus[start:end] for start, end in intervals)
    actual_tokens = count_tokens(text) if text else 0
    total_tokens = corpus_tokens if corpus_tokens is not None else count_tokens(corpus)
    return RagContext(
        text=text,
        tokens=actual_tokens,
        corpus_tokens=total_tokens,
        chunks_total=len(chunks),
        chunks_selected=len(chosen),
        queries=query_list,
        chunk_ids=[chunks[index].chunk_id for index, _ in chosen],
        char_ranges=intervals,
        scores=[round(score, 6) for _, score in chosen],
        budget_tokens=budget_tokens,
    )


def _manifest_payload(manifest: StackManifest | Mapping[str, Any]) -> dict:
    return manifest.to_dict() if isinstance(manifest, StackManifest) else dict(manifest)


def _default_repo_roots(manifest: StackManifest | Mapping[str, Any]) -> dict[str, str]:
    payload = _manifest_payload(manifest)
    roots: dict[str, str] = {}
    for repo in payload.get("repos", []) or []:
        if isinstance(repo, Mapping):
            name = str(repo.get("name", ""))
            path = str(repo.get("path", ""))
            if name and path:
                roots[name] = path
    return roots


def run_baseline(
    corpus: str,
    manifest: StackManifest | Mapping[str, Any],
    *,
    backend: str = "opencode",
    model: str | None = None,
    replay_path: str | Path | None = None,
    budget_tokens: int = DEFAULT_RAG_BUDGET,
    queries: Sequence[str] | None = None,
    run_repro: bool = True,
    timeout_s: float = 20.0,
    max_findings: int | None = None,
    repo_roots: Mapping[str, str | Path] | None = None,
    caller: Callable[..., SavantResponse] | None = None,
    savant_kwargs: Mapping[str, Any] | None = None,
) -> dict:
    """Run retrieval, one Savant request, and the same two-stage verifier."""
    payload_manifest = _manifest_payload(manifest)
    corpus_tokens = int(payload_manifest.get("o200k_tokens", 0) or 0) or None
    rag = retrieve_rag_context(
        corpus,
        budget_tokens=budget_tokens,
        queries=queries,
        corpus_tokens=corpus_tokens,
    )
    prompt = build_audit_prompt(rag.text, manifest)  # type: ignore[arg-type]
    call = caller or call_savant
    kwargs: dict[str, Any] = {
        "backend": backend,
        "model": model,
        "replay_path": replay_path,
    }
    if savant_kwargs:
        kwargs.update(savant_kwargs)
    response = call(prompt.text, **kwargs)
    payload = extract_json_payload(response.text)
    roots = dict(repo_roots) if repo_roots is not None else _default_repo_roots(payload_manifest)
    verification = verify_findings(
        payload,
        roots,
        manifest,
        run_repro=run_repro,
        timeout_s=timeout_s,
        max_findings=max_findings,
        mode="rag_64k",
    )
    return {
        "schema_version": 1,
        "mode": "rag_64k",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "budget_tokens": budget_tokens,
        "context_tokens": rag.tokens,
        "corpus_tokens": rag.corpus_tokens,
        "coverage": rag.coverage,
        "queries": rag.queries,
        "retrieval": rag.to_dict(),
        "context_text": rag.text,
        "prompt_text": prompt.text,
        "prompt_sha256": prompt.sha256,
        "prompt_o200k_tokens": prompt.o200k_tokens,
        "response": response.to_dict(),
        "payload": payload,
        "verification": verification.to_dict(),
    }


# ---------------------------------------------------------------------------
# Mechanical comparison
# ---------------------------------------------------------------------------


def _report_dict(report: VerificationReport | Mapping[str, Any]) -> dict:
    return report.to_dict() if isinstance(report, VerificationReport) else dict(report)


def _finding_citations(finding: Mapping[str, Any]) -> list[dict]:
    citations: list[dict] = []
    for citation in finding.get("citations", []) or []:
        if not isinstance(citation, Mapping):
            continue
        repo = str(citation.get("repo", ""))
        path = str(citation.get("path", "")).replace("\\", "/")
        if not repo or not path:
            continue
        line = citation.get("matched_line") or citation.get("line_start") or 0
        try:
            line = int(line)
        except (TypeError, ValueError):
            line = 0
        citations.append(
            {
                "repo": repo,
                "path": path,
                "line": line,
                "verified": bool(citation.get("verified")),
            }
        )
    return citations


def _title_tokens(value: str) -> set[str]:
    return {tok for tok in tokenize(value) if tok not in _STOPWORDS and len(tok) > 2}


def _title_similarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    left_tokens = _title_tokens(str(left.get("title", "")))
    right_tokens = _title_tokens(str(right.get("title", "")))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _match_pair(full: Mapping[str, Any], rag: Mapping[str, Any]) -> dict | None:
    best: dict | None = None
    for left in _finding_citations(full):
        for right in _finding_citations(rag):
            if left["repo"] != right["repo"] or left["path"] != right["path"]:
                continue
            delta = abs(left["line"] - right["line"])
            if delta > 10:
                continue
            candidate = {
                "match_type": "citation",
                "line_delta": delta,
                "repo": left["repo"],
                "path": left["path"],
            }
            if best is None or delta < best["line_delta"]:
                best = candidate
    if best is not None:
        return best
    similarity = _title_similarity(full, rag)
    if similarity >= 0.6:
        return {
            "match_type": "title",
            "line_delta": None,
            "title_similarity": round(similarity, 4),
        }
    return None


def _summary(report: Mapping[str, Any]) -> dict:
    stats = report.get("stats", {}) or {}
    stack = report.get("stack", {}) or {}
    return {
        "mode": report.get("mode", "full"),
        "findings": int(stats.get("findings_total", 0)),
        "confirmed_bugs": int(stats.get("confirmed_bugs", 0)),
        "possible_inconsistencies": int(stats.get("possible_inconsistencies", 0)),
        "unverified": int(stats.get("unverified", 0)),
        "cross_repo_findings": int(stats.get("cross_repo_findings", 0)),
        "cross_repo_confirmed": int(stats.get("cross_repo_confirmed", 0)),
        "citation_precision": float(stats.get("citation_precision", 0.0)),
        "citations_verified": int(stats.get("citations_verified", 0)),
        "citations_total": int(stats.get("citations_total", 0)),
        "repro_attempted": int(stats.get("repro_attempted", 0)),
        "repro_confirmed": int(stats.get("repro_confirmed", 0)),
        "prompt_o200k_tokens": int(stack.get("prompt_o200k_tokens", 0) or 0),
        "o200k_tokens": int(stack.get("o200k_tokens", 0) or 0),
    }


def compare_reports(
    full: VerificationReport | Mapping[str, Any],
    rag: VerificationReport | Mapping[str, Any],
) -> dict:
    """Match findings mechanically and compute recall of the full Savant run.

    A match requires an overlapping verified citation anchor (same repository
    and path, line within 10) or, as a fallback, title-token Jaccard >= 0.6.
    One baseline finding can match at most one full-stack finding.
    """
    full_report = _report_dict(full)
    rag_report = _report_dict(rag)
    full_findings = list(full_report.get("findings", []) or [])
    rag_findings = list(rag_report.get("findings", []) or [])

    candidates: list[tuple] = []
    for i, left in enumerate(full_findings):
        for j, right in enumerate(rag_findings):
            match = _match_pair(left, right)
            if match is None:
                continue
            status_priority = {
                STATUS_CONFIRMED: 0,
                STATUS_POSSIBLE: 1,
                "UNVERIFIED": 2,
            }.get(str(left.get("status")), 3)
            type_priority = 0 if match["match_type"] == "citation" else 1
            candidates.append(
                (
                    status_priority,
                    type_priority,
                    match.get("line_delta") or 10_000,
                    i,
                    j,
                    match,
                )
            )

    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
    used_full: set[int] = set()
    used_rag: set[int] = set()
    pairs: list[dict] = []
    for _, _, _, i, j, match in candidates:
        if i in used_full or j in used_rag:
            continue
        used_full.add(i)
        used_rag.add(j)
        left = full_findings[i]
        right = rag_findings[j]
        pairs.append(
            {
                "full_id": left.get("id"),
                "full_title": left.get("title"),
                "full_status": left.get("status"),
                "full_category": left.get("category"),
                "rag_id": right.get("id"),
                "rag_title": right.get("title"),
                "rag_status": right.get("status"),
                "rag_category": right.get("category"),
                "same_category": left.get("category") == right.get("category"),
                **match,
            }
        )

    matched_full = {pair["full_id"]: pair for pair in pairs}
    matched_rag = {pair["rag_id"]: pair for pair in pairs}

    confirmed_full = [
        finding for finding in full_findings if finding.get("status") == STATUS_CONFIRMED
    ]
    possible_full = [
        finding for finding in full_findings if finding.get("status") == STATUS_POSSIBLE
    ]
    static_full = confirmed_full + possible_full
    confirmed_matched = sum(
        1 for finding in confirmed_full if finding.get("id") in matched_full
    )
    possible_matched = sum(
        1 for finding in possible_full if finding.get("id") in matched_full
    )
    static_matched = confirmed_matched + possible_matched

    missed = [
        {
            "id": finding.get("id"),
            "title": finding.get("title"),
            "status": finding.get("status"),
            "category": finding.get("category"),
        }
        for finding in full_findings
        if finding.get("id") not in matched_full
    ]
    extra = [
        {
            "id": finding.get("id"),
            "title": finding.get("title"),
            "status": finding.get("status"),
            "category": finding.get("category"),
        }
        for finding in rag_findings
        if finding.get("id") not in matched_rag
    ]

    full_summary = _summary(full_report)
    rag_summary = _summary(rag_report)
    recall = (
        confirmed_matched / len(confirmed_full) if confirmed_full else None
    )
    static_recall = static_matched / len(static_full) if static_full else None
    any_recall = len(pairs) / len(full_findings) if full_findings else None

    return {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "savant_full": full_summary,
        "rag_64k": rag_summary,
        "recall": {
            "ground_truth_confirmed": len(confirmed_full),
            "matched_confirmed": confirmed_matched,
            "confirmed_bug_recall": recall,
            "confirmed_bug_recall_pct": round(recall * 100, 1) if recall is not None else None,
            "static_verified_ground_truth": len(static_full),
            "matched_static_verified": static_matched,
            "static_verified_recall": static_recall,
            "any_finding_recall": any_recall,
            "pairs": pairs,
            "missed": missed,
            "extra": extra,
        },
        "delta": {
            "confirmed_bugs": rag_summary["confirmed_bugs"]
            - full_summary["confirmed_bugs"],
            "possible_inconsistencies": rag_summary["possible_inconsistencies"]
            - full_summary["possible_inconsistencies"],
            "citation_precision": round(
                rag_summary["citation_precision"]
                - full_summary["citation_precision"],
                6,
            ),
            "prompt_tokens": rag_summary["prompt_o200k_tokens"]
            - full_summary["prompt_o200k_tokens"],
        },
    }


def save_comparison(comparison: Mapping[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(comparison), indent=2), encoding="utf-8")
    return target


def iter_pair_map(comparison: Mapping[str, Any]) -> dict[str, dict]:
    """Map a full-stack finding id to its baseline match (for the dashboard)."""
    return {
        str(pair.get("full_id")): pair
        for pair in (comparison.get("recall", {}) or {}).get("pairs", []) or []
    }
