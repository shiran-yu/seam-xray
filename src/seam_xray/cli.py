"""Command line interface: ``python -m seam_xray`` / ``seam-xray``.

Subcommands
-----------
pack      pack 1..N repositories into one line-numbered stack + prompt
audit     send that single prompt to Savant (opencode / subq-api / replay)
baseline  run the controlled 64K BM25 + TF-IDF RAG comparison
verify    two-stage mechanical verification (filesystem + AST + live pytest)
render    build the zero-CDN Multi-Repo Boundary Map dashboard
compare   produce a side-by-side full-stack vs 64K RAG comparison

SECURITY WARNING
----------------
``verify`` and ``baseline`` execute model-generated pytest code in a temporary
subprocess when ``--run-repro`` is enabled (the default). That code is untrusted.
Use ``--no-repro`` to perform static verification only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .baseline import (
    BOUNDARY_QUERIES,
    DEFAULT_RAG_BUDGET,
    compare_reports,
    run_baseline,
    save_comparison,
)
from .errors import SeamXrayError
from .packer import (
    DEFAULT_TARGET_TOKENS,
    MAX_FILE_BYTES,
    RepoSpec,
    StackManifest,
    pack_repos,
)
from .prompts import build_audit_prompt
from .report import render_dashboard
from .savant import DEFAULT_OPENCODE_BIN, call_savant, extract_json_payload
from .verify import (
    DEFAULT_REPRO_TIMEOUT_S,
    normalise_payload,
    verify_findings,
)

console = Console()

_SECURITY_TEXT = (
    "Live reproduction executes model-generated pytest code inside an offline "
    "bubblewrap (bwrap) sandbox (--ro-bind / /, --unshare-all, masked ~/.ssh, "
    "writable repro tmpdir only, 20s default timeout). If bwrap is unavailable, "
    "execution is refused (skipped:no-sandbox). Use --no-repro for static checks only."
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _read_json(path: str | Path) -> Any:
    target = Path(path)
    if not target.exists():
        raise SeamXrayError(f"JSON file not found: {target}")
    return json.loads(target.read_text(encoding="utf-8"))


def _write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def _artifact(path: str | Path | None, candidates: Sequence[str]) -> Path | None:
    if path is None:
        return None
    target = Path(path)
    if target.is_dir():
        for name in candidates:
            if (target / name).exists():
                return target / name
        return None
    if target.exists():
        return target
    return None


def _parse_pairs(values: Sequence[str] | None, what: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for value in values or []:
        if "=" not in value:
            raise SeamXrayError(f"{what} must be NAME=VALUE, got {value!r}")
        name, item = value.split("=", 1)
        name = name.strip()
        if not name or not item.strip():
            raise SeamXrayError(f"{what} must be NAME=VALUE, got {value!r}")
        pairs[name] = item.strip()
    return pairs


def _repo_specs(args: argparse.Namespace) -> list[RepoSpec]:
    pairs = _parse_pairs(args.repo, "--repo")
    docs = _parse_pairs(getattr(args, "docs_subpath", None), "--docs-subpath")
    unknown = sorted(set(docs) - set(pairs))
    if unknown:
        raise SeamXrayError(f"--docs-subpath names unknown repos: {unknown}")
    specs = [
        RepoSpec(
            name=name,
            path=path,
            include_tests=bool(getattr(args, "include_tests", True)),
            include_docs=bool(getattr(args, "include_docs", True)),
            docs_subpath=docs.get(name),
        )
        for name, path in pairs.items()
    ]
    if not specs:
        raise SeamXrayError("At least one --repo NAME=PATH is required")
    return specs


def _add_savant_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=("opencode", "subq-api", "replay"),
        default="opencode",
        help="Savant backend (default: opencode, the free zero-key route)",
    )
    parser.add_argument("--model", default=None, help="Override the backend model id")
    parser.add_argument(
        "--replay",
        default=None,
        help="Saved SavantResponse JSON for --backend replay",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Savant request timeout in seconds (default: 900)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32768,
        help="max_tokens for the SubQ API backend (default: 32768)",
    )
    parser.add_argument(
        "--allow-paid",
        action="store_true",
        help="Bypass the 2026-12-13 free-window guard (may spend money)",
    )
    parser.add_argument(
        "--opencode-bin",
        default=None,
        help="Path to the opencode binary (default: ~/.opencode/bin/opencode)",
    )
    parser.add_argument(
        "--strict-replay-hash",
        action="store_true",
        help="Fail replay if the saved prompt hash differs from the current prompt",
    )


def _add_repro_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-repro",
        dest="run_repro",
        action="store_true",
        default=True,
        help="Execute model-generated pytest reproductions (default: on; SECURITY WARNING)",
    )
    parser.add_argument(
        "--no-repro",
        dest="run_repro",
        action="store_false",
        help="Static verification only; do not execute model-generated code",
    )
    parser.add_argument(
        "--repro-timeout",
        type=float,
        default=DEFAULT_REPRO_TIMEOUT_S,
        help=f"Per-reproduction pytest timeout in seconds (default: {DEFAULT_REPRO_TIMEOUT_S:g})",
    )
    parser.add_argument(
        "--max-findings",
        type=int,
        default=None,
        help="Only verify the first N findings (useful for smoke tests)",
    )


def _savant_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "timeout_s": args.timeout,
        "max_tokens": args.max_tokens,
        "allow_paid": args.allow_paid,
        "strict_replay_hash": args.strict_replay_hash,
    }
    if args.opencode_bin:
        kwargs["opencode_bin"] = args.opencode_bin
    return kwargs


def _warn_repro() -> None:
    console.print(
        Panel(
            _SECURITY_TEXT,
            title="SECURITY WARNING — UNTRUSTED CODE",
            border_style="yellow",
        )
    )


def _print_pack(stack) -> None:
    table = Table(title="Packed stack", show_lines=False)
    table.add_column("repository")
    table.add_column("files", justify="right")
    table.add_column("o200k tokens", justify="right")
    table.add_column("git SHA")
    for repo in stack.manifest.repos:
        table.add_row(
            escape(repo.name),
            f"{repo.files_packed:,}",
            f"{repo.o200k_tokens:,}",
            (repo.git_sha or "—")[:12],
        )
    table.add_row(
        "[bold]total[/bold]",
        f"{len(stack.manifest.files):,}",
        f"{stack.manifest.o200k_tokens:,}",
        "—",
    )
    console.print(table)
    sections = stack.manifest.sections
    console.print(
        "sections: "
        + " · ".join(
            f"{name} {sections.get(name, {}).get('files', 0)} files / "
            f"{sections.get(name, {}).get('tokens', 0):,} tokens"
            for name in ("src", "docs", "tests")
        )
    )
    console.print(
        f"skipped: {len(stack.manifest.skipped):,} · "
        f"within target: {stack.manifest.within_budget} "
        f"(target {stack.manifest.target_tokens:,})"
    )


def _print_stats(report) -> None:
    stats = report.stats
    table = Table(title="Mechanical verification", show_header=False)
    table.add_column("metric")
    table.add_column("value", justify="right")
    rows = [
        ("findings", stats.get("findings_total", 0)),
        ("confirmed bugs (live pytest exit 0)", stats.get("confirmed_bugs", 0)),
        ("possible inconsistencies (static verified)", stats.get("possible_inconsistencies", 0)),
        ("unverified", stats.get("unverified", 0)),
        (
            "citation precision",
            f"{stats.get('citation_precision', 0.0) * 100:.1f}% "
            f"({stats.get('citations_verified', 0)}/{stats.get('citations_total', 0)})",
        ),
        ("cross-repo findings", stats.get("cross_repo_findings", 0)),
        (
            "pytest reproductions",
            f"{stats.get('repro_confirmed', 0)} confirmed · "
            f"{stats.get('repro_failed', 0)} failed · "
            f"{stats.get('repro_timeout', 0)} timeout",
        ),
        (
            "symbols found",
            f"{stats.get('symbols_found', 0)}/{stats.get('symbols_checked', 0)}",
        ),
    ]
    for label, value in rows:
        table.add_row(label, str(value))
    console.print(table)
    console.print(
        "statuses: "
        + " · ".join(
            f"{key} {value}" for key, value in stats.get("by_status", {}).items()
        )
    )


def _print_comparison(comparison: dict) -> None:
    full = comparison.get("savant_full", {})
    rag = comparison.get("rag_64k", {})
    recall = comparison.get("recall", {})
    table = Table(title="Savant full-stack vs 64K RAG")
    table.add_column("metric")
    table.add_column("Savant full", justify="right")
    table.add_column("64K RAG", justify="right")
    table.add_row("findings", str(full.get("findings", 0)), str(rag.get("findings", 0)))
    table.add_row(
        "confirmed bugs",
        str(full.get("confirmed_bugs", 0)),
        str(rag.get("confirmed_bugs", 0)),
    )
    table.add_row(
        "possible inconsistencies",
        str(full.get("possible_inconsistencies", 0)),
        str(rag.get("possible_inconsistencies", 0)),
    )
    table.add_row(
        "citation precision",
        f"{full.get('citation_precision', 0.0) * 100:.1f}%",
        f"{rag.get('citation_precision', 0.0) * 100:.1f}%",
    )
    table.add_row(
        "prompt tokens",
        f"{full.get('prompt_o200k_tokens', 0):,}",
        f"{rag.get('prompt_o200k_tokens', 0):,}",
    )
    console.print(table)
    value = recall.get("confirmed_bug_recall")
    console.print(
        "confirmed-bug recall: "
        + (
            f"{value * 100:.1f}% "
            f"({recall.get('matched_confirmed', 0)}/{recall.get('ground_truth_confirmed', 0)})"
            if value is not None
            else "n/a (no confirmed ground truth)"
        )
    )
    console.print(
        f"missed by RAG: {len(recall.get('missed', []))} · "
        f"RAG-only findings: {len(recall.get('extra', []))}"
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_pack(args: argparse.Namespace) -> int:
    specs = _repo_specs(args)
    stack = pack_repos(
        specs,
        target_tokens=args.target_tokens,
        max_file_bytes=max(1, args.max_file_kb) * 1024,
        git=not args.no_git,
    )
    prompt = build_audit_prompt(stack)
    out = Path(args.out)
    stack.save(out)
    (out / "prompt.txt").write_text(prompt.text, encoding="utf-8")
    _write_json(
        out / "pack_meta.json",
        {
            "version": __version__,
            "target_tokens": stack.manifest.target_tokens,
            "prompt_sha256": prompt.sha256,
            "prompt_o200k_tokens": prompt.o200k_tokens,
            "corpus_o200k_tokens": stack.manifest.o200k_tokens,
            "within_budget": stack.manifest.within_budget,
            "repos": [repo.name for repo in stack.manifest.repos],
        },
    )
    _print_pack(stack)
    console.print(
        f"prompt: {prompt.o200k_tokens:,} o200k tokens · sha256 {prompt.sha256[:16]}"
    )
    console.print(f"wrote [bold]{escape(str(out))}[/bold] (manifest.json, corpus.txt, prompt.txt)")
    if prompt.o200k_tokens > 3_200_000:
        console.print(
            "[yellow]warning:[/yellow] prompt exceeds the 3.2M-token demo target; "
            "Savant supports up to ~4.19M but the entry brief targets 1.5M–3.2M."
        )
    if prompt.o200k_tokens < 1_500_000:
        console.print(
            "[yellow]warning:[/yellow] prompt is below the 1.5M-token brief target."
        )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    run = Path(args.run) if args.run else None
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else (run / "manifest.json" if run else None)
    )
    manifest = StackManifest.load(manifest_path) if manifest_path and manifest_path.exists() else None

    prompt_text: str | None = None
    if args.prompt:
        prompt_text = Path(args.prompt).read_text(encoding="utf-8")
    elif run and (run / "prompt.txt").exists():
        prompt_text = (run / "prompt.txt").read_text(encoding="utf-8")
    elif args.corpus and manifest is not None:
        corpus = Path(args.corpus).read_text(encoding="utf-8")
        prompt_text = build_audit_prompt(corpus, manifest).text
    if prompt_text is None:
        raise SeamXrayError(
            "audit needs --run with prompt.txt, --prompt FILE, or --manifest + --corpus"
        )

    out = Path(args.out) if args.out else (run / "audit" if run else Path("runs/audit"))
    out.mkdir(parents=True, exist_ok=True)
    response = call_savant(
        prompt_text,
        backend=args.backend,
        model=args.model,
        replay_path=args.replay,
        timeout_s=args.timeout,
        max_tokens=args.max_tokens,
        allow_paid=args.allow_paid,
        opencode_bin=args.opencode_bin or DEFAULT_OPENCODE_BIN,
        strict_replay_hash=args.strict_replay_hash,
        meta={"version": __version__, "stage": "audit"},
    )
    response.save(out / "response.json")
    payload = extract_json_payload(response.text)
    header, findings, warnings = normalise_payload(payload)
    _write_json(
        out / "findings.json",
        {"stack_summary": header.get("stack_summary", {}), "findings": findings},
    )
    _write_json(
        out / "audit_meta.json",
        {
            "version": __version__,
            "backend": response.backend,
            "model": response.model,
            "elapsed_s": response.elapsed_s,
            "prompt_sha256": response.prompt_sha256,
            "prompt_o200k_tokens": response.prompt_o200k_tokens,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "reasoning_tokens": response.reasoning_tokens,
            "tool_calls_count": response.tool_calls_count,
            "cost_usd": response.cost_usd,
            "findings": len(findings),
            "warnings": warnings,
        },
    )
    console.print(
        f"Savant responded via {response.backend}/{response.model} in "
        f"{response.elapsed_s:.1f}s · {len(findings)} findings"
    )
    categories = Counter(item["category"] for item in findings)
    console.print(
        "categories: "
        + " · ".join(f"{name} {count}" for name, count in categories.most_common())
    )
    for warning in warnings:
        console.print(f"[yellow]warning:[/yellow] {escape(warning)}")
    console.print(f"wrote [bold]{escape(str(out))}[/bold] (response.json, findings.json)")
    console.print(
        "next: seam-xray verify --findings "
        f"{out / 'findings.json'} --manifest {manifest_path or 'runs/pack/manifest.json'}"
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    findings_path = _artifact(args.findings, ("findings.json",))
    if findings_path is None:
        raise SeamXrayError(f"findings file not found: {args.findings}")
    manifest_path = _artifact(args.manifest, ("manifest.json",))
    manifest = StackManifest.load(manifest_path) if manifest_path else None
    if manifest is not None:
        repo_roots = manifest.repo_roots
    else:
        repo_roots = {
            name: Path(path) for name, path in _parse_pairs(args.repo, "--repo").items()
        }
    if not repo_roots:
        raise SeamXrayError(
            "verify needs --manifest or at least one --repo NAME=PATH"
        )

    if args.run_repro:
        _warn_repro()
    payload = _read_json(findings_path)

    def progress(index: int, total: int, finding: dict) -> None:
        console.print(
            f"[{index}/{total}] {escape(str(finding.get('id')))} → "
            f"{escape(str(finding.get('status')))} "
            f"({finding.get('verified_citations')}/{finding.get('citation_count')} citations, "
            f"repro={escape(str(finding.get('repro', {}).get('status')))})",
            markup=True,
        )

    report = verify_findings(
        payload,
        repo_roots,
        manifest,
        run_repro=args.run_repro,
        timeout_s=args.repro_timeout,
        max_findings=args.max_findings,
        mode=args.mode,
        progress=progress,
    )
    out = Path(args.out) if args.out else findings_path.parent / "verification.json"
    report.save(out)
    _print_stats(report)
    for warning in report.warnings:
        console.print(f"[yellow]warning:[/yellow] {escape(warning)}")
    console.print(f"wrote [bold]{escape(str(out))}[/bold]")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    run = Path(args.run) if args.run else None
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else (run / "manifest.json" if run else None)
    )
    corpus_path = (
        Path(args.corpus)
        if args.corpus
        else (run / "corpus.txt" if run else None)
    )
    if manifest_path is None or not manifest_path.exists():
        raise SeamXrayError("baseline needs --run or --manifest")
    if corpus_path is None or not corpus_path.exists():
        raise SeamXrayError("baseline needs --run with corpus.txt or --corpus FILE")
    manifest = StackManifest.load(manifest_path)
    corpus = corpus_path.read_text(encoding="utf-8")
    if args.run_repro:
        _warn_repro()

    queries = None
    if args.queries:
        queries = [
            line.strip()
            for line in Path(args.queries).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    out = Path(args.out) if args.out else (
        run / "baseline" if run else Path("runs/baseline")
    )

    result = run_baseline(
        corpus,
        manifest,
        backend=args.backend,
        model=args.model,
        replay_path=args.replay,
        budget_tokens=args.budget,
        queries=queries,
        run_repro=args.run_repro,
        timeout_s=args.repro_timeout,
        max_findings=args.max_findings,
        savant_kwargs=_savant_kwargs(args),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "context.txt").write_text(result["context_text"], encoding="utf-8")
    (out / "prompt.txt").write_text(result["prompt_text"], encoding="utf-8")
    _write_json(out / "response.json", result["response"])
    _write_json(out / "payload_raw.json", result["payload"])
    header, findings, warnings = normalise_payload(result["payload"])
    _write_json(
        out / "findings.json",
        {"stack_summary": header.get("stack_summary", {}), "findings": findings},
    )
    _write_json(out / "verification.json", result["verification"])
    meta = {
        "version": __version__,
        "mode": result["mode"],
        "budget_tokens": result["budget_tokens"],
        "context_tokens": result["context_tokens"],
        "corpus_tokens": result["corpus_tokens"],
        "coverage": result["coverage"],
        "chunks_total": result["retrieval"]["chunks_total"],
        "chunks_selected": result["retrieval"]["chunks_selected"],
        "queries": result["queries"],
        "prompt_sha256": result["prompt_sha256"],
        "prompt_o200k_tokens": result["prompt_o200k_tokens"],
        "warnings": warnings,
    }
    _write_json(out / "meta.json", meta)

    console.print(
        f"64K RAG context: {result['context_tokens']:,} tokens "
        f"({result['coverage'] * 100:.2f}% of the packed stack) · "
        f"{result['retrieval']['chunks_selected']}/{result['retrieval']['chunks_total']} chunks"
    )
    verification = result["verification"]
    stats = verification.get("stats", {})
    console.print(
        f"findings {stats.get('findings_total', 0)} · "
        f"confirmed {stats.get('confirmed_bugs', 0)} · "
        f"possible {stats.get('possible_inconsistencies', 0)} · "
        f"citation precision {stats.get('citation_precision', 0.0) * 100:.1f}%"
    )
    if args.full_verify:
        full_path = _artifact(args.full_verify, ("verification.json",))
        if full_path is None:
            raise SeamXrayError(f"full verification report not found: {args.full_verify}")
        full = _read_json(full_path)
        comparison = compare_reports(full, verification)
        save_comparison(comparison, out / "comparison.json")
        _print_comparison(comparison)
    console.print(f"wrote [bold]{escape(str(out))}[/bold]")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    full_path = _artifact(args.full, ("verification.json",))
    rag_path = _artifact(args.rag, ("verification.json",))
    if full_path is None or not full_path.exists():
        raise SeamXrayError(f"full verification report not found: {args.full}")
    if rag_path is None or not rag_path.exists():
        raise SeamXrayError(f"RAG verification report not found: {args.rag}")
    comparison = compare_reports(_read_json(full_path), _read_json(rag_path))
    out = Path(args.out) if args.out else full_path.parent / "comparison.json"
    save_comparison(comparison, out)
    _print_comparison(comparison)
    console.print(f"wrote [bold]{escape(str(out))}[/bold]")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    verify_path = _artifact(args.verify, ("verification.json",))
    manifest_path = _artifact(args.manifest, ("manifest.json",))
    if verify_path is None:
        raise SeamXrayError(f"verification report not found: {args.verify}")
    if manifest_path is None:
        raise SeamXrayError(f"manifest not found: {args.manifest}")
    verification = _read_json(verify_path)
    manifest = StackManifest.load(manifest_path)
    comparison = None
    if args.compare:
        compare_path = _artifact(args.compare, ("comparison.json",))
        if compare_path is None:
            raise SeamXrayError(f"comparison not found: {args.compare}")
        comparison = _read_json(compare_path)

    savant_meta: dict[str, Any] = {"seam_xray_version": __version__}
    if args.savant_response:
        response = _read_json(args.savant_response)
        if isinstance(response, dict):
            savant_meta.update(
                {
                    "backend": response.get("backend"),
                    "model": response.get("model"),
                }
            )
    out = Path(args.out) if args.out else Path("runs/report.html")
    rendered = render_dashboard(
        verification,
        manifest,
        comparison,
        output=out,
        title=args.title,
        savant_meta=savant_meta,
    )
    console.print(
        f"wrote [bold]{escape(str(out))}[/bold] · "
        f"{len(rendered):,} bytes · zero external requests"
    )
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="seam-xray",
        description=(
            "Pack 1..N repositories into ONE SubQ Savant request, verify every "
            "citation mechanically, reproduce findings with live pytest, and "
            "compare against a controlled 64K RAG baseline."
        ),
        epilog=(
            "SECURITY: 'verify' and 'baseline' execute model-generated pytest code "
            "with --run-repro (default). Use --no-repro to disable.\n"
            "Freeze guard: opencode/subq-api Savant calls are refused after "
            "2026-12-13 20:00 UTC unless --allow-paid is passed."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"seam-xray {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    pack = sub.add_parser(
        "pack",
        help="pack repositories into one line-numbered stack",
        description="Read source, English docs and tests, pin git SHAs, and build the single-request prompt.",
    )
    pack.add_argument("--repo", action="append", required=True, metavar="NAME=PATH")
    pack.add_argument("--docs-subpath", action="append", metavar="NAME=SUBPATH", default=[])
    pack.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    pack.add_argument("--max-file-kb", type=int, default=MAX_FILE_BYTES // 1024)
    pack.add_argument("--include-tests", dest="include_tests", action="store_true", default=True)
    pack.add_argument("--no-tests", dest="include_tests", action="store_false")
    pack.add_argument("--include-docs", dest="include_docs", action="store_true", default=True)
    pack.add_argument("--no-docs", dest="include_docs", action="store_false")
    pack.add_argument("--no-git", action="store_true", help="do not query git SHAs")
    pack.add_argument("--out", default="runs/pack")
    pack.set_defaults(func=cmd_pack)

    audit = sub.add_parser(
        "audit",
        help="send the packed stack to Savant in one request",
        description="Send the single prompt (from a pack run, a file, or manifest+corpus) to Savant.",
    )
    audit.add_argument("--run", default=None, help="pack output directory with prompt.txt")
    audit.add_argument("--prompt", default=None)
    audit.add_argument("--manifest", default=None)
    audit.add_argument("--corpus", default=None)
    audit.add_argument("--out", default=None)
    _add_savant_args(audit)
    audit.set_defaults(func=cmd_audit)

    baseline = sub.add_parser(
        "baseline",
        help="run the controlled 64K BM25+TF-IDF RAG baseline",
        description=(
            "Retrieve 64K tokens from the exact packed corpus, call Savant with the "
            "same prompt, and verify with the same two-stage verifier. "
            + _SECURITY_TEXT
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    baseline.add_argument("--run", default=None, help="pack output directory")
    baseline.add_argument("--manifest", default=None)
    baseline.add_argument("--corpus", default=None)
    baseline.add_argument("--out", default=None)
    baseline.add_argument("--budget", type=int, default=DEFAULT_RAG_BUDGET)
    baseline.add_argument("--queries", default=None, help="Optional newline-separated query file")
    baseline.add_argument("--full-verify", default=None, help="Full verification.json for immediate recall")
    _add_savant_args(baseline)
    _add_repro_args(baseline)
    baseline.set_defaults(func=cmd_baseline)

    verify = sub.add_parser(
        "verify",
        help="verify citations and run live pytest reproductions",
        description=(
            "Stage 1 checks every file, line, verbatim quote and Python AST symbol. "
            "Stage 2 executes each repro_code with pytest. " + _SECURITY_TEXT
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    verify.add_argument("--findings", required=True, help="findings.json or audit directory")
    verify.add_argument("--manifest", default=None, help="manifest.json or pack directory")
    verify.add_argument("--repo", action="append", default=[], metavar="NAME=PATH")
    verify.add_argument("--out", default=None)
    verify.add_argument("--mode", default="full")
    _add_repro_args(verify)
    verify.set_defaults(func=cmd_verify)

    compare = sub.add_parser(
        "compare",
        help="compare full-stack and 64K RAG verification reports",
    )
    compare.add_argument("--full", required=True, help="full verification.json or directory")
    compare.add_argument("--rag", required=True, help="baseline verification.json or directory")
    compare.add_argument("--out", default=None)
    compare.set_defaults(func=cmd_compare)

    render = sub.add_parser(
        "render",
        help="render the zero-CDN Multi-Repo Boundary Map dashboard",
    )
    render.add_argument("--verify", required=True, help="verification.json or directory")
    render.add_argument("--manifest", required=True, help="manifest.json or pack directory")
    render.add_argument("--compare", default=None, help="comparison.json or directory")
    render.add_argument("--savant-response", default=None, help="Optional response.json for backend metadata")
    render.add_argument("--out", default="runs/report.html")
    render.add_argument("--title", default="seam-xray — Multi-Repo Boundary Map")
    render.set_defaults(func=cmd_render)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except SeamXrayError as exc:
        console.print(f"[red]error:[/red] {escape(str(exc))}")
        return 2
    except KeyboardInterrupt:
        console.print("[yellow]interrupted[/yellow]")
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
