"""Deterministic two-stage verifier.

Stage 1 (static)
    Every citation is checked against the real filesystem: the file must exist
    under the declared repository root, the quote must match a real line within
    a +/-10 line tolerance window (``exact`` or whitespace-``normalized``), and
    for Python files the cited symbol must exist in the file's AST.

Stage 2 (live)
    ``repro_code`` is written to a temporary ``test_repro_<id>.py`` and executed
    with the current interpreter's pytest in a clean temporary directory, with a
    20 second timeout. Exit code 0 means the anomaly was reproduced.

Classification is deliberately conservative:

``CONFIRMED_BUG``
    >=2 verified citations *and* a live pytest exit code 0.
``POSSIBLE_INCONSISTENCY``
    >=2 verified citations, but no passing live reproduction. Never called a bug.
``UNVERIFIED``
    fewer than two verified citations.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

from .errors import VerificationError
from .packer import StackManifest

SCHEMA_VERSION = 2
QUOTE_TOLERANCE = 10
DEFAULT_REPRO_TIMEOUT_S = 20.0

STATUS_CONFIRMED = "CONFIRMED_BUG"
STATUS_POSSIBLE = "POSSIBLE_INCONSISTENCY"
STATUS_UNVERIFIED = "UNVERIFIED"
STATUSES = (STATUS_CONFIRMED, STATUS_POSSIBLE, STATUS_UNVERIFIED)

REPRO_CONFIRMED = "CONFIRMED_EXECUTABLE"
REPRO_FAILED = "REPRO_FAILED"
REPRO_TIMEOUT = "REPRO_TIMEOUT"
REPRO_NONE = "NO_REPRO"
REPRO_SKIPPED_NO_SANDBOX = "skipped:no-sandbox"

CATEGORIES = (
    "cross_repo_contract_bug",
    "cross_layer_asymmetry",
    "doc_code_drift",
    "silent_failure",
)
SEVERITIES = ("critical", "high", "medium")


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _normalise_citation(raw: Mapping[str, Any]) -> dict:
    line_start = _as_int(raw.get("line_start", raw.get("start_line", 0)), 0)
    line_end = _as_int(raw.get("line_end", raw.get("end_line", line_start)), line_start)
    return {
        "repo": _as_str(raw.get("repo") or raw.get("repository")).strip(),
        "path": _as_str(raw.get("path") or raw.get("file")).replace("\\", "/").strip(),
        "line_start": line_start,
        "line_end": line_end,
        "symbol": _as_str(raw.get("symbol")).strip(),
        "quote": _as_str(raw.get("quote")),
    }


def normalise_payload(payload: Any) -> tuple[dict, list[dict], list[str]]:
    """Return ``(header, findings, warnings)`` from a Savant JSON payload.

    Tolerant on shape, strict on citation values: it never invents a file or a
    line, and it preserves invalid categories/severities for honest reporting.
    """
    warnings: list[str] = []
    if isinstance(payload, list):
        payload = {"findings": payload}
    if not isinstance(payload, Mapping):
        raise VerificationError(
            f"Audit payload must be a JSON object or array, got {type(payload).__name__}"
        )

    header = {
        "stack_summary": payload.get("stack_summary", {})
        if isinstance(payload.get("stack_summary"), Mapping)
        else {},
    }
    raw_findings = payload.get("findings", [])
    if not isinstance(raw_findings, list):
        warnings.append("payload.findings is not a list; no findings available")
        raw_findings = []

    findings: list[dict] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_findings):
        if not isinstance(raw, Mapping):
            warnings.append(f"finding #{index + 1} is not an object; skipped")
            continue
        finding_id = _as_str(raw.get("id")).strip() or f"F{index + 1}"
        if finding_id in seen_ids:
            suffix = 2
            candidate = f"{finding_id}-{suffix}"
            while candidate in seen_ids:
                suffix += 1
                candidate = f"{finding_id}-{suffix}"
            warnings.append(f"duplicate finding id {finding_id!r} renamed to {candidate!r}")
            finding_id = candidate
        seen_ids.add(finding_id)

        category_raw = _as_str(raw.get("category")).strip().lower()
        category = category_raw if category_raw in CATEGORIES else (category_raw or "unknown")
        severity_raw = _as_str(raw.get("severity")).strip().lower()
        severity = severity_raw if severity_raw in SEVERITIES else "medium"

        citations_raw = raw.get("citations", [])
        if not isinstance(citations_raw, list):
            citations_raw = []
        citations = [
            _normalise_citation(item)
            for item in citations_raw
            if isinstance(item, Mapping)
        ]

        repos = raw.get("repos_involved", [])
        if isinstance(repos, str):
            repos = [repos]
        if not isinstance(repos, list):
            repos = []
        repos = [_as_str(item).strip() for item in repos if _as_str(item).strip()]
        if not repos:
            repos = sorted({c["repo"] for c in citations if c["repo"]})

        findings.append(
            {
                "id": finding_id,
                "category": category,
                "category_valid": category in CATEGORIES,
                "severity": severity,
                "severity_valid": severity_raw in SEVERITIES,
                "severity_original": severity_raw,
                "title": _as_str(raw.get("title")).strip() or f"Finding {finding_id}",
                "repos_involved": repos,
                "explanation": _as_str(raw.get("explanation")).strip(),
                "citations": citations,
                "repro_code": _as_str(raw.get("repro_code")),
                "expected_repro_outcome": _as_str(
                    raw.get("expected_repro_outcome")
                ).strip(),
                "suggested_fix": _as_str(raw.get("suggested_fix")).strip(),
                "original_index": index,
            }
        )

    return header, findings, warnings


# ---------------------------------------------------------------------------
# Stage 1: filesystem + AST
# ---------------------------------------------------------------------------


def _normalise_rel_path(raw: str) -> PurePosixPath:
    value = raw.replace("\\", "/").strip()
    while value.startswith("./"):
        value = value[2:]
    return PurePosixPath(value)


def _read_lines(path: Path) -> list[str]:
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
    return text.splitlines()


def _normalise_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _find_quote(
    lines: Sequence[str],
    window_start: int,
    window_end: int,
    quote: str,
    *,
    max_quote_lines: int = 40,
) -> tuple[str, int | None, int | None]:
    """Find *quote* in ``lines[window_start-1:window_end]``.

    Returns ``(match_type, matched_start, matched_end)`` where match_type is
    ``exact``, ``normalized`` or ``missing``.
    """
    clean = quote.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not clean.strip():
        return "missing", None, None
    quote_line_count = clean.count("\n") + 1
    max_k = min(max_quote_lines, quote_line_count + 2, window_end - window_start + 1)
    if max_k < 1:
        return "missing", None, None

    for start in range(window_start, window_end + 1):
        limit = min(max_k, window_end - start + 1)
        for k in range(1, limit + 1):
            block = "\n".join(lines[start - 1 : start - 1 + k])
            if block == clean:
                return "exact", start, start + k - 1

    target = _normalise_ws(clean)
    for start in range(window_start, window_end + 1):
        limit = min(max_k, window_end - start + 1)
        for k in range(1, limit + 1):
            block = "\n".join(lines[start - 1 : start - 1 + k])
            if _normalise_ws(block) == target:
                return "normalized", start, start + k - 1

    return "missing", None, None


def _clean_symbol(symbol: str) -> str:
    value = symbol.strip().strip("`'\"")
    if value.startswith(("class ", "def ")):
        value = value.split(None, 1)[1]
    if "::" in value:
        value = value.split("::")[-1]
    value = value.split("(")[0].strip()
    if not value:
        return ""
    match = re.search(r"[A-Za-z_][A-Za-z0-9_.]*", value)
    return match.group(0) if match else ""


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for item in target.elts:
            names.extend(_target_names(item))
        return names
    return []


class _SymbolCollector:
    def __init__(self) -> None:
        self.qualified: dict[str, tuple[str, int]] = {}
        self.by_name: dict[str, tuple[str, int]] = {}

    def add(self, name: str, kind: str, lineno: int) -> None:
        if not name:
            return
        self.qualified.setdefault(name, (kind, lineno))
        short = name.rsplit(".", 1)[-1]
        if short:
            self.by_name.setdefault(short, (kind, lineno))

    def add_target(self, target: ast.AST, prefix: str, lineno: int) -> None:
        if isinstance(target, ast.Attribute):
            self.add(prefix + target.attr, "variable", lineno)
            return
        for name in _target_names(target):
            self.add(prefix + name, "variable", lineno)

    def visit(self, nodes: Sequence[ast.AST], prefix: str = "") -> None:
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                qualified = prefix + node.name
                self.add(qualified, "class", node.lineno)
                self.visit(node.body, qualified + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualified = prefix + node.name
                kind = "method" if prefix else "function"
                self.add(qualified, kind, node.lineno)
                self.visit(node.body, qualified + ".")
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    self.add_target(target, prefix, node.lineno)
            elif isinstance(node, ast.AnnAssign):
                self.add_target(node.target, prefix, node.lineno)
            elif isinstance(node, ast.AugAssign):
                self.add_target(node.target, prefix, node.lineno)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    imported = alias.asname or alias.name.split(".")[0]
                    self.add(prefix + imported, "import", node.lineno)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                self.add_target(node.target, prefix, node.lineno)
                self.visit(node.body, prefix)
                self.visit(node.orelse, prefix)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        self.add_target(item.optional_vars, prefix, node.lineno)
                self.visit(node.body, prefix)
            elif isinstance(node, ast.If):
                self.visit(node.body, prefix)
                self.visit(node.orelse, prefix)
            elif isinstance(node, ast.While):
                self.visit(node.body, prefix)
                self.visit(node.orelse, prefix)
            elif isinstance(node, ast.Try):
                self.visit(node.body, prefix)
                for handler in node.handlers:
                    self.visit(handler.body, prefix)
                self.visit(node.orelse, prefix)
                self.visit(node.finalbody, prefix)
            elif isinstance(node, ast.Match):
                for case in node.cases:
                    self.visit(case.body, prefix)


def symbol_lookup(source: str, symbol: str) -> dict:
    """Check whether *symbol* exists in Python *source* via its AST."""
    cleaned = _clean_symbol(symbol)
    if not cleaned:
        return {
            "symbol_checked": bool(symbol.strip()),
            "symbol_found": False if symbol.strip() else None,
            "symbol_kind": None,
            "symbol_line": None,
            "symbol_reason": "symbol_unparseable" if symbol.strip() else "no_symbol_given",
        }
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {
            "symbol_checked": True,
            "symbol_found": False,
            "symbol_kind": None,
            "symbol_line": None,
            "symbol_reason": f"ast_parse_error: {exc.msg} (line {exc.lineno})",
        }

    collector = _SymbolCollector()
    collector.visit(tree.body)
    found = collector.qualified.get(cleaned)
    if found is None and cleaned in collector.by_name:
        found = collector.by_name[cleaned]
    if found is None and "." in cleaned:
        short = cleaned.rsplit(".", 1)[-1]
        found = collector.by_name.get(short)
    if found is None:
        return {
            "symbol_checked": True,
            "symbol_found": False,
            "symbol_kind": None,
            "symbol_line": None,
            "symbol_reason": "symbol_not_found",
        }
    kind, lineno = found
    return {
        "symbol_checked": True,
        "symbol_found": True,
        "symbol_kind": kind,
        "symbol_line": lineno,
        "symbol_reason": "ok",
    }


def _excerpt(
    lines: Sequence[str],
    start: int,
    end: int,
    *,
    context: int = 2,
    max_lines: int = 60,
) -> dict:
    if not lines:
        return {"text": "", "start": 0, "end": 0, "truncated": False}
    total = len(lines)
    real_start = max(1, start - context)
    real_end = min(total, end + context)
    if real_end - real_start + 1 > max_lines:
        real_end = real_start + max_lines - 1
    width = max(4, len(str(total)))
    body = "\n".join(
        f"L{number:0{width}d}: {lines[number - 1]}"
        for number in range(real_start, real_end + 1)
    )
    return {
        "text": body,
        "start": real_start,
        "end": real_end,
        "truncated": real_end < end + context,
    }


def verify_citation(
    citation: Mapping[str, Any],
    repo_root: str | Path,
    *,
    tolerance: int = QUOTE_TOLERANCE,
    manifest_entry: Mapping[str, Any] | None = None,
) -> dict:
    """Mechanically verify one ``repo/file:line`` citation against the filesystem."""
    normalised = _normalise_citation(citation)
    repo = normalised["repo"]
    raw_path = normalised["path"]
    line_start = normalised["line_start"]
    line_end = normalised["line_end"]
    symbol = normalised["symbol"]
    quote = normalised["quote"]

    result: dict[str, Any] = {
        **normalised,
        "file_exists": False,
        "resolved_path": None,
        "file_lines": 0,
        "line_out_of_range": False,
        "quote_match": "missing",
        "matched_line": None,
        "matched_line_end": None,
        "symbol_checked": False,
        "symbol_found": None,
        "symbol_kind": None,
        "symbol_line": None,
        "verified": False,
        "reasons": [],
        "excerpt": {"text": "", "start": 0, "end": 0, "truncated": False},
        "in_manifest": manifest_entry is not None,
        "token_offset": int(manifest_entry.get("token_offset", 0))
        if manifest_entry
        else 0,
        "file_tokens": int(manifest_entry.get("o200k_tokens", 0))
        if manifest_entry
        else 0,
    }
    reasons: list[str] = result["reasons"]

    if not repo:
        reasons.append("missing_repo")
    if not raw_path:
        reasons.append("missing_path")
    if line_start < 1:
        reasons.append("invalid_line_start")
    if line_end < line_start:
        line_end = line_start
        result["line_end"] = line_end
        reasons.append("line_end_before_start")

    if reasons:
        return result

    root = Path(repo_root).expanduser().resolve()
    rel = _normalise_rel_path(raw_path)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        reasons.append("path_traversal_or_absolute")
        return result

    target = root / Path(*rel.parts)
    try:
        resolved = target.resolve()
    except OSError:
        reasons.append("path_unresolvable")
        return result
    try:
        resolved.relative_to(root)
    except ValueError:
        reasons.append("path_escapes_repo_root")
        return result

    result["resolved_path"] = str(resolved)
    if not resolved.is_file():
        reasons.append("file_missing")
        return result
    result["file_exists"] = True

    try:
        lines = _read_lines(resolved)
    except OSError:
        reasons.append("file_unreadable")
        return result
    result["file_lines"] = len(lines)
    if not lines:
        reasons.append("file_empty")
        return result

    if line_start > len(lines):
        result["line_out_of_range"] = True
        reasons.append("line_out_of_range")
        result["excerpt"] = _excerpt(lines, len(lines), len(lines))
        return result
    line_end = min(line_end, len(lines))
    result["line_end"] = line_end

    window_start = max(1, line_start - tolerance)
    window_end = min(len(lines), line_end + tolerance)
    match_type, matched_start, matched_end = _find_quote(
        lines, window_start, window_end, quote
    )
    result["quote_match"] = match_type
    result["matched_line"] = matched_start
    result["matched_line_end"] = matched_end
    if match_type == "missing":
        reasons.append("quote_not_found_within_tolerance")
        result["excerpt"] = _excerpt(lines, line_start, line_end)
    else:
        result["excerpt"] = _excerpt(
            lines, matched_start or line_start, matched_end or line_end
        )

    if rel.suffix.lower() == ".py":
        source = "\n".join(lines)
        lookup = symbol_lookup(source, symbol)
        result.update(lookup)
        if lookup["symbol_found"] is False:
            reasons.append(lookup["symbol_reason"] or "symbol_not_found")

    result["verified"] = (
        result["file_exists"]
        and result["quote_match"] in {"exact", "normalized"}
        and result["symbol_found"] is not False
    )
    return result


# ---------------------------------------------------------------------------
# Stage 2: live pytest harness
# ---------------------------------------------------------------------------


def _truncate(value: str, limit: int = 20_000) -> str:
    if value is None:
        return ""
    if len(value) <= limit:
        return value
    return value[: limit // 2] + "\n...[truncated]...\n" + value[-limit // 2 :]


def _safe_id(finding_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(finding_id)).strip("_")
    return cleaned or "finding"


def run_repro(
    finding_id: str,
    repro_code: str,
    *,
    timeout_s: float = DEFAULT_REPRO_TIMEOUT_S,
    python_executable: str | None = None,
    keep_pythonpath: bool = False,
    ro_bind_paths: Sequence[str | Path] | None = None,
) -> dict:
    """Execute model-generated ``repro_code`` as a pytest file inside a bubblewrap sandbox.

    SECURITY: every execution runs inside ``bwrap`` with a read-only root
    filesystem, isolated network/IPC/PID/UTS namespaces (``--unshare-all``),
    masked ``$HOME/.ssh``, a fresh ``/tmp``, and only the ephemeral repro
    directory bound read-write. If ``bwrap`` is not installed on ``PATH``,
    execution is refused with status ``skipped:no-sandbox`` (never falling back
    to unsandboxed execution).
    """
    code = repro_code or ""
    if not code.strip():
        return {
            "executed": False,
            "returncode": -1,
            "status": REPRO_NONE,
            "elapsed_ms": 0,
            "stdout": "",
            "stderr": "",
            "timed_out": False,
            "reason": "no repro_code",
            "sandbox": "bwrap",
            "test_file": None,
        }

    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        return {
            "executed": False,
            "returncode": -1,
            "status": REPRO_SKIPPED_NO_SANDBOX,
            "elapsed_ms": 0,
            "stdout": "",
            "stderr": "bwrap binary not found on PATH; refusing unsandboxed repro execution.",
            "timed_out": False,
            "reason": REPRO_SKIPPED_NO_SANDBOX,
            "sandbox": None,
            "test_file": None,
        }

    executable = python_executable or sys.executable
    started = time.monotonic()
    safe = _safe_id(finding_id)
    try:
        with tempfile.TemporaryDirectory(prefix=f"seam_xray_repro_{safe}_") as tmp:
            tmp_path = Path(tmp)
            test_file = tmp_path / f"test_repro_{safe}.py"
            test_file.write_text(code, encoding="utf-8")

            env = dict(os.environ)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONHASHSEED"] = "0"
            env["TMPDIR"] = tmp
            env.pop("PYTEST_ADDOPTS", None)
            env.pop("PYTEST_PLUGINS", None)
            env.pop("PYTEST_CURRENT_TEST", None)
            if not keep_pythonpath:
                env.pop("PYTHONPATH", None)

            home_ssh = os.path.join(os.path.expanduser("~"), ".ssh")
            command = [
                bwrap_bin,
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
            ]
            if os.path.exists(home_ssh):
                command.extend(["--tmpfs", home_ssh])
            command.extend(["--bind", tmp, tmp])
            for extra in ro_bind_paths or ():
                resolved = str(Path(extra).resolve())
                if resolved.startswith("/tmp/") and os.path.exists(resolved):
                    command.extend(["--ro-bind", resolved, resolved])
            command.extend(
                [
                    "--unshare-all",
                    "--die-with-parent",
                    "--new-session",
                    "--",
                    executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--tb=short",
                    str(test_file),
                ]
            )
            try:
                proc = subprocess.run(
                    command,
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                elapsed_ms = int((time.monotonic() - started) * 1000)
                status = (
                    REPRO_CONFIRMED if proc.returncode == 0 else REPRO_FAILED
                )
                return {
                    "executed": True,
                    "returncode": int(proc.returncode),
                    "status": status,
                    "elapsed_ms": elapsed_ms,
                    "stdout": _truncate(proc.stdout),
                    "stderr": _truncate(proc.stderr),
                    "timed_out": False,
                    "reason": "pytest exited 0" if proc.returncode == 0 else "pytest failed",
                    "sandbox": "bwrap",
                    "test_file": test_file.name,
                    "command": command,
                }
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = int((time.monotonic() - started) * 1000)
                stdout = exc.stdout or ""
                stderr = exc.stderr or ""
                if isinstance(stdout, bytes):
                    stdout = stdout.decode("utf-8", errors="replace")
                if isinstance(stderr, bytes):
                    stderr = stderr.decode("utf-8", errors="replace")
                return {
                    "executed": True,
                    "returncode": -1,
                    "status": REPRO_TIMEOUT,
                    "elapsed_ms": elapsed_ms,
                    "stdout": _truncate(stdout),
                    "stderr": _truncate(stderr),
                    "timed_out": True,
                    "reason": f"timeout after {timeout_s}s",
                    "sandbox": "bwrap",
                    "test_file": test_file.name,
                    "command": command,
                }
    except OSError as exc:
        elapsed_ms = int((time.monotonic() - started) * 1000)
        return {
            "executed": False,
            "returncode": -1,
            "status": REPRO_FAILED,
            "elapsed_ms": elapsed_ms,
            "stdout": "",
            "stderr": _truncate(f"{type(exc).__name__}: {exc}"),
            "timed_out": False,
            "reason": "harness error",
            "sandbox": "bwrap",
            "test_file": None,
        }


# ---------------------------------------------------------------------------
# Finding and report classification
# ---------------------------------------------------------------------------


def _manifest_lookup(
    manifest: StackManifest | Mapping[str, Any] | None,
) -> tuple[dict[tuple[str, str], dict], dict]:
    if manifest is None:
        return {}, {}
    if isinstance(manifest, StackManifest):
        payload = manifest.to_dict()
    else:
        payload = dict(manifest)
    index: dict[tuple[str, str], dict] = {}
    for item in payload.get("files", []) or []:
        if not isinstance(item, Mapping):
            continue
        repo = _as_str(item.get("repo"))
        rel = _as_str(item.get("rel_path")).replace("\\", "/")
        index[(repo, rel)] = dict(item)
    summary = {
        "repos": [
            _as_str(repo.get("name"))
            for repo in payload.get("repos", []) or []
            if isinstance(repo, Mapping)
        ],
        "files": len(index),
        "o200k_tokens": int(payload.get("o200k_tokens", 0) or 0),
        "sum_file_tokens": int(payload.get("sum_file_tokens", 0) or 0),
        "target_tokens": int(payload.get("target_tokens", 0) or 0),
        "within_budget": bool(payload.get("within_budget", True)),
        "prompt_sha256": payload.get("prompt_sha256"),
        "prompt_o200k_tokens": int(payload.get("prompt_o200k_tokens", 0) or 0),
        "corpus_sha256": payload.get("corpus_sha256"),
        "sections": payload.get("sections", {}),
    }
    return index, summary


def _verify_one(
    finding: Mapping[str, Any],
    repo_roots: Mapping[str, Path],
    manifest_index: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    run_repro_enabled: bool,
    timeout_s: float,
) -> dict:
    citation_results: list[dict] = []
    for citation in finding.get("citations", []):
        repo = citation.get("repo", "")
        root = repo_roots.get(repo)
        if root is None:
            result = verify_citation(citation, Path("."))
            result["reasons"].append("unknown_repo")
            result["verified"] = False
        else:
            rel = _normalise_rel_path(citation.get("path", "")).as_posix()
            entry = manifest_index.get((repo, rel))
            result = verify_citation(citation, root, manifest_entry=entry)
        citation_results.append(result)

    verified = [c for c in citation_results if c["verified"]]
    verified_repos = sorted({c["repo"] for c in verified if c["repo"]})
    files = {(c["repo"], c["path"]) for c in verified}
    manifest_entries = [c for c in verified if c["in_manifest"]]
    if manifest_entries:
        token_start = min(c["token_offset"] for c in manifest_entries)
        token_end = max(c["token_offset"] + c["file_tokens"] for c in manifest_entries)
        token_span = token_end - token_start
    else:
        token_span = 0

    static_passed = len(verified) >= 2
    cross_repo = len(verified_repos) >= 2

    repro_code = finding.get("repro_code", "")
    if not run_repro_enabled:
        repro = {
            "executed": False,
            "returncode": -1,
            "status": REPRO_NONE,
            "elapsed_ms": 0,
            "stdout": "",
            "stderr": "",
            "timed_out": False,
            "reason": "disabled by verify(run_repro=False) / --no-repro",
            "test_file": None,
        }
    else:
        repro = run_repro(
            finding.get("id", "finding"),
            repro_code,
            timeout_s=timeout_s,
            ro_bind_paths=list(repo_roots.values()),
        )

    if not static_passed:
        status = STATUS_UNVERIFIED
        reason = (
            f"{len(verified)}/{len(citation_results)} citations verified; "
            "need at least 2 for static classification"
        )
    elif repro.get("status") == REPRO_CONFIRMED and repro.get("returncode") == 0:
        status = STATUS_CONFIRMED
        reason = (
            f"{len(verified)}/{len(citation_results)} citations verified; "
            f"live pytest exited 0 in {repro.get('elapsed_ms', 0)} ms"
        )
    else:
        status = STATUS_POSSIBLE
        reason = (
            f"{len(verified)}/{len(citation_results)} citations verified; "
            f"live reproduction status={repro.get('status')}"
        )

    return {
        **{k: v for k, v in finding.items() if k != "citations"},
        "citations": citation_results,
        "citation_count": len(citation_results),
        "verified_citations": len(verified),
        "verified_repos": verified_repos,
        "repos_verified": len(verified_repos),
        "files_spanned": len(files),
        "token_span": token_span,
        "cross_repo": cross_repo,
        "static": {
            "passed": static_passed,
            "verified_citations": len(verified),
            "citation_count": len(citation_results),
            "verified_repos": verified_repos,
            "files_spanned": len(files),
            "token_span": token_span,
            "exact_quotes": sum(c["quote_match"] == "exact" for c in citation_results),
            "normalized_quotes": sum(
                c["quote_match"] == "normalized" for c in citation_results
            ),
            "missing_quotes": sum(c["quote_match"] == "missing" for c in citation_results),
        },
        "repro": repro,
        "status": status,
        "classification_reason": reason,
    }


def _aggregate(findings: Sequence[Mapping[str, Any]], *, run_repro: bool, timeout_s: float) -> dict:
    total = len(findings)
    citations = [c for f in findings for c in f.get("citations", [])]
    verified = [c for c in citations if c.get("verified")]
    quotes_exact = sum(c.get("quote_match") == "exact" for c in citations)
    quotes_normalized = sum(c.get("quote_match") == "normalized" for c in citations)
    quotes_missing = sum(c.get("quote_match") == "missing" for c in citations)
    symbols_checked = sum(bool(c.get("symbol_checked")) for c in citations)
    symbols_found = sum(c.get("symbol_found") is True for c in citations)

    by_status = {status: 0 for status in STATUSES}
    by_category: dict[str, dict[str, int]] = {}
    by_severity: dict[str, dict[str, int]] = {}
    for finding in findings:
        status = finding.get("status", STATUS_UNVERIFIED)
        by_status[status] = by_status.get(status, 0) + 1
        category = finding.get("category", "unknown")
        bucket = by_category.setdefault(
            category, {"total": 0, "confirmed": 0, "possible": 0, "unverified": 0}
        )
        bucket["total"] += 1
        bucket[status] = bucket.get(status, 0) + 1
        severity = finding.get("severity", "medium")
        sev_bucket = by_severity.setdefault(
            severity, {"total": 0, "confirmed": 0, "possible": 0, "unverified": 0}
        )
        sev_bucket["total"] += 1
        sev_bucket[status] = sev_bucket.get(status, 0) + 1

    confirmed = by_status.get(STATUS_CONFIRMED, 0)
    possible = by_status.get(STATUS_POSSIBLE, 0)
    unverified = by_status.get(STATUS_UNVERIFIED, 0)
    repros = [f.get("repro", {}) for f in findings]
    repos_cited = sorted({c["repo"] for c in citations if c.get("repo")})
    repos_verified = sorted({c["repo"] for c in verified if c.get("repo")})
    files_verified = {(c["repo"], c["path"]) for c in verified}

    return {
        "findings_total": total,
        "confirmed_bugs": confirmed,
        "possible_inconsistencies": possible,
        "unverified": unverified,
        "static_verified_findings": confirmed + possible,
        "confirmed_bug_rate": (confirmed / total) if total else 0.0,
        "cross_repo_findings": sum(bool(f.get("cross_repo")) for f in findings),
        "cross_repo_confirmed": sum(
            bool(f.get("cross_repo")) and f.get("status") == STATUS_CONFIRMED
            for f in findings
        ),
        "cross_repo_possible": sum(
            bool(f.get("cross_repo")) and f.get("status") == STATUS_POSSIBLE
            for f in findings
        ),
        "citations_total": len(citations),
        "citations_verified": len(verified),
        "citation_precision": (len(verified) / len(citations)) if citations else 0.0,
        "citations_file_exists": sum(bool(c.get("file_exists")) for c in citations),
        "citations_quote_ok": quotes_exact + quotes_normalized,
        "quotes_exact": quotes_exact,
        "quotes_normalized": quotes_normalized,
        "quotes_missing": quotes_missing,
        "symbols_checked": symbols_checked,
        "symbols_found": symbols_found,
        "symbol_precision": (symbols_found / symbols_checked) if symbols_checked else 0.0,
        "repro_attempted": sum(bool(r.get("executed")) for r in repros),
        "repro_confirmed": sum(r.get("status") == REPRO_CONFIRMED for r in repros),
        "repro_failed": sum(r.get("status") == REPRO_FAILED for r in repros),
        "repro_timeout": sum(r.get("status") == REPRO_TIMEOUT for r in repros),
        "repro_no_repro": sum(r.get("status") == REPRO_NONE for r in repros),
        "repro_skipped_no_sandbox": sum(
            r.get("status") == REPRO_SKIPPED_NO_SANDBOX for r in repros
        ),
        "repos_cited": repos_cited,
        "repos_verified": repos_verified,
        "files_verified": len(files_verified),
        "token_span_max": max((int(f.get("token_span", 0)) for f in findings), default=0),
        "token_span_sum": sum(int(f.get("token_span", 0)) for f in findings),
        "by_status": by_status,
        "by_category": by_category,
        "by_severity": by_severity,
        "run_repro": run_repro,
        "timeout_s": timeout_s,
    }


@dataclass
class VerificationReport:
    findings: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    mode: str = "full"
    run_repro: bool = True
    timeout_s: float = DEFAULT_REPRO_TIMEOUT_S
    stack: dict = field(default_factory=dict)
    repo_roots: dict = field(default_factory=dict)
    stack_summary: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    generated_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "VerificationReport":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise VerificationError(f"Verification report {path} is not a JSON object")
        return cls(
            findings=data.get("findings", []),
            stats=data.get("stats", {}),
            mode=data.get("mode", "full"),
            run_repro=bool(data.get("run_repro", True)),
            timeout_s=float(data.get("timeout_s", DEFAULT_REPRO_TIMEOUT_S)),
            stack=data.get("stack", {}),
            repo_roots=data.get("repo_roots", {}),
            stack_summary=data.get("stack_summary", {}),
            warnings=data.get("warnings", []),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            generated_utc=data.get("generated_utc", ""),
        )


def verify_findings(
    payload: Any,
    repo_roots: Mapping[str, str | Path],
    manifest: StackManifest | Mapping[str, Any] | None = None,
    *,
    run_repro: bool = True,
    timeout_s: float = DEFAULT_REPRO_TIMEOUT_S,
    max_findings: int | None = None,
    mode: str = "full",
    progress: Callable[[int, int, dict], None] | None = None,
) -> VerificationReport:
    """Verify every finding in a Savant payload and compute mechanical stats.

    Nothing in the returned statistics comes from the model: they are counted
    from the citation and subprocess results.
    """
    if timeout_s <= 0:
        raise VerificationError("timeout_s must be positive")
    header, findings, warnings = normalise_payload(payload)
    if max_findings is not None and max_findings >= 0:
        if len(findings) > max_findings:
            warnings.append(
                f"verification limited to {max_findings} of {len(findings)} findings"
            )
            findings = findings[:max_findings]

    roots = {
        str(name): Path(path).expanduser().resolve()
        for name, path in repo_roots.items()
    }
    manifest_index, stack_summary = _manifest_lookup(manifest)

    verified_findings: list[dict] = []
    for index, finding in enumerate(findings, start=1):
        result = _verify_one(
            finding,
            roots,
            manifest_index,
            run_repro_enabled=run_repro,
            timeout_s=timeout_s,
        )
        verified_findings.append(result)
        if progress is not None:
            progress(index, len(findings), result)

    stats = _aggregate(verified_findings, run_repro=run_repro, timeout_s=timeout_s)
    return VerificationReport(
        findings=verified_findings,
        stats=stats,
        mode=mode,
        run_repro=run_repro,
        timeout_s=timeout_s,
        stack=stack_summary,
        repo_roots={name: str(path) for name, path in roots.items()},
        stack_summary=header.get("stack_summary", {}),
        warnings=warnings,
    )
