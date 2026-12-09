"""Zero-CDN interactive dark-theme Multi-Repo Boundary Map dashboard.

Everything is inline: CSS, JavaScript, SVG, and the data. No fonts, scripts,
images, or styles are fetched from the network. All displayed counts come from
the verifier's mechanical statistics, and every model-generated string is HTML
escaped before it reaches the page.
"""

from __future__ import annotations

import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import ReportError
from .verify import STATUS_CONFIRMED, STATUS_POSSIBLE, STATUS_UNVERIFIED

VERSION = "0.1.0"

CATEGORY_LABELS = {
    "cross_repo_contract_bug": "cross-repo contract",
    "cross_layer_asymmetry": "cross-layer asymmetry",
    "doc_code_drift": "doc / code drift",
    "silent_failure": "silent failure",
    "unknown": "unknown",
}


def _as_dict(value: Any) -> dict:
    if value is None:
        return {}
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return dict(value)


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _num(value: Any) -> str:
    return f"{_int(value):,}"


def _compact_tokens(value: Any) -> str:
    tokens = _int(value)
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2f}M"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}K"
    return str(tokens)


def _pct(value: Any, digits: int = 1) -> str:
    return f"{_float(value) * 100:.{digits}f}%"


def _status_class(status: str) -> str:
    return {
        STATUS_CONFIRMED: "confirmed",
        STATUS_POSSIBLE: "possible",
        STATUS_UNVERIFIED: "unverified",
    }.get(status, "unverified")


def _status_label(status: str) -> str:
    return {
        STATUS_CONFIRMED: "CONFIRMED BUG",
        STATUS_POSSIBLE: "POSSIBLE INCONSISTENCY",
        STATUS_UNVERIFIED: "UNVERIFIED",
    }.get(status, str(status))


def _severity_class(severity: str) -> str:
    return severity if severity in {"critical", "high", "medium"} else "medium"


def _dom_id(index: int) -> str:
    return f"finding-{index}"


def _repo_rows(manifest: dict, findings: Sequence[Mapping[str, Any]]) -> list[dict]:
    rows: list[dict] = []
    raw_repos = manifest.get("repos", []) or []
    files = manifest.get("files", []) or []
    counts: dict[str, dict[str, int]] = {}
    for item in files:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("repo", ""))
        bucket = counts.setdefault(name, {"files": 0, "tokens": 0, "lines": 0})
        bucket["files"] += 1
        bucket["tokens"] += _int(item.get("o200k_tokens"))
        bucket["lines"] += _int(item.get("line_count"))
    for repo in raw_repos:
        if not isinstance(repo, Mapping):
            continue
        name = str(repo.get("name", ""))
        if not name:
            continue
        stats = counts.get(name, {"files": 0, "tokens": 0, "lines": 0})
        rows.append(
            {
                "name": name,
                "path": str(repo.get("path", "")),
                "git_sha": repo.get("git_sha"),
                "git_dirty": repo.get("git_dirty"),
                "files": _int(repo.get("files_packed"), stats["files"]),
                "tokens": _int(repo.get("o200k_tokens"), stats["tokens"]),
                "lines": stats["lines"],
            }
        )
    if rows:
        return rows
    seen: list[str] = []
    for finding in findings:
        for name in finding.get("repos_involved", []) or []:
            name = str(name)
            if name and name not in seen:
                seen.append(name)
    return [
        {"name": name, "path": "", "git_sha": None, "git_dirty": None, "files": 0, "tokens": 0, "lines": 0}
        for name in seen
    ]


def _status_counts(findings: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {STATUS_CONFIRMED: 0, STATUS_POSSIBLE: 0, STATUS_UNVERIFIED: 0}
    for finding in findings:
        status = str(finding.get("status", STATUS_UNVERIFIED))
        counts[status] = counts.get(status, 0) + 1
    return counts


def _finding_repos(finding: Mapping[str, Any]) -> list[str]:
    verified = [str(x) for x in (finding.get("verified_repos") or []) if x]
    if verified:
        return verified
    return [str(x) for x in (finding.get("repos_involved") or []) if x]


def _arc_specs(findings: Sequence[Mapping[str, Any]], node_names: set[str]) -> list[dict]:
    specs: list[dict] = []
    pair_index: dict[tuple[str, str], int] = {}
    for index, finding in enumerate(findings):
        if not finding.get("cross_repo"):
            continue
        repos: list[str] = []
        for name in _finding_repos(finding):
            if name in node_names and name not in repos:
                repos.append(name)
        if len(repos) < 2:
            continue
        pairs = list(zip(repos, repos[1:]))[:3]
        for left, right in pairs:
            key = tuple(sorted((left, right)))
            ordinal = pair_index.get(key, 0)
            pair_index[key] = ordinal + 1
            specs.append(
                {
                    "finding_index": index,
                    "finding_id": str(finding.get("id", f"F{index + 1}")),
                    "title": str(finding.get("title", "")),
                    "status": str(finding.get("status", STATUS_UNVERIFIED)),
                    "severity": str(finding.get("severity", "medium")),
                    "left": left,
                    "right": right,
                    "ordinal": ordinal,
                }
            )
    return specs


def _node_layout(repos: Sequence[Mapping[str, Any]]) -> tuple[dict[str, dict], float, float]:
    count = max(1, len(repos))
    cols = min(4, count)
    rows = math.ceil(count / cols)
    box_w, box_h = 208, 96
    gap_x, gap_y = 118, 132
    margin_x, margin_y = 46, 72
    width = margin_x * 2 + cols * box_w + (cols - 1) * gap_x
    height = margin_y * 2 + rows * box_h + (rows - 1) * gap_y
    positions: dict[str, dict] = {}
    for index, repo in enumerate(repos):
        col = index % cols
        row = index // cols
        x = margin_x + col * (box_w + gap_x)
        y = margin_y + row * (box_h + gap_y)
        positions[str(repo.get("name", ""))] = {
            "x": x,
            "y": y,
            "w": box_w,
            "h": box_h,
            "cx": x + box_w / 2,
            "cy": y + box_h / 2,
        }
    return positions, width, height


def _curve(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    ordinal: int,
) -> tuple[float, float, float, float, float, float, float, float]:
    dx = right["cx"] - left["cx"]
    dy = right["cy"] - left["cy"]
    if abs(dx) >= abs(dy):
        if abs(dx) > 400 and abs(dy) < 10:
            # Non-adjacent repos on the same row: arc cleanly over intermediate boxes.
            x1, y1 = left["cx"], left["y"]
            x2, y2 = right["cx"], right["y"]
            lift = 62 + (ordinal % 4) * 20
            mx = (x1 + x2) / 2
            my = y1 - lift
            qx = 0.25 * x1 + 0.5 * mx + 0.25 * x2
            qy = 0.25 * y1 + 0.5 * my + 0.25 * y2
            return x1, y1, mx, my, x2, y2, qx, qy
        if dx >= 0:
            x1, y1 = left["x"] + left["w"], left["cy"]
            x2, y2 = right["x"], right["cy"]
        else:
            x1, y1 = left["x"], left["cy"]
            x2, y2 = right["x"] + right["w"], right["cy"]
        perp_x, perp_y = 0.0, -1.0
    else:
        if dy >= 0:
            x1, y1 = left["cx"], left["y"] + left["h"]
            x2, y2 = right["cx"], right["y"]
        else:
            x1, y1 = left["cx"], left["y"]
            x2, y2 = right["cx"], right["y"] + right["h"]
        perp_x, perp_y = 1.0, 0.0
    magnitude = 34 + (ordinal % 5) * 17
    sign = 1 if ordinal % 2 == 0 else -1
    mx = (x1 + x2) / 2 + perp_x * magnitude * sign
    my = (y1 + y2) / 2 + perp_y * magnitude * sign
    qx = 0.25 * x1 + 0.5 * mx + 0.25 * x2
    qy = 0.25 * y1 + 0.5 * my + 0.25 * y2
    return x1, y1, mx, my, x2, y2, qx, qy


def _diagram_svg(repos: Sequence[Mapping[str, Any]], findings: Sequence[Mapping[str, Any]]) -> str:
    positions, width, height = _node_layout(repos)
    node_names = set(positions)
    specs = _arc_specs(findings, node_names)
    status_color = {
        STATUS_CONFIRMED: "#34d399",
        STATUS_POSSIBLE: "#fbbf24",
        STATUS_UNVERIFIED: "#f87171",
    }
    severity_width = {"critical": 4.2, "high": 3.2, "medium": 2.3}
    accent = ["#38bdf8", "#a78bfa", "#34d399", "#f472b6", "#fbbf24", "#22d3ee"]

    out: list[str] = [
        f'<svg class="seam-svg" viewBox="0 0 {width:.0f} {height:.0f}" role="img" '
        f'aria-label="Multi-repository seam architecture diagram with {len(specs)} cross-repo arcs">',
        "<defs>",
        '<filter id="seamGlow" x="-60%" y="-60%" width="220%" height="220%">',
        '<feGaussianBlur stdDeviation="4.2" result="blur"/>',
        '<feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>',
        "</filter>",
        '<linearGradient id="nodeFill" x1="0" y1="0" x2="0" y2="1">',
        '<stop offset="0%" stop-color="#1b273d"/>',
        '<stop offset="100%" stop-color="#111927"/>',
        "</linearGradient>",
        "</defs>",
    ]

    if not repos:
        out.append(
            f'<text x="{width/2:.0f}" y="{height/2:.0f}" text-anchor="middle" '
            'class="svg-empty">No repository metadata available</text>'
        )

    for index, repo in enumerate(repos):
        name = str(repo.get("name", ""))
        pos = positions.get(name)
        if pos is None:
            continue
        color = accent[index % len(accent)]
        display = name if len(name) <= 25 else name[:24] + "…"
        sha = str(repo.get("git_sha") or "not a git repo")
        sha = sha[:10] if sha != "not a git repo" else sha
        dirty = " · dirty" if repo.get("git_dirty") else ""
        out.append(
            f'<g class="repo-node" data-repo="{esc(name)}" tabindex="0" role="button" '
            f'aria-label="Filter findings to repository {esc(name)}">'
        )
        out.append(
            f'<title>{esc(name)} · {_num(repo.get("files"))} files · '
            f'{_num(repo.get("tokens"))} o200k tokens · {esc(sha)}{esc(dirty)}</title>'
        )
        out.append(
            f'<rect x="{pos["x"]:.1f}" y="{pos["y"]:.1f}" width="{pos["w"]}" '
            f'height="{pos["h"]}" rx="14" fill="url(#nodeFill)" stroke="#2b3a55" '
            'stroke-width="1.2" class="repo-rect"/>'
        )
        out.append(
            f'<rect x="{pos["x"]:.1f}" y="{pos["y"]:.1f}" width="{pos["w"]}" height="3.5" '
            f'rx="1.75" fill="{color}" opacity="0.95"/>'
        )
        out.append(
            f'<circle cx="{pos["x"] + 18:.1f}" cy="{pos["y"] + 30:.1f}" r="5" '
            f'fill="{color}" opacity="0.9"/>'
        )
        out.append(
            f'<text x="{pos["x"] + 32:.1f}" y="{pos["y"] + 35:.1f}" class="repo-name">'
            f"{esc(display)}</text>"
        )
        out.append(
            f'<text x="{pos["x"] + 18:.1f}" y="{pos["y"] + 62:.1f}" class="repo-meta">'
            f'{_num(repo.get("files"))} files · {_compact_tokens(repo.get("tokens"))} tokens</text>'
        )
        out.append(
            f'<text x="{pos["x"] + 18:.1f}" y="{pos["y"] + 80:.1f}" class="repo-sha">'
            f"{esc(sha)}{esc(dirty)}</text>"
        )
        out.append("</g>")

    for spec in specs:
        left = positions[spec["left"]]
        right = positions[spec["right"]]
        x1, y1, mx, my, x2, y2, qx, qy = _curve(left, right, spec["ordinal"])
        color = status_color.get(spec["status"], "#f87171")
        stroke_width = severity_width.get(spec["severity"], 2.3)
        dash = ' stroke-dasharray="6 7"' if spec["status"] == STATUS_UNVERIFIED else ""
        path = (
            f"M {x1:.1f} {y1:.1f} Q {mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}"
        )
        label = spec["finding_id"]
        if len(label) > 10:
            label = label[:9] + "…"
        target = _dom_id(spec["finding_index"])
        out.append(f'<a href="#{target}" class="seam-link" data-finding="{target}">')
        out.append(
            f'<title>{esc(spec["finding_id"])} · {esc(spec["title"])} · '
            f'{esc(_status_label(spec["status"]))}</title>'
        )
        out.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{stroke_width + 6:.1f}" '
            f'opacity="0.28" filter="url(#seamGlow)" stroke-linecap="round"{dash}/>'
        )
        out.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{stroke_width:.1f}" '
            f'opacity="0.95" stroke-linecap="round"{dash} class="seam-path"/>'
        )
        out.append(
            f'<text x="{qx:.1f}" y="{qy - 6:.1f}" text-anchor="middle" class="arc-label" '
            f'fill="{color}">{esc(label)}</text>'
        )
        out.append("</a>")

    if specs:
        out.append(
            f'<text x="{width - 16:.0f}" y="{height - 12:.0f}" text-anchor="end" '
            'class="svg-hint">click an arc to jump to its finding</text>'
        )
    out.append("</svg>")
    return "".join(out)


def _badge(text: str, css: str, title: str | None = None) -> str:
    title_attr = f' title="{esc(title)}"' if title else ""
    return f'<span class="badge {css}"{title_attr}>{esc(text)}</span>'


def _citation_html(citation: Mapping[str, Any]) -> str:
    repo = str(citation.get("repo", ""))
    path = str(citation.get("path", ""))
    line_start = _int(citation.get("line_start"))
    line_end = _int(citation.get("line_end"), line_start)
    matched = citation.get("matched_line")
    quote_match = str(citation.get("quote_match", "missing"))
    verified = bool(citation.get("verified"))
    symbol = str(citation.get("symbol", ""))
    symbol_found = citation.get("symbol_found")
    symbol_kind = citation.get("symbol_kind")

    if verified and quote_match == "exact":
        match_badge = _badge("VERIFIED EXACT", "verified", "Quote matched the real line exactly")
    elif verified and quote_match == "normalized":
        match_badge = _badge("VERIFIED NORMALIZED", "normalized", "Quote matched after whitespace normalisation")
    else:
        match_badge = _badge("UNVERIFIED", "unverified", "Citation did not pass filesystem + quote + AST checks")

    if symbol_found is True:
        ast_badge = _badge(f"AST {symbol_kind}: {symbol}", "ast", "Symbol found in the file AST")
    elif symbol_found is False:
        ast_badge = _badge("SYMBOL NOT FOUND", "unverified", "Cited symbol is not defined in this file")
    elif symbol:
        ast_badge = _badge(f"SYMBOL: {symbol}", "muted")
    else:
        ast_badge = _badge("NO SYMBOL", "muted")

    if matched and _int(matched) != line_start:
        line_note = (
            f'<span class="line-note">quoted at L{_int(matched)}'
            + (f"-L{_int(citation.get('matched_line_end'))}" if citation.get("matched_line_end") else "")
            + " (within ±10)</span>"
        )
    else:
        line_note = ""

    excerpt = citation.get("excerpt") or {}
    excerpt_text = str(excerpt.get("text", ""))
    if excerpt_text:
        code_html = f'<pre class="code excerpt">{esc(excerpt_text)}</pre>'
    elif citation.get("file_exists"):
        code_html = '<p class="empty-note">No excerpt available.</p>'
    else:
        code_html = '<p class="empty-note">File not found under the repository root.</p>'

    reasons = [str(r) for r in (citation.get("reasons") or []) if r]
    reasons_html = ""
    if reasons and not verified:
        reasons_html = (
            '<ul class="reasons">'
            + "".join(f"<li>{esc(reason)}</li>" for reason in reasons)
            + "</ul>"
        )

    return (
        '<div class="citation">'
        '<div class="citation-head">'
        f'<code class="cite-path">{esc(repo)}/{esc(path)}:L{line_start}-L{line_end}</code>'
        f'<div class="badges">{match_badge}{ast_badge}</div>'
        "</div>"
        f"{line_note}"
        f"{code_html}"
        f"{reasons_html}"
        "</div>"
    )


def _repro_html(finding: Mapping[str, Any]) -> str:
    repro = finding.get("repro") or {}
    status = str(repro.get("status", "NO_REPRO"))
    executed = bool(repro.get("executed"))
    returncode = _int(repro.get("returncode"), -1)
    elapsed = _int(repro.get("elapsed_ms"))
    code = str(finding.get("repro_code", ""))
    stdout = str(repro.get("stdout", ""))
    stderr = str(repro.get("stderr", ""))

    if status == "CONFIRMED_EXECUTABLE" and returncode == 0:
        head_badge = _badge("LIVE PYTEST CONFIRMED", "verified", "pytest exited 0; the anomaly was reproduced")
    elif status == "REPRO_TIMEOUT":
        head_badge = _badge("PYTEST TIMEOUT", "possible", "The reproduction exceeded the timeout")
    elif executed:
        head_badge = _badge("REPRO FAILED", "unverified", "pytest did not exit 0; the anomaly was not demonstrated")
    else:
        head_badge = _badge("NO RUNTIME REPRO", "muted", "No repro_code was supplied or execution was disabled")

    stats = (
        f'<span class="repro-stat">exit {returncode}</span>'
        f'<span class="repro-stat">{elapsed} ms</span>'
        f'<span class="repro-stat">{esc(repro.get("status", "NO_REPRO"))}</span>'
    )

    code_block = ""
    if code.strip():
        code_block = (
            '<details class="repro-details" open>'
            "<summary>runnable pytest reproduction</summary>"
            f'<div class="copy-wrap"><button class="copy-btn" data-copy="repro-{esc(finding.get("id", ""))}">copy</button>'
            f'<pre class="code" id="repro-{esc(finding.get("id", ""))}">{esc(code)}</pre></div>'
            "</details>"
        )

    output_blocks = ""
    if stdout.strip():
        output_blocks += (
            '<details class="repro-details"><summary>captured pytest stdout</summary>'
            f'<pre class="code output">{esc(stdout)}</pre></details>'
        )
    if stderr.strip():
        output_blocks += (
            '<details class="repro-details"><summary>captured stderr</summary>'
            f'<pre class="code output">{esc(stderr)}</pre></details>'
        )
    if not stdout.strip() and not stderr.strip():
        output_blocks = '<p class="empty-note">No subprocess output captured.</p>'

    expected = str(finding.get("expected_repro_outcome", "")).strip()
    expected_html = (
        f'<p class="expected"><strong>Expected outcome:</strong> {esc(expected)}</p>'
        if expected
        else ""
    )

    return (
        '<div class="repro">'
        f'<div class="repro-head">{head_badge}{stats}</div>'
        f"{code_block}{output_blocks}{expected_html}"
        "</div>"
    )


def _comparison_for_finding(
    finding: Mapping[str, Any],
    pair_map: Mapping[str, Mapping[str, Any]],
    comparison: Mapping[str, Any] | None,
) -> str:
    if comparison is None:
        return '<div class="finding-cmp muted-panel">64K RAG baseline not run.</div>'
    pair = pair_map.get(str(finding.get("id", "")))
    if pair:
        rag_status = str(pair.get("rag_status", ""))
        match_type = str(pair.get("match_type", ""))
        delta = pair.get("line_delta")
        detail = f"{match_type} match"
        if delta is not None:
            detail += f" · line Δ{_int(delta)}"
        return (
            '<div class="finding-cmp found">'
            '<span class="cmp-kicker">64K RAG RECOVERED</span>'
            f'<span class="cmp-body">as <code>{esc(pair.get("rag_id", ""))}</code> '
            f'({esc(_status_label(rag_status))}) · {esc(detail)}</span>'
            "</div>"
        )
    if finding.get("status") == STATUS_CONFIRMED:
        return (
            '<div class="finding-cmp missed">'
            '<span class="cmp-kicker">MISSED BY 64K RAG</span>'
            '<span class="cmp-body">This live-confirmed bug had no matching baseline finding.</span>'
            "</div>"
        )
    return (
        '<div class="finding-cmp muted-panel">'
        '<span class="cmp-kicker">64K RAG</span>'
        '<span class="cmp-body">No matching baseline finding.</span>'
        "</div>"
    )


def _finding_card(
    index: int,
    finding: Mapping[str, Any],
    pair_map: Mapping[str, Mapping[str, Any]],
    comparison: Mapping[str, Any] | None,
) -> str:
    status = str(finding.get("status", STATUS_UNVERIFIED))
    severity = str(finding.get("severity", "medium"))
    category = str(finding.get("category", "unknown"))
    category_label = CATEGORY_LABELS.get(category, category.replace("_", " "))
    repos = _finding_repos(finding)
    citations = finding.get("citations", []) or []
    citation_html = "".join(
        _citation_html(citation)
        for citation in citations
        if isinstance(citation, Mapping)
    )
    if not citation_html:
        citation_html = '<p class="empty-note">No citations were supplied for this finding.</p>'

    repos_text = ", ".join(repos) if repos else "none verified"
    static = finding.get("static", {}) or {}
    verified_citations = _int(finding.get("verified_citations"))
    citation_count = _int(finding.get("citation_count"))
    cross_text = "cross-repo" if finding.get("cross_repo") else "single-repo"
    meta = (
        f"<span>{esc(repos_text)}</span>"
        f"<span>{cross_text}</span>"
        f"<span>{_int(finding.get('files_spanned'))} files spanned</span>"
        f"<span>{_num(finding.get('token_span'))} token span</span>"
        f"<span>{verified_citations}/{citation_count} citations verified</span>"
    )

    explanation = str(finding.get("explanation", "")).strip()
    explanation_html = (
        f'<p class="prose">{esc(explanation)}</p>'
        if explanation
        else '<p class="empty-note">No explanation supplied.</p>'
    )
    fix = str(finding.get("suggested_fix", "")).strip()
    fix_html = (
        f'<div class="fix"><h4>Suggested fix</h4><p class="prose">{esc(fix)}</p></div>'
        if fix
        else ""
    )

    return (
        f'<article class="finding status-{_status_class(status)} sev-{_severity_class(severity)}" '
        f'id="{_dom_id(index)}" data-status="{esc(status)}" data-category="{esc(category)}" '
        f'data-cross="{"1" if finding.get("cross_repo") else "0"}" '
        f'data-repos="{esc(" ".join(repos))}" '
        f'data-search="{esc((str(finding.get("title", "")) + " " + explanation + " " + repos_text).lower())}">'
        '<div class="finding-head">'
        f'<span class="finding-id">{esc(finding.get("id", f"F{index + 1}"))}</span>'
        f'<h3>{esc(finding.get("title", "Untitled finding"))}</h3>'
        f'<div class="finding-badges">'
        f'{_badge(_status_label(status), _status_class(status))}'
        f'{_badge(severity.upper(), "sev-" + _severity_class(severity))}'
        f'{_badge(category_label, "category")}'
        "</div></div>"
        f'<div class="finding-meta">{meta}</div>'
        f"{explanation_html}"
        f'<div class="citations">{citation_html}</div>'
        f"{_repro_html(finding)}"
        f"{fix_html}"
        f"{_comparison_for_finding(finding, pair_map, comparison)}"
        f'<div class="finding-foot">Static classification: {esc(finding.get("classification_reason", ""))}</div>'
        "</article>"
    )


def _kpi_card(icon: str, label: str, value: str, sub: str, css: str = "") -> str:
    return (
        f'<div class="kpi {css}">'
        f'<div class="kpi-icon" aria-hidden="true">{esc(icon)}</div>'
        f'<div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        "</div>"
    )


def _comparison_panel(comparison: Mapping[str, Any] | None) -> str:
    if not comparison:
        return (
            '<section class="panel comparison empty-comparison">'
            "<h2>Savant full-stack vs 64K RAG baseline</h2>"
            '<p class="muted">Baseline not run for this report. Run '
            "<code>seam-xray baseline</code> and <code>seam-xray compare</code>, then render "
            "again to see recall, citation precision and side-by-side counts.</p>"
            "</section>"
        )
    full = comparison.get("savant_full", {}) or {}
    rag = comparison.get("rag_64k", {}) or {}
    recall = comparison.get("recall", {}) or {}
    recall_value = recall.get("confirmed_bug_recall")
    pairs = int(recall.get("matched_confirmed", 0) or 0)
    ground = int(recall.get("ground_truth_confirmed", 0) or 0)

    rows = [
        ("Confirmed bugs", _int(full.get("confirmed_bugs")), _int(rag.get("confirmed_bugs"))),
        (
            "Possible inconsistencies",
            _int(full.get("possible_inconsistencies")),
            _int(rag.get("possible_inconsistencies")),
        ),
        (
            "Cross-repo findings",
            _int(full.get("cross_repo_findings")),
            _int(rag.get("cross_repo_findings")),
        ),
        ("Findings returned", _int(full.get("findings")), _int(rag.get("findings"))),
    ]

    def row_html(label: str, left: int, right: int) -> str:
        maximum = max(left, right, 1)
        return (
            '<div class="cmp-row">'
            f'<div class="cmp-label">{esc(label)}</div>'
            f'<div class="cmp-cell"><span class="cmp-value">{left:,}</span>'
            f'<div class="bar full"><span style="width:{left / maximum * 100:.1f}%"></span></div></div>'
            f'<div class="cmp-cell"><span class="cmp-value">{right:,}</span>'
            f'<div class="bar rag"><span style="width:{right / maximum * 100:.1f}%"></span></div></div>'
            "</div>"
        )

    precision_full = _float(full.get("citation_precision"))
    precision_rag = _float(rag.get("citation_precision"))
    precision_html = (
        '<div class="cmp-precision">'
        f'<div><span class="cmp-kicker">Citation precision</span>'
        f'<strong>{_pct(precision_full)}</strong> full-stack · '
        f'<strong>{_pct(precision_rag)}</strong> RAG</div>'
        f'<div><span class="cmp-kicker">Prompt tokens</span>'
        f'<strong>{_num(full.get("prompt_o200k_tokens"))}</strong> full-stack · '
        f'<strong>{_num(rag.get("prompt_o200k_tokens"))}</strong> RAG</div>'
        "</div>"
    )

    recall_html = (
        f'<div class="recall-callout">'
        f'<div class="recall-number">{_pct(recall_value) if recall_value is not None else "n/a"}</div>'
        f'<div><div class="recall-label">confirmed-bug recall</div>'
        f'<div class="recall-sub">{pairs} of {ground} live-confirmed full-stack bugs recovered by the 64K baseline</div></div>'
        "</div>"
    )

    missed = recall.get("missed", []) or []
    extra = recall.get("extra", []) or []
    lists = ""
    if missed:
        lists += (
            '<div class="cmp-list"><h4>Missed by 64K RAG</h4><ul>'
            + "".join(
                f'<li><code>{esc(item.get("id", ""))}</code> {esc(item.get("title", ""))}</li>'
                for item in missed[:12]
            )
            + "</ul></div>"
        )
    if extra:
        lists += (
            '<div class="cmp-list"><h4>Only in 64K RAG</h4><ul>'
            + "".join(
                f'<li><code>{esc(item.get("id", ""))}</code> {esc(item.get("title", ""))} '
                f'({esc(_status_label(str(item.get("status", ""))))})</li>'
                for item in extra[:12]
            )
            + "</ul></div>"
        )

    return (
        '<section class="panel comparison">'
        '<div class="panel-head"><h2>Savant full-stack vs 64K RAG baseline</h2>'
        '<span class="panel-note">same corpus · same prompt · same verifier</span></div>'
        f"{recall_html}"
        '<div class="cmp-grid">'
        '<div class="cmp-head"><span></span><span class="cmp-col full">Savant full</span>'
        '<span class="cmp-col rag">64K RAG</span></div>'
        + "".join(row_html(label, left, right) for label, left, right in rows)
        + "</div>"
        f"{precision_html}"
        f"{lists}"
        "</section>"
    )


def _filter_html(repos: Sequence[Mapping[str, Any]]) -> str:
    repo_options = "".join(
        f'<option value="{esc(repo.get("name", ""))}">{esc(repo.get("name", ""))}</option>'
        for repo in repos
    )
    category_options = "".join(
        f'<option value="{esc(key)}">{esc(label)}</option>'
        for key, label in CATEGORY_LABELS.items()
        if key != "unknown"
    )
    return (
        '<section class="panel filters" id="filters">'
        '<div class="filter-row">'
        '<div class="filter-group filter-status" role="group" aria-label="Filter by verification status">'
        '<button class="chip active" data-status-filter="all" aria-pressed="true">All <span class="chip-count" data-count="all">0</span></button>'
        '<button class="chip" data-status-filter="CONFIRMED_BUG" aria-pressed="false">Confirmed <span class="chip-count" data-count="confirmed">0</span></button>'
        '<button class="chip" data-status-filter="POSSIBLE_INCONSISTENCY" aria-pressed="false">Possible <span class="chip-count" data-count="possible">0</span></button>'
        '<button class="chip" data-status-filter="UNVERIFIED" aria-pressed="false">Unverified <span class="chip-count" data-count="unverified">0</span></button>'
        "</div>"
        '<div class="filter-group">'
        '<label class="field"><span>Category</span><select id="category-filter">'
        '<option value="all">all categories</option>'
        f"{category_options}"
        "</select></label>"
        '<label class="field"><span>Repository</span><select id="repo-filter">'
        '<option value="all">all repositories</option>'
        f"{repo_options}"
        "</select></label>"
        '<label class="check"><input type="checkbox" id="cross-filter"> <span>cross-repo only</span></label>'
        '<label class="field search"><span>Search</span>'
        '<input type="search" id="search-filter" placeholder="title, explanation, repo…"></label>'
        '<button class="reset-btn" id="reset-filters">Reset</button>'
        "</div></div>"
        '<div class="filter-foot"><span id="visible-count">Showing 0 findings</span>'
        '<span class="muted">click an arc above to jump to it</span></div>'
        "</section>"
    )


CSS = r"""
:root {
  --bg: #080c16;
  --bg-2: #0c1322;
  --panel: rgba(17, 25, 39, 0.88);
  --panel-solid: #111927;
  --line: #22304a;
  --line-soft: #1a2538;
  --text: #e6edf7;
  --muted: #8fa3bf;
  --faint: #677a94;
  --green: #34d399;
  --green-dim: rgba(52, 211, 153, 0.12);
  --amber: #fbbf24;
  --amber-dim: rgba(251, 191, 36, 0.12);
  --red: #f87171;
  --red-dim: rgba(248, 113, 113, 0.12);
  --cyan: #38bdf8;
  --violet: #a78bfa;
  --mono: "SFMono-Regular", "Cascadia Code", "JetBrains Mono", Menlo, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --radius: 16px;
  --shadow: 0 22px 70px rgba(0, 0, 0, 0.38);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  color: var(--text);
  background:
    radial-gradient(1100px 620px at 12% -10%, rgba(56, 189, 248, 0.13), transparent 62%),
    radial-gradient(900px 600px at 92% 4%, rgba(167, 139, 250, 0.11), transparent 60%),
    radial-gradient(800px 600px at 50% 115%, rgba(52, 211, 153, 0.07), transparent 65%),
    linear-gradient(180deg, #080c16 0%, #0a1020 45%, #080c16 100%);
  background-attachment: fixed;
  font-family: var(--sans);
  font-size: 15px;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
body::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  opacity: 0.22;
  background-image:
    linear-gradient(rgba(120, 150, 190, 0.07) 1px, transparent 1px),
    linear-gradient(90deg, rgba(120, 150, 190, 0.07) 1px, transparent 1px);
  background-size: 44px 44px;
  mask-image: radial-gradient(ellipse at 50% 0%, black 10%, transparent 78%);
  z-index: 0;
}
a { color: var(--cyan); text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre { font-family: var(--mono); }
.wrap { position: relative; z-index: 1; width: min(1460px, calc(100% - 40px)); margin: 0 auto; }
.topbar {
  position: sticky; top: 0; z-index: 20;
  border-bottom: 1px solid rgba(34, 48, 74, 0.8);
  background: rgba(8, 12, 22, 0.78);
  backdrop-filter: blur(14px);
}
.topbar-inner { display: flex; align-items: center; justify-content: space-between; gap: 18px; padding: 13px 0; }
.brand { display: flex; align-items: baseline; gap: 10px; font-weight: 750; letter-spacing: -0.02em; }
.brand .logo {
  display: inline-grid; place-items: center; width: 27px; height: 27px; border-radius: 9px;
  color: #06121f; background: linear-gradient(135deg, var(--cyan), var(--green));
  font-size: 18px; font-weight: 900; transform: translateY(3px);
}
.brand .word { font-size: 19px; }
.brand .xray { color: var(--cyan); }
.tagline { color: var(--muted); font-size: 12.5px; }
.top-meta { display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }
.top-pill {
  border: 1px solid var(--line); border-radius: 999px; padding: 4px 10px;
  color: var(--muted); font-size: 11.5px; background: rgba(17, 25, 39, 0.7);
}
.hero { padding: 44px 0 10px; }
.hero-kicker {
  display: inline-flex; align-items: center; gap: 8px; color: var(--green);
  font-size: 12px; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase;
}
.hero-kicker::before { content: ""; width: 22px; height: 1px; background: var(--green); display: inline-block; }
h1 { margin: 13px 0 10px; font-size: clamp(30px, 4.5vw, 53px); line-height: 1.04; letter-spacing: -0.035em; }
h1 .grad { background: linear-gradient(100deg, #e6edf7 5%, var(--cyan) 48%, var(--green) 95%); -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p.lede { max-width: 940px; color: var(--muted); font-size: 16.5px; margin: 0 0 24px; }
.hero p.lede strong { color: var(--text); font-weight: 600; }
.kpis { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; margin: 26px 0 8px; }
.kpi {
  position: relative; overflow: hidden;
  border: 1px solid var(--line); border-radius: 14px; padding: 15px 15px 13px;
  background: linear-gradient(180deg, rgba(20, 31, 50, 0.92), rgba(13, 20, 33, 0.92));
  box-shadow: 0 8px 30px rgba(0, 0, 0, 0.16);
}
.kpi::after {
  content: ""; position: absolute; inset: 0 auto auto 0; width: 100%; height: 2px;
  background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.7), transparent);
  opacity: 0.55;
}
.kpi.green::after { background: linear-gradient(90deg, transparent, var(--green), transparent); }
.kpi.amber::after { background: linear-gradient(90deg, transparent, var(--amber), transparent); }
.kpi-icon { color: var(--faint); font-size: 15px; margin-bottom: 7px; }
.kpi-label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.1em; min-height: 29px; }
.kpi-value { font-size: 25px; font-weight: 750; letter-spacing: -0.025em; line-height: 1.15; margin-top: 2px; }
.kpi-sub { color: var(--faint); font-size: 11.5px; margin-top: 5px; }
.panel {
  border: 1px solid var(--line); border-radius: var(--radius);
  background: var(--panel); box-shadow: var(--shadow);
  padding: 22px; margin: 18px 0;
  backdrop-filter: blur(10px);
}
.panel-head { display: flex; align-items: baseline; justify-content: space-between; gap: 14px; margin-bottom: 12px; }
.panel h2 { margin: 0 0 8px; font-size: 20px; letter-spacing: -0.02em; }
.panel-head h2 { margin: 0; }
.panel-note { color: var(--faint); font-size: 12px; }
.diagram { overflow: hidden; }
.seam-svg { display: block; width: 100%; height: auto; overflow: visible; }
.repo-rect { transition: stroke 0.18s ease, filter 0.18s ease; }
.repo-node { cursor: pointer; outline: none; }
.repo-node:hover .repo-rect, .repo-node:focus-visible .repo-rect { stroke: var(--cyan); filter: drop-shadow(0 0 12px rgba(56, 189, 248, 0.35)); }
.repo-node:focus-visible { outline: none; }
.repo-name { fill: #f1f6ff; font-family: var(--sans); font-size: 15.5px; font-weight: 700; letter-spacing: -0.01em; }
.repo-meta { fill: #8fa3bf; font-family: var(--sans); font-size: 11.5px; }
.repo-sha { fill: #5f7390; font-family: var(--mono); font-size: 10.5px; }
.svg-empty, .svg-hint { fill: #667a95; font-family: var(--sans); font-size: 12px; }
.seam-link { cursor: pointer; }
.seam-path { transition: opacity 0.18s ease, stroke-width 0.18s ease; }
.seam-link:hover .seam-path { opacity: 1; }
.arc-label { font-family: var(--mono); font-size: 10.5px; font-weight: 700; paint-order: stroke; stroke: #080c16; stroke-width: 3.5px; stroke-linejoin: round; }
.legend { display: flex; flex-wrap: wrap; gap: 17px; margin: 4px 0 8px; color: var(--muted); font-size: 12px; }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.dot { width: 9px; height: 9px; border-radius: 999px; display: inline-block; }
.dot.confirmed { background: var(--green); box-shadow: 0 0 9px rgba(52, 211, 153, 0.7); }
.dot.possible { background: var(--amber); box-shadow: 0 0 9px rgba(251, 191, 36, 0.55); }
.dot.unverified { background: var(--red); box-shadow: 0 0 9px rgba(248, 113, 113, 0.55); }
.dot.node { background: #31415c; border: 1px solid #526b8d; }
.filters { position: static; padding: 15px 18px; }
.filter-row { display: flex; flex-wrap: wrap; gap: 14px; align-items: flex-end; justify-content: space-between; }
.filter-group { display: flex; flex-wrap: wrap; gap: 8px; align-items: flex-end; }
.filter-status { display: flex; gap: 6px; }
.chip {
  border: 1px solid var(--line); background: #0e1728; color: var(--muted);
  border-radius: 999px; padding: 7px 11px; font: inherit; font-size: 12px; cursor: pointer;
  transition: border-color 0.16s ease, color 0.16s ease, background 0.16s ease;
}
.chip:hover { border-color: #355078; color: var(--text); }
.chip.active { border-color: var(--cyan); color: #06121f; background: var(--cyan); font-weight: 700; }
.chip-count { opacity: 0.75; margin-left: 3px; font-variant-numeric: tabular-nums; }
.field { display: flex; flex-direction: column; gap: 4px; color: var(--faint); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.08em; }
.field select, .field input {
  min-width: 135px; border: 1px solid var(--line); border-radius: 9px;
  background: #0c1423; color: var(--text); padding: 8px 9px; font: inherit;
  font-size: 12.5px; text-transform: none; letter-spacing: 0;
}
.field.search input { min-width: 225px; }
.field select:focus, .field input:focus { outline: none; border-color: var(--cyan); box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.13); }
.check { display: inline-flex; align-items: center; gap: 7px; color: var(--muted); font-size: 12.5px; padding-bottom: 9px; }
.check input { accent-color: var(--cyan); }
.reset-btn {
  border: 1px solid var(--line); background: transparent; color: var(--muted);
  border-radius: 9px; padding: 8px 11px; font: inherit; font-size: 12px; cursor: pointer;
}
.reset-btn:hover { color: var(--text); border-color: #355078; }
.filter-foot { display: flex; justify-content: space-between; gap: 12px; border-top: 1px solid var(--line-soft); margin-top: 12px; padding-top: 10px; color: var(--faint); font-size: 12px; }
.muted { color: var(--muted); }
.finding {
  position: relative; border: 1px solid var(--line); border-left: 4px solid #3a4d6b;
  border-radius: 14px; background: linear-gradient(180deg, rgba(18, 28, 45, 0.95), rgba(12, 19, 31, 0.95));
  padding: 20px 22px; margin: 15px 0; scroll-margin-top: 150px;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.finding:target { border-color: var(--cyan); box-shadow: 0 0 0 1px var(--cyan), 0 0 42px rgba(56, 189, 248, 0.18); }
.finding.status-confirmed { border-left-color: var(--green); }
.finding.status-possible { border-left-color: var(--amber); }
.finding.status-unverified { border-left-color: var(--red); }
.finding-head { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
.finding-id {
  font-family: var(--mono); font-size: 11px; font-weight: 700; color: var(--cyan);
  border: 1px solid rgba(56, 189, 248, 0.35); background: rgba(56, 189, 248, 0.09);
  border-radius: 7px; padding: 3px 7px;
}
.finding h3 { margin: 0; font-size: 17px; letter-spacing: -0.015em; flex: 1 1 320px; }
.finding-badges { display: flex; flex-wrap: wrap; gap: 6px; }
.badge {
  display: inline-flex; align-items: center; gap: 4px;
  border-radius: 999px; border: 1px solid transparent;
  padding: 2.5px 8px; font-size: 9.5px; font-weight: 750; letter-spacing: 0.07em;
  text-transform: uppercase; white-space: nowrap;
}
.badge.confirmed, .badge.verified { color: #06251a; background: var(--green); border-color: var(--green); }
.badge.possible { color: #2b1c00; background: var(--amber); border-color: var(--amber); }
.badge.unverified { color: #2a0707; background: var(--red); border-color: var(--red); }
.badge.normalized { color: #2b1c00; background: #fcd34d; border-color: #fcd34d; }
.badge.sev-critical { color: #fff; background: #b91c1c; border-color: #ef4444; }
.badge.sev-high { color: #2a0707; background: #fca5a5; border-color: #f87171; }
.badge.sev-medium { color: #1e293b; background: #cbd5e1; border-color: #94a3b8; }
.badge.category { color: #c4b5fd; background: rgba(167, 139, 250, 0.11); border-color: rgba(167, 139, 250, 0.4); }
.badge.ast { color: #bae6fd; background: rgba(56, 189, 248, 0.09); border-color: rgba(56, 189, 248, 0.32); text-transform: none; letter-spacing: 0.01em; }
.badge.muted { color: var(--muted); background: rgba(143, 163, 191, 0.08); border-color: rgba(143, 163, 191, 0.25); }
.finding-meta { display: flex; flex-wrap: wrap; gap: 6px 15px; color: var(--faint); font-size: 11.5px; margin: 11px 0 12px; }
.finding-meta span::before { content: "·"; color: #3d506c; margin-right: 7px; }
.finding-meta span:first-child::before { content: ""; margin: 0; }
.prose { white-space: pre-wrap; margin: 8px 0; color: #c7d4e6; }
.citations { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin: 16px 0 4px; }
.citation { border: 1px solid var(--line-soft); border-radius: 11px; background: #0a1220; overflow: hidden; min-width: 0; }
.citation-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 7px; padding: 9px 10px; border-bottom: 1px solid var(--line-soft); background: rgba(20, 31, 50, 0.62); }
.cite-path { color: #9fd3ff; font-size: 11px; overflow-wrap: anywhere; }
.badges { display: flex; flex-wrap: wrap; gap: 5px; }
.line-note { display: block; padding: 5px 10px 0; color: var(--faint); font-size: 10.5px; }
.code {
  margin: 0; padding: 11px 12px; overflow: auto; max-height: 330px;
  color: #c9d8ea; background: #070d18; font-size: 11.2px; line-height: 1.55;
  tab-size: 4; white-space: pre; border: 0;
}
.code.excerpt { border-top: 1px solid var(--line-soft); }
.code.output { max-height: 240px; color: #a9bad0; font-size: 10.8px; white-space: pre-wrap; }
.reasons { margin: 0; padding: 8px 10px 10px 28px; color: #fca5a5; font-size: 11px; background: rgba(248, 113, 113, 0.04); }
.reasons li { margin: 2px 0; }
.empty-note { color: var(--faint); font-size: 12px; padding: 8px 1px; margin: 0; }
.repro { border: 1px solid var(--line-soft); border-radius: 11px; margin: 14px 0 4px; background: #0a1220; overflow: hidden; }
.repro-head { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; padding: 9px 11px; border-bottom: 1px solid var(--line-soft); background: rgba(20, 31, 50, 0.55); }
.repro-stat { color: var(--faint); font-size: 10.5px; font-family: var(--mono); border-left: 1px solid var(--line); padding-left: 7px; }
.repro-details { border-top: 1px solid var(--line-soft); }
.repro-details:first-of-type { border-top: 0; }
.repro-details summary { cursor: pointer; color: var(--muted); font-size: 11.5px; padding: 8px 11px; user-select: none; }
.repro-details summary:hover { color: var(--text); }
.copy-wrap { position: relative; }
.copy-btn {
  position: absolute; top: 7px; right: 8px; z-index: 2;
  border: 1px solid var(--line); background: #0e1728; color: var(--muted);
  border-radius: 6px; font: inherit; font-size: 10px; padding: 3px 7px; cursor: pointer;
}
.copy-btn:hover { color: var(--text); border-color: var(--cyan); }
.expected { margin: 0; padding: 8px 11px; border-top: 1px solid var(--line-soft); color: var(--faint); font-size: 11.5px; }
.expected strong { color: var(--muted); }
.fix { border-top: 1px solid var(--line-soft); margin-top: 12px; padding-top: 10px; }
.fix h4 { margin: 0 0 4px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.1em; color: var(--green); }
.finding-cmp { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; border-top: 1px solid var(--line-soft); margin-top: 12px; padding: 10px 11px; border-radius: 0 0 10px 10px; font-size: 12px; }
.finding-cmp.found { background: rgba(52, 211, 153, 0.055); }
.finding-cmp.missed { background: rgba(248, 113, 113, 0.06); border-left: 2px solid var(--red); }
.finding-cmp.muted-panel { color: var(--faint); background: rgba(143, 163, 191, 0.03); }
.cmp-kicker { font-size: 9.5px; font-weight: 750; letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); }
.finding-cmp.found .cmp-kicker { color: var(--green); }
.finding-cmp.missed .cmp-kicker { color: var(--red); }
.cmp-body { color: var(--muted); }
.finding-foot { color: #566a86; font-size: 10.5px; margin-top: 10px; }
.empty-state { display: none; text-align: center; color: var(--muted); padding: 46px 20px; border: 1px dashed var(--line); border-radius: 14px; margin: 16px 0; }
.empty-state.visible { display: block; }
.comparison { overflow: hidden; }
.recall-callout { display: flex; align-items: center; gap: 18px; border: 1px solid rgba(52, 211, 153, 0.24); background: linear-gradient(100deg, rgba(52, 211, 153, 0.09), rgba(56, 189, 248, 0.05)); border-radius: 12px; padding: 15px 17px; margin: 6px 0 18px; }
.recall-number { font-size: 38px; font-weight: 800; letter-spacing: -0.04em; color: var(--green); line-height: 1; }
.recall-label { font-size: 13px; font-weight: 700; }
.recall-sub { color: var(--muted); font-size: 12px; }
.cmp-grid { display: flex; flex-direction: column; gap: 2px; }
.cmp-head, .cmp-row { display: grid; grid-template-columns: minmax(150px, 1.1fr) minmax(160px, 1fr) minmax(160px, 1fr); gap: 14px; align-items: center; }
.cmp-head { color: var(--faint); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.09em; padding: 0 0 6px; }
.cmp-col.full { color: var(--cyan); }
.cmp-col.rag { color: var(--violet); }
.cmp-row { padding: 7px 0; border-top: 1px solid var(--line-soft); }
.cmp-label { color: var(--muted); font-size: 12.5px; }
.cmp-cell { display: flex; align-items: center; gap: 9px; }
.cmp-value { font-family: var(--mono); font-size: 12.5px; font-weight: 700; min-width: 28px; text-align: right; }
.bar { flex: 1; height: 5px; border-radius: 999px; background: #162136; overflow: hidden; }
.bar span { display: block; height: 100%; border-radius: inherit; }
.bar.full span { background: linear-gradient(90deg, #1d9dd8, var(--cyan)); }
.bar.rag span { background: linear-gradient(90deg, #7c5cd6, var(--violet)); }
.cmp-precision { display: flex; flex-wrap: wrap; gap: 26px; border-top: 1px solid var(--line-soft); margin-top: 10px; padding-top: 13px; color: var(--muted); font-size: 12px; }
.cmp-precision strong { color: var(--text); font-family: var(--mono); }
.cmp-precision .cmp-kicker { display: block; margin-bottom: 2px; }
.cmp-list { margin-top: 16px; }
.cmp-list h4 { margin: 0 0 6px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); }
.cmp-list ul { margin: 0; padding-left: 20px; color: var(--muted); font-size: 12px; }
.cmp-list li { margin: 3px 0; }
.cmp-list code { color: var(--cyan); }
.empty-comparison p { max-width: 840px; }
footer { color: var(--faint); font-size: 11.5px; padding: 24px 0 40px; border-top: 1px solid var(--line-soft); margin-top: 26px; }
footer .foot-grid { display: flex; flex-wrap: wrap; gap: 10px 24px; }
footer code { color: var(--muted); }
@media (max-width: 1120px) {
  .kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .citations { grid-template-columns: 1fr; }
}
@media (max-width: 760px) {
  .wrap { width: calc(100% - 22px); }
  .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .filters { position: static; }
  .filter-row { align-items: stretch; }
  .field.search input { min-width: 100%; }
  .cmp-head, .cmp-row { grid-template-columns: 1fr 1fr; }
  .cmp-head span:first-child { display: none; }
  .cmp-label { grid-column: 1 / -1; }
  .recall-number { font-size: 30px; }
  .finding { padding: 16px; }
  .finding h3 { flex-basis: 100%; }
  .topbar-inner { align-items: flex-start; }
  .tagline { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  * { transition: none !important; animation: none !important; }
}
@media print {
  body { background: #fff; color: #111; }
  body::before, .filters, .topbar, .copy-btn { display: none !important; }
  .panel, .finding, .kpi { box-shadow: none; border-color: #bbb; background: #fff; color: #111; }
  .finding { break-inside: avoid; }
  .code { background: #f6f6f6; color: #111; }
}
"""


JS = r"""
(function () {
  "use strict";
  var state = { status: "all", category: "all", repo: "all", cross: false, query: "" };
  var cards = Array.prototype.slice.call(document.querySelectorAll(".finding"));
  var visibleCount = document.getElementById("visible-count");
  var emptyState = document.getElementById("empty-state");

  function apply() {
    var shown = 0;
    cards.forEach(function (card) {
      var ok = true;
      if (state.status !== "all" && card.dataset.status !== state.status) ok = false;
      if (state.category !== "all" && card.dataset.category !== state.category) ok = false;
      if (state.repo !== "all") {
        var repos = (card.dataset.repos || "").split(/\s+/);
        if (repos.indexOf(state.repo) === -1) ok = false;
      }
      if (state.cross && card.dataset.cross !== "1") ok = false;
      if (state.query && (card.dataset.search || "").indexOf(state.query) === -1) ok = false;
      card.style.display = ok ? "" : "none";
      if (ok) shown += 1;
    });
    if (visibleCount) {
      visibleCount.textContent = "Showing " + shown + " of " + cards.length + " findings";
    }
    if (emptyState) emptyState.classList.toggle("visible", cards.length > 0 && shown === 0);
  }

  function statusCounts() {
    var counts = { all: cards.length, confirmed: 0, possible: 0, unverified: 0 };
    cards.forEach(function (card) {
      if (card.dataset.status === "CONFIRMED_BUG") counts.confirmed += 1;
      else if (card.dataset.status === "POSSIBLE_INCONSISTENCY") counts.possible += 1;
      else counts.unverified += 1;
    });
    Object.keys(counts).forEach(function (key) {
      var node = document.querySelector('[data-count="' + key + '"]');
      if (node) node.textContent = counts[key];
    });
  }

  document.querySelectorAll("[data-status-filter]").forEach(function (button) {
    button.addEventListener("click", function () {
      state.status = button.dataset.statusFilter;
      document.querySelectorAll("[data-status-filter]").forEach(function (other) {
        var active = other === button;
        other.classList.toggle("active", active);
        other.setAttribute("aria-pressed", active ? "true" : "false");
      });
      apply();
    });
  });

  var category = document.getElementById("category-filter");
  if (category) category.addEventListener("change", function () { state.category = category.value; apply(); });
  var repo = document.getElementById("repo-filter");
  if (repo) repo.addEventListener("change", function () { state.repo = repo.value; apply(); });
  var cross = document.getElementById("cross-filter");
  if (cross) cross.addEventListener("change", function () { state.cross = cross.checked; apply(); });
  var search = document.getElementById("search-filter");
  if (search) search.addEventListener("input", function () { state.query = search.value.trim().toLowerCase(); apply(); });
  var reset = document.getElementById("reset-filters");
  if (reset) reset.addEventListener("click", function () {
    state = { status: "all", category: "all", repo: "all", cross: false, query: "" };
    if (category) category.value = "all";
    if (repo) repo.value = "all";
    if (cross) cross.checked = false;
    if (search) search.value = "";
    document.querySelectorAll("[data-status-filter]").forEach(function (button) {
      var active = button.dataset.statusFilter === "all";
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });
    apply();
  });

  function filterRepo(name) {
    if (!repo) return;
    var exists = Array.prototype.some.call(repo.options, function (option) { return option.value === name; });
    if (!exists) return;
    repo.value = name;
    state.repo = name;
    apply();
    var target = document.getElementById("filters");
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  document.querySelectorAll(".repo-node").forEach(function (node) {
    node.addEventListener("click", function () { filterRepo(node.dataset.repo); });
    node.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        filterRepo(node.dataset.repo);
      }
    });
  });

  document.querySelectorAll(".seam-link").forEach(function (link) {
    link.addEventListener("click", function (event) {
      var targetId = link.getAttribute("href");
      var target = targetId ? document.querySelector(targetId) : null;
      if (!target) return;
      event.preventDefault();
      target.style.display = "";
      target.scrollIntoView({ behavior: "smooth", block: "start" });
      if (history && history.replaceState) history.replaceState(null, "", targetId);
    });
  });

  document.querySelectorAll(".copy-btn").forEach(function (button) {
    button.addEventListener("click", function () {
      var id = button.dataset.copy;
      var node = id ? document.getElementById(id) : null;
      if (!node) return;
      var text = node.textContent || "";
      var done = function () {
        var old = button.textContent;
        button.textContent = "copied";
        setTimeout(function () { button.textContent = old; }, 1200);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, function () {});
      }
    });
  });

  statusCounts();
  apply();
})();
"""


def render_dashboard(
    verification: Any,
    manifest: Any,
    comparison: Mapping[str, Any] | None = None,
    *,
    output: str | Path | None = None,
    title: str = "seam-xray — Multi-Repo Boundary Map",
    savant_meta: Mapping[str, Any] | None = None,
) -> str:
    """Render the dashboard and optionally write it to *output*."""
    report = _as_dict(verification)
    manifest_dict = _as_dict(manifest)
    findings = [f for f in (report.get("findings", []) or []) if isinstance(f, Mapping)]
    stats = report.get("stats", {}) or {}
    repos = _repo_rows(manifest_dict, findings)
    counts = _status_counts(findings)
    pair_map = {
        str(pair.get("full_id")): pair
        for pair in ((comparison or {}).get("recall", {}) or {}).get("pairs", []) or []
    }

    prompt_tokens = (
        _int(report.get("stack", {}).get("prompt_o200k_tokens"))
        or _int(manifest_dict.get("prompt_o200k_tokens"))
        or _int(manifest_dict.get("o200k_tokens"))
    )
    target_tokens = _int(manifest_dict.get("target_tokens"))
    files_count = len(manifest_dict.get("files", []) or [])
    sections = manifest_dict.get("sections", {}) or {}

    citation_total = _int(stats.get("citations_total"))
    citation_verified = _int(stats.get("citations_verified"))
    citation_precision = (
        _float(stats.get("citation_precision"))
        if citation_total
        else (citation_verified / citation_total if citation_total else 0.0)
    )
    confirmed = _int(stats.get("confirmed_bugs"), counts[STATUS_CONFIRMED])
    possible = _int(stats.get("possible_inconsistencies"), counts[STATUS_POSSIBLE])

    recall = (comparison or {}).get("recall", {}) or {}
    recall_value = recall.get("confirmed_bug_recall")
    recall_text = f"{_float(recall_value) * 100:.1f}%" if recall_value is not None else "n/a"
    recall_sub = (
        f'{_int(recall.get("matched_confirmed"))}/{_int(recall.get("ground_truth_confirmed"))} '
        "confirmed bugs recovered by 64K RAG"
        if comparison
        else "baseline not run"
    )

    section_bits = []
    for name in ("src", "docs", "tests"):
        bucket = sections.get(name, {}) or {}
        section_bits.append(f"{name} {_int(bucket.get('files'))}")
    section_text = " · ".join(section_bits) if any(sections.values()) else "no section metadata"

    kpis = "".join(
        [
            _kpi_card(
                "⌁",
                "Stack Tokens (1 Request)",
                _compact_tokens(prompt_tokens),
                f"target {_compact_tokens(target_tokens)} · single Savant request",
            ),
            _kpi_card(
                "▦",
                "Repositories & Files Loaded",
                f"{len(repos)} / {_num(files_count)}",
                section_text,
            ),
            _kpi_card(
                "✓",
                "Confirmed Bugs (Live pytest Repro)",
                _num(confirmed),
                f"{_int(stats.get('repro_confirmed'))} exit-0 reproductions",
                "green",
            ),
            _kpi_card(
                "≈",
                "Possible Inconsistencies (Static Verified)",
                _num(possible),
                f"{_int(stats.get('citations_verified'))} verified citations",
                "amber",
            ),
            _kpi_card(
                "◎",
                "Citation Precision",
                _pct(citation_precision),
                f"{_num(citation_verified)} / {_num(citation_total)} citations",
            ),
            _kpi_card(
                "⇄",
                "Savant vs 64K RAG Recall",
                recall_text,
                recall_sub,
            ),
        ]
    )

    version = str((savant_meta or {}).get("seam_xray_version", VERSION))
    backend = str((savant_meta or {}).get("backend", ""))
    model = str((savant_meta or {}).get("model", ""))
    backend_bits = " · ".join(bit for bit in (backend, model) if bit)
    generated = report.get("generated_utc") or datetime.now(timezone.utc).isoformat()
    prompt_sha = (
        report.get("stack", {}).get("prompt_sha256")
        or manifest_dict.get("prompt_sha256")
        or ""
    )
    corpus_sha = manifest_dict.get("corpus_sha256") or report.get("stack", {}).get("corpus_sha256") or ""

    cards = "".join(
        _finding_card(index, finding, pair_map, comparison)
        for index, finding in enumerate(findings)
    )
    if not cards:
        cards = '<div class="empty-state visible">No findings in this report.</div>'

    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>{esc(title)}</title>
<style>{CSS}</style>
</head>
<body>
<header class="topbar">
  <div class="wrap topbar-inner">
    <div class="brand"><span class="logo">⌁</span><span class="word">seam<span class="xray">-xray</span></span></div>
    <div class="tagline">cross-repository boundary audit · one long-context request · mechanical verification</div>
    <div class="top-meta">
      <span class="top-pill">v{esc(version)}</span>
      <span class="top-pill">zero-CDN</span>
      <span class="top-pill">{esc(report.get("mode", "full"))}</span>
    </div>
  </div>
</header>
<main class="wrap">
  <section class="hero">
    <div class="hero-kicker">whole-stack x-ray</div>
    <h1>Multi-Repo <span class="grad">Boundary Map</span></h1>
    <p class="lede">One Savant request over <strong>{_num(prompt_tokens)} tokens</strong> across
    <strong>{len(repos)} repositories</strong> and <strong>{_num(files_count)} files</strong>.
    Every citation was checked against the real filesystem and AST; every confirmed bug was
    reproduced inside an <strong>offline bubblewrap (bwrap) pytest sandbox</strong>. Un-reproduced findings are labelled
    possible inconsistencies, never bugs.</p>
    <div class="kpis">{kpis}</div>
  </section>

  <section class="panel diagram">
    <div class="panel-head"><h2>Seam Architecture</h2><span class="panel-note">click a repo box to filter · click an arc to jump</span></div>
    <div class="legend">
      <span><i class="dot confirmed"></i> confirmed (live pytest)</span>
      <span><i class="dot possible"></i> possible (static verified)</span>
      <span><i class="dot unverified"></i> unverified</span>
      <span><i class="dot node"></i> repository</span>
    </div>
    {_diagram_svg(repos, findings)}
  </section>

  {_comparison_panel(comparison)}

  {_filter_html(repos)}

  <section id="findings">
    {cards}
    <div class="empty-state" id="empty-state">No findings match these filters.</div>
  </section>

  <footer>
    <div class="foot-grid">
      <span>seam-xray v{esc(version)}</span>
      <span>generated {esc(generated)}</span>
      {f"<span>backend {esc(backend_bits)}</span>" if backend_bits else ""}
      <span>prompt sha256 <code>{esc(str(prompt_sha)[:16])}</code></span>
      <span>corpus sha256 <code>{esc(str(corpus_sha)[:16])}</code></span>
    </div>
    <p>All metrics are computed mechanically from filesystem checks, Python AST lookups and pytest
    subprocess exit codes. Nothing on this page is fetched from the network: CSS, JavaScript, SVG and
    data are inline. A finding is called a confirmed bug only when at least two citations verify
    <em>and</em> its live pytest reproduction exits 0; everything else with verified citations is a
    possible inconsistency.</p>
  </footer>
</main>
<script>{JS}</script>
</body>
</html>
"""
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html_text, encoding="utf-8")
    return html_text
