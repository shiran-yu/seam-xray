"""Build the single-request whole-stack audit prompt.

The prompt is intentionally explicit about two things models usually get wrong:

1. **Citations** must be copied verbatim from the ``Lxxxx:`` lines, with
   repository-relative paths and real Python symbols.
2. **``repro_code``** is a pytest function that *passes* when the defect is
   present. This is the opposite of a normal regression test, and it is what
   lets the harness separate a live ``CONFIRMED_BUG`` from a statically
   plausible ``POSSIBLE_INCONSISTENCY``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from .packer import PackedStack, StackManifest
from .savant import count_o200k_tokens, sha256_text

CATEGORIES = (
    "cross_repo_contract_bug",
    "cross_layer_asymmetry",
    "doc_code_drift",
    "silent_failure",
)
SEVERITIES = ("critical", "high", "medium")

REQUIRED_INSTRUCTION = (
    "Do NOT call any tools or read external files. Cite exact repo, path, "
    "1-based line numbers, symbol name, and exact verbatim quote from the "
    "`Lxxxx:` lines above. Only report cross-file / cross-repo findings that "
    "require inspecting multiple modules or repositories together."
)

REPRO_CONTRACT = """\
## The `repro_code` contract (read carefully)

`repro_code` is a self-contained Python pytest function:

```python
def test_repro():
    ...
```

It MUST PASS with exit code 0 **when the reported defect is present**, and it
must fail when the defect is absent. This is the opposite of a normal
regression test. Demonstrate the anomalous behaviour with explicit `assert`
statements (or `pytest.raises`) instead of asserting the desired behaviour.

- BAD:  `assert parse(payload) == expected`  (fails on the bug)
- GOOD: `with pytest.raises(KeyError): parse(payload)`  (passes on the bug)
- GOOD: `assert build_payload(1)["userId"] != parse_required_field()`

Execution environment: a temporary directory, the pinned installed packages,
Python standard library and `pytest` only. It must not read repository files by
path, must not use the network, must finish in under 15 seconds, and must be a
single `def test_repro():` function (helper functions are allowed before it).
If no runtime reproduction is possible (for example a documentation-only
mismatch), set `repro_code` to `""` and explain why in
`expected_repro_outcome`; the finding will then be labelled
`POSSIBLE_INCONSISTENCY`, which is the honest outcome.
"""

_JSON_SHAPE = r"""
{
  "stack_summary": {
    "repos": ["repo-a", "repo-b"],
    "key_boundaries": [
      "repo-a -> repo-b: the HTTP request object crosses this seam"
    ],
    "architecture_notes": "Short prose describing the layering and the seams."
  },
  "findings": [
    {
      "id": "F1",
      "category": "cross_repo_contract_bug",
      "severity": "critical",
      "title": "Short specific title",
      "repos_involved": ["repo-a", "repo-b"],
      "explanation": "What breaks, on which seam, and why each side is individually reasonable.",
      "citations": [
        {
          "repo": "repo-a",
          "path": "pkg/module.py",
          "line_start": 10,
          "line_end": 14,
          "symbol": "parse_payload",
          "quote": "exact line or contiguous lines copied verbatim from the Lxxxx: text"
        },
        {
          "repo": "repo-b",
          "path": "pkg/client.py",
          "line_start": 22,
          "line_end": 26,
          "symbol": "build_payload",
          "quote": "exact line or contiguous lines copied verbatim from the Lxxxx: text"
        }
      ],
      "repro_code": "import pytest\n\ndef test_repro():\n    ...\n",
      "expected_repro_outcome": "pytest exits 0 because the payload uses a key the parser rejects.",
      "suggested_fix": "Concrete change on one side of the seam, with the invariant to enforce."
    }
  ]
}
"""


@dataclass
class AuditPrompt:
    text: str
    sha256: str
    o200k_tokens: int
    corpus_o200k_tokens: int
    repos: list[str] = field(default_factory=list)

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return self.text


def _manifest_view(manifest: StackManifest | Mapping[str, Any]) -> Any:
    """Return an attribute-style manifest view, converting dicts if needed."""
    if isinstance(manifest, StackManifest):
        return manifest
    repos = [
        SimpleNamespace(
            name=str(repo.get("name", "")),
            files_packed=int(repo.get("files_packed", 0) or 0),
            o200k_tokens=int(repo.get("o200k_tokens", 0) or 0),
            git_sha=repo.get("git_sha"),
            git_dirty=repo.get("git_dirty"),
            docs_subpath=repo.get("docs_subpath"),
        )
        for repo in manifest.get("repos", []) or []
        if isinstance(repo, Mapping)
    ]
    return SimpleNamespace(
        repos=repos,
        o200k_tokens=int(manifest.get("o200k_tokens", 0) or 0),
        prompt_sha256=manifest.get("prompt_sha256"),
        prompt_o200k_tokens=int(manifest.get("prompt_o200k_tokens", 0) or 0),
    )


def _repo_table(manifest: Any) -> str:
    lines: list[str] = []
    for repo in manifest.repos:
        sha = repo.git_sha[:12] if repo.git_sha else "not-a-git-repo"
        dirty = " dirty" if repo.git_dirty else ""
        subpath = f", docs_subpath={repo.docs_subpath}" if repo.docs_subpath else ""
        lines.append(
            f"- {repo.name}: {repo.files_packed} files, "
            f"{repo.o200k_tokens:,} tokens, git={sha}{dirty}{subpath}"
        )
    return "\n".join(lines) if lines else "- (no repository metadata)"


def _instructions() -> str:
    return f"""\
# seam-xray whole-stack audit

You are **seam-xray**, a senior cross-repository boundary auditor. You are given
a line-numbered corpus drawn from a stack of software repositories in ONE
request. Your job is to find real defects that live on the **seams between
repositories and layers** - contract mismatches, asymmetries between parallel
paths, documentation that no longer matches code, and failures that are silently
swallowed at a boundary.

This is not a generic code review. A finding must require reading multiple
modules, layers, or repositories together. Single-file style issues, missing type
hints, and local refactors are out of scope.

## Corpus format

Every file starts with a header and every line has a 1-based prefix:

```
=== FILE: repo-name/relative/path.py [lines 1..N | section=src|docs|tests] ===
L0001: the real first line
L0002: the real second line
```

`section=src` is library source, `section=docs` is English documentation, and
`section=tests` is the test suite. Paths in citations are relative to the
repository root (do not prefix them with the repository name). Quotes must come
from the `Lxxxx:` text exactly as shown.

## Categories (use exactly these strings)

- `cross_repo_contract_bug` - one repository produces a value, shape, field name,
  exception type, or protocol that another repository consumes under a different
  assumption, and the mismatch is not adapted at the boundary.
- `cross_layer_asymmetry` - two parallel code paths/layers that are supposed to
  enforce the same invariant do not: one validates, normalises, or raises while
  the other silently passes the value through.
- `doc_code_drift` - English documentation states a signature, default, field
  name, exception, or behaviour that the current source contradicts.
- `silent_failure` - a boundary catches, coerces, drops, or defaults a value such
  that the caller cannot observe that the operation failed.

Severity is `critical`, `high`, or `medium`. Reserve `critical` for a defect that
causes data loss, a security-relevant validation bypass, or a crash on a normal
documented path.

## Hard rules

1. {REQUIRED_INSTRUCTION}
2. Every finding must have **at least two citations**. Cross-repository findings
   must cite at least two **different** repositories. Do not cite a file that is
   not present in the corpus.
3. Never invent a repository, path, line number, symbol, or quote. The quote is
   checked mechanically against the real file. A fabricated citation makes the
   whole finding unverified and worthless.
4. For Python files, `symbol` must name a real function, method, class, or
   variable that exists in that file (qualified names like `Class.method` are
   fine). For non-Python files, use `""`.
5. `quote` must be one contiguous run of lines inside
   `line_start..line_end`, copied verbatim including indentation. If you only
   need part of a line, cite the whole line and quote the whole line.
6. Prefer findings that a runtime reproduction can demonstrate. A finding with a
   passing `repro_code` is reported as a **confirmed bug**; a finding without one
   is reported only as a **possible inconsistency**. Never describe an
   unreproduced finding as confirmed.

{REPRO_CONTRACT}

## What to return

Report **5 to 7 concise, high-signal findings** (1-2 sentence explanations, short 8-20 line runnable pytest `repro_code` using `fastapi`/`starlette`/`pydantic` directly, brief `stack_summary`). Keep reasoning brief and output strict JSON immediately — do not exhaust reasoning length. Quality beats quantity: return only substantiated cross-file / cross-repo findings rather than padding with invented citations.

Return **exactly one JSON object** and nothing else - no markdown fences, no
preamble, no trailing commentary. Required shape:

{_JSON_SHAPE}

Field notes:

- `stack_summary.repos` lists the repository names you actually saw.
- `stack_summary.key_boundaries` is a list of short strings naming the seams.
- `stack_summary.architecture_notes` is one paragraph.
- `findings[*].id` is unique, e.g. `F1`.
- `findings[*].repos_involved` is the list of repositories implicated.
- `findings[*].citations` has two or more entries; each entry has exactly the
  keys shown.
- `findings[*].repro_code` is a string containing Python source. Escape newlines
  as `\\n` inside JSON. Use `""` when no runtime reproduction is possible.
- `findings[*].expected_repro_outcome` says what pytest exit code 0 proves.
- `findings[*].suggested_fix` is a concrete change, not "add validation".
"""


def build_audit_prompt(
    stack: PackedStack | str,
    manifest: StackManifest | Mapping[str, Any] | None = None,
    *,
    corpus_label: str = "THE LINE-NUMBERED STACK",
    extra_rules: Sequence[str] | None = None,
) -> AuditPrompt:
    """Build the one-request audit prompt and pin its hash on the manifest.

    ``stack`` may be a :class:`~seam_xray.packer.PackedStack` (normal full-stack
    run) or a raw corpus string plus an explicit *manifest* (used by the 64K RAG
    baseline with the exact same instructions).
    """
    if isinstance(stack, PackedStack):
        corpus = stack.text
        manifest = stack.manifest
    else:
        corpus = stack
    if manifest is None:
        raise ValueError("build_audit_prompt requires a StackManifest for raw text")
    view = _manifest_view(manifest)

    rules = ""
    if extra_rules:
        rules = "\n".join(f"- {rule}" for rule in extra_rules)
        rules = f"\n## Additional constraints\n\n{rules}\n"

    header = _instructions()
    if rules:
        header += rules
    text = (
        "## Repositories in this request\n\n"
        f"{_repo_table(view)}\n\n"
        f"## {corpus_label}\n\n"
        f"{corpus}\n"
        "=== END OF STACK ===\n\n"
        f"{header}\n"
    )
    prompt_tokens = count_o200k_tokens(text)
    digest = sha256_text(text)
    if isinstance(manifest, StackManifest):
        manifest.prompt_sha256 = digest
        manifest.prompt_o200k_tokens = prompt_tokens
    else:
        # Best-effort annotation for callers holding the original dict.
        try:
            manifest["prompt_sha256"] = digest  # type: ignore[index]
            manifest["prompt_o200k_tokens"] = prompt_tokens  # type: ignore[index]
        except (TypeError, AttributeError):
            pass
    return AuditPrompt(
        text=text,
        sha256=digest,
        o200k_tokens=prompt_tokens,
        corpus_o200k_tokens=int(view.o200k_tokens),
        repos=[repo.name for repo in view.repos],
    )
