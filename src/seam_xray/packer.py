"""Pack one to N local repositories into a single line-numbered corpus.

Every file is formatted as::

    === FILE: repo/rel/path.py [lines 1..42 | section=src] ===
    L0001: from __future__ import annotations
    L0002: ...

The resulting :class:`PackedStack` carries a fully mechanical
:class:`StackManifest` (pinned git SHA, per-file char/token offsets, exact
``o200k_base`` token total, SHA-256 hashes) that the verifier and dashboard use
to prove what the model actually saw.

Budget policy
-------------
Section order is ``src`` then ``docs`` then ``tests``, each deterministically
sorted by ``(repo order, rel_path)``. **All source files are always included**;
documentation and tests fill the remaining token budget. If source alone
exceeds the target, the pack is marked ``within_budget=False`` rather than
silently dropping library code.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

from .errors import PackError
from .savant import count_o200k_tokens, sha256_text

SCHEMA_VERSION = 1
DEFAULT_TARGET_TOKENS = 2_500_000
MAX_FILE_BYTES = 300 * 1024
SAFETY_MARGIN_TOKENS = 64

TEXT_EXTENSIONS = (
    ".py",
    ".md",
    ".rst",
    ".toml",
    ".yaml",
    ".yml",
    ".cfg",
    ".ini",
)

SECTION_ORDER = {"src": 0, "docs": 1, "tests": 2}

SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".tox",
    ".nox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "dist",
    ".eggs",
    "site-packages",
    "htmlcov",
    ".idea",
    ".vscode",
}

DOCS_ROOT_NAMES = {"docs", "doc", "documentation", "docs_src", "examples"}
TESTS_DIR_NAMES = {"tests", "test", "testing"}

LOCK_FILE_NAMES = {
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "uv.lock",
    "cargo.lock",
    "package-lock.json",
    "yarn.lock",
    "composer.lock",
}

LANG_CODES = {
    "zh",
    "zh-cn",
    "zh-tw",
    "ja",
    "ko",
    "es",
    "fr",
    "de",
    "pt",
    "pt-br",
    "ru",
    "it",
    "tr",
    "pl",
    "nl",
    "vi",
    "id",
    "uk",
    "ar",
    "fa",
    "hi",
    "th",
    "cs",
    "sv",
    "da",
    "fi",
    "no",
    "el",
    "he",
}

_TRANSLATED_NAME_RE = re.compile(
    r"\.(?:zh|zh-cn|zh-tw|ja|ko|es|fr|de|pt|pt-br|ru|it|tr|pl|nl|vi|id|uk|ar|fa|hi|th|cs|sv|da|fi|no|el|he)"
    r"(?:[-_][a-z]{2,4})?\.(?:md|rst)$",
    flags=re.I,
)
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class RepoSpec:
    """One repository to pack."""

    name: str
    path: str | Path
    include_tests: bool = True
    include_docs: bool = True
    docs_subpath: str | None = None

    def resolved(self) -> "RepoSpec":
        name = self.name.strip()
        if not _REPO_NAME_RE.match(name):
            raise PackError(
                f"Invalid repo name {self.name!r}: use letters, digits, '.', '_' or '-'"
            )
        path = Path(self.path).expanduser().resolve()
        if not path.is_dir():
            raise PackError(f"Repository path is not a directory: {path}")
        subpath = None
        if self.docs_subpath:
            subpath = _normalise_subpath(self.docs_subpath)
            candidate = path / PurePosixPath(subpath)
            if not candidate.is_dir():
                raise PackError(
                    f"docs_subpath {self.docs_subpath!r} does not exist under {path}"
                )
        return RepoSpec(
            name=name,
            path=path,
            include_tests=self.include_tests,
            include_docs=self.include_docs,
            docs_subpath=subpath,
        )


@dataclass
class RepoInfo:
    name: str
    path: str
    git_sha: str | None
    git_dirty: bool | None
    include_tests: bool
    include_docs: bool
    docs_subpath: str | None
    files_packed: int = 0
    files_skipped: int = 0
    o200k_tokens: int = 0


@dataclass
class PackedFile:
    repo: str
    rel_path: str
    section: str
    line_count: int
    char_start: int
    char_end: int
    token_offset: int
    o200k_tokens: int
    sha256: str
    size_bytes: int


@dataclass
class SkippedFile:
    repo: str
    rel_path: str
    reason: str


@dataclass
class StackManifest:
    schema_version: int = SCHEMA_VERSION
    generated_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    target_tokens: int = DEFAULT_TARGET_TOKENS
    o200k_tokens: int = 0
    sum_file_tokens: int = 0
    bpe_boundary_delta: int = 0
    within_budget: bool = True
    corpus_sha256: str = ""
    prompt_sha256: str | None = None
    prompt_o200k_tokens: int = 0
    repos: list[RepoInfo] = field(default_factory=list)
    files: list[PackedFile] = field(default_factory=list)
    skipped: list[SkippedFile] = field(default_factory=list)
    sections: dict[str, dict[str, int]] = field(default_factory=dict)
    token_count_note: str = (
        "o200k_tokens is exact for the concatenated corpus; per-file token_offset "
        "and o200k_tokens are measured block-by-block, so BPE boundary effects can "
        "produce bpe_boundary_delta != 0."
    )

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "StackManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise PackError(f"Manifest {path} is not a JSON object")
        repos = [RepoInfo(**item) for item in data.get("repos", [])]
        files = [PackedFile(**item) for item in data.get("files", [])]
        skipped = [SkippedFile(**item) for item in data.get("skipped", [])]
        known = {
            "schema_version",
            "generated_utc",
            "target_tokens",
            "o200k_tokens",
            "sum_file_tokens",
            "bpe_boundary_delta",
            "within_budget",
            "corpus_sha256",
            "prompt_sha256",
            "prompt_o200k_tokens",
            "sections",
            "token_count_note",
        }
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(repos=repos, files=files, skipped=skipped, **kwargs)

    @property
    def repo_roots(self) -> dict[str, Path]:
        return {repo.name: Path(repo.path) for repo in self.repos}

    def file_index(self) -> dict[tuple[str, str], PackedFile]:
        return {(f.repo, f.rel_path): f for f in self.files}

    def summary(self) -> dict:
        return {
            "repos": len(self.repos),
            "files": len(self.files),
            "skipped": len(self.skipped),
            "o200k_tokens": self.o200k_tokens,
            "sum_file_tokens": self.sum_file_tokens,
            "target_tokens": self.target_tokens,
            "within_budget": self.within_budget,
            "sections": self.sections,
            "prompt_o200k_tokens": self.prompt_o200k_tokens,
            "corpus_sha256": self.corpus_sha256,
            "prompt_sha256": self.prompt_sha256,
        }


@dataclass
class PackedStack:
    text: str
    manifest: StackManifest

    @property
    def repo_roots(self) -> dict[str, Path]:
        return self.manifest.repo_roots

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "corpus.txt").write_text(self.text, encoding="utf-8")
        self.manifest.save(out / "manifest.json")
        return out


@dataclass
class _Candidate:
    repo: RepoSpec
    repo_index: int
    rel_path: str
    section: str
    text: str
    line_count: int
    block: str
    block_tokens: int
    size_bytes: int


def _normalise_subpath(value: str) -> str:
    raw = str(value).replace("\\", "/").strip()
    while raw.startswith("./"):
        raw = raw[2:]
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise PackError(f"Invalid docs_subpath {value!r}: must be repo-relative")
    return path.as_posix()


def _git_info(path: Path) -> tuple[str | None, bool | None]:
    try:
        sha = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if sha.returncode != 0:
            return None, None
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=8,
        )
        return sha.stdout.strip() or None, bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def _is_minified(name: str) -> bool:
    lower = name.lower()
    return ".min." in lower or lower.endswith((".min.js", ".min.css"))


def _is_test_path(parts: tuple[str, ...], name: str) -> bool:
    if any(part.lower() in TESTS_DIR_NAMES for part in parts[:-1]):
        return True
    lower = name.lower()
    return (
        lower == "conftest.py"
        or lower.startswith("test_")
        or lower.endswith(("_test.py", "_tests.py"))
    )


def _docs_root_index(parts: tuple[str, ...]) -> int | None:
    for index, part in enumerate(parts[:-1]):
        if part.lower() in DOCS_ROOT_NAMES:
            return index
    return None


def _is_non_english_filename(name: str) -> bool:
    return bool(_TRANSLATED_NAME_RE.search(name))


def _classify(
    rel: PurePosixPath, spec: RepoSpec
) -> tuple[str | None, str | None]:
    """Return ``(section, skip_reason)`` for a repo-relative path."""
    parts = rel.parts
    name = rel.name
    suffix = rel.suffix.lower()

    if suffix not in TEXT_EXTENSIONS:
        return None, "unsupported_extension"
    if _is_minified(name):
        return None, "minified"
    if name.lower() in LOCK_FILE_NAMES:
        return None, "lock_file"

    if _is_test_path(parts, name):
        return ("tests", None) if spec.include_tests else (None, "tests_disabled")

    docs_index = _docs_root_index(parts)
    if spec.docs_subpath:
        sub = PurePosixPath(spec.docs_subpath)
        if rel == sub or sub in rel.parents:
            return ("docs", None) if spec.include_docs else (None, "docs_disabled")
        if docs_index is not None:
            root = parts[docs_index].lower()
            sub_root = sub.parts[0].lower()
            if root == sub_root:
                return None, "outside_docs_subpath"
            return ("docs", None) if spec.include_docs else (None, "docs_disabled")
        if suffix in {".md", ".rst"}:
            if _is_non_english_filename(name):
                return None, "non_english_doc"
            return ("docs", None) if spec.include_docs else (None, "docs_disabled")
        return "src", None

    if docs_index is not None:
        next_index = docs_index + 1
        if next_index < len(parts) and parts[next_index].lower() in LANG_CODES:
            if parts[next_index].lower() != "en":
                return None, "non_english_doc"
        return ("docs", None) if spec.include_docs else (None, "docs_disabled")

    if suffix in {".md", ".rst"}:
        if _is_non_english_filename(name):
            return None, "non_english_doc"
        return ("docs", None) if spec.include_docs else (None, "docs_disabled")

    return "src", None


def _read_text(path: Path, max_file_bytes: int) -> tuple[str | None, str | None, int]:
    try:
        size = path.stat().st_size
    except OSError:
        return None, "unreadable", 0
    if size == 0:
        return None, "empty", 0
    if size > max_file_bytes:
        return None, "too_large", size
    try:
        data = path.read_bytes()
    except OSError:
        return None, "unreadable", size
    if b"\x00" in data[:8192]:
        return None, "binary", size
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            return None, "non_utf8", size
    if not text.strip():
        return None, "empty", size
    return text, None, size


def _format_block(
    repo_name: str, rel_path: str, section: str, lines: Sequence[str]
) -> str:
    count = len(lines)
    width = max(4, len(str(count)))
    header = (
        f"=== FILE: {repo_name}/{rel_path} "
        f"[lines 1..{count} | section={section}] ==="
    )
    out = [header]
    for line_number, line in enumerate(lines, start=1):
        out.append(f"L{line_number:0{width}d}: {line}")
    return "\n".join(out) + "\n"


def _walk_repo(root: Path) -> tuple[list[str], list[tuple[str, str]]]:
    """Return ``(rel_paths, early_skips)`` for text-extension files."""
    rel_paths: list[str] = []
    early_skips: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in SKIP_DIRS
            and not d.startswith(".")
            and not fnmatch.fnmatch(d, "*.egg-info")
        )
        base = Path(dirpath)
        for filename in sorted(filenames):
            full = base / filename
            rel = full.relative_to(root).as_posix()
            suffix = full.suffix.lower()
            if suffix not in TEXT_EXTENSIONS:
                continue
            if full.is_symlink():
                early_skips.append((rel, "symlink"))
                continue
            if filename.lower() in LOCK_FILE_NAMES:
                early_skips.append((rel, "lock_file"))
                continue
            if _is_minified(filename):
                early_skips.append((rel, "minified"))
                continue
            rel_paths.append(rel)
    return rel_paths, early_skips


def _assemble(
    included: Sequence[_Candidate],
) -> tuple[str, list[PackedFile], int]:
    parts: list[str] = []
    files: list[PackedFile] = []
    char_cursor = 0
    token_cursor = 0
    for candidate in included:
        block = candidate.block
        files.append(
            PackedFile(
                repo=candidate.repo.name,
                rel_path=candidate.rel_path,
                section=candidate.section,
                line_count=candidate.line_count,
                char_start=char_cursor,
                char_end=char_cursor + len(block),
                token_offset=token_cursor,
                o200k_tokens=candidate.block_tokens,
                sha256=sha256_text(candidate.text),
                size_bytes=candidate.size_bytes,
            )
        )
        parts.append(block)
        char_cursor += len(block)
        token_cursor += candidate.block_tokens
    return "".join(parts), files, token_cursor


def _sections_stats(files: Sequence[PackedFile]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {
        "src": {"files": 0, "tokens": 0, "lines": 0},
        "docs": {"files": 0, "tokens": 0, "lines": 0},
        "tests": {"files": 0, "tokens": 0, "lines": 0},
    }
    for item in files:
        bucket = stats.setdefault(
            item.section, {"files": 0, "tokens": 0, "lines": 0}
        )
        bucket["files"] += 1
        bucket["tokens"] += item.o200k_tokens
        bucket["lines"] += item.line_count
    return stats


def pack_repos(
    repos: Iterable[RepoSpec],
    *,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    max_file_bytes: int = MAX_FILE_BYTES,
    safety_margin: int = SAFETY_MARGIN_TOKENS,
    git: bool = True,
) -> PackedStack:
    """Pack *repos* into one deterministic, line-numbered corpus."""
    if target_tokens < 1:
        raise PackError("target_tokens must be positive")
    resolved_specs = [spec.resolved() for spec in repos]
    if not resolved_specs:
        raise PackError("At least one RepoSpec is required")
    names = [spec.name for spec in resolved_specs]
    if len(set(names)) != len(names):
        raise PackError(f"Duplicate repo names: {names}")

    repo_infos: list[RepoInfo] = []
    for spec in resolved_specs:
        sha, dirty = _git_info(Path(spec.path)) if git else (None, None)
        repo_infos.append(
            RepoInfo(
                name=spec.name,
                path=str(spec.path),
                git_sha=sha,
                git_dirty=dirty,
                include_tests=spec.include_tests,
                include_docs=spec.include_docs,
                docs_subpath=spec.docs_subpath,
            )
        )
    info_by_name = {info.name: info for info in repo_infos}

    candidates: list[_Candidate] = []
    skipped: list[SkippedFile] = []
    for repo_index, spec in enumerate(resolved_specs):
        root = Path(spec.path)
        rel_paths, early_skips = _walk_repo(root)
        for rel, reason in early_skips:
            skipped.append(SkippedFile(repo=spec.name, rel_path=rel, reason=reason))
        for rel in rel_paths:
            rel_posix = PurePosixPath(rel)
            section, reason = _classify(rel_posix, spec)
            if section is None:
                skipped.append(
                    SkippedFile(
                        repo=spec.name, rel_path=rel, reason=reason or "skipped"
                    )
                )
                continue
            text, read_reason, size = _read_text(root / rel_posix, max_file_bytes)
            if text is None:
                skipped.append(
                    SkippedFile(
                        repo=spec.name,
                        rel_path=rel,
                        reason=read_reason or "unreadable",
                    )
                )
                continue
            lines = text.splitlines()
            if not lines:
                skipped.append(
                    SkippedFile(repo=spec.name, rel_path=rel, reason="empty")
                )
                continue
            block = _format_block(spec.name, rel, section, lines)
            candidates.append(
                _Candidate(
                    repo=spec,
                    repo_index=repo_index,
                    rel_path=rel,
                    section=section,
                    text=text,
                    line_count=len(lines),
                    block=block,
                    block_tokens=count_o200k_tokens(block),
                    size_bytes=size,
                )
            )

    candidates.sort(
        key=lambda c: (SECTION_ORDER[c.section], c.repo_index, c.rel_path)
    )

    included: list[_Candidate] = []
    budget_skips: set[tuple[str, str]] = set()
    token_cursor = 0
    for candidate in candidates:
        if candidate.section == "src":
            included.append(candidate)
            token_cursor += candidate.block_tokens
            continue
        if token_cursor + candidate.block_tokens + safety_margin <= target_tokens:
            included.append(candidate)
            token_cursor += candidate.block_tokens
        else:
            budget_skips.add((candidate.repo.name, candidate.rel_path))

    text, files, sum_file_tokens = _assemble(included)
    exact_tokens = count_o200k_tokens(text) if text else 0

    # BPE boundary effects can push the concatenated corpus a few tokens over
    # the block-sum budget. Drop optional files from the end until it fits.
    optional_positions = [
        index for index, candidate in enumerate(included) if candidate.section != "src"
    ]
    while exact_tokens > target_tokens and optional_positions:
        position = optional_positions.pop()
        dropped = included.pop(position)
        budget_skips.add((dropped.repo.name, dropped.rel_path))
        text, files, sum_file_tokens = _assemble(included)
        exact_tokens = count_o200k_tokens(text) if text else 0

    for candidate in candidates:
        key = (candidate.repo.name, candidate.rel_path)
        if key in budget_skips:
            skipped.append(
                SkippedFile(
                    repo=candidate.repo.name,
                    rel_path=candidate.rel_path,
                    reason="budget",
                )
            )

    for item in files:
        info = info_by_name[item.repo]
        info.files_packed += 1
        info.o200k_tokens += item.o200k_tokens
    for item in skipped:
        if item.repo in info_by_name:
            info_by_name[item.repo].files_skipped += 1

    manifest = StackManifest(
        target_tokens=target_tokens,
        o200k_tokens=exact_tokens,
        sum_file_tokens=sum_file_tokens,
        bpe_boundary_delta=exact_tokens - sum_file_tokens,
        within_budget=exact_tokens <= target_tokens,
        corpus_sha256=sha256_text(text),
        prompt_sha256=None,
        prompt_o200k_tokens=0,
        repos=repo_infos,
        files=files,
        skipped=skipped,
        sections=_sections_stats(files),
    )
    return PackedStack(text=text, manifest=manifest)


def iter_manifest_files(manifest: StackManifest) -> Iterable[PackedFile]:
    """Convenience iterator used by reports and tests."""
    return iter(manifest.files)


def manifest_digest(manifest: StackManifest) -> str:
    payload = json.dumps(manifest.to_dict(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
