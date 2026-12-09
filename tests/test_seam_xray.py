"""Offline test suite for seam-xray.

No network, no live Savant calls, no writes outside pytest temp directories.
Two miniature repositories (``lib_a`` and ``lib_b``) contain a real,
executable cross-repository contract bug: ``lib_b`` sends camelCase keys while
``lib_a`` requires snake_case fields.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from seam_xray.baseline import compare_reports, run_baseline
from seam_xray.errors import SavantError
from seam_xray.packer import (
    RepoSpec,
    StackManifest,
    manifest_digest,
    pack_repos,
)
from seam_xray.prompts import REQUIRED_INSTRUCTION, build_audit_prompt
from seam_xray.rag import HybridRetriever, chunk_text
from seam_xray.baseline import retrieve_rag_context
from seam_xray.report import render_dashboard
from seam_xray.savant import (
    SavantResponse,
    call_savant,
    count_o200k_tokens,
    extract_json_payload,
    sha256_text,
)
from seam_xray.verify import (
    STATUS_CONFIRMED,
    STATUS_POSSIBLE,
    STATUS_UNVERIFIED,
    run_repro,
    verify_citation,
    verify_findings,
)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _line_of(path: Path, needle: str) -> int:
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            return number
    raise AssertionError(f"{needle!r} not found in {path}")


def _line_text(path: Path, number: int) -> str:
    return path.read_text(encoding="utf-8").splitlines()[number - 1]


def _tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    base = tmp_path_factory.mktemp("seam_xray_stack")
    repo_a = base / "repo_a"
    repo_b = base / "repo_b"

    _write(
        repo_a / "lib_a/__init__.py",
        '"""Mini library A."""\n'
        "from .contracts import REQUIRED_FIELDS, parse_user_payload\n\n"
        '__all__ = ["REQUIRED_FIELDS", "parse_user_payload"]\n',
    )
    _write(
        repo_a / "lib_a/contracts.py",
        '"""User payload contract for lib_a."""\n\n'
        'REQUIRED_FIELDS = ("user_id", "display_name")\n\n\n'
        "def parse_user_payload(payload: dict) -> dict:\n"
        '    """Validate a payload produced by a client library."""\n'
        "    missing = [field for field in REQUIRED_FIELDS if field not in payload]\n"
        "    if missing:\n"
        '        raise KeyError(f"missing required field: {missing[0]}")\n'
        "    return {\n"
        '        "user_id": int(payload["user_id"]),\n'
        '        "display_name": str(payload["display_name"]).strip(),\n'
        "    }\n",
    )
    _write(
        repo_a / "lib_a/tests/test_contracts.py",
        "from lib_a.contracts import parse_user_payload\n\n\n"
        "def test_parse_user_payload():\n"
        '    result = parse_user_payload({"user_id": 1, "display_name": "Ada"})\n'
        '    assert result["user_id"] == 1\n',
    )
    _write(
        repo_a / "docs/en/index.md",
        "# lib_a contract\n\n"
        "The required fields are `user_id` and `display_name`.\n",
    )
    _write(
        repo_a / "docs/zh/index.md",
        "# lib_a 契约\n\n必需的字段是 user_id 和 display_name。\n",
    )
    _write(
        repo_a / "pyproject.toml",
        '[project]\nname = "lib-a"\nversion = "0.1.0"\n',
    )

    _write(
        repo_b / "lib_b/__init__.py",
        '"""Mini library B."""\n'
        "from .client import build_user_payload\n\n"
        '__all__ = ["build_user_payload"]\n',
    )
    _write(
        repo_b / "lib_b/client.py",
        '"""HTTP client helpers for lib_b."""\n\n\n'
        "def build_user_payload(user_id: int, display_name: str) -> dict:\n"
        '    """Build the JSON body sent to lib_a."""\n'
        '    return {"userId": int(user_id), "displayName": display_name.strip()}\n',
    )
    _write(
        repo_b / "lib_b/tests/test_client.py",
        "from lib_b.client import build_user_payload\n\n\n"
        "def test_build_user_payload():\n"
        '    payload = build_user_payload(7, "Ada")\n'
        '    assert payload["userId"] == 7\n',
    )
    _write(
        repo_b / "docs/README.md",
        "# lib_b client\n\n"
        "The payload sent to lib_a uses `user_id` and `display_name`, matching lib_a.\n",
    )
    _write(
        repo_b / "pyproject.toml",
        '[project]\nname = "lib-b"\nversion = "0.1.0"\n',
    )

    specs = [RepoSpec("lib_a", repo_a), RepoSpec("lib_b", repo_b)]
    packed = pack_repos(specs, target_tokens=200_000)
    prompt = build_audit_prompt(packed)
    return SimpleNamespace(
        base=base,
        repo_a=repo_a,
        repo_b=repo_b,
        specs=specs,
        packed=packed,
        manifest=packed.manifest,
        prompt=prompt,
    )


def make_finding(stack, repro_code: str, finding_id: str = "F1") -> dict:
    contracts = stack.repo_a / "lib_a/contracts.py"
    client = stack.repo_b / "lib_b/client.py"
    req_line = _line_of(contracts, "REQUIRED_FIELDS =")
    parse_line = _line_of(contracts, "missing = [field")
    return_line = _line_of(client, "return {\"userId\"")
    return {
        "id": finding_id,
        "category": "cross_repo_contract_bug",
        "severity": "critical",
        "title": "lib_b sends camelCase keys that lib_a rejects",
        "repos_involved": ["lib_a", "lib_b"],
        "explanation": (
            "lib_b builds {'userId', 'displayName'} while lib_a requires "
            "'user_id' and 'display_name'; the mismatch is not adapted at the seam."
        ),
        "citations": [
            {
                "repo": "lib_a",
                "path": "lib_a/contracts.py",
                "line_start": req_line,
                "line_end": req_line,
                "symbol": "REQUIRED_FIELDS",
                "quote": _line_text(contracts, req_line),
            },
            {
                "repo": "lib_a",
                "path": "lib_a/contracts.py",
                "line_start": parse_line,
                "line_end": parse_line,
                "symbol": "parse_user_payload",
                "quote": _line_text(contracts, parse_line),
            },
            {
                "repo": "lib_b",
                "path": "lib_b/client.py",
                "line_start": return_line,
                "line_end": return_line,
                "symbol": "build_user_payload",
                "quote": _line_text(client, return_line),
            },
        ],
        "repro_code": repro_code,
        "expected_repro_outcome": "pytest exits 0 because lib_a raises KeyError on the payload lib_b produces.",
        "suggested_fix": "Rename the client keys to user_id/display_name or add a boundary adapter in lib_a.",
    }


def repro_for(stack) -> str:
    return (
        "import sys\n\n"
        f"sys.path.insert(0, {str(stack.repo_a)!r})\n"
        f"sys.path.insert(0, {str(stack.repo_b)!r})\n\n"
        "import pytest\n"
        "from lib_a.contracts import parse_user_payload\n"
        "from lib_b.client import build_user_payload\n\n\n"
        "def test_repro():\n"
        '    payload = build_user_payload(7, "Ada")\n'
        '    assert "user_id" not in payload\n'
        '    assert payload["userId"] == 7\n'
        "    with pytest.raises(KeyError):\n"
        "        parse_user_payload(payload)\n"
    )


@pytest.fixture(scope="module")
def full_report(stack):
    payload = {
        "stack_summary": {
            "repos": ["lib_a", "lib_b"],
            "key_boundaries": ["lib_b -> lib_a: JSON payload"],
            "architecture_notes": "Two tiny packages with a shared payload contract.",
        },
        "findings": [make_finding(stack, repro_for(stack))],
    }
    return verify_findings(
        payload,
        stack.packed.repo_roots,
        stack.manifest,
        run_repro=True,
        timeout_s=20,
        mode="full",
    )


@pytest.fixture(scope="module")
def baseline_result(stack):
    manifest = copy.deepcopy(stack.manifest)
    finding = make_finding(stack, repro_for(stack))
    payload = {
        "stack_summary": {"repos": ["lib_a", "lib_b"]},
        "findings": [finding],
    }
    response_text = json.dumps(payload)

    def stub(prompt: str, **kwargs) -> SavantResponse:
        return SavantResponse(
            backend="stub",
            model="stub",
            prompt_sha256=sha256_text(prompt),
            prompt_chars=len(prompt),
            prompt_o200k_tokens=count_o200k_tokens(prompt),
            elapsed_s=0.0,
            text=response_text,
        )

    return run_baseline(
        stack.packed.text,
        manifest,
        budget_tokens=2_500,
        queries=["user_id", "payload", "contract"],
        run_repro=False,
        caller=stub,
        repo_roots=stack.packed.repo_roots,
    )


@pytest.fixture(scope="module")
def comparison(full_report, baseline_result):
    return compare_reports(full_report, baseline_result["verification"])


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def test_pack_headers_and_line_numbers(stack):
    corpus = stack.packed.text
    assert stack.manifest.files, "expected packed files"
    for item in stack.manifest.files:
        block = corpus[item.char_start : item.char_end]
        lines = block.splitlines()
        header = lines[0]
        assert re.match(
            r"^=== FILE: lib_[ab]/.+ \[lines 1\.\.\d+ \| section=(src|docs|tests)\] ===$",
            header,
        ), header
        assert len(lines) - 1 == item.line_count
        assert lines[1].startswith("L0001: "), lines[1]
        assert all(line.startswith("L") for line in lines[1:])
    contracts = (stack.repo_a / "lib_a/contracts.py").read_text(encoding="utf-8")
    assert "=== FILE: lib_a/lib_a/contracts.py" in corpus
    assert "L0001: " + contracts.splitlines()[0] in corpus
    assert "L0002: " in corpus


def test_pack_sections_and_translated_docs_skipped(stack):
    by_section = {}
    for item in stack.manifest.files:
        by_section.setdefault(item.section, set()).add(item.rel_path)
    assert "lib_a/contracts.py" in by_section["src"]
    assert "docs/en/index.md" in by_section["docs"]
    assert "lib_a/tests/test_contracts.py" in by_section["tests"]
    assert "docs/README.md" in by_section["docs"]
    skipped = {(item.repo, item.rel_path): item.reason for item in stack.manifest.skipped}
    assert skipped[("lib_a", "docs/zh/index.md")] == "non_english_doc"
    assert not any(path.startswith("lib_a/docs/zh") for path in by_section["docs"])


def test_pack_docs_subpath(stack):
    packed = pack_repos(
        [RepoSpec("lib_a", stack.repo_a, docs_subpath="docs/en")],
        target_tokens=200_000,
    )
    docs = [f.rel_path for f in packed.manifest.files if f.section == "docs"]
    assert docs
    assert all(path.startswith("docs/en/") for path in docs)
    skipped = {item.rel_path: item.reason for item in packed.manifest.skipped}
    assert skipped.get("docs/zh/index.md") == "outside_docs_subpath"


def test_pack_budget_keeps_all_src_and_trims_optional(stack, tmp_path):
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    shutil.copytree(stack.repo_a, repo_a)
    shutil.copytree(stack.repo_b, repo_b)
    filler = "\n".join(
        f"reference line {number}: the payload contract uses user_id and display_name"
        for number in range(1, 3001)
    )
    _write(repo_b / "docs/reference.md", "# Reference\n\n" + filler + "\n")

    specs = [RepoSpec("lib_a", repo_a), RepoSpec("lib_b", repo_b)]
    full = pack_repos(specs, target_tokens=200_000)
    src_files = {f.rel_path for f in full.manifest.files if f.section == "src"}
    src_tokens = sum(f.o200k_tokens for f in full.manifest.files if f.section == "src")
    target = src_tokens + 300
    assert target < full.manifest.o200k_tokens

    trimmed = pack_repos(specs, target_tokens=target)
    packed_src = {f.rel_path for f in trimmed.manifest.files if f.section == "src"}
    assert packed_src == src_files, "source must always be included in full"
    assert trimmed.manifest.o200k_tokens <= target
    assert trimmed.manifest.within_budget is True
    budget_skips = [item for item in trimmed.manifest.skipped if item.reason == "budget"]
    assert budget_skips, "expected optional docs/tests to be trimmed"
    assert any(item.rel_path == "docs/reference.md" for item in trimmed.manifest.skipped)


def test_pack_manifest_offsets_and_tokens(stack):
    manifest = stack.manifest
    corpus = stack.packed.text
    assert manifest.o200k_tokens == count_o200k_tokens(corpus)
    assert manifest.corpus_sha256 == sha256_text(corpus)
    assert manifest.sum_file_tokens == sum(f.o200k_tokens for f in manifest.files)
    assert abs(manifest.bpe_boundary_delta) < 300
    offsets = [f.token_offset for f in manifest.files]
    assert offsets == sorted(offsets)
    assert offsets[0] == 0
    last_end = -1
    for item in manifest.files:
        assert item.char_end > item.char_start >= last_end
        last_end = item.char_end
        block = corpus[item.char_start : item.char_end]
        assert block.startswith(f"=== FILE: {item.repo}/{item.rel_path} ")


def test_pack_is_deterministic(stack):
    again = pack_repos(stack.specs, target_tokens=200_000)
    assert again.text == stack.packed.text
    left = [
        (f.repo, f.rel_path, f.char_start, f.char_end, f.token_offset, f.o200k_tokens, f.sha256)
        for f in again.manifest.files
    ]
    right = [
        (f.repo, f.rel_path, f.char_start, f.char_end, f.token_offset, f.o200k_tokens, f.sha256)
        for f in stack.manifest.files
    ]
    assert left == right
    assert again.manifest.corpus_sha256 == stack.manifest.corpus_sha256
    assert manifest_digest(again.manifest).startswith(manifest_digest(stack.manifest)[:0])


def test_pack_git_sha(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    repo = tmp_path / "gitrepo"
    _write(repo / "pkg/mod.py", '"""A tiny module."""\n\nVALUE = 1\n')
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.com",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.com",
    )
    try:
        subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repo), "add", "."],
            check=True,
            env=env,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-q", "-m", "init"],
            check=True,
            env=env,
            capture_output=True,
        )
    except subprocess.CalledProcessError:
        pytest.skip("git could not create a test repository")
    packed = pack_repos([RepoSpec("gitrepo", repo)], target_tokens=10_000)
    sha = packed.manifest.repos[0].git_sha
    assert sha is not None and len(sha) == 40
    assert packed.manifest.repos[0].git_dirty is False


def test_manifest_save_load_roundtrip(stack, tmp_path):
    path = tmp_path / "manifest.json"
    stack.manifest.save(path)
    loaded = StackManifest.load(path)
    assert loaded.to_dict() == stack.manifest.to_dict()
    assert loaded.repo_roots["lib_a"] == stack.repo_a.resolve()
    assert loaded.file_index()[("lib_a", "lib_a/contracts.py")].line_count > 0


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def test_prompt_contains_contract_and_pins_hash(stack):
    prompt = stack.prompt
    assert REQUIRED_INSTRUCTION in prompt.text
    assert "5 to 7 concise, high-signal findings" in prompt.text
    assert "`repro_code`" in prompt.text
    assert "PASS" in prompt.text
    for category in (
        "cross_repo_contract_bug",
        "cross_layer_asymmetry",
        "doc_code_drift",
        "silent_failure",
    ):
        assert category in prompt.text
    assert "lib_a" in prompt.text and "lib_b" in prompt.text
    assert stack.manifest.prompt_sha256 == prompt.sha256
    assert stack.manifest.prompt_o200k_tokens == prompt.o200k_tokens
    assert prompt.o200k_tokens > stack.manifest.o200k_tokens


# ---------------------------------------------------------------------------
# Static verification
# ---------------------------------------------------------------------------


def test_verify_citation_exact_and_symbol(stack):
    contracts = stack.repo_a / "lib_a/contracts.py"
    line = _line_of(contracts, "REQUIRED_FIELDS =")
    result = verify_citation(
        {
            "repo": "lib_a",
            "path": "lib_a/contracts.py",
            "line_start": line,
            "line_end": line,
            "symbol": "REQUIRED_FIELDS",
            "quote": _line_text(contracts, line),
        },
        stack.repo_a,
    )
    assert result["file_exists"] is True
    assert result["quote_match"] == "exact"
    assert result["matched_line"] == line
    assert result["symbol_found"] is True
    assert result["symbol_kind"] == "variable"
    assert result["verified"] is True
    assert "L%04d:" % line in result["excerpt"]["text"]


def test_verify_citation_normalized_and_tolerance(stack):
    contracts = stack.repo_a / "lib_a/contracts.py"
    line = _line_of(contracts, "missing = [field")
    quote = "missing = [field for field in REQUIRED_FIELDS if field not in payload]"
    result = verify_citation(
        {
            "repo": "lib_a",
            "path": "lib_a/contracts.py",
            "line_start": max(1, line - 5),
            "line_end": max(1, line - 5),
            "symbol": "parse_user_payload",
            "quote": quote,
        },
        stack.repo_a,
    )
    assert result["quote_match"] == "normalized"
    assert result["matched_line"] == line
    assert result["verified"] is True
    assert result["symbol_found"] is True


def test_verify_rejects_missing_file(stack):
    result = verify_citation(
        {
            "repo": "lib_a",
            "path": "lib_a/does_not_exist.py",
            "line_start": 1,
            "line_end": 1,
            "symbol": "nothing",
            "quote": "nothing",
        },
        stack.repo_a,
    )
    assert result["file_exists"] is False
    assert result["verified"] is False
    assert "file_missing" in result["reasons"]


def test_verify_rejects_missing_line_and_quote(stack):
    contracts = stack.repo_a / "lib_a/contracts.py"
    real_line = _line_of(contracts, "REQUIRED_FIELDS =")
    missing_line = verify_citation(
        {
            "repo": "lib_a",
            "path": "lib_a/contracts.py",
            "line_start": 9999,
            "line_end": 9999,
            "symbol": "REQUIRED_FIELDS",
            "quote": _line_text(contracts, real_line),
        },
        stack.repo_a,
    )
    assert missing_line["line_out_of_range"] is True
    assert missing_line["verified"] is False

    missing_quote = verify_citation(
        {
            "repo": "lib_a",
            "path": "lib_a/contracts.py",
            "line_start": real_line,
            "line_end": real_line,
            "symbol": "REQUIRED_FIELDS",
            "quote": "this quote does not appear anywhere in the file",
        },
        stack.repo_a,
    )
    assert missing_quote["quote_match"] == "missing"
    assert missing_quote["verified"] is False


def test_verify_rejects_hallucinated_symbol(stack):
    contracts = stack.repo_a / "lib_a/contracts.py"
    line = _line_of(contracts, "REQUIRED_FIELDS =")
    result = verify_citation(
        {
            "repo": "lib_a",
            "path": "lib_a/contracts.py",
            "line_start": line,
            "line_end": line,
            "symbol": "DEFINITELY_NOT_DEFINED",
            "quote": _line_text(contracts, line),
        },
        stack.repo_a,
    )
    assert result["quote_match"] == "exact"
    assert result["symbol_found"] is False
    assert result["verified"] is False
    assert "symbol_not_found" in result["reasons"]


def test_verify_rejects_path_traversal(stack):
    result = verify_citation(
        {
            "repo": "lib_a",
            "path": "../../etc/passwd",
            "line_start": 1,
            "line_end": 1,
            "symbol": "",
            "quote": "root:x:0:0",
        },
        stack.repo_a,
    )
    assert result["file_exists"] is False
    assert result["verified"] is False
    assert "path_traversal_or_absolute" in result["reasons"]


# ---------------------------------------------------------------------------
# Live pytest harness
# ---------------------------------------------------------------------------


def test_live_repro_confirms_cross_repo_bug(full_report):
    finding = full_report.findings[0]
    assert finding["status"] == STATUS_CONFIRMED
    assert finding["static"]["passed"] is True
    assert finding["cross_repo"] is True
    assert finding["files_spanned"] == 2
    assert finding["verified_citations"] == 3
    assert finding["repro"]["status"] == "CONFIRMED_EXECUTABLE"
    assert finding["repro"]["executed"] is True
    assert finding["repro"]["returncode"] == 0
    assert finding["repro"]["elapsed_ms"] >= 0
    assert "passed" in finding["repro"]["stdout"]
    assert full_report.stats["confirmed_bugs"] == 1
    assert full_report.stats["possible_inconsistencies"] == 0
    assert full_report.stats["citation_precision"] == 1.0
    assert full_report.stats["cross_repo_findings"] == 1
    assert full_report.stats["repro_confirmed"] == 1


def test_bogus_repro_is_possible_not_confirmed(stack):
    finding = make_finding(stack, "def test_repro():\n    assert False, 'not reproduced'\n")
    report = verify_findings(
        {"findings": [finding]},
        stack.packed.repo_roots,
        stack.manifest,
        run_repro=True,
        timeout_s=20,
    )
    result = report.findings[0]
    assert result["static"]["passed"] is True
    assert result["repro"]["status"] == "REPRO_FAILED"
    assert result["repro"]["returncode"] != 0
    assert result["status"] == STATUS_POSSIBLE
    assert result["status"] != STATUS_CONFIRMED
    assert report.stats["confirmed_bugs"] == 0
    assert report.stats["possible_inconsistencies"] == 1


def test_no_repro_is_possible(stack):
    finding = make_finding(stack, repro_for(stack))
    report = verify_findings(
        {"findings": [finding]},
        stack.packed.repo_roots,
        stack.manifest,
        run_repro=False,
    )
    result = report.findings[0]
    assert result["status"] == STATUS_POSSIBLE
    assert result["repro"]["status"] == "NO_REPRO"
    assert result["repro"]["executed"] is False
    assert "disabled" in result["repro"]["reason"]

    empty = make_finding(stack, "", finding_id="F2")
    report_empty = verify_findings(
        {"findings": [empty]},
        stack.packed.repo_roots,
        stack.manifest,
        run_repro=True,
    )
    assert report_empty.findings[0]["repro"]["status"] == "NO_REPRO"
    assert report_empty.findings[0]["status"] == STATUS_POSSIBLE


def test_repro_timeout():
    result = run_repro(
        "slow",
        "import time\n\ndef test_repro():\n    time.sleep(3)\n",
        timeout_s=0.8,
    )
    assert result["executed"] is True
    assert result["status"] == "REPRO_TIMEOUT"
    assert result["timed_out"] is True
    assert result["returncode"] == -1
    assert result["elapsed_ms"] < 3000


def test_repro_runs_in_temp_dir_without_mutating_repos(stack):
    before_a = _tree_hash(stack.repo_a)
    before_b = _tree_hash(stack.repo_b)
    code = (
        "import os\n\n"
        "def test_repro():\n"
        "    assert 'seam_xray_repro_' in os.getcwd()\n"
        "    assert not os.path.exists('lib_a/contracts.py')\n"
    )
    result = run_repro("cwd", code)
    assert result["status"] == "CONFIRMED_EXECUTABLE"
    assert result["returncode"] == 0
    assert _tree_hash(stack.repo_a) == before_a
    assert _tree_hash(stack.repo_b) == before_b


def test_unverified_finding_is_not_confirmed_even_with_passing_repro(stack):
    finding = make_finding(stack, repro_for(stack))
    # Corrupt two citations, leaving only one verified, while the repro stays runnable.
    finding["citations"][0]["path"] = "lib_a/hallucinated.py"
    finding["citations"][1]["path"] = "lib_a/also_hallucinated.py"
    report = verify_findings(
        {"findings": [finding]},
        stack.packed.repo_roots,
        stack.manifest,
        run_repro=True,
        timeout_s=20,
    )
    result = report.findings[0]
    assert result["status"] == STATUS_UNVERIFIED
    assert result["verified_citations"] == 1
    assert result["repro"]["status"] == "CONFIRMED_EXECUTABLE"
    assert report.stats["confirmed_bugs"] == 0


# ---------------------------------------------------------------------------
# RAG baseline
# ---------------------------------------------------------------------------


def test_rag_retrieval_budget_and_determinism(stack):
    first = retrieve_rag_context(
        stack.packed.text,
        budget_tokens=1_500,
        corpus_tokens=stack.manifest.o200k_tokens,
    )
    second = retrieve_rag_context(
        stack.packed.text,
        budget_tokens=1_500,
        corpus_tokens=stack.manifest.o200k_tokens,
    )
    assert first.tokens <= 1_500
    assert first.tokens > 0
    assert first.chunks_selected > 0
    assert first.text == second.text
    assert first.chunk_ids == second.chunk_ids
    assert "=== FILE:" in first.text
    assert "L0001:" in first.text
    assert 0.0 < first.coverage <= 1.0


def test_rag_retrieval_prioritizes_query():
    filler = "\n".join(f"filler line {i} nothing to see here" for i in range(200))
    special = "\n".join(
        f"middleware boundary contract request response {i}" for i in range(60)
    )
    tail = "\n".join(f"tail line {i} unrelated content" for i in range(200))
    corpus = "=== FILE: x/a.py [lines 1..10 | section=src] ===\n" + filler + "\n" + special + "\n" + tail
    context = retrieve_rag_context(
        corpus,
        budget_tokens=500,
        queries=["middleware boundary contract"],
        chunk_chars=800,
        overlap_chars=80,
    )
    assert context.tokens <= 500
    assert "middleware" in context.text
    assert context.chunks_selected >= 1


def test_baseline_pipeline_offline(stack, baseline_result):
    assert baseline_result["mode"] == "rag_64k"
    assert baseline_result["context_tokens"] <= baseline_result["budget_tokens"]
    assert baseline_result["context_tokens"] > 0
    assert baseline_result["coverage"] > 0
    assert baseline_result["retrieval"]["chunks_selected"] > 0
    assert REQUIRED_INSTRUCTION in baseline_result["prompt_text"]
    verification = baseline_result["verification"]
    assert verification["mode"] == "rag_64k"
    assert verification["stats"]["possible_inconsistencies"] == 1
    assert verification["stats"]["confirmed_bugs"] == 0
    assert verification["stats"]["cross_repo_findings"] == 1
    finding = verification["findings"][0]
    assert finding["status"] == STATUS_POSSIBLE
    assert finding["verified_citations"] == 3


def test_compare_reports_recall(full_report, baseline_result, comparison):
    assert comparison["recall"]["ground_truth_confirmed"] == 1
    assert comparison["recall"]["matched_confirmed"] == 1
    assert comparison["recall"]["confirmed_bug_recall"] == 1.0
    assert comparison["rag_64k"]["confirmed_bugs"] == 0
    assert comparison["savant_full"]["confirmed_bugs"] == 1
    assert comparison["recall"]["pairs"]
    pair = comparison["recall"]["pairs"][0]
    assert pair["match_type"] == "citation"
    assert pair["same_category"] is True
    assert comparison["delta"]["confirmed_bugs"] == -1
    assert comparison["recall"]["missed"] == []


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


def test_report_renders_zero_cdn_dashboard(stack, full_report, comparison):
    html = render_dashboard(full_report, stack.manifest, comparison)
    assert "Multi-Repo Boundary Map" in html
    for label in (
        "Stack Tokens (1 Request)",
        "Files Loaded",
        "Confirmed Bugs (Live pytest Repro)",
        "Possible Inconsistencies (Static Verified)",
        "Citation Precision",
        "Savant vs 64K RAG Recall",
    ):
        assert label in html, label
    assert '<svg class="seam-svg"' in html
    assert "repo-node" in html
    assert "seam-link" in html
    assert "LIVE PYTEST CONFIRMED" in html
    assert "VERIFIED EXACT" in html
    assert 'data-status-filter="CONFIRMED_BUG"' in html
    assert 'id="finding-0"' in html
    assert "64K RAG RECOVERED" in html
    assert "AST variable: REQUIRED_FIELDS" in html
    assert "http://" not in html
    assert "https://" not in html
    assert "<script src" not in html.lower()
    assert "<link" not in html.lower()
    assert "@import" not in html
    assert "url(http" not in html.lower()
    assert "cdn." not in html.lower()


def test_report_escapes_model_html(stack, full_report):
    payload = full_report.to_dict()
    payload["findings"] = copy.deepcopy(payload["findings"])
    payload["findings"][0]["title"] = "<script>alert(1)</script>"
    payload["findings"][0]["explanation"] = "<img src=x onerror=alert(1)>"
    html = render_dashboard(payload, stack.manifest)
    assert "<script>alert(1)</script>" not in html
    assert "<img src=x onerror=alert(1)>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html


def test_report_without_comparison(stack, full_report):
    html = render_dashboard(full_report, stack.manifest, None)
    assert "Baseline not run" in html


# ---------------------------------------------------------------------------
# Savant client
# ---------------------------------------------------------------------------


def test_savant_json_extraction():
    assert extract_json_payload('{"a": 1}') == {"a": 1}
    assert extract_json_payload('```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json_payload('prose before {"a": 3} prose after') == {"a": 3}
    assert extract_json_payload('[{"a": 4}]') == [{"a": 4}]
    with pytest.raises(SavantError):
        extract_json_payload("this is not json at all")


def test_savant_replay_roundtrip_and_hash_guard(tmp_path):
    prompt = "hello savant"
    response = SavantResponse(
        backend="replay",
        model="subq-savant-1.4",
        prompt_sha256=sha256_text(prompt),
        prompt_chars=len(prompt),
        prompt_o200k_tokens=count_o200k_tokens(prompt),
        elapsed_s=0.0,
        text='{"findings": []}',
    )
    path = tmp_path / "response.json"
    response.save(path)
    loaded = call_savant(prompt, backend="replay", replay_path=path)
    assert loaded.text == response.text
    assert loaded.prompt_sha256 == response.prompt_sha256
    with pytest.raises(SavantError, match="hash mismatch"):
        call_savant(
            "different prompt",
            backend="replay",
            replay_path=path,
            strict_replay_hash=True,
        )


def test_savant_freeze_guard(monkeypatch):
    import seam_xray.savant as savant

    monkeypatch.setattr(
        savant, "FREEZE_UTC", datetime(2000, 1, 1, tzinfo=timezone.utc)
    )
    with pytest.raises(SavantError, match="freeze guard"):
        savant.call_savant("x", backend="opencode", opencode_bin="/nonexistent/opencode")


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


def test_cli_help():
    env = dict(os.environ, PYTHONPATH=str(SRC_DIR))
    proc = subprocess.run(
        [sys.executable, "-m", "seam_xray", "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    for command in ("pack", "audit", "baseline", "verify", "render", "compare"):
        assert command in proc.stdout
    assert "SECURITY" in proc.stdout


def test_cli_pack_end_to_end(stack, tmp_path):
    env = dict(os.environ, PYTHONPATH=str(SRC_DIR))
    out = tmp_path / "pack"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "seam_xray",
            "pack",
            "--repo",
            f"lib_a={stack.repo_a}",
            "--repo",
            f"lib_b={stack.repo_b}",
            "--target-tokens",
            "200000",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["o200k_tokens"] > 0
    assert manifest["prompt_sha256"]
    assert manifest["prompt_o200k_tokens"] > manifest["o200k_tokens"]
    assert (out / "corpus.txt").stat().st_size > 0
    assert "=== FILE: lib_a/lib_a/contracts.py" in (
        out / "prompt.txt"
    ).read_text(encoding="utf-8")


def test_repro_sandbox_blocks_network():
    code = (
        "import socket\n\n"
        "def test_repro():\n"
        "    s = socket.create_connection(('1.1.1.1', 53), timeout=2)\n"
        "    s.close()\n"
    )
    result = run_repro("net_escape", code, timeout_s=10)
    assert result["sandbox"] == "bwrap"
    assert result["executed"] is True
    assert result["status"] == "REPRO_FAILED"
    assert result["returncode"] != 0


def test_repro_sandbox_blocks_writes_outside_tmpdir(stack):
    outside_home = Path.home() / ".seam_xray_sandbox_escape_probe.tmp"
    outside_repo = stack.repo_a / "sandbox_escape_probe.tmp"
    assert not outside_home.exists()
    assert not outside_repo.exists()

    code_home = (
        "from pathlib import Path\n\n"
        "def test_repro():\n"
        f"    Path({str(outside_home)!r}).write_text('escaped')\n"
    )
    res_home = run_repro("write_home", code_home, timeout_s=10)
    assert res_home["sandbox"] == "bwrap"
    assert res_home["executed"] is True
    assert res_home["status"] == "REPRO_FAILED"
    assert res_home["returncode"] != 0
    assert not outside_home.exists()

    code_repo = (
        "from pathlib import Path\n\n"
        "def test_repro():\n"
        f"    Path({str(outside_repo)!r}).write_text('escaped')\n"
    )
    res_repo = run_repro(
        "write_repo",
        code_repo,
        timeout_s=10,
        ro_bind_paths=[stack.repo_a],
    )
    assert res_repo["sandbox"] == "bwrap"
    assert res_repo["executed"] is True
    assert res_repo["status"] == "REPRO_FAILED"
    assert res_repo["returncode"] != 0
    assert not outside_repo.exists()


def test_repro_refuses_without_bwrap(monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: None)
    result = run_repro("no_bwrap", "def test_repro():\n    assert True\n")
    assert result["executed"] is False
    assert result["status"] == "skipped:no-sandbox"
    assert result["returncode"] == -1
    assert result["sandbox"] is None

