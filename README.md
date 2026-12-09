# seam-xray

**Whole-stack multi-repository boundary auditor with offline `bubblewrap` live `pytest` verification.**
Pack an entire multi-repository software stack (`FastAPI + Starlette + Pydantic`, line-numbered source + English docs) into **one SubQ Savant 1.4 request**, surface cross-library contract mismatches, cross-layer asymmetries, and doc-vs-code drift, mechanically verify every cited `repo/path:line` and Python AST symbol against the real repositories, and execute every candidate reproduction inside an **offline read-only `bubblewrap` (`bwrap`) sandbox** to separate live-confirmed bugs from static-only inconsistencies.

> **Live interactive dashboard:** [https://shiran-yu.github.io/seam-xray/](https://shiran-yu.github.io/seam-xray/) · Offline copy: [`docs/index.html`](docs/index.html) (zero server, zero CDN, zero API key).

```text
pack (3 repos, 835 files, 1.65M tok) → audit (1 Savant request) → verify (AST + offline bwrap pytest) → render (SVG boundary map)
                                              └→ baseline (64K BM25+TF-IDF RAG, same model & verifier) → compare
```

## Why this requires a 4M-token single request

Cross-library defects live on the **seams** where neither repository looks broken on its own: `FastAPI` relies on a `Starlette` middleware whose nested state mutation leaks back into the outer responder; `FastAPI` overrides `Starlette`'s `StaticFiles` and drops the `Allow` header on HTTP 405; `FastAPI` validates `max_body_size >= 0` while `Starlette` silently accepts `-1`; `FastAPI`'s docs recommend `httpx` and Pydantic 1.x while pinned `Starlette 1.10.0` migrates to `httpx2` and `FastAPI 0.166.0` requires `pydantic>=2.9.0`.

Single-repo search cannot see across repository boundaries, and 64K retrieval fragments 835 files into isolated snippets so the model cannot ground both sides of a seam. Loading all three pinned repositories together in one SubQ Savant 1.4 request lets attention read callers, callees, and documentation simultaneously — then deterministic AST checks and sandboxed `pytest` prove what actually executes.

## Measured Results — Pinned Python Web Stack (`FastAPI 0.166.0` + `Starlette 1.10.0` + `Pydantic 2.14.4`)

Flagship public OSS stack (MIT / BSD-3-Clause), checked out at the **exact release tags** matching the installed packages in `.venv`:
- `fastapi/fastapi` (`0.166.0`, commit `23f37aecf66e`, MIT): 639 files · 810,452 tokens
- `encode/starlette` (`1.10.0`, commit `8aa828ceaff7`, BSD-3-Clause): 73 files · 140,896 tokens
- `pydantic/pydantic` (`v2.14.4`, commit `1642a8161717`, MIT): 123 files · 698,587 tokens
- **Total packed in ONE request:** **835 files** (all 246 library source files + 589 English docs) = **1,651,780 `o200k` tokens** (`1,743,003` Savant input tokens).

Controlled ablation: **exact same model (`opencode/subq-savant-1.4-free#low`), exact same audit prompt, exact same two-stage AST + `bwrap` `pytest` verifier** — comparing the full 1.65M-token stack against 64K BM25 + TF-IDF chunk retrieval (38 of 1,061 chunks = 3.75% of the stack).

| Metric | SubQ Savant 1.4 (Full Stack, 1 Request) | Controlled 64K RAG Baseline (Same Model) |
|---|---:|---:|
| Context tokens | **1,651,780** (`1,743,003` Savant · 835 files) | 63,698 (38 / 1,061 chunks · 3.75% of stack) |
| **Confirmed bugs (live `bwrap` `pytest` exit 0 + verified citations)** | **4** | **0** |
| Possible inconsistencies (static AST + quote verified) | **3** | **0** |
| Unverified findings (rejected by citation verifier) | **0** | **5 / 5** |
| **Citation precision (file + line + verbatim quote)** | **100.0% (18 / 18 exact)** | **10.0% (1 / 10)** |
| **Python AST symbol verification** | **100.0% (14 / 14)** | — |
| Cross-repo findings verified | **6** | **0** |
| **Confirmed-bug recall** | **100.0% (4 / 4)** | **0.0% (0 / 4)** |
| **Static-verified finding recall** | **100.0% (7 / 7)** | **0.0% (0 / 7)** |

### Verified Findings on Pinned `FastAPI 0.166.0` + `Starlette 1.10.0` + `Pydantic 2.14.4`

Strict wording discipline: **only findings with a passing live reproduction in the offline `bwrap` sandbox on the pinned released versions are labelled `CONFIRMED_BUG`.** All statically verified findings without a passing live repro are labelled `POSSIBLE_INCONSISTENCY` (never "bugs"). Full citations, repro scripts, and captured `pytest` output live in [`examples/fastapi-stack/verification.json`](examples/fastapi-stack/verification.json) and [`docs/index.html`](docs/index.html).

| ID | Status | Repos | Token Span | Summary | Live `bwrap` `pytest` |
|---|---|---|---|---|---|
| `F2` | **`CONFIRMED_BUG`** | `fastapi`, `starlette` | 214,257 | Nested `RequestBodyLimitMiddleware` mutates outer responder's `max_body_size` (10 → 100) without restoring it; outer app reads 12 bytes past its 10-byte limit and returns HTTP 200 | Exit 0 (`152 ms`) |
| `F3` | **`CONFIRMED_BUG`** | `fastapi`, `starlette` | 374,805 | `FastAPI(max_body_size=-1)` raises `ValueError` while `Starlette(max_body_size=-1)` accepts `-1` despite non-negative contract | Exit 0 (`244 ms`) |
| `F6` | **`CONFIRMED_BUG`** | `fastapi`, `starlette` | 256,852 | Starlette `StaticFiles` returns an `Allow` header on HTTP 405; FastAPI `_FrontendStaticFiles` omits `Allow` (`headers=None`) | Exit 0 (`245 ms`) |
| `F7` | **`CONFIRMED_BUG`** | `fastapi` (docs ↔ src) | 1,503,638 | Behind-a-proxy docs deprecate `FastAPI(root_path=...)`, but linked `docs_src` example still calls it and emits `FastAPIDeprecationWarning` | Exit 0 (`258 ms`) |
| `F1` | `POSSIBLE_INCONSISTENCY` | `fastapi`, `pydantic` | 598,853 | `AliasPath` validation alias handling between `request_params_to_args` / `_get_param_aliases` and Pydantic's non-frozen `AliasPath` | Static verified (3/3 exact; repro failed) |
| `F4` | `POSSIBLE_INCONSISTENCY` | `fastapi`, `starlette` | 1,082,780 | FastAPI testing docs recommend `httpx` while Starlette 1.10 `TestClient` migrates to `httpx2` and deprecates `httpx` | Static verified (2/2 exact; doc-only) |
| `F5` | `POSSIBLE_INCONSISTENCY` | `fastapi`, `pydantic` | 1,062,357 | FastAPI version docs mention Pydantic 1.x compatibility while `pyproject.toml` requires `pydantic>=2.9.0` | Static verified (3/3 exact; doc-only) |

## Offline `bubblewrap` Sandbox Security

Model-generated `repro_code` is **never** executed bare on the host:

- Every live reproduction runs inside Linux `bubblewrap` (`bwrap`) with:
  ```text
  bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --tmpfs $HOME/.ssh \
        --bind <repro_tmpdir> <repro_tmpdir> --unshare-all --die-with-parent --new-session
  ```
- **Offline:** `--unshare-all` unshares the network namespace; outbound connections fail immediately.
- **Read-only host:** `--ro-bind / /` prevents writes anywhere outside the ephemeral repro directory, and `$HOME/.ssh` is masked by an empty `tmpfs`.
- **Fail-closed:** if `bwrap` is absent from `PATH`, `run_repro` refuses execution and records `status="skipped:no-sandbox"` (never falling back to unsandboxed host execution). A hard 20-second timeout bounds every test.
- Verified directly in `tests/test_seam_xray.py` (`test_repro_sandbox_blocks_network`, `test_repro_sandbox_blocks_writes_outside_tmpdir`, `test_repro_refuses_without_bwrap`). Use `--no-repro` to run Stage 1 static AST/quote verification only.

## How It Uses SubQ Savant

1. **Line-Numbered Multi-Repo Packer (`packer.py`):** Packs 1–N local git repositories with explicit `L0001:` prefixes and pinned git SHAs, prioritizing library source, English docs, and tests to fit a target token budget.
2. **Corpus-First Audit Prompt (`prompts.py`, `savant.py`):** Places the entire multi-repo corpus before the JSON schema and `repro_code` contract in **one** SubQ Savant request (`--backend opencode` zero-key `opencode/subq-savant-1.4-free#low`, `--backend subq-api` with `SUBQ_API_KEY`, or `--backend replay` offline).
3. **Two-Stage Mechanical Verifier (`verify.py`):** Stage 1 checks file existence, ±10-line verbatim quote match, and Python `ast.parse` symbol presence; Stage 2 executes `repro_code` inside the offline `bwrap` sandbox.
4. **Controlled 64K RAG Ablation (`baseline.py`) & Dashboard (`report.py`):** Evaluates 64K BM25 + TF-IDF retrieval with the same model and verifier, and renders a zero-CDN interactive **Multi-Repo Boundary Map** SVG dashboard.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# Run full offline test suite (36 tests, including bwrap network/write-isolation tests)
pytest -q

# Inspect the committed offline FastAPI + Starlette + Pydantic dashboard (zero API cost)
open docs/index.html

# Audit any 1..N local repositories
seam-xray pack --repo app=./my-app --repo sdk=./my-sdk --target-tokens 1650000 --out runs/stack
seam-xray audit --run runs/stack --out runs/stack/audit --backend opencode --model opencode/subq-savant-1.4-free#low
seam-xray verify --findings runs/stack/audit/findings.json --manifest runs/stack/manifest.json --out runs/stack/verification.json --run-repro
seam-xray baseline --run runs/stack --out runs/stack/baseline --full-verify runs/stack/verification.json --backend opencode --model opencode/subq-savant-1.4-free#low
seam-xray render --verify runs/stack/verification.json --manifest runs/stack/manifest.json --compare runs/stack/baseline/comparison.json --out runs/stack/report.html
```

A built-in freeze guard refuses accidental paid Savant calls after `2026-12-13 20:00 UTC` unless `--allow-paid` is passed.

## Limitations & Responsible Disclosure Note

- Live sandboxed reproduction requires Linux `bubblewrap` (`bwrap`) installed on `PATH`; without it, Stage 1 static verification still runs and Stage 2 cleanly records `skipped:no-sandbox`.
- Complex multi-repo code reasoning over 1.74M tokens with `repro_code` generation took 1,064.8 s (~48.8K reasoning + 4.7K output tokens) on the free route.
- All findings are reported locally as reproducible research artifacts for this benchmark; no automated issues or PRs are opened upstream.

## Credits & Licence

- Code: MIT License ([`LICENSE`](LICENSE)).
- Audited example repositories (credited under their permissive upstream licenses):
  - [FastAPI](https://github.com/fastapi/fastapi) `0.166.0` (MIT License)
  - [Starlette](https://github.com/encode/starlette) `1.10.0` (BSD-3-Clause License)
  - [Pydantic](https://github.com/pydantic/pydantic) `v2.14.4` (MIT License)
- Built for Subquadratic's Contextmaxxing Competition (`#BuiltWithSavant #contest`).
