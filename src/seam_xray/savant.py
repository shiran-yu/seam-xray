"""Dual-backend client for SubQ Savant 1.4.

Three backends are supported:

``opencode``
    Zero-key free execution through the local ``opencode`` binary with a
    multi-million-token prompt piped over stdin in a single request.
``subq-api``
    The standard OpenAI-compatible SubQ API (``https://api.subq.ai/v1``),
    enabled when ``SUBQ_API_KEY`` is set.
``replay``
    Deterministic offline replay from a saved :class:`SavantResponse` JSON file,
    so demos and papers remain reproducible after the free window closes.

A freeze guard refuses accidental paid Savant calls after the free window
(2026-12-13 20:00 UTC) unless ``allow_paid=True`` is passed explicitly.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import tiktoken

from .errors import SavantError

DEFAULT_OPENCODE_BIN = os.path.expanduser("~/.opencode/bin/opencode")
DEFAULT_OPENCODE_MODEL = "opencode/subq-savant-1.4-free"
DEFAULT_SUBQ_MODEL = "subq-savant-1.4"
DEFAULT_SUBQ_BASE_URL = "https://api.subq.ai/v1"
FREEZE_UTC = datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)


@dataclass
class SavantResponse:
    """One complete Savant response plus mechanical request metadata."""

    backend: str
    model: str
    prompt_sha256: str
    prompt_chars: int
    prompt_o200k_tokens: int
    elapsed_s: float
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    finish_reason: str | None = None
    tool_calls_count: int = 0
    cost_usd: float = 0.0
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "SavantResponse":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise SavantError(f"Replay file {path} does not contain a JSON object")
        allowed = {f.name for f in fields(cls)}
        kwargs = {key: value for key, value in data.items() if key in allowed}
        missing = {"backend", "model", "prompt_sha256", "text"} - set(kwargs)
        if missing:
            raise SavantError(
                f"Replay file {path} is missing required fields: {sorted(missing)}"
            )
        return cls(**kwargs)


@lru_cache(maxsize=4)
def _get_encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_o200k_tokens(text: str) -> int:
    """Exact number of ``o200k_base`` tokens in ``text`` (offline)."""
    return len(_get_encoder().encode(text, disallowed_special=()))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_json_payload(text: str) -> Any:
    """Extract a JSON object or array from model output, tolerating fences.

    Savant normally obeys the "JSON only" instruction, but this helper is
    deliberately forgiving: direct parse, fenced block, then outermost
    ``{...}`` / ``[...]`` via ``raw_decode``.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        raise SavantError("Empty model output; cannot parse JSON.")

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", cleaned, flags=re.S | re.I)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for start_char in ("{", "["):
        idx = cleaned.find(start_char)
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                return obj
            except json.JSONDecodeError:
                idx = cleaned.find(start_char, idx + 1)

    raise SavantError(
        f"Could not extract valid JSON from output (len={len(cleaned)}): "
        f"{cleaned[:300]!r}"
    )


def _check_freeze_guard(backend: str, model: str, allow_paid: bool) -> None:
    if allow_paid or backend == "replay":
        return
    if "savant" not in model.lower():
        return
    now = datetime.now(timezone.utc)
    if now >= FREEZE_UTC:
        raise SavantError(
            f"Savant free-window freeze guard tripped (now={now.isoformat()} >= "
            f"{FREEZE_UTC.isoformat()}). Use --backend replay or pass "
            "allow_paid=True explicitly."
        )


def call_savant(
    prompt: str,
    *,
    backend: str = "opencode",
    model: str | None = None,
    replay_path: str | Path | None = None,
    timeout_s: int = 900,
    max_tokens: int = 32_768,
    max_retries: int = 2,
    allow_paid: bool = False,
    opencode_bin: str = DEFAULT_OPENCODE_BIN,
    strict_replay_hash: bool = False,
    meta: dict[str, Any] | None = None,
) -> SavantResponse:
    """Send *one* prompt to SubQ Savant (or replay a saved response).

    The prompt is never split: the whole packed stack travels in one request.
    """
    prompt_hash = sha256_text(prompt)
    prompt_o200k = count_o200k_tokens(prompt)

    if backend == "replay":
        if replay_path is None:
            raise SavantError("backend='replay' requires replay_path")
        path = Path(replay_path)
        if not path.exists():
            raise SavantError(f"Replay file not found: {path}")
        response = SavantResponse.load(path)
        if strict_replay_hash and response.prompt_sha256 != prompt_hash:
            raise SavantError(
                "Replay prompt hash mismatch: saved response was produced from a "
                f"different prompt ({response.prompt_sha256[:12]} != {prompt_hash[:12]})"
            )
        response.meta.setdefault("replayed_from", str(path))
        response.meta.setdefault("replay_prompt_matches", response.prompt_sha256 == prompt_hash)
        return response

    if backend == "opencode":
        resolved_model = model or DEFAULT_OPENCODE_MODEL
        _check_freeze_guard(backend, resolved_model, allow_paid)
        return _call_opencode(
            prompt=prompt,
            prompt_hash=prompt_hash,
            prompt_o200k=prompt_o200k,
            model=resolved_model,
            timeout_s=timeout_s,
            max_retries=max_retries,
            opencode_bin=opencode_bin,
            meta=meta or {},
        )

    if backend == "subq-api":
        resolved_model = model or DEFAULT_SUBQ_MODEL
        _check_freeze_guard(backend, resolved_model, allow_paid)
        return _call_subq_api(
            prompt=prompt,
            prompt_hash=prompt_hash,
            prompt_o200k=prompt_o200k,
            model=resolved_model,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            meta=meta or {},
        )

    raise SavantError(
        f"Unknown backend: {backend!r} (expected 'opencode', 'subq-api', or 'replay')"
    )


def _call_opencode(
    *,
    prompt: str,
    prompt_hash: str,
    prompt_o200k: int,
    model: str,
    timeout_s: int,
    max_retries: int,
    opencode_bin: str,
    meta: dict[str, Any],
) -> SavantResponse:
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        with tempfile.TemporaryDirectory(prefix="seam_xray_oc_") as tmp_dir:
            cmd = [
                opencode_bin,
                "run",
                "-m",
                model,
                "--format",
                "json",
                "--archived",
            ]
            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    timeout=timeout_s,
                    cwd=tmp_dir,
                )
            except FileNotFoundError as exc:
                raise SavantError(
                    f"opencode binary not found at {opencode_bin!r}. "
                    "Install OpenCode or use --backend subq-api / replay."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise SavantError(
                    f"opencode timed out after {timeout_s}s on attempt {attempt + 1}"
                ) from exc
            elapsed_s = time.monotonic() - t0

        if proc.returncode != 0:
            last_err = SavantError(
                f"opencode exited {proc.returncode} (attempt {attempt + 1}): "
                f"{proc.stderr[-800:]}"
            )
            if attempt < max_retries:
                time.sleep(5 * (attempt + 1))
                continue
            raise last_err

        texts: list[str] = []
        tokens_info: dict[str, Any] = {}
        finish_reason: str | None = None
        tool_calls = 0
        cost = 0.0
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = event.get("type")
            part = event.get("part", {}) or {}
            if etype == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
            elif etype == "step_finish":
                tokens_info = part.get("tokens", {}) or {}
                finish_reason = part.get("reason")
                cost += float(part.get("cost", 0.0) or 0.0)
            elif etype and "tool" in str(etype):
                tool_calls += 1

        answer_text = "".join(texts).strip()
        if not answer_text:
            last_err = SavantError(
                f"opencode returned empty text (attempt {attempt + 1}, "
                f"finish={finish_reason}): stderr={proc.stderr[-500:]}"
            )
            if attempt < max_retries:
                time.sleep(5 * (attempt + 1))
                continue
            raise last_err

        cache = tokens_info.get("cache", {}) or {}
        return SavantResponse(
            backend="opencode",
            model=model,
            prompt_sha256=prompt_hash,
            prompt_chars=len(prompt),
            prompt_o200k_tokens=prompt_o200k,
            elapsed_s=round(elapsed_s, 2),
            text=answer_text,
            input_tokens=int(tokens_info.get("input", 0) or 0),
            output_tokens=int(tokens_info.get("output", 0) or 0),
            reasoning_tokens=int(tokens_info.get("reasoning", 0) or 0),
            cache_read_tokens=int(cache.get("read", 0) or 0),
            cache_write_tokens=int(cache.get("write", 0) or 0),
            finish_reason=finish_reason,
            tool_calls_count=tool_calls,
            cost_usd=cost,
            meta=meta,
        )

    assert last_err is not None
    raise last_err


def _call_subq_api(
    *,
    prompt: str,
    prompt_hash: str,
    prompt_o200k: int,
    model: str,
    timeout_s: int,
    max_tokens: int,
    meta: dict[str, Any],
) -> SavantResponse:
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise SavantError(
            "The 'openai' package is required for backend='subq-api'."
        ) from exc

    api_key = os.environ.get("SUBQ_API_KEY")
    if not api_key:
        raise SavantError(
            "SUBQ_API_KEY is not set. Export SUBQ_API_KEY or use "
            "--backend opencode / --backend replay."
        )
    base_url = os.environ.get("SUBQ_BASE_URL", DEFAULT_SUBQ_BASE_URL)
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)
    t0 = time.monotonic()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
    except Exception as exc:  # noqa: BLE001 - surface a single clear error
        raise SavantError(f"SubQ API request failed: {exc}") from exc
    elapsed_s = time.monotonic() - t0
    choice = resp.choices[0]
    text = (choice.message.content or "").strip()
    usage = resp.usage
    input_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    comp_details = getattr(usage, "completion_tokens_details", None)
    reasoning_tok = int(getattr(comp_details, "reasoning_tokens", 0) or 0)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    cache_read = int(getattr(prompt_details, "cached_tokens", 0) or 0)

    return SavantResponse(
        backend="subq-api",
        model=model,
        prompt_sha256=prompt_hash,
        prompt_chars=len(prompt),
        prompt_o200k_tokens=prompt_o200k,
        elapsed_s=round(elapsed_s, 2),
        text=text,
        input_tokens=input_tok,
        output_tokens=output_tok,
        reasoning_tokens=reasoning_tok,
        cache_read_tokens=cache_read,
        cache_write_tokens=0,
        finish_reason=choice.finish_reason,
        tool_calls_count=0,
        cost_usd=0.0,
        meta=meta,
    )
