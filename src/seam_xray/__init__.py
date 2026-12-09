"""seam-xray: whole-stack multi-repository boundary auditor.

The public API is deliberately small. Heavy modules are imported lazily so that
``import seam_xray`` stays cheap and ``python -m seam_xray --help`` never needs a
model client.

Typical pipeline::

    from seam_xray.packer import RepoSpec, pack_repos
    from seam_xray.prompts import build_audit_prompt
    from seam_xray.savant import call_savant, extract_json_payload
    from seam_xray.verify import verify_findings
    from seam_xray.report import render_dashboard

    stack = pack_repos([RepoSpec("lib_a", "/src/lib_a"), RepoSpec("lib_b", "/src/lib_b")])
    prompt = build_audit_prompt(stack)
    response = call_savant(prompt.text, backend="opencode")
    findings = extract_json_payload(response.text)
    report = verify_findings(findings, stack.repo_roots, stack.manifest)
    html = render_dashboard(report, stack.manifest)
"""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"
__author__ = "Shiran Yu"
__license__ = "MIT"

_EXPORTS = {
    "RepoSpec": ("seam_xray.packer", "RepoSpec"),
    "StackManifest": ("seam_xray.packer", "StackManifest"),
    "PackedStack": ("seam_xray.packer", "PackedStack"),
    "pack_repos": ("seam_xray.packer", "pack_repos"),
    "build_audit_prompt": ("seam_xray.prompts", "build_audit_prompt"),
    "AuditPrompt": ("seam_xray.prompts", "AuditPrompt"),
    "verify_findings": ("seam_xray.verify", "verify_findings"),
    "verify_citation": ("seam_xray.verify", "verify_citation"),
    "run_repro": ("seam_xray.verify", "run_repro"),
    "call_savant": ("seam_xray.savant", "call_savant"),
    "SavantResponse": ("seam_xray.savant", "SavantResponse"),
    "extract_json_payload": ("seam_xray.savant", "extract_json_payload"),
    "compare_reports": ("seam_xray.baseline", "compare_reports"),
    "run_baseline": ("seam_xray.baseline", "run_baseline"),
    "render_dashboard": ("seam_xray.report", "render_dashboard"),
}

__all__ = ["__version__", "__author__", "__license__", *_EXPORTS]


def __getattr__(name: str) -> Any:
    """Resolve public names lazily (PEP 562)."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    from importlib import import_module

    module = import_module(module_name)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
