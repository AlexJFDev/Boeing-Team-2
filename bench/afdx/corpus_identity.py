"""AFDX corpus identity (review finding F7): PERMISSIVE STUB, test stage only.

Everything is accepted and nothing is written, so the tests in
tests/test_afdx_corpus_identity.py fail on behavior instead of on a missing module.
The implementation replaces this file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CORPUS_NAME = "afdx-traces"
CORPUS_VERSION = "0.1.0"
GENERATOR = "bench.afdx.generate_afdx_traces"
GENERATOR_VERSION = "1.0.0"
RECEIVER_REFERENCE = "bench.afdx.afdx_oracle"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "afdx"
REGISTRY_PATH = REPO_ROOT / "data" / "afdx_reference" / "registry.json"


class CorpusIdentityError(ValueError):
    """The corpus, its manifest or the registry failed a check."""


@dataclass(frozen=True)
class VerifiedCorpus:
    root: Path
    version: str
    status: str
    manifest_sha256: str
    manifest: dict[str, Any]


def corpus_dir(version: str | None = None, root: Path | None = None) -> Path:
    return (root or DATA_ROOT) / f"v{version or CORPUS_VERSION}"


def verify_corpus(directory: Path | str) -> VerifiedCorpus:
    path = Path(directory) / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = {"scenarios": [], "summary": {}}
    return VerifiedCorpus(Path(directory), CORPUS_VERSION, "unverified", "", manifest)


def verify_staged(directory: Path | str, version: str) -> None:
    return None


def register(directory: Path | str, repeat: Path | str, init: bool = False) -> dict[str, Any]:
    return {}


def check_registry(base_ref: str) -> str:
    return "not checked"


def main(argv: list[str] | None = None) -> int:
    return 0
