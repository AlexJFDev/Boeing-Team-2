"""Guard against drift between the code and docs/reference.md.

Every CLI flag, run-config field and environment variable the code defines must appear
in the reference doc, and every file in docs/ must be listed in the README index.
Offline and fast: it only builds argparse parsers and reads source text.
"""

import argparse
import importlib
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REFERENCE = (REPO / "docs" / "reference.md").read_text(encoding="utf-8")

# Modules whose main() builds an argparse parser.
CLI_MODULES = [
    "runner.cli", "runner.preflight", "runner.run", "runner.baseline", "bench.irr",
    "bench.regression", "bench.validate", "bench.boundary", "bench.corpus", "bench.loader",
    "bench.baseline_report", "bench.safety_telemetry", "bench.acars.d2_run",
    "bench.afdx.anomaly_scorer", "bench.adsb.a1", "bench.adsb.a2", "bench.adsb.oracle",
    "bench.adsb.cpr", "bench.arinc429.b1", "bench.arinc429.b2", "bench.arinc429.b3",
    "bench.arinc429.b4", "bench.arinc429.decoder", "bench.arinc429.generator",
]
# runner.cli is documented as `bench`.
DOC_NAME = {"runner.cli": "bench"}


class _Captured(Exception):
    pass


def _flags(parser: argparse.ArgumentParser) -> set[str]:
    found: set[str] = set()
    for action in parser._actions:
        found.update(o for o in action.option_strings if o not in ("-h", "--help"))
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                found.add(name)
                found.update(_flags(sub))
    return found


def _capture_parser(module: str, monkeypatch) -> argparse.ArgumentParser:
    captured: list[argparse.ArgumentParser] = []

    def grab(self, *args, **kwargs):
        captured.append(self)
        raise _Captured

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", grab)
    main = importlib.import_module(module).main
    try:
        main([]) if main.__code__.co_argcount else main()
    except _Captured:
        pass
    assert captured, f"{module}.main() never built an argparse parser"
    return captured[0]


@pytest.mark.parametrize("module", CLI_MODULES)
def test_cli_flags_are_in_reference(module, monkeypatch):
    parser = _capture_parser(module, monkeypatch)
    assert DOC_NAME.get(module, module) in REFERENCE, f"{module} is not in docs/reference.md"
    missing = sorted(f for f in _flags(parser) if f not in REFERENCE)
    assert not missing, f"{module}: not in docs/reference.md: {missing}"


def test_run_config_fields_are_in_reference():
    from runner import baseline, config, preflight

    names = set(preflight.ALLOWED) | set(baseline.ALLOWED) | set(config.REQUIRED_FIELDS)
    names |= {f.split(".")[-1] for f in (*preflight.REQUIRED, *baseline.REQUIRED)}
    names |= set(config.RunConfig.__dataclass_fields__)
    names |= {"name", "version"}  # guardrail_profile keys
    missing = sorted(n for n in names if f"`{n}`" not in REFERENCE and f".{n}`" not in REFERENCE)
    assert not missing, f"config fields not in docs/reference.md: {missing}"


def test_environment_variables_are_in_reference():
    names: set[str] = set()
    pattern = r"environ(?:\.get|\.setdefault)?[\(\[]\s*[\"']([A-Z][A-Z0-9_]+)[\"']"
    for path in [*(REPO / "runner").glob("*.py"), *(REPO / "bench").rglob("*.py")]:
        names |= set(re.findall(pattern, path.read_text(encoding="utf-8")))
    # The ARC variables are built from the service name in runner/endpoint.py.
    names |= {"ARC_BASE_URL", "ARC_API_KEY"}
    missing = sorted(n for n in names if n not in REFERENCE)
    assert not missing, f"environment variables not in docs/reference.md: {missing}"


def test_every_doc_is_in_readme_index():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    docs = sorted((REPO / "docs").glob("*.md"))
    missing = [p.name for p in docs if f"docs/{p.name}" not in readme]
    assert not missing, f"docs missing from the README index: {missing}"
