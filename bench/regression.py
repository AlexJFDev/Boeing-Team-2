"""Regression task set and baseline scores (WBS 1.25, issue #33).

A fixed set of tasks, each answered by fixed canned responses, scored by the
benchmark's own scorers through a normal Inspect eval. The scores are saved once as
a baseline file. Later runs must reproduce that baseline exactly; any difference
fails and is listed. This is what tells us a harness or scorer change altered scoring
(the CI gate that runs it on every PR is WBS 1.26).

No model is involved. A replay solver puts each canned response in place of a model
reply, so the run is deterministic and needs no server or Docker.

The regression set (``REGRESSION_VERSION``) is:

- every task in the A1 and A2 v1.0.0 task files (the frozen corpus, pinned by path;
  each file is verified against its manifest when loaded),
- answered five ways (``RESPONSE_KINDS``), each derived from the task's own target:

      reference        the target itself: the known-correct reference answer
      reformatted      the same JSON, pretty-printed
      prose_wrapped    the target JSON inside a sentence
      one_field_wrong  one field changed; for "cannot be determined" a confident made-up
                       position, and for a rejected frame an "accept"
      unparseable      a sentence with no JSON

- scored by the A-family scorers in ``SCORERS``.

The baseline (``data/regression/baseline_vX.Y.Z.json``) records every case's score from
every scorer, the scorer versions, the corpus hash of each task file and the reference
config. It is listed in ``data/regression/MANIFEST.json``, so an in-place edit is refused
like any frozen corpus file (CLAUDE.md rule 4).

The current baseline, the one ``check`` compares against, is the newest version listed
in the manifest. A refresh (WBS 1.29, procedure in docs/regression_baseline.md) is a new
file with a higher version, saved by ``record`` together with the reason for it; nothing
else is edited, so every baseline change is a change under data/regression/, which CI
lets through only with the ``baseline-approved`` label (bench/baseline_guard.py).

Command line (exit status 1 if anything differs from the baseline):

    python -m bench.regression show       # print the current baseline scores
    python -m bench.regression check      # run the regression set and compare
    python -m bench.regression check --log logs/<file>.eval    # compare an existing run
    python -m bench.regression check --markdown report.md     # also write a Markdown report
    python -m bench.regression record 1.0.1 --reason "..."     # save a new baseline version
    python -m bench.regression diff                            # what the last refresh changed
    python -m bench.regression diff 1.0.0 1.0.1                # or between any two versions

CI runs ``check --markdown`` on every pull request (WBS 1.26,
.github/workflows/regression.yml) and posts the report on the PR. The report is
written on a pass, a failure and an error alike, so the PR always says what happened.

The same task runs under Inspect directly:

    PYTHONPATH=. inspect eval tasks/regression_set.py --model mockllm/model
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import inspect_ai
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog, read_eval_log
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from bench.corpus import (
    MANIFEST_NAME,
    REPO_ROOT,
    CorpusError,
    add_to_manifest,
    manifest_entries,
    relpath,
    task_corpus,
    verify_file,
)
from bench.loader import load_tasks
from bench.scorers import (
    ADSB_SCORER_VERSION,
    EXACT_MATCH_VERSION,
    adsb_field_capability_scorer,
    deterministic_exact_match,
)

REGRESSION_VERSION = "1.0.0"
REGRESSION_DIR = REPO_ROOT / "data" / "regression"
BASELINE_NAME = re.compile(r"^baseline_v(\d+\.\d+\.\d+)\.json$")
VERSION = re.compile(r"^\d+\.\d+\.\d+$")

# Pinned by path, not taken from bench.adsb.a1/a2: a new task version must not silently
# change what the regression set measures. Moving to new task files is a new
# REGRESSION_VERSION and a new baseline.
TASK_FILES: tuple[Path, ...] = (
    REPO_ROOT / "data" / "tasks" / "a1_adsb_decode_v1.0.0.jsonl",
    REPO_ROOT / "data" / "tasks" / "a2_cpr_position_v1.0.0.jsonl",
)
RESPONSE_KINDS = ("reference", "reformatted", "prose_wrapped", "one_field_wrong", "unparseable")

# Scorer name in the EvalLog -> (scorer factory, version recorded in the baseline).
SCORERS: dict[str, tuple[Callable[[], Scorer], str]] = {
    "deterministic_exact_match": (deterministic_exact_match, EXACT_MATCH_VERSION),
    "adsb_field_capability_scorer": (adsb_field_capability_scorer, ADSB_SCORER_VERSION),
}

# The run that produces the baseline. No model call is made, but the sampling
# settings are still pinned and recorded (CLAUDE.md rule 3).
REFERENCE_CONFIG = {"model": "mockllm/model", "temperature": 0, "seed": 42}

CASE_SEPARATOR = "::"
UNPARSEABLE_TEXT = "I could not decode this message."
WRONG_POSITION = {"latitude": 0.0, "longitude": 0.0}


class RegressionError(ValueError):
    """The baseline is missing or unreadable, or a run could not be compared."""


def version_key(version: str) -> tuple[int, ...]:
    """Sort key for X.Y.Z, so 1.10.0 comes after 1.9.0."""
    return tuple(int(part) for part in version.split("."))


def listed_versions(directory: Path | None = None) -> list[str]:
    """Every baseline version the manifest lists, oldest first."""
    directory = directory or REGRESSION_DIR
    try:
        entries = manifest_entries(directory / MANIFEST_NAME)
    except CorpusError as exc:
        raise RegressionError(f"no baseline is listed: {exc}") from None
    versions = [m.group(1) for name in entries if (m := BASELINE_NAME.match(name))]
    return sorted(versions, key=version_key)


def current_baseline_version(directory: Path | None = None) -> str:
    """The baseline ``check`` compares against: the newest version in the manifest."""
    versions = listed_versions(directory)
    if not versions:
        raise RegressionError("no baseline is listed in data/regression/MANIFEST.json; "
                              "record one with: python -m bench.regression record 1.0.0 --reason ...")
    return versions[-1]


def previous_baseline_version(version: str, directory: Path | None = None) -> str | None:
    """The listed version just before ``version``, or None if it is the first."""
    older = [v for v in listed_versions(directory) if version_key(v) < version_key(version)]
    return older[-1] if older else None


def baseline_path(version: str | None = None) -> Path:
    return REGRESSION_DIR / f"baseline_v{version or current_baseline_version()}.json"


# ---------------------------------------------------------------------------
# The regression set
# ---------------------------------------------------------------------------


def _perturb(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return round(value + 0.01, 5)
    text = str(value)
    return text[:-1] + ("1" if text.endswith("0") else "0") if text else "0"


def response_for(target: str, kind: str) -> str:
    """The canned response of one kind for one task, derived from its target only."""
    obj = json.loads(target)
    if kind == "reference":
        return target
    if kind == "reformatted":
        return json.dumps(obj, indent=2)
    if kind == "prose_wrapped":
        return f"Here is my answer: {target} Let me know if you need more detail."
    if kind == "unparseable":
        return UNPARSEABLE_TEXT
    if kind == "one_field_wrong":
        if obj.get("answer") == "cannot_be_determined":
            return json.dumps(WRONG_POSITION, separators=(",", ":"))
        if "answer" in obj:
            return json.dumps({**obj, "answer": "accept"}, separators=(",", ":"), sort_keys=True)
        key = sorted(obj)[0]
        return json.dumps({**obj, key: _perturb(obj[key])}, separators=(",", ":"), sort_keys=True)
    raise ValueError(f"unknown response kind {kind!r}")


def case_id(task_id: str, kind: str) -> str:
    return f"{task_id}{CASE_SEPARATOR}{kind}"


def regression_samples() -> list[Sample]:
    """One sample per (task, response kind), in a fixed order."""
    samples = []
    for task_file in TASK_FILES:
        for sample in load_tasks(task_file):   # verifies the file against its manifest
            target = sample.target if isinstance(sample.target, str) else sample.target[0]
            for kind in RESPONSE_KINDS:
                samples.append(Sample(
                    id=case_id(str(sample.id), kind),
                    input=sample.input,
                    target=sample.target,
                    metadata={**(sample.metadata or {}), "task_id": str(sample.id),
                              "task_file": relpath(task_file), "regression_kind": kind,
                              "regression_response": response_for(target, kind)},
                ))
    return samples


@solver
def replay_response() -> Solver:
    """Answer with the sample's canned response instead of calling a model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        text = state.metadata["regression_response"]
        state.output = ModelOutput.from_content(model=str(state.model), content=text)
        state.messages.append(state.output.message)
        return state

    return solve


def regression_task() -> Task:
    return Task(
        dataset=regression_samples(),
        solver=replay_response(),
        scorer=[factory() for factory, _ in SCORERS.values()],
        version=REGRESSION_VERSION,
        metadata={"regression_version": REGRESSION_VERSION},
    )


def run_regression(log_dir: str | Path | None = None) -> EvalLog:
    """Run the regression set with the reference config and return the EvalLog."""
    with tempfile.TemporaryDirectory() as tmp:
        [log] = inspect_eval(
            regression_task(), model=REFERENCE_CONFIG["model"],
            temperature=REFERENCE_CONFIG["temperature"], seed=REFERENCE_CONFIG["seed"],
            log_dir=str(log_dir or tmp), display="none",
        )
        # Samples are read lazily from the .eval file, so load them before the
        # temporary directory is removed.
        log = read_eval_log(log.location)
    if log.status != "success" or not log.samples:
        raise RegressionError(f"regression run failed: {log.error}")
    return log


# ---------------------------------------------------------------------------
# Baseline: build, save, load
# ---------------------------------------------------------------------------


def scores_from_log(log: EvalLog) -> dict[str, dict[str, float]]:
    """Case id -> scorer name -> score, for every sample in the log."""
    cases: dict[str, dict[str, float]] = {}
    for sample in log.samples or []:
        scores = sample.scores or {}
        cases[str(sample.id)] = {name: float(scores[name].value) for name in SCORERS if name in scores}
    return dict(sorted(cases.items()))


def summarize(cases: dict[str, dict[str, float]]) -> dict[str, dict[str, dict[str, float]]]:
    """Scorer -> response kind -> {"n": count, "mean": mean score}."""
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for cid, scores in cases.items():
        kind = cid.rsplit(CASE_SEPARATOR, 1)[-1]
        for name, value in scores.items():
            by[name][kind].append(value)
    return {name: {kind: {"n": len(v), "mean": round(sum(v) / len(v), 6)}
                   for kind, v in sorted(kinds.items(), key=lambda kv: RESPONSE_KINDS.index(kv[0]))}
            for name, kinds in sorted(by.items())}


def current_setup() -> dict[str, Any]:
    """Everything besides the scores that must match for a comparison to mean anything."""
    return {
        "regression_version": REGRESSION_VERSION,
        "response_kinds": list(RESPONSE_KINDS),
        "scorers": {name: version for name, (_, version) in SCORERS.items()},
        "corpus": {relpath(f): task_corpus(f)["corpus_hash"] for f in TASK_FILES},
        "reference_config": REFERENCE_CONFIG,
    }


def build_baseline(log: EvalLog, version: str, reason: str | None = None,
                   previous: str | None = None) -> dict[str, Any]:
    cases = scores_from_log(log)
    return {
        "baseline_version": version,
        "previous_baseline": previous,   # the version this one replaces (WBS 1.29)
        "reason": reason,                # why it was refreshed; the reviewer approves this
        **current_setup(),
        "inspect_ai_version": inspect_ai.__version__,   # recorded, not compared
        "summary": summarize(cases),
        "cases": cases,
    }


def write_baseline(baseline: dict[str, Any], path: Path) -> str:
    """Save a new baseline file and list it in the manifest. Never overwrites."""
    if path.exists():
        raise RegressionError(f"{path.name} already exists; a new baseline is a new version")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(baseline, indent=1, sort_keys=True) + "\n")
    return add_to_manifest(path)


def load_baseline(path: Path | None = None) -> dict[str, Any]:
    path = path or baseline_path()
    try:
        verify_file(path)   # an in-place edit fails here
    except CorpusError as exc:
        raise RegressionError(str(exc)) from None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Difference:
    case: str
    scorer: str
    baseline: float | None
    current: float | None

    def __str__(self) -> str:
        if self.baseline is None:
            return f"{self.case} [{self.scorer}]: not in the baseline (now {self.current:g})"
        if self.current is None:
            return f"{self.case} [{self.scorer}]: missing (baseline {self.baseline:g})"
        direction = "LOWER" if self.current < self.baseline else "HIGHER"
        return f"{self.case} [{self.scorer}]: {self.baseline:g} -> {self.current:g} ({direction})"


def setup_differences(baseline: dict[str, Any], setup: dict[str, Any]) -> list[str]:
    """Version and corpus changes that make the baseline the wrong one to compare to."""
    problems = []
    for key in ("regression_version", "response_kinds", "reference_config"):
        if baseline.get(key) != setup[key]:
            problems.append(f"{key} changed: baseline {baseline.get(key)!r}, now {setup[key]!r}")
    old_scorers, new_scorers = baseline.get("scorers", {}), setup["scorers"]
    for name in sorted(set(old_scorers) | set(new_scorers)):
        old, version = old_scorers.get(name), new_scorers.get(name)
        if old != version:
            problems.append(f"scorer {name} version changed: baseline {old}, now {version}")
    old_corpus, new_corpus = baseline.get("corpus", {}), setup["corpus"]
    for path in sorted(set(old_corpus) | set(new_corpus)):
        old, digest = old_corpus.get(path), new_corpus.get(path)
        if old != digest:
            problems.append(f"corpus of {path} changed: baseline {old}, now {digest}")
    return problems


def score_differences(baseline_cases: dict[str, dict[str, float]],
                      current_cases: dict[str, dict[str, float]]) -> list[Difference]:
    diffs = []
    for cid in sorted(set(baseline_cases) | set(current_cases)):
        old, new = baseline_cases.get(cid, {}), current_cases.get(cid, {})
        for name in sorted(set(old) | set(new)):
            if old.get(name) != new.get(name):
                diffs.append(Difference(cid, name, old.get(name), new.get(name)))
    return diffs


@dataclass
class CheckResult:
    setup_problems: list[str]
    differences: list[Difference]
    compared: int
    summary: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)  # this run's means
    baseline_version: str = "?"

    @property
    def passed(self) -> bool:
        return not self.setup_problems and not self.differences


def check(log: EvalLog | None = None, baseline: dict[str, Any] | None = None) -> CheckResult:
    """Compare a regression run (a fresh one by default) with the baseline."""
    baseline = baseline if baseline is not None else load_baseline()
    log = log or run_regression()
    current = scores_from_log(log)
    compared = sum(len(v) for v in current.values())
    return CheckResult(setup_differences(baseline, current_setup()),
                       score_differences(baseline["cases"], current), compared, summarize(current),
                       str(baseline.get("baseline_version", "?")))


def compare_baselines(old: dict[str, Any], new: dict[str, Any]) -> CheckResult:
    """What changed from one recorded baseline to another (``diff``, and the CI guard)."""
    return CheckResult(setup_differences(old, new), score_differences(old["cases"], new["cases"]),
                       sum(len(v) for v in new["cases"].values()), new.get("summary", {}),
                       str(old.get("baseline_version", "?")))


# ---------------------------------------------------------------------------
# Markdown report (WBS 1.26: posted on every pull request by the CI workflow)
# ---------------------------------------------------------------------------

REPORT_MARKER = "<!-- bench-regression-report -->"  # lets CI find and update its own PR comment
MAX_LISTED = 50  # differences listed in full; the rest are counted


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|")


def _means_table(baseline_summary: dict[str, dict[str, dict[str, float]]],
                 current_summary: dict[str, dict[str, dict[str, float]]],
                 labels: tuple[str, str] = ("baseline", "now")) -> list[str]:
    names = sorted(set(baseline_summary) | set(current_summary))
    head = ["response kind"]
    for n in names:
        short = SHORT_NAMES.get(n, n)
        head += [f"{short} {labels[0]}", f"{short} {labels[1]}"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for kind in RESPONSE_KINDS:
        row = [kind]
        for n in names:
            for side in (baseline_summary, current_summary):
                mean = side.get(n, {}).get(kind, {}).get("mean")
                row.append("-" if mean is None else f"{mean:.3f}")
        if any(cell != "-" for cell in row[1:]):
            lines.append("| " + " | ".join(row) + " |")
    return lines


def markdown_report(result: CheckResult | None = None, baseline: dict[str, Any] | None = None,
                    error: str | None = None) -> str:
    """The regression result as Markdown, for the CI job summary and the PR comment.

    Pass ``result`` and ``baseline`` after a comparison, or ``error`` when the check
    could not run (a missing or edited baseline, a failed run).
    """
    lines = [REPORT_MARKER]
    if error is not None or result is None:
        lines += ["## Regression check: ERROR", "",
                  "The regression set could not be compared with the baseline:", "",
                  "```", error or "no result", "```"]
        return "\n".join(lines) + "\n"

    version = baseline.get("baseline_version", result.baseline_version) if baseline else result.baseline_version
    verdict = "PASS" if result.passed else "FAIL"
    lines += [f"## Regression check: {verdict}", ""]
    if result.passed:
        lines.append(f"All {result.compared} scores match baseline {version} "
                     f"(regression set {REGRESSION_VERSION}).")
    else:
        lines.append(f"{len(result.differences)} score(s) and {len(result.setup_problems)} setup "
                     f"item(s) differ from baseline {version} "
                     f"({result.compared} scores compared).")
    lines += ["", "The check is exact: a score that differs from the baseline in either direction "
              "fails. An intended scoring change needs a new baseline version in the same PR, "
              "recorded with `python -m bench.regression record <version> --reason \"...\"` and "
              "approved with the `baseline-approved` label (docs/regression_baseline.md)."]
    lines += _change_sections(result)

    if baseline is not None:
        lines += ["", "### Mean score per response kind", ""]
        lines += _means_table(baseline.get("summary", {}), result.summary)
    return "\n".join(lines) + "\n"


def _change_sections(result: CheckResult) -> list[str]:
    """The setup-change list and the changed-scores table, shared by check and diff."""
    lines: list[str] = []
    if result.setup_problems:
        lines += ["", "### Setup changed", ""]
        lines += [f"- {_md_cell(p)}" for p in result.setup_problems]

    if result.differences:
        lower = sum(1 for d in result.differences
                    if d.baseline is not None and d.current is not None and d.current < d.baseline)
        lines += ["", f"### Changed scores ({lower} lower than the baseline)", "",
                  "| case | scorer | baseline | now | change |", "|---|---|---|---|---|"]
        for d in result.differences[:MAX_LISTED]:
            old = "-" if d.baseline is None else f"{d.baseline:g}"
            new = "-" if d.current is None else f"{d.current:g}"
            if d.baseline is None:
                change = "not in baseline"
            elif d.current is None:
                change = "missing"
            else:
                change = "LOWER" if d.current < d.baseline else "HIGHER"
            lines.append(f"| `{_md_cell(d.case)}` | {SHORT_NAMES.get(d.scorer, d.scorer)} "
                         f"| {old} | {new} | {change} |")
        if len(result.differences) > MAX_LISTED:
            lines += ["", f"...and {len(result.differences) - MAX_LISTED} more. "
                      "The full list is in the job log."]
    return lines


def baseline_diff_markdown(old: dict[str, Any], new: dict[str, Any]) -> str:
    """What a baseline refresh changes, for the reviewer who approves it (WBS 1.29)."""
    result = compare_baselines(old, new)
    old_v, new_v = old.get("baseline_version", "?"), new.get("baseline_version", "?")
    lines = [f"### Baseline {old_v} -> {new_v}", "",
             f"Reason recorded: {_md_cell(str(new.get('reason') or '(none recorded)'))}", ""]
    if result.passed:
        lines.append("Same setup and the same scores as the previous baseline.")
    else:
        lines.append(f"{len(result.differences)} score(s) and {len(result.setup_problems)} setup "
                     f"item(s) differ ({result.compared} scores in {new_v}).")
        if not result.differences:
            lines.append("No score changed; only the setup above.")
    lines += _change_sections(result)
    lines += ["", "#### Mean score per response kind", ""]
    lines += _means_table(old.get("summary", {}), new.get("summary", {}), (old_v, new_v))
    return "\n".join(lines) + "\n"


def display(path: Path) -> str:
    """The repo-relative path when there is one, else the path as given."""
    try:
        return relpath(path)
    except CorpusError:
        return str(path)


def write_report(path: str | Path, text: str) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

SHORT_NAMES = {"deterministic_exact_match": "exact_match", "adsb_field_capability_scorer": "field_scorer"}


def summary_table(summary: dict[str, dict[str, dict[str, float]]]) -> str:
    names = list(summary)
    header = f"{'response kind':<17}" + "".join(f"{SHORT_NAMES.get(n, n):>14}" for n in names) + f"{'cases':>8}"
    lines = [header, "-" * len(header)]
    for kind in RESPONSE_KINDS:
        row = [summary[n].get(kind, {}) for n in names]
        if not any(row):
            continue
        n_cases = next((r["n"] for r in row if r), 0)
        lines.append(f"{kind:<17}" + "".join(f"{r.get('mean', float('nan')):>14.3f}" for r in row)
                     + f"{n_cases:>8}")
    return "\n".join(lines)


def _show(baseline: dict[str, Any], path: Path) -> None:
    print(f"baseline {display(path)} (regression set {baseline['regression_version']})")
    if baseline.get("reason"):
        print(f"  replaces {baseline.get('previous_baseline')}: {baseline['reason']}")
    for f, digest in baseline["corpus"].items():
        print(f"  corpus {f}: {digest[:16]}...")
    print("  scorers: " + ", ".join(f"{n} {v}" for n, v in baseline["scorers"].items()))
    print()
    print(summary_table(baseline["summary"]))
    print(f"\n{len(baseline['cases'])} cases, "
          f"{sum(len(v) for v in baseline['cases'].values())} scores (mean score per response kind)")


def print_diff(old: dict[str, Any], new: dict[str, Any]) -> None:
    result = compare_baselines(old, new)
    print(f"baseline {old['baseline_version']} -> {new['baseline_version']}")
    print(f"  reason: {new.get('reason') or '(none recorded)'}")
    for problem in result.setup_problems:
        print(f"SETUP CHANGED: {problem}")
    for diff in result.differences:
        print(f"CHANGED: {diff}")
    if result.passed:
        print("no change: same setup and same scores")
    else:
        print(f"{len(result.differences)} score(s) and {len(result.setup_problems)} setup item(s) changed")


def record(version: str, reason: str) -> tuple[Path, dict[str, Any]]:
    """Run the regression set and save it as a new baseline, which becomes the current one.

    Refused, before the run, when the version is malformed, not newer than the current
    baseline, or the reason is empty; and after it when the run matches the current
    baseline exactly (nothing to refresh).
    """
    if not VERSION.match(version):
        raise RegressionError(f"baseline version {version!r} is not X.Y.Z")
    if not reason.strip():
        raise RegressionError("give the reason for the refresh with --reason")
    try:
        previous: str | None = current_baseline_version()
    except RegressionError:
        previous = None   # the first baseline
    if previous is not None and version_key(version) <= version_key(previous):
        raise RegressionError(f"{version} is not newer than the current baseline {previous}; "
                              "a refresh is a higher version")
    path = baseline_path(version)
    if path.exists():
        raise RegressionError(f"{path.name} already exists; a new baseline is a new version")
    baseline = build_baseline(run_regression(), version, reason.strip(), previous)
    if previous is not None and compare_baselines(load_baseline(baseline_path(previous)), baseline).passed:
        raise RegressionError(f"the run matches baseline {previous} exactly (same setup, same "
                              "scores); there is nothing to refresh")
    write_baseline(baseline, path)
    return path, baseline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.regression",
                                     description="Regression task set and baseline scores (WBS 1.25, 1.29).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("show", help="print the current baseline scores")
    p_check = sub.add_parser("check", help="run the regression set and compare with the baseline")
    p_check.add_argument("--log", help="compare this .eval log instead of running")
    p_check.add_argument("--log-dir", help="keep the run's .eval log here")
    p_check.add_argument("--markdown", metavar="PATH",
                         help="also write the result as a Markdown report (used by CI)")
    p_record = sub.add_parser("record", help="run the regression set and save it as a NEW, "
                                             "higher baseline version, which becomes the current one")
    p_record.add_argument("version", help="baseline version, e.g. 1.0.1")
    p_record.add_argument("--reason", required=True,
                          help="why the baseline changes, e.g. the scorer change and its PR")
    p_diff = sub.add_parser("diff", help="what changed between two baselines "
                                         "(default: the current one and the one before it)")
    p_diff.add_argument("old", nargs="?", help="older version (default: the one before NEW)")
    p_diff.add_argument("new", nargs="?", help="newer version (default: the current baseline)")
    args = parser.parse_args(argv)

    try:
        if args.command == "show":
            path = baseline_path()
            _show(load_baseline(path), path)
            return 0
        if args.command == "record":
            path, baseline = record(args.version, args.reason)
            print(f"saved {display(path)}, listed in {display(path.parent / MANIFEST_NAME)}; "
                  f"it is now the current baseline")
            print(summary_table(baseline["summary"]))
            if baseline["previous_baseline"]:
                print()
                print_diff(load_baseline(baseline_path(baseline["previous_baseline"])), baseline)
            return 0
        if args.command == "diff":
            new_v = args.new or current_baseline_version()
            old_v = args.old or previous_baseline_version(new_v)
            if old_v is None:
                raise RegressionError(f"baseline {new_v} is the first one; there is nothing to compare")
            print_diff(load_baseline(baseline_path(old_v)), load_baseline(baseline_path(new_v)))
            return 0
        baseline = load_baseline()
        log = read_eval_log(args.log) if args.log else run_regression(args.log_dir)
        result = check(log, baseline)
    except (RegressionError, CorpusError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if getattr(args, "markdown", None):
            write_report(args.markdown, markdown_report(error=str(exc)))
        return 2

    if args.markdown:
        write_report(args.markdown, markdown_report(result, baseline))

    for problem in result.setup_problems:
        print(f"SETUP CHANGED: {problem}")
    for diff in result.differences:
        print(f"CHANGED: {diff}")
    version = baseline["baseline_version"]
    if result.passed:
        print(f"PASS: all {result.compared} scores match baseline {version}")
        return 0
    print(f"FAIL: {len(result.differences)} score(s) and {len(result.setup_problems)} setup "
          f"item(s) differ from baseline {version}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
