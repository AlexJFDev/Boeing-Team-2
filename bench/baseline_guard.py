"""Baseline approval check (WBS 1.29, issue #37).

The regression gate (WBS 1.25/1.26) fails any PR whose scores differ from the current
baseline, so an intended scoring change has to ship with a new baseline. This check is
the other half: a PR that changes anything under ``data/regression/`` (a new baseline
file, or the manifest that lists it) is rejected unless it carries the
``baseline-approved`` label, which a reviewer adds after reading what the refresh
changes. Without it, a PR could make a failing regression check pass just by
re-recording the baseline.

Some baseline changes are refused even with the label, because the label approves a
new version, never a rewrite of an old one (CLAUDE.md rule 4):

- an existing ``baseline_vX.Y.Z.json`` modified, deleted or renamed,
- an entry already in ``data/regression/MANIFEST.json`` changed or removed,
- the current baseline moved to a lower version than on the base branch.

Whatever the verdict, the report shows what the refresh changes (old current baseline
-> new current baseline: setup, scores and means), so the reviewer can decide.

Command line (exit 0 pass, 1 rejected, 2 the check could not run):

    python -m bench.baseline_guard --base origin/development
    python -m bench.baseline_guard --base origin/development --labels baseline-approved
    python -m bench.baseline_guard --base origin/development --labels '["sprint-05"]' \\
        --annotations --markdown baseline-approval.md        # what CI runs

``--labels`` takes a JSON list (what the workflow passes) or a comma-separated list.
CI: .github/workflows/baseline-approval.yml, re-run when a label is added or removed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from bench.corpus import MANIFEST_NAME, REPO_ROOT
from bench.regression import BASELINE_NAME, baseline_diff_markdown, version_key

APPROVAL_LABEL = "baseline-approved"
PROTECTED_DIR = "data/regression"
MANIFEST_PATH = f"{PROTECTED_DIR}/{MANIFEST_NAME}"
REPORT_TITLE = "## Baseline approval"


class GuardError(RuntimeError):
    """The check could not run (for example, git could not diff against the base)."""


@dataclass(frozen=True)
class Change:
    status: str   # git's letter: A added, M modified, D deleted, T type changed
    path: str     # repo-relative POSIX path

    def __str__(self) -> str:
        return f"{self.status} {self.path}"


@dataclass
class Verdict:
    protected: list[Change]
    labelled: bool
    frozen_problems: list[str] = field(default_factory=list)
    old_version: str | None = None   # current baseline on the base branch
    new_version: str | None = None   # current baseline in the PR

    @property
    def passed(self) -> bool:
        if self.frozen_problems:
            return False
        return not self.protected or self.labelled

    @property
    def headline(self) -> str:
        if not self.protected:
            return "PASS: this PR does not change the regression baseline"
        if self.frozen_problems:
            return (f"REJECTED: this PR rewrites the regression baseline instead of adding a new "
                    f"version; the {APPROVAL_LABEL} label cannot approve that")
        if self.labelled:
            return f"PASS: the baseline change carries the {APPROVAL_LABEL} label"
        return (f"REJECTED: this PR changes the regression baseline without the "
                f"{APPROVAL_LABEL} label")


# ---------------------------------------------------------------------------
# Reading the PR: changed files, labels, manifests
# ---------------------------------------------------------------------------


def _git(args: list[str], cwd: Path) -> str:
    try:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        raise GuardError("git is not installed") from None
    except subprocess.CalledProcessError as exc:
        raise GuardError(f"git {' '.join(args)} failed: {exc.stderr.strip()}") from None
    return done.stdout


def changed_files(base: str, cwd: Path = REPO_ROOT) -> list[Change]:
    """Files the PR changes: ``git diff base...HEAD``, with renames split into D and A."""
    out = _git(["diff", "--name-status", "--no-renames", f"{base}...HEAD"], cwd)
    changes = []
    for line in out.splitlines():
        if line.strip():
            status, path = line.split("\t", 1)
            changes.append(Change(status[0], path))
    return changes


def is_protected(path: str) -> bool:
    return PurePosixPath(path).parts[:2] == tuple(PROTECTED_DIR.split("/"))


def parse_labels(raw: str | None) -> list[str]:
    """Label names from a JSON list (CI) or a comma-separated list (by hand)."""
    if not raw or not raw.strip():
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value]
    raise GuardError(f"--labels is not a list of names: {raw!r}")


def manifest_files(text: str | None) -> dict[str, str]:
    """File name -> sha256 from a data/regression manifest's text ({} if there is none)."""
    if text is None:
        return {}
    try:
        files = json.loads(text).get("files", {})
    except (json.JSONDecodeError, AttributeError):
        raise GuardError(f"{MANIFEST_PATH} is not a JSON object with a \"files\" map") from None
    return {str(k): str(v) for k, v in files.items()}


def base_manifest_text(base: str, cwd: Path = REPO_ROOT) -> str | None:
    try:
        return _git(["show", f"{base}:{MANIFEST_PATH}"], cwd)
    except GuardError:
        return None   # the base branch has no baseline yet


def head_manifest_text(cwd: Path = REPO_ROOT) -> str | None:
    path = cwd / MANIFEST_PATH
    return path.read_text(encoding="utf-8") if path.is_file() else None


def newest_version(files: dict[str, str]) -> str | None:
    versions = [m.group(1) for name in files if (m := BASELINE_NAME.match(name))]
    return max(versions, key=version_key) if versions else None


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------


def frozen_problems(changes: list[Change], base_files: dict[str, str],
                    head_files: dict[str, str]) -> list[str]:
    """Rewrites of the baseline that no label can approve (CLAUDE.md rule 4)."""
    problems = []
    for change in changes:
        name = PurePosixPath(change.path).name
        if is_protected(change.path) and BASELINE_NAME.match(name) and change.status != "A":
            verb = {"M": "edited", "D": "deleted", "T": "changed"}.get(change.status, "changed")
            problems.append(f"{change.path} was {verb}; a recorded baseline is never changed. "
                            f"Restore it with git and record a new version instead.")
    for name, sha in base_files.items():
        if name not in head_files:
            problems.append(f"{MANIFEST_PATH} no longer lists {name}")
        elif head_files[name] != sha:
            problems.append(f"{MANIFEST_PATH} changed the sha256 of {name}")
    old, new = newest_version(base_files), newest_version(head_files)
    if old and new and version_key(new) < version_key(old):
        problems.append(f"the current baseline went down from {old} to {new}")
    return problems


def evaluate(changes: list[Change], labels: list[str], base_manifest: str | None,
             head_manifest: str | None) -> Verdict:
    protected = [c for c in changes if is_protected(c.path)]
    base_files, head_files = manifest_files(base_manifest), manifest_files(head_manifest)
    return Verdict(
        protected=protected,
        labelled=APPROVAL_LABEL in labels,
        frozen_problems=frozen_problems(changes, base_files, head_files) if protected else [],
        old_version=newest_version(base_files),
        new_version=newest_version(head_files),
    )


def guard(base: str, labels: list[str], cwd: Path = REPO_ROOT) -> Verdict:
    return evaluate(changed_files(base, cwd), labels, base_manifest_text(base, cwd),
                    head_manifest_text(cwd))


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _load(version: str, cwd: Path) -> dict[str, Any] | None:
    path = cwd / PROTECTED_DIR / f"baseline_v{version}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def refresh_diff(verdict: Verdict, cwd: Path = REPO_ROOT) -> str | None:
    """Markdown of what the PR's new current baseline changes, if it has one."""
    if not (verdict.protected and verdict.old_version and verdict.new_version
            and verdict.old_version != verdict.new_version):
        return None
    old, new = _load(verdict.old_version, cwd), _load(verdict.new_version, cwd)
    if old is None or new is None:
        return None
    return baseline_diff_markdown(old, new)


def markdown(verdict: Verdict, diff: str | None = None) -> str:
    lines = [f"{REPORT_TITLE}: {'PASS' if verdict.passed else 'REJECTED'}", "", verdict.headline + "."]
    if verdict.protected:
        lines += ["", "Baseline files changed in this PR:", ""]
        lines += [f"- `{c}`" for c in verdict.protected]
    if verdict.frozen_problems:
        lines += ["", "### Not allowed, with or without the label", ""]
        lines += [f"- {p}" for p in verdict.frozen_problems]
    elif verdict.protected and not verdict.labelled:
        lines += ["", f"A reviewer who has read the change below and agrees with it adds the "
                  f"`{APPROVAL_LABEL}` label; this check then runs again. The procedure is in "
                  f"docs/regression_baseline.md."]
    if diff:
        lines += ["", diff.rstrip()]
    return "\n".join(lines) + "\n"


def annotations(verdict: Verdict) -> list[str]:
    """GitHub workflow commands that mark each baseline file on the PR's diff."""
    if verdict.passed:
        return []
    message = verdict.frozen_problems[0] if verdict.frozen_problems else (
        f"Baseline change without the {APPROVAL_LABEL} label")
    return [f"::error file={c.path},title=Baseline approval::{message}" for c in verdict.protected]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.baseline_guard",
                                     description="Reject regression-baseline changes that lack "
                                                 f"the {APPROVAL_LABEL} label (WBS 1.29).")
    parser.add_argument("--base", required=True, help="the PR's base, e.g. origin/development")
    parser.add_argument("--labels", default="", help="the PR's labels: a JSON list or a,b,c")
    parser.add_argument("--markdown", metavar="PATH", help="also write the report as Markdown")
    parser.add_argument("--annotations", action="store_true",
                        help="print GitHub error annotations for the baseline files")
    args = parser.parse_args(argv)

    try:
        root = Path(_git(["rev-parse", "--show-toplevel"], Path.cwd()).strip())
        verdict = guard(args.base, parse_labels(args.labels), root)
        diff = refresh_diff(verdict, root)
    except GuardError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.markdown:
            Path(args.markdown).write_text(f"{REPORT_TITLE}: ERROR\n\n```\n{exc}\n```\n", encoding="utf-8")
        return 2

    if args.annotations:
        for line in annotations(verdict):
            print(line)
    for change in verdict.protected:
        print(f"baseline change: {change}")
    for problem in verdict.frozen_problems:
        print(f"NOT ALLOWED: {problem}")
    if args.markdown:
        Path(args.markdown).write_text(markdown(verdict, diff), encoding="utf-8")
    print(verdict.headline)
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    sys.exit(main())
