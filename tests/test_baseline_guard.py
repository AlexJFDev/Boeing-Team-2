"""Baseline approval check (WBS 1.29, issue #37).

Acceptance criterion 2 (product backlog):
- When the baseline file changes without the approval label on the PR, CI rejects it.

Its positive side (a labelled baseline change passes) and the rewrites no label can
approve (CLAUDE.md rule 4) are covered too. Criterion 1, regenerating the baseline with
the documented steps, is in tests/test_regression.py.

Each test builds a small git repository with a "development" branch holding a copy of
the real data/regression/ and a PR branch on top, then runs the check the way CI does:
``git diff development...HEAD`` plus the PR's labels. The workflow file is checked last;
what runs on GitHub cannot be run here.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from bench import baseline_guard as bg
from bench.baseline_guard import (
    APPROVAL_LABEL,
    Change,
    GuardError,
    annotations,
    evaluate,
    guard,
    is_protected,
    main,
    markdown,
    parse_labels,
    refresh_diff,
)
from bench.corpus import REPO_ROOT, add_to_manifest
from bench.regression import current_baseline_version

WORKFLOW = REPO_ROOT / ".github" / "workflows" / "baseline-approval.yml"
CURRENT = current_baseline_version()
NEXT = f"{int(CURRENT.split('.')[0]) + 1}.0.0"
FIELD_V = json.loads((REPO_ROOT / "data" / "regression" / f"baseline_v{CURRENT}.json").read_text())[
    "scorers"]["adsb_field_capability_scorer"]
REGDIR = "data/regression"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """development: the real data/regression/ and a README. HEAD: a PR branch off it."""
    root = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / REGDIR, root / REGDIR)
    (root / "README.md").write_text("bench\n")
    git(root, "init", "-q", "-b", "development")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "test")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    git(root, "checkout", "-q", "-b", "feat-0/pr")
    return root


def commit(repo: Path, message: str = "change") -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)


def add_refreshed_baseline(repo: Path, version: str = NEXT) -> Path:
    """What `python -m bench.regression record` leaves: a new file and a manifest entry."""
    current = json.loads((repo / REGDIR / f"baseline_v{CURRENT}.json").read_text())
    new = copy.deepcopy(current)
    new.update(baseline_version=version, previous_baseline=CURRENT, reason="field scorer fix (PR #0)",
               scorers={**current["scorers"], "adsb_field_capability_scorer": "99.0.0"})
    new["cases"]["a2-001-global-pair::one_field_wrong"]["adsb_field_capability_scorer"] = 1.0
    path = repo / REGDIR / f"baseline_v{version}.json"
    path.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n")
    add_to_manifest(path)
    return path


def edit_current_baseline(repo: Path) -> Path:
    path = repo / REGDIR / f"baseline_v{CURRENT}.json"
    path.write_text(path.read_text().replace('"deterministic_exact_match": 1.0', '"deterministic_exact_match": 0.5', 1))
    return path


# ---------------------------------------------------------------------------
# Acceptance criterion 2: a baseline change without the label is rejected
# ---------------------------------------------------------------------------


def test_a_new_baseline_without_the_label_is_rejected(repo: Path) -> None:
    add_refreshed_baseline(repo)
    commit(repo)
    verdict = guard("development", ["sprint-05", "scoring"], repo)
    assert not verdict.passed
    assert {str(c) for c in verdict.protected} == {f"A {REGDIR}/baseline_v{NEXT}.json",
                                                   f"M {REGDIR}/MANIFEST.json"}
    assert verdict.frozen_problems == []
    assert verdict.headline == ("REJECTED: this PR changes the regression baseline without the "
                                "baseline-approved label")


def test_the_same_change_with_the_label_passes(repo: Path) -> None:
    add_refreshed_baseline(repo)
    commit(repo)
    verdict = guard("development", ["sprint-05", APPROVAL_LABEL], repo)
    assert verdict.passed
    assert (verdict.old_version, verdict.new_version) == (CURRENT, NEXT)
    assert verdict.headline == "PASS: the baseline change carries the baseline-approved label"


def test_a_pr_that_leaves_the_baseline_alone_needs_no_label(repo: Path) -> None:
    (repo / "README.md").write_text("bench, edited\n")
    commit(repo)
    verdict = guard("development", [], repo)
    assert verdict.passed and verdict.protected == []
    assert verdict.headline == "PASS: this PR does not change the regression baseline"


def test_any_file_under_data_regression_needs_the_label(repo: Path) -> None:
    (repo / REGDIR / "NOTES.md").write_text("why the baseline moved\n")
    commit(repo)
    assert not guard("development", [], repo).passed
    assert guard("development", [APPROVAL_LABEL], repo).passed


def test_the_label_is_checked_against_the_whole_pr_not_the_last_commit(repo: Path) -> None:
    add_refreshed_baseline(repo)
    commit(repo, "refresh")
    (repo / "README.md").write_text("later, unrelated commit\n")
    commit(repo, "docs")
    assert not guard("development", [], repo).passed


def test_removing_the_label_rejects_it_again(repo: Path) -> None:
    add_refreshed_baseline(repo)
    commit(repo)
    assert guard("development", [APPROVAL_LABEL], repo).passed
    assert not guard("development", [], repo).passed    # the "unlabeled" event re-runs the check


@pytest.mark.parametrize("path, expected", [
    ("data/regression/baseline_v1.0.1.json", True),
    ("data/regression/MANIFEST.json", True),
    ("data/regression/sub/x.json", True),
    ("data/regression_old/baseline_v1.0.0.json", False),
    ("data/tasks/MANIFEST.json", False),
    ("bench/regression.py", False),
    ("regression/baseline_v1.0.0.json", False),
])
def test_what_counts_as_a_baseline_change(path: str, expected: bool) -> None:
    assert is_protected(path) is expected


# ---------------------------------------------------------------------------
# Rewrites the label cannot approve (CLAUDE.md rule 4)
# ---------------------------------------------------------------------------


def test_an_edited_baseline_is_rejected_even_with_the_label(repo: Path) -> None:
    edit_current_baseline(repo)
    commit(repo)
    verdict = guard("development", [APPROVAL_LABEL], repo)
    assert not verdict.passed
    assert verdict.frozen_problems == [
        f"{REGDIR}/baseline_v{CURRENT}.json was edited; a recorded baseline is never changed. "
        f"Restore it with git and record a new version instead."]
    assert "cannot approve" in verdict.headline


def test_an_edited_baseline_re_hashed_into_the_manifest_is_still_rejected(repo: Path) -> None:
    path = edit_current_baseline(repo)
    manifest = json.loads((repo / REGDIR / "MANIFEST.json").read_text())
    manifest["files"][path.name] = "f" * 64
    (repo / REGDIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    commit(repo)
    problems = guard("development", [APPROVAL_LABEL], repo).frozen_problems
    assert any("was edited" in p for p in problems)
    assert f"{REGDIR}/MANIFEST.json changed the sha256 of {path.name}" in problems


def test_a_deleted_baseline_is_rejected_even_with_the_label(repo: Path) -> None:
    git(repo, "rm", "-q", f"{REGDIR}/baseline_v{CURRENT}.json")
    manifest = json.loads((repo / REGDIR / "MANIFEST.json").read_text())
    del manifest["files"][f"baseline_v{CURRENT}.json"]
    (repo / REGDIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    commit(repo)
    problems = guard("development", [APPROVAL_LABEL], repo).frozen_problems
    assert f"{REGDIR}/baseline_v{CURRENT}.json was deleted; a recorded baseline is never changed. " \
           f"Restore it with git and record a new version instead." in problems
    assert f"{REGDIR}/MANIFEST.json no longer lists baseline_v{CURRENT}.json" in problems


def test_a_renamed_baseline_is_a_delete_and_is_rejected(repo: Path) -> None:
    git(repo, "mv", f"{REGDIR}/baseline_v{CURRENT}.json", f"{REGDIR}/baseline_v{NEXT}.json")
    commit(repo)
    problems = guard("development", [APPROVAL_LABEL], repo).frozen_problems
    assert any(p.startswith(f"{REGDIR}/baseline_v{CURRENT}.json was deleted") for p in problems)


def test_moving_the_current_baseline_back_down_is_rejected(repo: Path) -> None:
    add_refreshed_baseline(repo)
    commit(repo, "refresh")
    git(repo, "checkout", "-q", "development")
    git(repo, "merge", "-q", "--ff-only", "feat-0/pr")       # the refresh is merged
    git(repo, "checkout", "-q", "-b", "feat-1/undo")
    git(repo, "rm", "-q", f"{REGDIR}/baseline_v{NEXT}.json")
    manifest = json.loads((repo / REGDIR / "MANIFEST.json").read_text())
    del manifest["files"][f"baseline_v{NEXT}.json"]
    (repo / REGDIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    commit(repo, "undo")
    problems = guard("development", [APPROVAL_LABEL], repo).frozen_problems
    assert f"the current baseline went down from {NEXT} to {CURRENT}" in problems


# ---------------------------------------------------------------------------
# The report a reviewer reads before adding the label
# ---------------------------------------------------------------------------


def test_the_report_shows_the_refresh_whatever_the_verdict(repo: Path) -> None:
    add_refreshed_baseline(repo)
    commit(repo)
    for labels, verdict_word in (([], "REJECTED"), ([APPROVAL_LABEL], "PASS")):
        verdict = guard("development", labels, repo)
        text = markdown(verdict, refresh_diff(verdict, repo))
        assert text.startswith(f"## Baseline approval: {verdict_word}\n")
        assert f"- `A {REGDIR}/baseline_v{NEXT}.json`" in text
        assert f"### Baseline {CURRENT} -> {NEXT}" in text
        assert "Reason recorded: field scorer fix (PR #0)" in text
        assert f"- scorer adsb_field_capability_scorer version changed: baseline {FIELD_V}, now 99.0.0" in text
        assert "| `a2-001-global-pair::one_field_wrong` | field_scorer | 0.5 | 1 | HIGHER |" in text
    unlabelled = markdown(guard("development", [], repo))
    assert f"adds the `{APPROVAL_LABEL}` label" in unlabelled and "docs/regression_baseline.md" in unlabelled


def test_annotations_mark_each_baseline_file_only_on_rejection(repo: Path) -> None:
    add_refreshed_baseline(repo)
    commit(repo)
    lines = annotations(guard("development", [], repo))
    assert sorted(lines) == sorted(
        f"::error file={REGDIR}/{name},title=Baseline approval::Baseline change without the "
        f"baseline-approved label" for name in (f"baseline_v{NEXT}.json", "MANIFEST.json"))
    assert annotations(guard("development", [APPROVAL_LABEL], repo)) == []


def test_no_diff_when_the_current_baseline_did_not_move() -> None:
    verdict = evaluate([Change("A", f"{REGDIR}/NOTES.md")], [], None, None)
    assert refresh_diff(verdict) is None


# ---------------------------------------------------------------------------
# Command line (what the workflow runs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("labels, code", [("", 1), ('[\n  "sprint-05"\n]', 1), ("[]", 1),
                                          (f'[\n  "sprint-05",\n  "{APPROVAL_LABEL}"\n]', 0),
                                          (f"sprint-05,{APPROVAL_LABEL}", 0)])
def test_exit_status_follows_the_labels(repo: Path, monkeypatch: pytest.MonkeyPatch,
                                        labels: str, code: int) -> None:
    add_refreshed_baseline(repo)
    commit(repo)
    monkeypatch.chdir(repo)
    assert main(["--base", "development", "--labels", labels]) == code


def test_the_command_writes_the_report_and_annotations(repo: Path, monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    add_refreshed_baseline(repo)
    commit(repo)
    monkeypatch.chdir(repo)
    assert main(["--base", "development", "--annotations", "--markdown", "report.md"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("::error file=data/regression/")
    assert out.strip().endswith("REJECTED: this PR changes the regression baseline without the "
                                "baseline-approved label")
    assert (repo / "report.md").read_text().startswith("## Baseline approval: REJECTED")


def test_an_unknown_base_is_an_error_not_a_pass(repo: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(repo)
    assert main(["--base", "origin/nowhere", "--markdown", "report.md"]) == 2
    assert "git diff" in capsys.readouterr().err
    assert (repo / "report.md").read_text().startswith("## Baseline approval: ERROR")


@pytest.mark.parametrize("raw, expected", [
    ("", []), ("[]", []), ('["a", "b"]', ["a", "b"]), ('[\n  "a"\n]', ["a"]),
    ("a, b ,", ["a", "b"]), ('"a"', ["a"]),
])
def test_labels_are_read_from_json_or_a_comma_list(raw: str, expected: list[str]) -> None:
    assert parse_labels(raw) == expected


def test_labels_that_are_not_a_list_are_an_error() -> None:
    with pytest.raises(GuardError, match="not a list"):
        parse_labels('{"name": "baseline-approved"}')


def test_the_label_name_is_the_one_the_docs_use() -> None:
    assert APPROVAL_LABEL == "baseline-approved"
    assert f"`{APPROVAL_LABEL}`" in (REPO_ROOT / "docs" / "regression_baseline.md").read_text()


# ---------------------------------------------------------------------------
# The workflow file
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def workflow() -> dict[Any, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def job(workflow: dict[Any, Any]) -> dict[str, Any]:
    return workflow["jobs"]["baseline-approval"]


def guard_step(workflow: dict[Any, Any]) -> dict[str, Any]:
    [step] = [s for s in job(workflow)["steps"] if "bench.baseline_guard" in s.get("run", "")]
    return step


def test_the_job_name_branch_protection_requires_is_baseline_approval(workflow: dict[Any, Any]) -> None:
    assert list(workflow["jobs"]) == ["baseline-approval"]
    assert "if" not in job(workflow)                          # never skipped


def test_it_reruns_when_a_label_is_added_or_removed(workflow: dict[Any, Any]) -> None:
    on = workflow.get("on", workflow.get(True))               # YAML 1.1 reads `on` as True
    pr = on["pull_request"]
    assert "development" in pr["branches"]
    assert {"opened", "reopened", "synchronize", "labeled", "unlabeled"} <= set(pr["types"])
    assert "paths" not in pr and "paths-ignore" not in pr     # a skipped required check never reports


def test_it_diffs_against_the_full_base_branch(workflow: dict[Any, Any]) -> None:
    checkout = next(s for s in job(workflow)["steps"] if str(s.get("uses", "")).startswith("actions/checkout"))
    assert checkout["with"]["fetch-depth"] == 0
    assert '--base "origin/$BASE_REF"' in guard_step(workflow)["run"]


def test_labels_reach_the_check_through_env_not_the_script(workflow: dict[Any, Any]) -> None:
    step = guard_step(workflow)
    assert step["env"]["LABELS"] == "${{ toJSON(github.event.pull_request.labels.*.name) }}"
    assert '--labels "$LABELS"' in step["run"]
    assert "${{" not in step["run"]                           # nothing interpolated into the shell


def test_its_exit_status_decides_the_check(workflow: dict[Any, Any]) -> None:
    step = guard_step(workflow)
    assert "continue-on-error" not in step and "if" not in step
    assert "|| true" not in step["run"] and "set +e" not in step["run"]


def test_the_report_reaches_the_job_summary_and_the_token_is_read_only(workflow: dict[Any, Any]) -> None:
    summary = next(s for s in job(workflow)["steps"] if "GITHUB_STEP_SUMMARY" in s.get("run", ""))
    assert summary["if"] == "always()" and "baseline-approval.md" in summary["run"]
    assert workflow["permissions"] == {"contents": "read"}
