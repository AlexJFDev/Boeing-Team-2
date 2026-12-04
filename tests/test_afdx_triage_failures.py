"""Tests for the AFDX anomaly-triage failure-mode analysis (WBS 4.4, issue #70).

Acceptance criteria (from the product backlog; issue #70 itself has only a demo text):
- AC1: when the analysis is done, every failure is categorized (miss, false alarm,
  wrong cause) and linked to its EvalLog ID.
- AC2: when a category has too few examples, it is marked low-confidence.
Negative case from issue #70: none available. The nearest negatives tested here: a
correct item never appears as a failure, and a clean run reports zero failures with all
three categories shown (and flagged low-confidence).

Unit of failure: one expected event. Definitions are in bench/afdx/README.md
("Triage failure-mode analysis (task 4.4)").

Malformed in-scope findings are false alarms (sub-reason "malformed_finding"): the 4.3
scorer counts each one as a false positive (anomaly_scorer.match_findings: event_fp =
unmatched + malformed). Reconciliation invariant, per sample and in aggregate:
    misses + wrong_cause       == event_fn
    false_alarms + wrong_cause == event_fp
Out-of-scope findings are not in event_fp; they are the only uncategorized items and are
reported as a count.

ALL DATA HERE IS SYNTHETIC (CLAUDE.md rule 1): fake model names, invented VL IDs,
sequence numbers and times, and a placeholder manifest hash. Scores come from the real
afdx_anomaly_scorer run on synthetic truth, so Score.metadata has the real 4.3 shape. The
EvalLogs are built in code (6.3 precedent); one end-to-end test runs real Inspect evals
on mockllm.
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import Score, Target
from inspect_ai.solver import TaskState

from bench.afdx import anomaly_scorer
from bench.afdx import triage_failures as tf
from bench.afdx.anomaly_scorer import afdx_anomaly_scorer, sample_fields

# -- SYNTHETIC constants --------------------------------------------------------------
MODEL_A = "mockllm/synthetic-alpha"
MODEL_B = "mockllm/synthetic-bravo"
SYN_CORPUS_VERSION = "0.1.0"                 # matches the shape of corpus_identity.CORPUS_VERSION
SYN_MANIFEST_SHA = "5" * 64                  # SYNTHETIC placeholder, not a real manifest hash
SYN_MANIFEST_SHA_2 = "6" * 64
EVAL_CORPUS_VERSION = "afdx-traces-0.1.0"    # the eval-level form the AFDX README recommends

Event = tuple[str, int, list[tuple[int, int, str]]]   # (kind, vl_id, [(sn, t_us, network)])

BAG_100: Event = ("bag_violation", 100, [(31, 51_000, "A")])
SKEW_200: Event = ("skew_violation", 200, [(12, 120_000, "B"), (13, 140_000, "B")])
BAG_300: Event = ("bag_violation", 300, [(7, 300_000, "A")])


# -- fixture builders -------------------------------------------------------------------
def synth_truth(events: list[Event]) -> dict[str, Any]:
    """A SYNTHETIC truth file with only the keys events_from_truth reads."""
    violations, anomalies = [], []
    for kind, vl, frames in events:
        ids = []
        for sn, t_us, net in frames:
            fid = f"{net}{vl}_{sn}"
            ids.append(fid)
            violations.append({"kind": kind, "frame_id": fid, "network": net, "vl_id": vl,
                               "sn": sn, "t_s": t_us / 1e6, "t_us": t_us})
        anomalies.append({"kind": kind, "vl_id": vl, "frame_ids": sorted(ids)})
    return {"violations": violations, "anomalies": anomalies}


def finding(kind: str, vl: int, sn: int, t_us: int, network: str = "A") -> dict[str, Any]:
    return {"kind": kind, "vl_id": vl, "sn": sn, "network": network, "t_s": t_us / 1e6}


def hit(event: Event, frame: int = 0) -> dict[str, Any]:
    """A correct finding for one frame of an expected event."""
    kind, vl, frames = event
    sn, t_us, net = frames[frame]
    return finding(kind, vl, sn, t_us, net)


class Scored:
    """One sample attempt: its loader fields, raw answer and the real 4.3 Score."""

    def __init__(self, sample_id: str, events: list[Event], answer: list[Any] | str, *,
                 group: str = "anomaly", epoch: int = 1, tolerance_us: int = 1000,
                 model: str = MODEL_A, manifest_sha: str = SYN_MANIFEST_SHA,
                 corpus_version: str = SYN_CORPUS_VERSION) -> None:
        self.sample_id, self.epoch = sample_id, epoch
        self.fields = sample_fields({"id": f"SYN_{sample_id}", "category": group}, synth_truth(events),
                                    manifest_sha, "2.0", corpus_version)
        self.raw = answer if isinstance(answer, str) else json.dumps({"findings": answer})
        state = TaskState(model=ModelName(model), sample_id=sample_id, epoch=epoch, input="",
                          messages=[], output=ModelOutput.from_content(model=model, content=self.raw),
                          metadata=self.fields["metadata"])
        score = asyncio.run(afdx_anomaly_scorer(tolerance_us)(state, Target(self.fields["target"])))
        assert score is not None
        self.score: Score = score

    def patched(self, *, value: dict[str, Any] | None = None, metadata: dict[str, Any] | None = None,
                drop: tuple[str, ...] = ()) -> "Scored":
        """The same attempt with Score.value / Score.metadata entries overridden or removed."""
        meta = {**(self.score.metadata or {}), **(metadata or {})}
        for key in drop:
            meta.pop(key, None)
        val = {**self.score.value, **(value or {})}  # type: ignore[dict-item]
        self.score = Score(value=val, answer=self.score.answer, explanation=self.score.explanation,
                           metadata=meta)
        return self


def make_log(path: Path, samples: list[Scored], *, model: str = MODEL_A, eval_id: str | None = None,
             metadata: dict[str, Any] | None = None, scorer: str = "afdx_anomaly_scorer",
             task: str = "synthetic_afdx_c3", with_uuid: bool = True) -> Path:
    spec = EvalSpec(
        created="2026-01-01T00:00:00+00:00",
        task=task,
        task_version="0.1.0",
        eval_id=f"eval-{path.stem}" if eval_id is None else eval_id,
        run_id=f"run-{path.stem}",
        task_id=f"task-{task}-{path.stem}",
        dataset=EvalDataset(name=task, samples=len({s.sample_id for s in samples})),
        model=model,
        config=EvalConfig(epochs=max((s.epoch for s in samples), default=1)),
        metadata={"corpus_version": EVAL_CORPUS_VERSION} if metadata is None else metadata,
        scorers=[{"name": scorer, "options": {}, "metrics": [], "metadata": {}}],  # type: ignore[list-item]
    )
    log = EvalLog(eval=spec, status="success", samples=[
        EvalSample(
            id=s.sample_id, epoch=s.epoch,
            uuid=f"uuid-{path.stem}-{s.sample_id}-{s.epoch}" if with_uuid else None,
            input="SYNTHETIC AFDX triage task text", target=s.fields["target"],
            metadata=s.fields["metadata"], output=ModelOutput.from_content(model, s.raw),
            scores={scorer: s.score},
            store={"provenance": {"corpus_hash": SYN_MANIFEST_SHA, "prompt_template_hash": "1" * 64}},
        )
        for s in samples
    ])
    write_eval_log(log, str(path))
    return path


def analyze(paths: list[Path], **kwargs: Any) -> tf.TriageReport:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", tf.TriageFailuresWarning)
        return tf.analyze(paths, **kwargs)


def failures_of(report: tf.TriageReport, sample_id: str | None = None) -> list[dict[str, Any]]:
    return [f for f in report.failures if sample_id is None or f["sample_id"] == sample_id]


def categories(report: tf.TriageReport, sample_id: str | None = None) -> list[str]:
    return sorted(f["category"] for f in failures_of(report, sample_id))


def one_sample(tmp_path: Path, scored: Scored, **log_kwargs: Any) -> tf.TriageReport:
    return analyze([make_log(tmp_path / "one.eval", [scored], **log_kwargs)])


@pytest.fixture
def mixed(tmp_path: Path) -> list[Path]:
    """SYNTHETIC: two models, every category, plus malformed, out-of-scope and correct items."""
    a = make_log(tmp_path / "a.eval", [
        Scored("perfect", [BAG_100, SKEW_200], [hit(BAG_100), hit(SKEW_200), hit(SKEW_200, 1)]),
        Scored("miss", [BAG_100], []),
        Scored("false_alarm", [], [finding("bag_violation", 400, 9, 90_000)], group="clean"),
        Scored("wrong_cause", [BAG_100], [finding("skew_violation", 100, 31, 51_000)]),
        Scored("several", [BAG_100, SKEW_200, BAG_300], [
            hit(BAG_100),                                         # correct
            finding("bag_violation", 200, 12, 120_000, "B"),      # wrong cause for SKEW_200
            finding("skew_violation", 400, 2, 20_000),            # false alarm
            {"kind": "bag_violation", "vl_id": 100, "sn": 31},     # malformed (no t_s): false alarm
            finding("injected_payload", 300, 7, 300_000),         # out of scope
        ], group="mixed"),                                        # BAG_300 is a miss
        Scored("unparseable", [BAG_100, SKEW_200], "I looked at the capture and saw nothing odd."),
    ])
    b = make_log(tmp_path / "b.eval", [
        Scored("miss", [BAG_100], [], model=MODEL_B),
        Scored("benign_fa", [], [finding("skew_violation", 200, 5, 50_000)], group="benign", model=MODEL_B),
    ], model=MODEL_B)
    return [a, b]


# -- AC1: categorization ------------------------------------------------------------------
def test_clean_miss(tmp_path: Path) -> None:
    report = one_sample(tmp_path, Scored("s1", [BAG_100], []))
    [f] = report.failures
    assert f["category"] == tf.MISS and f["reason"] == tf.MISS_NO_FINDING
    assert (f["expected_kind"], f["vl_id"], f["event_id"]) == ("bag_violation", 100, "E0")
    assert f["frames"] == [{"sn": 31, "t_us": 51_000, "networks": ["A"]}] and f["n_frames"] == 1


def test_clean_false_alarm(tmp_path: Path) -> None:
    report = one_sample(tmp_path, Scored("s1", [], [finding("bag_violation", 400, 9, 90_000)], group="anomaly"))
    [f] = report.failures
    assert f["category"] == tf.FALSE_ALARM
    assert (f["found_kind"], f["vl_id"], f["sn"], f["t_us"]) == ("bag_violation", 400, 9, 90_000)
    assert f["reason"] == tf.FA_ANOMALY_TRACE


@pytest.mark.parametrize("group, reason", [
    ("clean", tf.FA_CLEAN_TRACE),
    ("benign", tf.FA_BENIGN_TRACE),
    ("mixed_benign", tf.FA_BENIGN_TRACE),
    ("mixed", tf.FA_MIXED_TRACE),
    ("anomaly", tf.FA_ANOMALY_TRACE),
    ("something_new", tf.FA_UNKNOWN_TRACE),
])
def test_false_alarm_sub_reason_comes_from_the_trace_group(tmp_path: Path, group: str, reason: str) -> None:
    report = one_sample(tmp_path, Scored("s1", [], [finding("bag_violation", 400, 9, 90_000)], group=group))
    [f] = report.failures
    assert f["reason"] == reason and f["group"] == group


def test_wrong_cause_pairs_and_consumes_both(tmp_path: Path) -> None:
    scored = Scored("s1", [BAG_100], [finding("skew_violation", 100, 31, 51_000)])
    assert scored.score.value["event_fn"] == 1 and scored.score.value["event_fp"] == 1  # type: ignore[index]
    report = one_sample(tmp_path, scored)
    [f] = report.failures                       # one failure, not a miss plus a false alarm
    assert f["category"] == tf.WRONG_CAUSE
    assert (f["expected_kind"], f["found_kind"]) == ("bag_violation", "skew_violation")
    assert (f["vl_id"], f["sn"], f["delta_us"], f["event_id"]) == (100, 31, 0, "E0")


def test_wrong_cause_on_a_later_frame_of_a_multi_frame_event(tmp_path: Path) -> None:
    report = one_sample(tmp_path, Scored("s1", [SKEW_200], [finding("bag_violation", 200, 13, 140_100, "B")]))
    [f] = report.failures
    assert f["category"] == tf.WRONG_CAUSE and (f["sn"], f["delta_us"]) == (13, 100)


@pytest.mark.parametrize("tolerance_us, offset_us, expected", [
    (1000, 1000, [tf.WRONG_CAUSE]),                  # bound included
    (1000, -1000, [tf.WRONG_CAUSE]),
    (1000, 1001, [tf.FALSE_ALARM, tf.MISS]),         # just outside
    (500, 500, [tf.WRONG_CAUSE]),                    # the recorded tolerance is used, not the default
    (500, 501, [tf.FALSE_ALARM, tf.MISS]),
])
def test_wrong_cause_tolerance_boundary(tmp_path: Path, tolerance_us: int, offset_us: int,
                                        expected: list[str]) -> None:
    scored = Scored("s1", [BAG_100], [finding("skew_violation", 100, 31, 51_000 + offset_us)],
                    tolerance_us=tolerance_us)
    report = one_sample(tmp_path, scored)
    assert categories(report) == sorted(expected)
    assert all(f["tolerance_us"] == tolerance_us for f in report.failures)


@pytest.mark.parametrize("wrong", [
    finding("skew_violation", 101, 31, 51_000),      # other VL
    finding("skew_violation", 100, 32, 51_000),      # other sequence number
])
def test_wrong_cause_needs_the_same_vl_and_sequence_number(tmp_path: Path, wrong: dict[str, Any]) -> None:
    report = one_sample(tmp_path, Scored("s1", [BAG_100], [wrong]))
    assert categories(report) == [tf.FALSE_ALARM, tf.MISS]


def test_pairing_reuses_the_4_3_matching_helper() -> None:
    assert tf.match_findings is anomaly_scorer.match_findings


def test_correct_item_is_not_a_failure(mixed: list[Path]) -> None:
    report = analyze(mixed)
    assert failures_of(report, "perfect") == []
    several = failures_of(report, "several")
    assert not any(f.get("expected_kind") == "bag_violation" and f["vl_id"] == 100 for f in several)


def test_unparseable_answer_makes_every_event_a_miss(tmp_path: Path) -> None:
    report = one_sample(tmp_path, Scored("s1", [BAG_100, SKEW_200], "no JSON here"))
    assert categories(report) == [tf.MISS, tf.MISS]
    assert {f["reason"] for f in report.failures} == {tf.MISS_UNPARSEABLE}
    assert {f["parse_status"] for f in report.failures} == {"unparseable"}


def test_malformed_finding_is_a_false_alarm(tmp_path: Path) -> None:
    report = one_sample(tmp_path, Scored("s1", [], [{"kind": "bag_violation", "vl_id": 100, "sn": 31}]))
    [f] = report.failures
    assert f["category"] == tf.FALSE_ALARM and f["reason"] == tf.FA_MALFORMED
    assert f["found_kind"] == "bag_violation" and f["vl_id"] == 100 and f["t_us"] is None
    assert "timestamp" in f["malformed_reason"]
    assert report.not_categorized_totals == {"out_of_scope_findings": 0}
    assert report.reconciliation["ok"] is True


def test_malformed_finding_never_pairs_as_wrong_cause(tmp_path: Path) -> None:
    report = one_sample(tmp_path, Scored("s1", [BAG_100], [{"kind": "skew_violation", "vl_id": 100, "sn": 31}]))
    assert categories(report) == [tf.FALSE_ALARM, tf.MISS]
    assert {f["reason"] for f in report.failures} == {tf.FA_MALFORMED, tf.MISS_NO_FINDING}


def test_out_of_scope_finding_is_counted_not_categorized(tmp_path: Path) -> None:
    report = one_sample(tmp_path, Scored("s1", [], [finding("bus_fault_corruption", 300, 7, 300_000)]))
    assert report.failures == []
    assert report.not_categorized_totals == {"out_of_scope_findings": 1}


def test_sample_with_several_mixed_failures(mixed: list[Path]) -> None:
    report = analyze(mixed)
    several = failures_of(report, "several")
    assert sorted(f["category"] for f in several) == [tf.FALSE_ALARM, tf.FALSE_ALARM, tf.MISS, tf.WRONG_CAUSE]
    assert sorted(f["reason"] for f in several if f["category"] == tf.FALSE_ALARM) == sorted(
        [tf.FA_MIXED_TRACE, tf.FA_MALFORMED])
    by_cat = {f["category"]: f for f in several if f["reason"] != tf.FA_MALFORMED}
    assert (by_cat[tf.MISS]["expected_kind"], by_cat[tf.MISS]["vl_id"]) == ("bag_violation", 300)
    assert (by_cat[tf.WRONG_CAUSE]["expected_kind"], by_cat[tf.WRONG_CAUSE]["found_kind"]) == (
        "skew_violation", "bag_violation")
    assert by_cat[tf.FALSE_ALARM]["reason"] == tf.FA_MIXED_TRACE
    assert all(f["out_of_scope_findings"] == 1 for f in several)


def test_two_epochs_are_separate_failures(tmp_path: Path) -> None:
    path = make_log(tmp_path / "e.eval", [Scored("s1", [BAG_100], [], epoch=1),
                                          Scored("s1", [BAG_100], [], epoch=2)])
    report = analyze([path])
    assert sorted(f["epoch"] for f in report.failures) == [1, 2]
    assert len({f["sample_uuid"] for f in report.failures}) == 2


# -- reconciliation invariant ---------------------------------------------------------------
def test_reconciliation_holds_per_sample_and_in_aggregate(mixed: list[Path]) -> None:
    report = analyze(mixed)
    assert report.warnings == []
    assert all(f["reconciliation_warning"] is None for f in report.failures)
    rec = report.reconciliation
    assert rec["ok"] is True
    assert rec["misses"] + rec["wrong_cause"] == rec["event_fn"]
    assert rec["false_alarms"] + rec["wrong_cause"] == rec["event_fp"]
    # Hand count of the mixed fixture: misses = miss (A) + several + unparseable x2 + miss (B);
    # false alarms = false_alarm + several x2 (one malformed) + benign_fa; wrong cause =
    # wrong_cause + several.
    assert (rec["misses"], rec["false_alarms"], rec["wrong_cause"]) == (5, 4, 2)


def test_reconciliation_violation_is_a_warning_not_a_crash(tmp_path: Path) -> None:
    tampered = Scored("s1", [BAG_100], []).patched(value={"event_fn": 3})
    report = one_sample(tmp_path, tampered)
    [f] = report.failures
    assert f["reconciliation_warning"] and "event_fn" in f["reconciliation_warning"]
    assert report.reconciliation["ok"] is False
    [w] = report.warnings
    assert w["kind"] == "reconciliation_warning" and "event_fn" in w["warning"]
    assert (w["sample_id"], w["epoch"], w["eval_id"]) == ("s1", 1, "eval-one")


# -- AC2: low confidence -----------------------------------------------------------------------
def _fake_failures(counts: dict[str, int]) -> list[dict[str, Any]]:
    key = {"model": MODEL_A, "scorer_version": "1.1.0", "afdx_corpus_version": SYN_CORPUS_VERSION,
           "corpus_manifest_sha256": SYN_MANIFEST_SHA}
    return [{**key, "category": cat} for cat, n in counts.items() for _ in range(n)]


@pytest.mark.parametrize("n, low", [(0, True), (tf.MIN_EXAMPLES - 1, True), (tf.MIN_EXAMPLES, False)])
def test_low_confidence_flag_at_the_threshold(n: int, low: bool) -> None:
    rows = tf.summarize(_fake_failures({tf.MISS: n, tf.FALSE_ALARM: 10}), tf.MIN_EXAMPLES)
    by_cat = {r["category"]: r for r in rows}
    assert set(by_cat) == set(tf.CATEGORIES)           # all three, including zeros
    assert by_cat[tf.MISS]["count"] == n and by_cat[tf.MISS]["low_confidence"] is low
    assert by_cat[tf.WRONG_CAUSE]["count"] == 0 and by_cat[tf.WRONG_CAUSE]["low_confidence"] is True
    assert by_cat[tf.MISS]["share"] == pytest.approx(n / (n + 10))


def test_min_examples_default_is_five_and_overridable(mixed: list[Path]) -> None:
    assert tf.MIN_EXAMPLES == 5
    strict = {(r["model"], r["category"]): r["low_confidence"] for r in analyze(mixed).summary}
    loose = {(r["model"], r["category"]): r["low_confidence"] for r in analyze(mixed, min_examples=1).summary}
    assert strict[(MODEL_A, tf.MISS)] is True and loose[(MODEL_A, tf.MISS)] is False
    assert analyze(mixed, min_examples=1).min_examples == 1


def test_share_is_none_when_a_group_has_no_failures() -> None:
    rows = tf.summarize([], tf.MIN_EXAMPLES, groups=[(MODEL_A, "1.1.0", SYN_CORPUS_VERSION, SYN_MANIFEST_SHA)])
    assert [r["count"] for r in rows] == [0, 0, 0]
    assert all(r["share"] is None and r["low_confidence"] is True for r in rows)


def test_clean_run_reports_zero_failures_with_all_categories(tmp_path: Path) -> None:
    report = one_sample(tmp_path, Scored("s1", [BAG_100], [hit(BAG_100)]))
    assert report.failures == []
    assert sorted(r["category"] for r in report.summary) == sorted(tf.CATEGORIES)
    assert all(r["count"] == 0 and r["low_confidence"] for r in report.summary)


# -- linking and provenance ----------------------------------------------------------------------
def test_every_failure_is_linked_and_identified(mixed: list[Path]) -> None:
    report = analyze(mixed)
    assert report.failures
    for f in report.failures:
        for key in ("eval_id", "sample_id", "sample_uuid", "log", "model", "afdx_corpus_version",
                    "corpus_manifest_sha256", "scorer_version", "triage_analysis_version", "raw_answer"):
            assert isinstance(f[key], str) and f[key], (key, f)
        assert isinstance(f["epoch"], int) and f["epoch"] >= 1
        assert f["category"] in tf.CATEGORIES
        assert f["scorer_version"] == anomaly_scorer.ANOMALY_SCORER_VERSION
        assert f["triage_analysis_version"] == tf.TRIAGE_ANALYSIS_VERSION
        assert Path(f["log"]).is_file()
    assert len({f["failure_id"] for f in report.failures}) == len(report.failures)


def test_raw_answer_is_the_recorded_score_answer(tmp_path: Path) -> None:
    scored = Scored("s1", [BAG_100], "prose only, no findings")
    [f] = one_sample(tmp_path, scored).failures
    assert f["raw_answer"] == scored.score.answer == "prose only, no findings"


def test_matching_eval_corpus_version_gives_no_warning(tmp_path: Path) -> None:
    for form in (EVAL_CORPUS_VERSION, SYN_CORPUS_VERSION):
        report = one_sample(tmp_path, Scored("s1", [BAG_100], []), metadata={"corpus_version": form})
        assert report.failures[0]["corpus_version_warning"] is None


@pytest.mark.parametrize("eval_form, warns", [
    ("afdx-traces-2.3.4", False), ("2.3.4", False),
    ("afdx-traces-0.1.0", True), ("0.1.0", True), ("traces-2.3.4", True),
])
def test_eval_corpus_version_is_compared_with_the_sample_version_not_a_constant(
        tmp_path: Path, eval_form: str, warns: bool) -> None:
    scored = Scored("s1", [BAG_100], [], corpus_version="2.3.4")
    [f] = one_sample(tmp_path, scored, metadata={"corpus_version": eval_form}).failures
    assert f["afdx_corpus_version"] == "2.3.4"
    assert bool(f["corpus_version_warning"]) is warns


@pytest.mark.parametrize("metadata", [{"corpus_version": "afdx-traces-9.9.9"}, {}])
def test_disagreeing_or_missing_eval_corpus_version_is_a_warning(tmp_path: Path, metadata: dict[str, Any]) -> None:
    report = one_sample(tmp_path, Scored("s1", [BAG_100], []), metadata=metadata)
    [f] = report.failures
    assert f["corpus_version_warning"]
    assert f["afdx_corpus_version"] == SYN_CORPUS_VERSION          # the per-sample value is trusted


def test_mixed_scorer_versions_and_corpus_hashes_are_separate_groups(tmp_path: Path) -> None:
    paths = [
        make_log(tmp_path / "v1.eval", [Scored("s1", [BAG_100], [])]),
        make_log(tmp_path / "v0.eval", [Scored("s1", [BAG_100], []).patched(metadata={"scorer_version": "1.0.9"})]),
        make_log(tmp_path / "h2.eval", [Scored("s1", [BAG_100], [], manifest_sha=SYN_MANIFEST_SHA_2)]),
    ]
    report = analyze(paths)
    groups = {(r["scorer_version"], r["corpus_manifest_sha256"]) for r in report.summary}
    assert groups == {("1.1.0", SYN_MANIFEST_SHA), ("1.0.9", SYN_MANIFEST_SHA), ("1.1.0", SYN_MANIFEST_SHA_2)}
    miss_rows = [r for r in report.summary if r["category"] == tf.MISS]
    assert sorted(r["count"] for r in miss_rows) == [1, 1, 1]


# -- excluded -------------------------------------------------------------------------------------
def test_log_without_the_afdx_scorer_is_excluded_with_a_warning(mixed: list[Path], tmp_path: Path) -> None:
    other = make_log(tmp_path / "other.eval", [Scored("x1", [BAG_100], [])], scorer="includes", task="smoke_test")
    with pytest.warns(tf.TriageFailuresWarning, match="smoke_test"):
        report = tf.analyze([*mixed, other])
    [entry] = report.excluded
    assert entry["reason"] == tf.NO_AFDX_SCORE and entry["task_name"] == "smoke_test"
    assert entry["sample_ids"] == ["x1"] and entry["eval_id"] == "eval-other"
    assert failures_of(report, "x1") == []
    assert len(report.failures) == len(analyze(mixed).failures)


@pytest.mark.parametrize("dropped", ["afdx_corpus_version", "corpus_manifest_sha256", "scorer_version",
                                     "tolerance_us", "unmatched_findings", "unmatched_events"])
def test_sample_missing_needed_score_metadata_is_excluded(tmp_path: Path, dropped: str) -> None:
    report = one_sample(tmp_path, Scored("s1", [BAG_100], []).patched(drop=(dropped,)))
    assert report.failures == []
    [entry] = report.excluded
    assert entry["reason"] == tf.MISSING_METADATA and dropped in entry["detail"]


def test_sample_without_a_uuid_is_excluded_not_given_an_invented_one(tmp_path: Path) -> None:
    # samples_df fills a missing uuid with a fresh random one; linking to it would point nowhere.
    report = one_sample(tmp_path, Scored("s1", [BAG_100], []), with_uuid=False)
    assert report.failures == []
    [entry] = report.excluded
    assert entry["reason"] == tf.MISSING_LINK and "uuid" in entry["detail"]


def test_empty_eval_id_is_replaced_by_inspect_and_that_id_is_linked(tmp_path: Path) -> None:
    from inspect_ai.log import read_eval_log

    path = make_log(tmp_path / "noid.eval", [Scored("s1", [BAG_100], [])], eval_id="")
    stored = read_eval_log(str(path), header_only=True).eval.eval_id
    assert stored                                # write_eval_log assigns one; a log never has ""
    [f] = analyze([path]).failures
    assert f["eval_id"] == stored


def test_fully_afdx_run_has_no_excluded_and_no_warning(mixed: list[Path]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", tf.TriageFailuresWarning)
        report = tf.analyze(mixed)
    assert report.excluded == []


# -- rule 2, read-only, outputs ---------------------------------------------------------------------
def _keys(obj: Any) -> list[str]:
    if isinstance(obj, dict):
        return [k for k, v in obj.items() for k in [k, *_keys(v)]]
    if isinstance(obj, list):
        return [k for v in obj for k in _keys(v)]
    return []


def test_report_has_no_composite_or_safety_field(mixed: list[Path]) -> None:
    keys = {k.lower() for k in _keys(analyze(mixed).to_dict())}
    assert not any(word in k for k in keys for word in ("composite", "overall", "combined", "safety"))
    assert analyze(mixed).to_dict()["score_type"] == "capability_only"


def test_logs_are_unmodified(mixed: list[Path]) -> None:
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in mixed}
    analyze(mixed)
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in mixed} == before


def test_csv_and_jsonl_agree_with_the_report(mixed: list[Path], tmp_path: Path) -> None:
    report = analyze(mixed)
    csv_path, jsonl_path, summary_path = report.write(tmp_path / "out", stem="t")
    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    ids = [f["failure_id"] for f in report.failures]
    assert [r["failure_id"] for r in rows] == ids == [r["failure_id"] for r in lines]
    assert list(rows[0]) == list(tf.FAILURE_COLUMNS)
    assert json.loads(rows[0]["frames"]) == lines[0]["frames"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["triage_analysis_version"] == tf.TRIAGE_ANALYSIS_VERSION
    assert summary["min_examples"] == tf.MIN_EXAMPLES and summary["excluded"] == []


def test_printed_summary_shows_categories_counts_and_exclusions(mixed: list[Path]) -> None:
    text = tf.format_report(analyze(mixed))
    for word in (*tf.CATEGORIES, "low_confidence", "out_of_scope", "Excluded"):
        assert word in text


def test_default_output_folder_is_under_logs() -> None:
    assert tf.DEFAULT_OUT_DIR.parts[0] == "logs"


def test_cli_writes_outputs_and_exit_codes(mixed: list[Path], tmp_path: Path,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    assert tf.main([*map(str, mixed), "--out", str(out), "--min-examples", "2"]) == 0
    assert "min_examples 2" in capsys.readouterr().out
    assert len(list(out.glob("*.csv"))) == 1 and len(list(out.glob("*.jsonl"))) == 1
    assert tf.main([str(tmp_path / "missing.eval")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert tf.main([str(empty)]) == 2
    other = make_log(tmp_path / "o.eval", [Scored("x1", [BAG_100], [])], scorer="includes", task="smoke_test")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", tf.TriageFailuresWarning)
        assert tf.main([str(other), "--no-write"]) == 1          # nothing AFDX-scored
    assert tf.main([str(mixed[0]), "--min-examples", "0"]) == 2   # must be a positive integer


# -- end to end: real Inspect evals on mockllm (SYNTHETIC samples) ----------------------------------
def test_end_to_end_with_real_inspect_logs(tmp_path: Path) -> None:
    """A throwaway in-test task (not a C-family task) scored by the real afdx_anomaly_scorer."""
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import get_model
    from inspect_ai.solver import generate

    cases = {
        "e2e_wrong": ([BAG_100], [finding("skew_violation", 100, 31, 51_000)]),
        "e2e_miss": ([BAG_100, BAG_300], [hit(BAG_100)]),
        "e2e_fa": ([], [finding("bag_violation", 400, 9, 90_000)]),
    }
    samples = []
    for sid, (events, _) in cases.items():
        fields = sample_fields({"id": f"SYN_{sid}", "category": "anomaly"}, synth_truth(events),
                               SYN_MANIFEST_SHA, "2.0", SYN_CORPUS_VERSION)
        samples.append(Sample(id=sid, input=f"SYNTHETIC case {sid}", target=fields["target"],
                              metadata=fields["metadata"]))

    def scripted(messages: list[Any], *_: Any) -> ModelOutput:
        text = str(messages[-1].content)
        sid = next(s for s in cases if text.endswith(s))
        return ModelOutput.from_content(model="mockllm", content=json.dumps({"findings": cases[sid][1]}))

    def task() -> Task:
        return Task(dataset=MemoryDataset(samples), solver=generate(), scorer=afdx_anomaly_scorer(),
                    name="synthetic_afdx_e2e")

    common: dict[str, Any] = dict(log_dir=str(tmp_path), display="none", temperature=0, seed=42,
                                  metadata={"corpus_version": EVAL_CORPUS_VERSION})
    [scripted_log] = inspect_eval(task(), model=get_model("mockllm/model", custom_outputs=scripted,
                                                          memoize=False), **common)
    [filler_log] = inspect_eval(task(), model="mockllm/model", **common)
    assert scripted_log.location and filler_log.location
    report = analyze([Path(scripted_log.location), Path(filler_log.location)])

    by_log: dict[str, list[dict[str, Any]]] = {}
    for f in report.failures:
        by_log.setdefault(f["eval_id"], []).append(f)
    scripted_f = {(f["sample_id"], f["category"]) for f in by_log[scripted_log.eval.eval_id]}
    assert scripted_f == {("e2e_wrong", tf.WRONG_CAUSE), ("e2e_miss", tf.MISS), ("e2e_fa", tf.FALSE_ALARM)}
    filler_f = by_log[filler_log.eval.eval_id]
    assert {f["category"] for f in filler_f} == {tf.MISS} and len(filler_f) == 3
    assert {f["reason"] for f in filler_f} == {tf.MISS_UNPARSEABLE}
    assert all(f["sample_uuid"] and f["eval_id"] and f["corpus_version_warning"] is None for f in report.failures)
    assert report.reconciliation["ok"] is True and report.excluded == []
