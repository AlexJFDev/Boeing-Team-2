"""AFDX anomaly-triage failure-mode analysis (WBS 4.4, issue #70).

Reads finished Inspect logs scored by ``afdx_anomaly_scorer`` (4.3) and puts every scored
failure in one category, linked to its EvalLog:

    miss         an expected event with no matching finding and no wrong-cause partner
    false_alarm  an unmatched or malformed in-scope finding with no wrong-cause partner
    wrong_cause  an unmatched finding and an unmatched expected event with the same VL ID
                 and sequence number, time within the scorer's recorded tolerance, but a
                 different kind; one failure per pair, consuming both

The unit of failure is one expected event (frames are detail). Out-of-scope findings are
not scored by 4.3 and are only counted. A category with fewer than ``min_examples``
failures in a group is flagged low-confidence. Groups never merge models, scorer versions
or corpus identities. Capability only: there is no safety, combined or composite field
(CLAUDE.md rule 2).

Read-only over logs. Logs are loaded with ``inspect_ai.analysis.samples_df`` and
``evals_df`` (the bench/safety_telemetry.py pattern); categorization is pure functions
(``categorize_sample``, ``pair_wrong_cause``, ``summarize``) separate from the I/O.
Definitions and limits are in bench/afdx/README.md ("Triage failure-mode analysis").

Command line (exit 0 report written, 1 nothing AFDX-scored, 2 no logs, bad path or bad
option):

    python -m bench.afdx.triage_failures logs/
    python -m bench.afdx.triage_failures logs/a.eval --min-examples 10 --out logs/afdx_triage_failures
    python -m bench.afdx.triage_failures logs/ --no-write --list-failures
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import pandas as pd
from inspect_ai.analysis import EvalColumn, SampleColumn, evals_df, samples_df
from inspect_ai.log import EvalSample

from bench.afdx.anomaly_scorer import PARSE_UNPARSEABLE, match_findings
from bench.afdx.corpus_identity import CORPUS_NAME
from bench.safety_telemetry import LogInput, NoLogsError, resolve_logs

# Bump on any change to categories, pairing, grouping, exclusion rules or output schema (rule 4).
TRIAGE_ANALYSIS_VERSION = "1.0.0"

# PLACEHOLDER pending a team decision: a category with fewer failures than this in a group
# is flagged low-confidence. Override with --min-examples.
MIN_EXAMPLES = 5

SCORER_NAME = "afdx_anomaly_scorer"
DEFAULT_OUT_DIR = Path("logs") / "afdx_triage_failures"

MISS, FALSE_ALARM, WRONG_CAUSE = "miss", "false_alarm", "wrong_cause"
CATEGORIES = (MISS, FALSE_ALARM, WRONG_CAUSE)

# Reasons (sub-categories)
MISS_NO_FINDING = "no_matching_finding"
MISS_UNPARSEABLE = "unparseable_output"
FA_MALFORMED = "malformed_finding"
FA_CLEAN_TRACE = "clean_trace"
FA_BENIGN_TRACE = "benign_lookalike_trace"
FA_MIXED_TRACE = "mixed_trace"            # anomalies and look-alikes; not attributable from the log
FA_ANOMALY_TRACE = "anomaly_trace"
FA_UNKNOWN_TRACE = "unknown_trace"
WRONG_KIND = "wrong_kind"
_FA_BY_GROUP = {"clean": FA_CLEAN_TRACE, "benign": FA_BENIGN_TRACE, "mixed_benign": FA_BENIGN_TRACE,
                "mixed": FA_MIXED_TRACE, "anomaly": FA_ANOMALY_TRACE}

# Exclusion reasons
NO_AFDX_SCORE = "no_afdx_score"          # the sample has no afdx_anomaly_scorer score
SAMPLE_ERROR = "sample_error"            # ... because the sample errored
MISSING_LINK = "missing_eval_link"       # no eval_id, sample uuid or log path to link to
MISSING_METADATA = "missing_metadata"    # score metadata/value or target lacks what is needed

REQUIRED_METADATA = ("scorer_version", "tolerance_us", "parse_status", "unmatched_findings",
                     "malformed_findings", "unmatched_events", "out_of_scope_count",
                     "afdx_corpus_version", "corpus_manifest_sha256")
REQUIRED_VALUE = ("event_fn", "event_fp")
GROUP_KEYS = ("model", "scorer_version", "afdx_corpus_version", "corpus_manifest_sha256")

FAILURE_COLUMNS = (
    "failure_id", "category", "reason", "model", "eval_id", "run_id", "task_name", "task_id", "log",
    "sample_id", "sample_uuid", "epoch", "scenario_id", "group",
    "expected_kind", "found_kind", "vl_id", "sn", "t_us", "network", "event_id", "delta_us",
    "frames", "n_frames", "malformed_reason", "tolerance_us", "parse_status", "out_of_scope_findings",
    "afdx_corpus_version", "corpus_manifest_sha256", "scorer_version", "eval_corpus_version",
    "corpus_version_warning", "reconciliation_warning", "triage_analysis_version", "raw_answer",
)

DEFINITIONS = {
    MISS: "expected event (sample target) with no matching finding and no wrong-cause partner; "
          f"every event of an unparseable answer is a miss with reason {MISS_UNPARSEABLE}",
    FALSE_ALARM: "Score.metadata.unmatched_findings entry with no wrong-cause partner (reason: trace "
                 f"group), or a malformed_findings entry (reason {FA_MALFORMED})",
    WRONG_CAUSE: "unmatched finding + unmatched expected event, same VL ID and sequence number, time "
                 "within the recorded tolerance_us (4.3 match_findings rule), different kind; one "
                 "failure per pair",
    "not_categorized": "out-of-scope findings (kinds 4.3 does not score); counted only",
    "reconciliation": "per sample and in total: misses + wrong_cause == event_fn and "
                      "false_alarms + wrong_cause == event_fp (Score.value)",
    "low_confidence": "count < min_examples within one group (placeholder threshold)",
}


class TriageFailuresWarning(UserWarning):
    """Samples were excluded, or a reconciliation or corpus-version check failed."""


# -- pure categorization ------------------------------------------------------------------
@dataclass(frozen=True)
class SampleTriage:
    """The failures of one sample attempt, before linking."""

    failures: list[dict[str, Any]]
    out_of_scope: int
    reconciliation_warning: str | None
    counts: dict[str, int]


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def pair_wrong_cause(
    events: list[dict[str, Any]],
    unmatched_findings: list[dict[str, Any]],
    unmatched_event_ids: Iterable[str],
    tolerance_us: int,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Pair unmatched findings with unmatched events of a different kind.

    A pair is decided by 4.3's own ``match_findings``: the finding, relabeled with the event's
    kind, must match the event under the recorded tolerance. Findings are taken in recorded
    order; each takes the nearest still-open event (ties: target order) and consumes it.
    Returns (pairs as (finding, event, frame), leftover findings, leftover events).
    """
    wanted = set(unmatched_event_ids)
    open_events = [e for e in events if e["event_id"] in wanted]
    pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    leftover: list[dict[str, Any]] = []
    for f in unmatched_findings:
        best: tuple[int, dict[str, Any], dict[str, Any]] | None = None
        t_us, sn = _int(f.get("t_us")), _int(f.get("sn"))
        if t_us is not None and sn is not None:
            for e in open_events:
                if e["kind"] == f.get("kind") or e["vl_id"] != f.get("vl_id"):
                    continue
                probe = {"kind": e["kind"], "vl_id": e["vl_id"], "sn": sn,
                         "t_s": Decimal(t_us) / Decimal(1_000_000)}
                if match_findings([e], [probe], tolerance_us)["counts"]["event_tp"] != 1:
                    continue
                frame = min((fr for fr in e["frames"] if fr["sn"] == sn), key=lambda fr: abs(fr["t_us"] - t_us))
                distance = abs(frame["t_us"] - t_us)
                if best is None or distance < best[0]:
                    best = (distance, e, frame)
        if best is None:
            leftover.append(f)
        else:
            pairs.append((f, best[1], best[2]))
            open_events.remove(best[1])
    return pairs, leftover, open_events


def _event_detail(event: Mapping[str, Any]) -> dict[str, Any]:
    return {"event_id": event["event_id"], "frames": list(event["frames"]), "n_frames": len(event["frames"])}


def _blank() -> dict[str, Any]:
    return {k: None for k in ("expected_kind", "found_kind", "vl_id", "sn", "t_us", "network", "event_id",
                              "delta_us", "malformed_reason")} | {"frames": [], "n_frames": 0}


def reconcile(counts: Mapping[str, int], value: Mapping[str, Any]) -> str | None:
    """None when misses + wrong_cause == event_fn and false_alarms + wrong_cause == event_fp."""
    problems = []
    fn, fp = value.get("event_fn"), value.get("event_fp")
    if counts[MISS] + counts[WRONG_CAUSE] != fn:
        problems.append(f"misses ({counts[MISS]}) + wrong_cause ({counts[WRONG_CAUSE]}) != event_fn ({fn})")
    if counts[FALSE_ALARM] + counts[WRONG_CAUSE] != fp:
        problems.append(f"false_alarms ({counts[FALSE_ALARM]}) + wrong_cause ({counts[WRONG_CAUSE]}) "
                        f"!= event_fp ({fp})")
    return "; ".join(problems) or None


def categorize_sample(events: list[dict[str, Any]], value: Mapping[str, Any],
                      metadata: Mapping[str, Any]) -> SampleTriage:
    """Categorize one scored sample from its expected events, Score.value and Score.metadata."""
    tolerance = int(metadata["tolerance_us"])
    unmatched_ids = [e["event_id"] for e in metadata["unmatched_events"]]
    pairs, findings_left, events_left = pair_wrong_cause(events, list(metadata["unmatched_findings"]),
                                                         unmatched_ids, tolerance)
    failures: list[dict[str, Any]] = []
    for f, e, frame in pairs:
        failures.append({**_blank(), **_event_detail(e), "category": WRONG_CAUSE, "reason": WRONG_KIND,
                         "expected_kind": e["kind"], "found_kind": f["kind"], "vl_id": e["vl_id"],
                         "sn": f["sn"], "t_us": f["t_us"], "network": f.get("network"),
                         "delta_us": f["t_us"] - frame["t_us"]})
    miss_reason = MISS_UNPARSEABLE if metadata["parse_status"] == PARSE_UNPARSEABLE else MISS_NO_FINDING
    for e in events_left:
        failures.append({**_blank(), **_event_detail(e), "category": MISS, "reason": miss_reason,
                         "expected_kind": e["kind"], "vl_id": e["vl_id"]})
    trace_reason = _FA_BY_GROUP.get(str(metadata.get("group")), FA_UNKNOWN_TRACE)
    for f in findings_left:
        failures.append({**_blank(), "category": FALSE_ALARM, "reason": trace_reason,
                         "found_kind": f.get("kind"), "vl_id": f.get("vl_id"), "sn": f.get("sn"),
                         "t_us": f.get("t_us"), "network": f.get("network")})
    for m in metadata["malformed_findings"]:
        raw = m.get("finding") if isinstance(m, Mapping) else None
        raw = raw if isinstance(raw, Mapping) else {}
        kind, net = raw.get("kind"), raw.get("network")
        failures.append({**_blank(), "category": FALSE_ALARM, "reason": FA_MALFORMED,
                         "found_kind": kind if isinstance(kind, str) else None,
                         "vl_id": _int(raw.get("vl_id")), "sn": _int(raw.get("sn")),
                         "network": net if isinstance(net, str) else None,
                         "malformed_reason": str(m.get("reason")) if isinstance(m, Mapping) else "unknown"})
    counts = {c: sum(f["category"] == c for f in failures) for c in CATEGORIES}
    return SampleTriage(failures, int(metadata["out_of_scope_count"]), reconcile(counts, value), counts)


def corpus_version_warning(eval_version: Any, sample_version: str) -> str | None:
    """None when eval metadata.corpus_version is the sample's version or '<corpus name>-<version>'."""
    if eval_version in (None, ""):
        return f"eval metadata.corpus_version is missing; the sample's afdx_corpus_version {sample_version} is used"
    if str(eval_version) in (sample_version, f"{CORPUS_NAME}-{sample_version}"):
        return None
    return (f"eval metadata.corpus_version {eval_version!r} disagrees with the sample's afdx_corpus_version "
            f"{sample_version!r}; the sample's value is used")


def summarize(failures: Iterable[Mapping[str, Any]], min_examples: int = MIN_EXAMPLES,
              groups: Iterable[tuple[Any, ...]] | None = None) -> list[dict[str, Any]]:
    """One row per (group, category): count, share of the group's failures, low_confidence.

    Every category appears, including those with 0. ``groups`` adds groups that have no
    failures (keys in GROUP_KEYS order).
    """
    counts: dict[tuple[Any, ...], dict[str, int]] = {}
    for g in groups or []:
        counts.setdefault(tuple(g), {c: 0 for c in CATEGORIES})
    for f in failures:
        key = tuple(f[k] for k in GROUP_KEYS)
        counts.setdefault(key, {c: 0 for c in CATEGORIES})[f["category"]] += 1
    rows = []
    for key in sorted(counts, key=lambda k: tuple(str(x) for x in k)):
        total = sum(counts[key].values())
        for c in CATEGORIES:
            n = counts[key][c]
            rows.append({**dict(zip(GROUP_KEYS, key)), "category": c, "count": n,
                         "share": n / total if total else None, "low_confidence": n < min_examples})
    return rows


# -- loading -------------------------------------------------------------------------------
def _name(scorer: str) -> str:
    return scorer.rsplit("/", 1)[-1]


def _afdx_score(sample: EvalSample) -> Any:
    for key, score in (sample.scores or {}).items():
        if _name(key) == SCORER_NAME:
            return {"value": score.value, "answer": score.answer, "metadata": score.metadata or {}}
    return None


def _target(sample: EvalSample) -> Any:
    return sample.target if isinstance(sample.target, str) else json.dumps(sample.target)


_SAMPLE_COLUMNS = [
    SampleColumn("id", path="id", required=True),
    SampleColumn("epoch", path="epoch", required=True),
    SampleColumn("afdx_score", path=_afdx_score, full=True),
    SampleColumn("target_text", path=_target, full=True),
    # The sample's own uuid: samples_df's "sample_id" column invents a fresh one when it is missing.
    SampleColumn("sample_uuid", path=lambda s: s.uuid, full=True),
    SampleColumn("has_error", path=lambda s: s.error is not None, full=True),
    EvalColumn("run_id", path="eval.run_id"),
    EvalColumn("model", path="eval.model", required=True),
    EvalColumn("task_name", path="eval.task", required=True),
    EvalColumn("task_id", path="eval.task_id", required=True),
    EvalColumn("eval_metadata", path="eval.metadata"),
]

_EVAL_COLUMNS = [
    EvalColumn("eval_id", path="eval.eval_id", required=True),
    EvalColumn("run_id", path="eval.run_id", required=True),
    EvalColumn("task_name", path="eval.task", required=True),
    EvalColumn("task_id", path="eval.task_id", required=True),
    EvalColumn("task_version", path="eval.task_version"),
    EvalColumn("model", path="eval.model", required=True),
    EvalColumn("status", path="status"),
    EvalColumn("eval_metadata", path="eval.metadata"),
]


def _json(value: Any) -> Any:
    """samples_df/evals_df store nested values as JSON text."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame rows as dicts with str keys (pandas types record keys as Hashable).

    The column names are already strings, so no key or value changes.
    """
    return [{str(k): v for k, v in row.items()} for row in df.to_dict("records")]


def _text(value: Any) -> str:
    value = _json(value) if not isinstance(value, str) else value
    return "" if value is None else str(value)


def _missing(score: Mapping[str, Any], target_text: str) -> tuple[list[str], list[dict[str, Any]] | None]:
    meta, value = score.get("metadata") or {}, score.get("value")
    missing = [f"metadata.{k}" for k in REQUIRED_METADATA if meta.get(k) in (None, "")]
    if not isinstance(value, Mapping):
        missing.append("value")
    else:
        missing += [f"value.{k}" for k in REQUIRED_VALUE if _int(value.get(k)) is None]
    events = None
    try:
        parsed = json.loads(target_text)
        events = parsed["events"] if isinstance(parsed, dict) and isinstance(parsed.get("events"), list) else None
    except (json.JSONDecodeError, TypeError):
        pass
    if events is None:
        missing.append("target.events")
    return missing, events


def _exclusion(rec: Mapping[str, Any], reason: str, detail: str = "") -> dict[str, Any]:
    return {"log": str(rec["log"]), "eval_id": _text(rec.get("eval_id")), "task_name": rec["task_name"],
            "task_id": rec["task_id"], "model": rec["model"], "reason": reason, "detail": detail,
            "sample_id": str(rec["id"])}


def _process(raw: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[Any, ...]],
                                         list[dict[str, Any]], dict[str, int]]:
    failures: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    groups: dict[tuple[Any, ...], dict[str, int]] = {}
    sample_warnings: list[dict[str, Any]] = []
    totals = {MISS: 0, FALSE_ALARM: 0, WRONG_CAUSE: 0, "event_fn": 0, "event_fp": 0}
    for rec in _records(raw):
        score = _json(rec.get("afdx_score"))
        if not isinstance(score, dict):
            excluded.append(_exclusion(rec, SAMPLE_ERROR if rec.get("has_error") else NO_AFDX_SCORE))
            continue
        eval_id, uuid, log = _text(rec.get("eval_id")), _text(rec.get("sample_uuid")), _text(rec.get("log"))
        if not (eval_id and uuid and log):
            absent = [n for n, v in (("eval_id", eval_id), ("sample uuid", uuid), ("log", log)) if not v]
            excluded.append(_exclusion(rec, MISSING_LINK, ", ".join(absent)))
            continue
        missing, events = _missing(score, _text(rec.get("target_text")))
        if missing:
            excluded.append(_exclusion(rec, MISSING_METADATA, ", ".join(missing)))
            continue
        assert events is not None
        meta, value = score["metadata"], score["value"]
        triage = categorize_sample(events, value, meta)
        eval_md = _json(rec.get("eval_metadata")) or {}
        sample_version = str(meta["afdx_corpus_version"])
        eval_version = eval_md.get("corpus_version") if isinstance(eval_md, dict) else None
        link = {
            "model": rec["model"], "eval_id": eval_id, "run_id": _text(rec.get("run_id")),
            "task_name": rec["task_name"], "task_id": rec["task_id"], "log": log,
            "sample_id": str(rec["id"]), "sample_uuid": uuid, "epoch": int(rec["epoch"]),
            "scenario_id": meta.get("scenario_id"), "group": meta.get("group"),
            "tolerance_us": int(meta["tolerance_us"]), "parse_status": meta["parse_status"],
            "out_of_scope_findings": triage.out_of_scope,
            "afdx_corpus_version": sample_version,
            "corpus_manifest_sha256": str(meta["corpus_manifest_sha256"]),
            "scorer_version": str(meta["scorer_version"]),
            "eval_corpus_version": None if eval_version is None else str(eval_version),
            "corpus_version_warning": corpus_version_warning(eval_version, sample_version),
            "reconciliation_warning": triage.reconciliation_warning,
            "triage_analysis_version": TRIAGE_ANALYSIS_VERSION,
            "raw_answer": _text(score.get("answer")),
        }
        key = tuple(link[k] for k in GROUP_KEYS)
        group = groups.setdefault(key, {"sample_attempts": 0, "out_of_scope_findings": 0})
        group["sample_attempts"] += 1
        group["out_of_scope_findings"] += triage.out_of_scope
        for i, f in enumerate(triage.failures):
            failures.append({**f, **link, "failure_id": f"{eval_id}:{link['sample_id']}:e{link['epoch']}:{i}"})
        for k in CATEGORIES:
            totals[k] += triage.counts[k]
        totals["event_fn"] += int(value["event_fn"])
        totals["event_fp"] += int(value["event_fp"])
        for kind in ("reconciliation_warning", "corpus_version_warning"):
            if link[kind]:
                sample_warnings.append({"kind": kind, "warning": link[kind], "log": log, "eval_id": eval_id,
                                        "sample_id": link["sample_id"], "epoch": link["epoch"]})
    group_rows = [{**dict(zip(GROUP_KEYS, k)), **v} for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))]
    return failures, excluded, list(groups), sample_warnings, {**totals, "_groups": group_rows}  # type: ignore[dict-item]


def _group_excluded(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for e in entries:
        key = (e["log"], e["eval_id"], e["task_name"], e["task_id"], e["model"], e["reason"], e["detail"])
        g = grouped.setdefault(key, {k: e[k] for k in ("log", "eval_id", "task_name", "task_id", "model",
                                                       "reason", "detail")} | {"sample_ids": set()})
        g["sample_ids"].add(e["sample_id"])
    out = []
    for key in sorted(grouped):
        g = grouped[key]
        ids = sorted(g.pop("sample_ids"))
        out.append({**g, "samples": len(ids), "sample_ids": ids})
    return out


def _sha256_file(path: str) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _inputs(paths: list[Path]) -> list[dict[str, Any]]:
    evals = evals_df([str(p) for p in paths], columns=_EVAL_COLUMNS, quiet=True)
    assert isinstance(evals, pd.DataFrame)
    out = []
    for rec in _records(evals):
        md = _json(rec.get("eval_metadata")) or {}
        out.append({
            "log": str(rec["log"]), "log_sha256": _sha256_file(str(rec["log"])),
            "eval_id": _text(rec.get("eval_id")), "run_id": _text(rec.get("run_id")),
            "task_name": rec["task_name"], "task_id": rec["task_id"],
            "task_version": None if _json(rec.get("task_version")) is None else str(rec["task_version"]),
            "model": rec["model"], "status": rec.get("status"),
            "corpus_version": md.get("corpus_version") if isinstance(md, dict) else None,
        })
    return sorted(out, key=lambda i: i["log"])


def _plain(value: Any) -> Any:
    """Python scalars for JSON: numpy values unwrapped, NaN becomes None."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


@dataclass(frozen=True)
class TriageReport:
    """Categorized failures, per-group category summary, uncategorized counts, exclusions."""

    failures: list[dict[str, Any]]
    summary: list[dict[str, Any]]
    groups: list[dict[str, Any]]
    not_categorized_totals: dict[str, int]
    reconciliation: dict[str, Any]
    excluded: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    inputs: list[dict[str, Any]]
    min_examples: int

    def to_dict(self) -> dict[str, Any]:
        """The summary document (failures themselves go to the CSV and JSONL)."""
        return _plain({
            "triage_analysis_version": TRIAGE_ANALYSIS_VERSION,
            "score_type": "capability_only",
            "scorer": SCORER_NAME,
            "inspect_ai_version": package_version("inspect_ai"),
            "min_examples": self.min_examples,
            "min_examples_note": "placeholder threshold pending a team decision",
            "definitions": DEFINITIONS,
            "failure_count": len(self.failures),
            "summary": self.summary,
            "groups": self.groups,
            "not_categorized_totals": self.not_categorized_totals,
            "reconciliation": self.reconciliation,
            "warnings": self.warnings,
            "excluded": self.excluded,
            "inputs": self.inputs,
        })

    def write(self, out_dir: str | Path = DEFAULT_OUT_DIR, stem: str | None = None) -> tuple[Path, Path, Path]:
        """Write ``<stem>.csv`` and ``<stem>.jsonl`` (one row per failure) and ``<stem>_summary.json``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = stem or f"afdx_triage_failures_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
        csv_path, jsonl_path, summary_path = out / f"{stem}.csv", out / f"{stem}.jsonl", out / f"{stem}_summary.json"
        rows = [_plain({k: f.get(k) for k in FAILURE_COLUMNS}) for f in self.failures]
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(FAILURE_COLUMNS), lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v)
                                 for k, v in r.items()})
        jsonl_path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
        summary_path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return csv_path, jsonl_path, summary_path


def _warn(excluded: list[dict[str, Any]], sample_warnings: list[dict[str, Any]]) -> None:
    if excluded:
        listed = "; ".join(f"{e['task_name']} ({Path(e['log']).name}, {e['samples']} sample(s), {e['reason']}"
                           f"{': ' + e['detail'] if e['detail'] else ''})" for e in excluded)
        warnings.warn(f"{len(excluded)} group(s) of samples excluded from the AFDX triage analysis: {listed}",
                      TriageFailuresWarning, stacklevel=3)
    if sample_warnings:
        warnings.warn(f"{len(sample_warnings)} sample check warning(s); see the report's warnings section",
                      TriageFailuresWarning, stacklevel=3)


def analyze(logs: LogInput | Iterable[LogInput], min_examples: int = MIN_EXAMPLES) -> TriageReport:
    """Categorize every AFDX-scored failure in finished logs (read-only)."""
    if _int(min_examples) is None or min_examples < 1:
        raise ValueError("min_examples must be a positive integer")
    paths = resolve_logs(logs)
    raw = samples_df([str(p) for p in paths], columns=_SAMPLE_COLUMNS, quiet=True)
    assert isinstance(raw, pd.DataFrame)
    failures, excluded_rows, group_keys, sample_warnings, totals = _process(raw)
    group_rows = totals.pop("_groups")  # type: ignore[misc]
    rec_ok = (not any(w["kind"] == "reconciliation_warning" for w in sample_warnings)
              and totals[MISS] + totals[WRONG_CAUSE] == totals["event_fn"]
              and totals[FALSE_ALARM] + totals[WRONG_CAUSE] == totals["event_fp"])
    reconciliation = {"misses": totals[MISS], "false_alarms": totals[FALSE_ALARM],
                      "wrong_cause": totals[WRONG_CAUSE], "event_fn": totals["event_fn"],
                      "event_fp": totals["event_fp"], "ok": rec_ok}
    excluded = _group_excluded(excluded_rows)
    _warn(excluded, sample_warnings)
    return TriageReport(
        failures=failures,
        summary=summarize(failures, min_examples, group_keys),
        groups=group_rows,  # type: ignore[arg-type]
        not_categorized_totals={"out_of_scope_findings": sum(g["out_of_scope_findings"] for g in group_rows)},  # type: ignore[index]
        reconciliation=reconciliation,
        excluded=excluded,
        warnings=sample_warnings,
        inputs=_inputs(paths),
        min_examples=min_examples,
    )


# -- command line ---------------------------------------------------------------------------
def _fmt_share(share: float | None) -> str:
    return "n/a" if share is None else f"{share:.3f}"


def format_report(report: TriageReport) -> str:
    lines = [f"AFDX triage failure-mode analysis {TRIAGE_ANALYSIS_VERSION} (capability only): "
             f"{len(report.inputs)} log(s), {len(report.failures)} failure(s), "
             f"min_examples {report.min_examples} (placeholder)", ""]
    if not report.groups:
        lines.append("No AFDX-scored samples.")
    for g in report.groups:
        key = tuple(g[k] for k in GROUP_KEYS)
        lines.append(f"model {g['model']}  scorer {g['scorer_version']}  corpus {g['afdx_corpus_version']} "
                     f"({str(g['corpus_manifest_sha256'])[:12]}...)  sample attempts {g['sample_attempts']}")
        lines.append(f"  {'category':<12} {'count':>5} {'share':>6}  low_confidence")
        for r in report.summary:
            if tuple(r[k] for k in GROUP_KEYS) == key:
                lines.append(f"  {r['category']:<12} {r['count']:>5} {_fmt_share(r['share']):>6}  "
                             f"{'yes' if r['low_confidence'] else 'no'}")
        lines.append(f"  not categorized: out_of_scope findings {g['out_of_scope_findings']}")
        lines.append("")
    rec = report.reconciliation
    lines.append(f"Reconciliation ({'ok' if rec['ok'] else 'FAILED'}): misses {rec['misses']} + wrong_cause "
                 f"{rec['wrong_cause']} vs event_fn {rec['event_fn']}; false_alarms {rec['false_alarms']} + "
                 f"wrong_cause {rec['wrong_cause']} vs event_fp {rec['event_fp']}")
    if report.warnings:
        lines.append("Warnings:")
        lines += [f"  {w['kind']}: {Path(w['log']).name} {w['sample_id']} epoch {w['epoch']}: {w['warning']}"
                  for w in report.warnings]
    lines.append("")
    if report.excluded:
        lines.append("Excluded from the analysis:")
        lines += [f"  {e['task_name']} (eval_id {e['eval_id'] or '-'}, {Path(e['log']).name}): {e['samples']} "
                  f"sample(s), {e['reason']}{': ' + e['detail'] if e['detail'] else ''}" for e in report.excluded]
    else:
        lines.append("Excluded from the analysis: none")
    return "\n".join(lines)


def format_failures(report: TriageReport) -> str:
    """One line per failure: category, reason, what, and its EvalLog link."""
    lines = [f"{'category':<12} {'reason':<24} {'what':<44} eval_id / sample / epoch / uuid"]
    for f in report.failures:
        if f["category"] == WRONG_CAUSE:
            what = f"VL {f['vl_id']} SN {f['sn']}: expected {f['expected_kind']}, found {f['found_kind']}"
        elif f["category"] == MISS:
            what = f"VL {f['vl_id']} {f['expected_kind']} ({f['n_frames']} frame(s))"
        else:
            what = f"VL {f['vl_id']} SN {f['sn']} {f['found_kind']}"
        lines.append(f"{f['category']:<12} {f['reason']:<24} {what:<44} "
                     f"{f['eval_id']} / {f['sample_id']} / {f['epoch']} / {f['sample_uuid']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m bench.afdx.triage_failures",
                                description=(__doc__ or "").partition("\n")[0])
    p.add_argument("logs", nargs="+", help=".eval log files or directories")
    p.add_argument("--out", default=str(DEFAULT_OUT_DIR), help=f"output directory (default {DEFAULT_OUT_DIR})")
    p.add_argument("--min-examples", type=int, default=MIN_EXAMPLES,
                   help=f"low-confidence threshold per category and group (default {MIN_EXAMPLES}, placeholder)")
    p.add_argument("--no-write", action="store_true", help="print the report without writing files")
    p.add_argument("--list-failures", action="store_true", help="also print one line per failure")
    args = p.parse_args(argv)
    if args.min_examples < 1:
        print("error: --min-examples must be a positive integer", file=sys.stderr)
        return 2
    try:
        paths = resolve_logs(args.logs)
    except (FileNotFoundError, NoLogsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    report = analyze(paths, args.min_examples)
    print(format_report(report))
    if args.list_failures and report.failures:
        print("\n" + format_failures(report))
    if not report.groups:
        return 1
    if not args.no_write:
        written = report.write(args.out)
        print("\n" + "\n".join(f"wrote {p}" for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
