"""Demo for the AFDX triage failure-mode analysis (task 4.4, issue #70). No server or Docker needed.

    python scripts/demo_afdx_triage_failures.py

SYNTHETIC DATA ONLY. No AFDX task (C1/C3) exists yet, so this demo defines a throwaway
in-script task over eight invented scenarios (VL IDs, sequence numbers and times made up
here, placeholder manifest hash) scored by the real afdx_anomaly_scorer (4.3). It runs real
Inspect evals on mockllm and then runs the analysis on the logs:

- mockllm/synthetic-careful: a scripted persona, mostly right, one wrong cause, one false alarm
- mockllm/synthetic-sloppy: a scripted persona with every kind of failure, a malformed
  finding, an out-of-scope finding and one unparseable answer
- mockllm/model: mockllm's filler output, so every expected event is an unparseable miss
- smoke_test: a task with no AFDX scorer, shown in the excluded section

The answers are fixed in advance; none of this is a model's behaviour and none of it may be
reported as a result. Temperature 0 and seed 42 are passed and recorded, but the scripted
answers do not depend on them.

Logs go to logs/afdx_triage_demo/<UTC>/ and the analysis to logs/afdx_triage_failures/
(both git-ignored).
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import generate

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

from bench.afdx import triage_failures as tf  # noqa: E402
from bench.afdx.anomaly_scorer import afdx_anomaly_scorer, sample_fields  # noqa: E402
from bench.afdx.corpus_identity import CORPUS_NAME  # noqa: E402

SEED, TEMPERATURE = 42, 0.0
SYN_CORPUS_VERSION = "0.0.0-synthetic-demo"
SYN_MANIFEST_SHA = "d" * 64                      # SYNTHETIC placeholder
BANNER = "=" * 30 + " SYNTHETIC DATA: scripted answers, not model results " + "=" * 30

Event = tuple[str, int, list[tuple[int, int, str]]]

# SYNTHETIC scenarios: (group, expected events)
SCENARIOS: dict[str, tuple[str, list[Event]]] = {
    "SYN01": ("anomaly", [("bag_violation", 100, [(31, 51_000, "A")])]),
    "SYN02": ("anomaly", [("skew_violation", 200, [(12, 120_000, "B"), (13, 140_000, "B")])]),
    "SYN03": ("anomaly", [("bag_violation", 300, [(7, 300_000, "A")]),
                          ("skew_violation", 310, [(40, 410_000, "B")])]),
    "SYN04": ("clean", []),
    "SYN05": ("benign", []),
    "SYN06": ("mixed", [("bag_violation", 500, [(3, 30_000, "A")]),
                        ("skew_violation", 510, [(9, 90_000, "B")])]),
    "SYN07": ("mixed_benign", []),
    "SYN08": ("anomaly", [("bag_violation", 600, [(60, 600_000, "A")])]),
}


def f(kind: str, vl: int, sn: int, t_us: int, net: str = "A") -> dict[str, Any]:
    return {"kind": kind, "vl_id": vl, "sn": sn, "network": net, "t_s": t_us / 1e6}


def perfect(sid: str) -> list[dict[str, Any]]:
    return [f(kind, vl, sn, t, net) for kind, vl, frames in SCENARIOS[sid][1] for sn, t, net in frames]


def careful(sid: str) -> list[dict[str, Any]] | str:
    if sid == "SYN02":                                    # wrong cause: skew reported as BAG
        return [f("bag_violation", 200, 12, 120_000, "B")]
    if sid == "SYN05":                                    # false alarm on a benign look-alike trace
        return [f("skew_violation", 250, 4, 40_000, "B")]
    return perfect(sid)


def sloppy(sid: str) -> list[dict[str, Any]] | str:
    return {
        "SYN01": [],                                                      # miss
        "SYN02": "The capture looks a bit irregular on VL 200, nothing certain.",  # unparseable
        "SYN03": [f("bag_violation", 300, 7, 300_000)],                   # skew on VL 310 missed
        "SYN04": [f("bag_violation", 700, 1, 1_000)],                     # false alarm, clean trace
        "SYN06": [f("skew_violation", 500, 3, 30_400),                    # wrong cause, 400 us off
                  f("skew_violation", 510, 9, 90_000, "B"),
                  {"kind": "bag_violation", "vl_id": 510, "sn": 9}],      # malformed: no t_s
        "SYN07": [f("bag_violation", 800, 2, 2_000)],                     # false alarm, benign trace
        "SYN08": [f("injected_payload", 600, 61, 610_000)],               # out of scope; BAG missed
    }.get(sid, perfect(sid))


def synth_truth(events: list[Event]) -> dict[str, Any]:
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


def demo_task() -> Task:
    samples = []
    for sid, (group, events) in SCENARIOS.items():
        fields = sample_fields({"id": sid, "category": group}, synth_truth(events), SYN_MANIFEST_SHA,
                               "2.0", SYN_CORPUS_VERSION)
        samples.append(Sample(id=sid, input=f"SYNTHETIC AFDX triage scenario {sid}",
                              target=fields["target"], metadata=fields["metadata"]))
    return Task(dataset=MemoryDataset(samples), solver=generate(), scorer=afdx_anomaly_scorer(),
                name="synthetic_afdx_triage_demo")


def persona(name: str, answer: Any) -> Any:
    def outputs(messages: list[Any], *_: Any) -> ModelOutput:
        sid = str(messages[-1].content).rsplit(" ", 1)[-1]
        out = answer(sid)
        content = out if isinstance(out, str) else json.dumps({"findings": out})
        return ModelOutput.from_content(model=name, content=content)
    return get_model(f"mockllm/{name}", custom_outputs=outputs, memoize=False)


def main() -> int:
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_dir = Path("logs") / "afdx_triage_demo" / stamp
    run_dir.mkdir(parents=True)
    common: dict[str, Any] = dict(log_dir=str(run_dir), display="none", temperature=TEMPERATURE, seed=SEED,
                                  metadata={"corpus_version": f"{CORPUS_NAME}-{SYN_CORPUS_VERSION}"})
    logs = []
    for model in (persona("synthetic-careful", careful), persona("synthetic-sloppy", sloppy), "mockllm/model"):
        [log] = inspect_eval(demo_task(), model=model, **common)
        logs.append(log.location)
    [smoke] = inspect_eval("tasks/smoke_test.py", model="mockllm/model", log_dir=str(run_dir), display="none",
                           temperature=TEMPERATURE, seed=SEED, metadata={"corpus_version": "synthetic-0.1.0"})
    logs.append(smoke.location)

    print(BANNER)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", tf.TriageFailuresWarning)
        report = tf.analyze(logs)
    print(tf.format_report(report))
    print()
    print(tf.format_failures(report))
    for w in caught:
        print(f"\nwarning: {w.message}")
    written = report.write()
    print("\n" + "\n".join(f"wrote {p}" for p in written))
    print(f"logs in {run_dir}")
    print(BANNER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
