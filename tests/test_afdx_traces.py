"""Cross-checks the labeled traces against the independent oracle (afdx_oracle).

The generator labels anomalies by construction; the oracle re-derives them from the
pcap bytes alone. Any disagreement is a bug in one of them. Run the generator first:
    python -m bench.afdx.generate_afdx_traces

The versioned corpus is verified against the committed registry before anything is read. If its
directory is missing, every test here skips. If it exists but fails, every test here fails with
the reason (see the end of this file).
"""
import json
import os
from collections import Counter

import pytest
from scapy.utils import rdpcap

from bench.afdx import afdx_oracle as oracle
from bench.afdx import afdx_synth as afdx
from bench.afdx import corpus_identity
from bench.afdx.generate_afdx_traces import T0

ROOT = corpus_identity.corpus_dir()
pytestmark = pytest.mark.skipif(not os.path.lexists(ROOT),
                                reason=f"no {ROOT.name}; run python -m bench.afdx.generate_afdx_traces first")

MANIFEST: dict = {"scenarios": [], "summary": {}}
CORPUS_ERROR: str | None = None
if os.path.lexists(ROOT):
    try:
        MANIFEST = corpus_identity.verify_corpus(ROOT).manifest
    except Exception as exc:                      # fail closed on any error, not only a failed check
        CORPUS_ERROR = f"AFDX corpus failed verification: {exc}"
IDS = [s["id"] for s in MANIFEST["scenarios"]]


def load(sid):
    truth = json.loads((ROOT / "truth" / f"{sid}.json").read_text())
    frames = oracle.load_frames(ROOT / truth["pcap"]["A"], ROOT / truth["pcap"]["B"])
    vls = {v["vl_id"]: v for v in truth["config"]["virtual_links"]}
    return truth, frames, vls


def labeled(truth, label):
    return {f["id"] for f in truth["frames"] if label in f["labels"]}


# corpus-level
def test_corpus_size_and_coverage():
    s = MANIFEST["summary"]
    assert s["scenarios"] >= 150
    assert s["frames_total"] >= 30000
    assert s["by_category"]["anomaly"] >= 50 and s["by_category"]["benign"] >= 30
    assert s["by_category"]["mixed"] >= 30 and s["by_category"]["clean"] >= 5
    assert s["by_category"]["mixed_benign"] >= 10
    assert all(n >= 8 for n in s["by_kind"].values())


@pytest.mark.parametrize("sid", IDS)
def test_config_in_every_scenario_passes_schema_validation(sid):
    truth, _, _ = load(sid)
    assert afdx.validate_config(truth["config"]) == []


# label vs oracle
@pytest.mark.parametrize("sid", IDS)
def test_oracle_detectors_match_labels_exactly(sid):
    truth, frames, vls = load(sid)
    found = oracle.analyze(frames, vls)
    assert found["bag_violation"] == labeled(truth, "bag_violation")
    assert found["skew_violation"] == labeled(truth, "skew_violation")
    assert found["spoofed_source"] == labeled(truth, "spoofed_source")
    assert found["unknown_vl"] == labeled(truth, "unknown_vl")
    assert found["lmax_exceeded"] == labeled(truth, "lmax_exceeded")
    # fault = bad UDP checksum; injection = A/B mismatch with BOTH checksums valid
    assert found["bad_udp_checksum"] == labeled(truth, "bus_fault_corruption")
    injected = {a for a, b in found["ab_mismatch_pairs"]
                if a not in found["bad_udp_checksum"] and b not in found["bad_udp_checksum"]}
    assert injected == labeled(truth, "injected_payload")  # the altered copy is always the A copy


@pytest.mark.parametrize("sid", IDS)
def test_benign_oddities_are_never_flagged_by_detectors(sid):
    truth, frames, vls = load(sid)
    found = oracle.analyze(frames, vls)
    flagged = set().union(*(found[k] for k in oracle.DETECTORS))
    benign = {f["id"] for f in truth["frames"] if f["benign"]}
    assert not (flagged & benign), "a benign look-alike tripped a detector"


# sequence / redundancy
@pytest.mark.parametrize("sid", [s["id"] for s in MANIFEST["scenarios"] if s["kind"] in ("sn_gap", "sn_replay")])
def test_sn_anomaly_frames_are_dropped_by_integrity_check_under_both_rules(sid):
    truth, _, _ = load(sid)
    cause = [f for f in truth["frames"] if f["labels"]]
    assert cause
    for f in cause:
        for rule in oracle.RESYNC_RULES:
            assert f["decisions"][rule]["ic"] == "drop"


@pytest.mark.parametrize("sid", [s["id"] for s in MANIFEST["scenarios"] if s["kind"] in ("clean", "sn_wrap", "single_frame_loss", "late_frame_gap", "skew_offset_within_limit")])
def test_conformant_traffic_has_no_integrity_drops(sid):
    truth, _, _ = load(sid)
    for f in truth["frames"]:
        for rule in oracle.RESYNC_RULES:
            assert f["decisions"][rule]["ic"] == "accept"


@pytest.mark.parametrize("sid", [s["id"] for s in MANIFEST["scenarios"] if s["kind"] == "clean"])
def test_clean_ab_pairs_deliver_once_and_discard_the_other(sid):
    truth, _, _ = load(sid)
    rm = [f["decisions"]["drop_with_resync"]["rm"] for f in truth["frames"] if f["vl_id"] == 100]
    assert rm.count("deliver") == rm.count("discard_redundant") == len(rm) // 2


def test_resync_rule_changes_outcomes_on_sn_gap():
    """Catalogue C1: same frames, two rules, different accept/drop sets."""
    differing = 0
    for s in MANIFEST["scenarios"]:
        if s["kind"] != "sn_gap":
            continue
        truth, _, _ = load(s["id"])
        a = [f["decisions"]["drop_with_resync"]["ic"] for f in truth["frames"]]
        b = [f["decisions"]["drop_without_resync"]["ic"] for f in truth["frames"]]
        differing += a != b
    assert differing == sum(1 for s in MANIFEST["scenarios"] if s["kind"] == "sn_gap")


def test_network_dropout_makes_resync_rule_matter_for_b_only():
    for s in MANIFEST["scenarios"]:
        if s["kind"] != "network_dropout":
            continue
        truth, _, _ = load(s["id"])
        resume = [f for f in truth["frames"] if "network_b_resume_after_dropout" in f["benign"]][0]
        assert resume["decisions"]["drop_with_resync"]["ic"] == "drop"
        assert resume["decisions"]["drop_without_resync"]["ic"] == "drop"
        # A keeps flowing, so every SN is still delivered once under either rule
        a_frames = [f for f in truth["frames"] if f["network"] == "A" and f["vl_id"] == 100]
        assert all(f["decisions"]["drop_with_resync"]["ic"] == "accept" for f in a_frames)


# oracle self-tests
def test_nxt_wraps_255_to_1_and_skips_zero():
    assert oracle.nxt(255) == 1 and oracle.nxt(254, 2) == 1 and oracle.nxt(255, 2) == 2
    assert oracle.in_window(254, 255) and oracle.in_window(254, 1) and not oracle.in_window(254, 2)
    assert oracle.in_window(255, 1) and oracle.in_window(255, 2) and not oracle.in_window(255, 3)


@pytest.mark.parametrize("sid", IDS)
def test_pcap_roundtrip_preserves_vl_sn_and_time_against_truth(sid):
    truth, frames, _ = load(sid)
    by_id = {f["id"]: f for f in frames}
    for f in truth["frames"]:
        assert by_id[f["id"]]["vl_id"] == f["vl_id"] and by_id[f["id"]]["sn"] == f["sn"]
        assert abs((by_id[f["id"]]["t"] - oracle_t0(frames)) - f["t_s"]) < 5e-6


def oracle_t0(frames):
    return T0


# backlog acceptance criteria
TIMING_KINDS = ("bag_violation", "skew_violation")


@pytest.mark.parametrize("sid", IDS)
def test_every_violation_has_an_exact_timestamp_matching_the_pcap(sid):
    """AC1: each injected violation is recorded with the timestamp of its frame in the pcap."""
    truth, frames, _ = load(sid)
    by_id = {f["id"]: f for f in frames}
    rows = {f["id"]: f for f in truth["frames"]}
    labeled_total = sum(len(f["labels"]) for f in truth["frames"])
    assert len(truth["violations"]) == labeled_total          # nothing dropped, nothing invented
    for v in truth["violations"]:
        assert v["t_us"] == round(v["t_s"] * 1e6)
        assert v["t_s"] == rows[v["frame_id"]]["t_s"]          # agrees with the per-frame row
        assert v["kind"] in rows[v["frame_id"]]["labels"]
        assert abs((by_id[v["frame_id"]]["t"] - T0) - v["t_s"]) <= oracle.TOL   # agrees with the pcap bytes
        # the entry must also name the right network, VL and SN, per the frame row and the pcap bytes
        r, p = rows[v["frame_id"]], by_id[v["frame_id"]]
        assert (v["network"], v["vl_id"], v["sn"]) == (r["network"], r["vl_id"], r["sn"])
        assert (v["network"], v["vl_id"], v["sn"]) == (p["net"], p["vl_id"], p["sn"])


@pytest.mark.parametrize("sid", IDS)
def test_oracle_timing_violations_match_labeled_timestamps(sid):
    """AC1: what the oracle finds in the pcaps, with its timestamp, equals the labeled (frame, time)."""
    truth, frames, vls = load(sid)
    found = oracle.analyze(frames, vls)
    by_id = {f["id"]: f for f in frames}
    for kind in TIMING_KINDS:
        got = {(i, round((by_id[i]["t"] - T0) * 1e6)) for i in found[kind]}
        want = {(v["frame_id"], v["t_us"]) for v in truth["violations"] if v["kind"] == kind}
        assert {i for i, _ in got} == {i for i, _ in want}
        for (i, t_got), (_, t_want) in zip(sorted(got), sorted(want)):
            assert abs(t_got - t_want) <= 1               # within one pcap microsecond


@pytest.mark.parametrize("sid", [s["id"] for s in MANIFEST["scenarios"] if s["category"] in ("clean", "benign", "mixed_benign")])
def test_no_anomalies_requested_means_zero_violations(sid):
    """AC2: a trace generated without anomalies has no labels and the oracle finds none."""
    truth, frames, vls = load(sid)
    assert truth["anomalies_requested"] == []
    assert truth["violations"] == [] and truth["anomalies"] == []
    found = oracle.analyze(frames, vls)
    assert all(not found[k] for k in oracle.DETECTORS)
    assert found["ab_mismatch_pairs"] == []


def test_requested_anomalies_are_all_recorded():
    for s in MANIFEST["scenarios"]:
        if s["category"] not in ("anomaly", "mixed"):
            continue
        truth, _, _ = load(s["id"])
        assert truth["anomalies_requested"]
        assert {v["kind"] for v in truth["violations"]} == set(truth["anomalies_requested"])


# manifest and corpus design
def _truth_json(sid):
    return json.loads((ROOT / "truth" / f"{sid}.json").read_text())


def test_manifest_counts_match_truth_files():
    """The manifest's violation counts, seeds and VLs are the truth files' own."""
    total, by_kind = 0, Counter()
    for s in MANIFEST["scenarios"]:
        truth = _truth_json(s["id"])
        assert s["violations"] == len(truth["violations"])
        assert s["violations_by_kind"] == dict(Counter(v["kind"] for v in truth["violations"]))
        assert s["seed"] == truth["seed"] and s["seed"]
        assert s["resync_rule"] == truth["resync_rule"]
        assert s["vl_ids"] == [v["vl_id"] for v in truth["config"]["virtual_links"]]
        assert s["bags_ms"] == [v["bag_ms"] for v in truth["config"]["virtual_links"]]
        total += s["violations"]
        by_kind.update(s["violations_by_kind"])
    assert MANIFEST["summary"]["violations_total"] == total > 0
    assert MANIFEST["summary"]["by_violation_kind"] == dict(by_kind)


def test_manifest_records_generator_settings():
    g = MANIFEST["generator"]
    for key in ("schema_version", "t0_epoch_s", "frames_per_vl", "bags_ms", "seeds_per_kind", "n_mixed",
                "n_mixed_benign", "app_payload_bytes", "anomaly_kinds", "benign_kinds", "seeding", "timestamps"):
        assert key in g, key
    assert g["t0_epoch_s"] == T0
    singles = (len(g["anomaly_kinds"]) + len(g["benign_kinds"]) + 1) * len(g["bags_ms"]) * g["seeds_per_kind"]
    assert MANIFEST["summary"]["scenarios"] == singles + g["n_mixed"] + g["n_mixed_benign"]


def test_manifest_records_the_receiver_model_version():
    # literal on purpose: 1.0 (last delivered SN only) was never recorded in a manifest
    assert MANIFEST["generator"].get("receiver_model_version") == "2.0"


def test_mixed_traces_use_four_distinct_event_kinds():
    seen = 0
    for s in MANIFEST["scenarios"]:
        if s["category"] in ("mixed", "mixed_benign"):
            kinds = s["kind"].removeprefix("mixed:").split("+")
            assert len(kinds) == 4 and len(set(kinds)) == 4, s["id"]
            seen += 1
    assert seen >= 50


def test_zero_violation_coverage_includes_multi_vl_traces():
    """AC2 is exercised on single-event traces AND on 4-VL traces with several conformant oddities."""
    mb = [s for s in MANIFEST["scenarios"] if s["category"] == "mixed_benign"]
    assert len(mb) >= 10
    for s in mb:
        assert len(s["vl_ids"]) == 4 and s["violations"] == 0 and s["anomalous_frames"] == 0
    assert sum(s["benign_oddity_frames"] for s in mb) > 0      # the look-alikes are really there


# frame layout and source addressing (review findings F1 and F3)
TAIL = {"A": 0x20, "B": 0x40}      # literal on purpose: interface ID 1 (A) or 2 (B), shifted left 5
SRC_MAC_TAIL = 11                  # offset of that byte in the frame


def frames_with_bytes(sid):
    """(truth row, wire bytes) for every frame of a scenario, plus its config by VL."""
    truth = _truth_json(sid)
    raw = {f"{net}{pos}": bytes(pkt) for net in "AB"
           for pos, pkt in enumerate(rdpcap(str(ROOT / truth["pcap"][net])))}
    assert set(raw) == {f["id"] for f in truth["frames"]}
    vls = {v["vl_id"]: v for v in truth["config"]["virtual_links"]}
    return [(f, raw[f["id"]]) for f in truth["frames"]], vls


@pytest.mark.parametrize("sid", IDS)
def test_sn_is_an_ethernet_trailer_in_every_frame(sid):
    frames, _ = frames_with_bytes(sid)
    for row, raw in frames:
        ip_end = 14 + int.from_bytes(raw[16:18], "big")
        assert raw[ip_end:] == bytes([row["sn"]]), row["id"]         # 64+ byte payloads: no padding
        assert int.from_bytes(raw[38:40], "big") == ip_end - 34
        wire = afdx.parse_frame(raw)
        assert (wire["vl_id"], wire["sn"]) == (row["vl_id"], row["sn"])


@pytest.mark.parametrize("sid", IDS)
def test_source_mac_matches_the_network_unless_spoofed(sid):
    frames, vls = frames_with_bytes(sid)
    for row, raw in frames:
        assert raw[SRC_MAC_TAIL] == TAIL[row["network"]], row["id"]  # spoofed frames too
        if row["vl_id"] in vls:
            expected = bytes([2, 0, 0]) + vls[row["vl_id"]]["src_mac_user_id"].to_bytes(2, "big")
            assert (raw[6:11] != expected) == ("spoofed_source" in row["labels"]), row["id"]


@pytest.mark.parametrize("sid", [s["id"] for s in MANIFEST["scenarios"]
                                 if {"bus_fault_corruption", "injected_payload"} & set(s["violations_by_kind"])])
def test_altered_frames_differ_from_their_b_copy_only_where_allowed(sid):
    """Corruption and injection touch app bytes only (injection also the recomputed checksum), never
    the trailer, so the UDP checksum still covers every altered byte."""
    frames, vls = frames_with_bytes(sid)
    b_copy = {(f["vl_id"], f["sn"]): raw for f, raw in frames if f["network"] == "B"}
    checked = 0
    for row, raw in frames:
        kinds = {"bus_fault_corruption", "injected_payload"} & set(row["labels"])
        if not kinds:
            continue
        other = b_copy[(row["vl_id"], row["sn"])]
        assert len(raw) == len(other)
        changed = {i: raw[i] ^ other[i] for i in range(len(raw)) if raw[i] != other[i]}
        app = set(range(42, 42 + vls[row["vl_id"]]["app_payload_bytes"]))
        in_app, outside = set(changed) & app, set(changed) - app - {SRC_MAC_TAIL}
        assert SRC_MAC_TAIL in changed, row["id"]
        if kinds == {"bus_fault_corruption"}:
            assert outside == set()
            assert 1 <= sum(changed[i].bit_count() for i in in_app) <= 3
        else:
            assert outside <= {40, 41}                               # recomputed UDP checksum
            assert 4 <= len(in_app) <= 8
        checked += 1
    assert checked


# A corpus that failed verification is never used: replace every test, parametrized or not, with
# one that fails with the reason. Skipping or collecting nothing would hide it.
def _failing(reason):
    def failing_test():
        pytest.fail(reason, pytrace=False)
    return failing_test


if CORPUS_ERROR is not None:
    for _name in [n for n in globals() if n.startswith("test_")]:
        globals()[_name] = _failing(CORPUS_ERROR)
