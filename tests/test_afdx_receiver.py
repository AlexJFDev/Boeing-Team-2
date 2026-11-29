"""Receiver decisions against hand-written fixtures (review findings F2 and F4).

The expected decisions are literals in bench/afdx/cases/receiver_cases.json, each with its
reasoning and premises. Nothing here derives an expectation from oracle.decisions() or from
a receiver rule: the test only translates the literals and compares. No corpus is needed.
"""
import json
from decimal import Decimal
from pathlib import Path

import pytest
from scapy.layers.l2 import Ether
from scapy.utils import wrpcap

from bench.afdx import afdx_oracle as oracle
from bench.afdx import afdx_synth as afdx

CASES_PATH = Path(__file__).resolve().parents[1] / "bench" / "afdx" / "cases" / "receiver_cases.json"
CASES = {c["id"]: c for c in json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]}
POLICIES = {"drop_with_resync": "with", "drop_without_resync": "without"}
OUTCOMES = {"deliver": {"ic": "accept", "rm": "deliver"},
            "discard": {"ic": "accept", "rm": "discard_redundant"},
            "drop": {"ic": "drop", "rm": "n/a"}}
CONFORMING = [i for i, c in CASES.items() if c["premises"]["conforming"]]
T0_S = 1000                          # a realistic nonzero capture start


def rows(case):
    """The fixture's frames in arrival order. A run only counts SNs and adds a fixed time step;
    its expected outcomes are the literals written in the fixture."""
    if "frames" in case:
        return case["frames"]
    out = []
    for run in case["runs"]:
        for k in range(run["last_sn"] - run["first_sn"] + 1):
            sn = run["first_sn"] + k
            out.append({"net": run["net"], "vl": run["vl"], "sn": sn,
                        "t_us": run["first_t_us"] + k * run["step_us"],
                        "sent_us": run["first_sent_us"] + k * run["step_us"],
                        "logical": f"{run['logical_prefix']}{sn}",
                        "with": run["with"], "without": run["without"], "why": run["why"]})
    return sorted(out, key=lambda r: (r["t_us"], r["net"]))


def vls(case):
    return {int(k): {"vl_id": int(k), **v} for k, v in case["premises"]["vls"].items()}


def wire_frames(case):
    """Frames in the shape load_frames() returns, limited to what the receiver model reads."""
    return [{"id": f"{i}:{r['net']}{r['sn']}", "net": r["net"], "pos": i, "t": T0_S + r["t_us"] / 1_000_000,
             "vl_id": r["vl"], "sn": r["sn"]} for i, r in enumerate(rows(case))]


# the fixtures against the receiver
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("cid", CASES)
def test_receiver_matches_the_hand_written_decisions(cid, policy):
    case = CASES[cid]
    frames = wire_frames(case)
    got = oracle.decisions(frames, vls(case), policy)
    assert len(got) == len(frames)
    for f, r in zip(frames, rows(case)):
        assert got[f["id"]] == OUTCOMES[r[POLICIES[policy]]], f"{cid} {f['id']} @{r['t_us']} us: {r['why']}"


@pytest.mark.parametrize("policy", POLICIES)
def test_review_example_through_real_pcaps(tmp_path, policy):
    """R01 written to two pcaps and read back, so the arrival times are the ones load_frames() gives."""
    case = CASES["R01"]
    cfg = {"vl_id": 1, "bag_ms": 16, "lmax_bytes": 128, "skew_max_ms": 32, "src_ip": "10.1.0.1",
           "src_mac_user_id": 0x0101, "udp_src_port": 4001, "udp_dst_port": 5001,
           "app_payload_bytes": 64, "networks": ["A", "B"], "initial_sn": 10}
    packets = {"A": [], "B": []}
    want = {}
    for r in rows(case):
        pkt = Ether(bytes(afdx.build_frame(cfg, r["sn"], r["net"])))
        pkt.time = T0_S + r["t_us"] / 1_000_000
        want[f"{r['net']}{len(packets[r['net']])}"] = OUTCOMES[r[POLICIES[policy]]]
        packets[r["net"]].append(pkt)
    paths = {net: tmp_path / f"net{net}.pcap" for net in packets}
    for net, pkts in packets.items():
        wrpcap(str(paths[net]), pkts)
    frames = oracle.load_frames(paths["A"], paths["B"])
    assert oracle.decisions(frames, {1: cfg}, policy) == want


# the fixtures against their own premises
def test_all_twenty_fixtures_are_present_and_documented():
    assert list(CASES) == [f"R{n:02d}" for n in range(1, 21)]
    for case in CASES.values():
        assert case["source"] and case["reasoning"] and case["criteria"]
        for r in case.get("frames", case.get("runs")):
            assert r["why"]
            assert r["with"] in OUTCOMES and r["without"] in OUTCOMES


@pytest.mark.parametrize("cid", CASES)
def test_fixture_is_in_arrival_order_and_in_model(cid):
    r = rows(CASES[cid])
    assert [(f["t_us"], f["net"]) for f in r] == sorted((f["t_us"], f["net"]) for f in r)
    assert all(1 <= f["sn"] <= 255 for f in r)                 # SN 0 is out of model
    assert all(isinstance(f["t_us"], int) for f in r)
    for vl in vls(CASES[cid]).values():
        assert vl["bag_ms"] in afdx.VALID_BAG_MS
        assert 0 <= vl["skew_max_ms"] <= afdx.SKEW_MAX_BAG_MULTIPLE * vl["bag_ms"]


@pytest.mark.parametrize("cid", CONFORMING)
def test_conforming_fixture_satisfies_its_premises(cid):
    """255*BAG - J - D > SkewMax, one slot per BAG, consecutive SNs, copies within SkewMax."""
    case = CASES[cid]
    r, p = rows(case), case["premises"]
    (vl,) = vls(case).values()                                 # conforming fixtures use one VL
    bag_us, skew_us = vl["bag_ms"] * 1000, Decimal(str(vl["skew_max_ms"])) * 1000
    delays = [f["t_us"] - f["sent_us"] for f in r]
    assert min(delays) >= 0
    assert p["delay_spread_us"] == max(delays) - min(delays)   # D, from actual emission
    assert p["jitter_us"] == 0                                 # J: every slot starts on time
    assert 255 * bag_us - p["jitter_us"] - p["delay_spread_us"] > skew_us

    sent = {}
    for f in r:
        assert sent.setdefault(f["logical"], (f["sent_us"], f["sn"])) == (f["sent_us"], f["sn"])
    slots = sorted(sent.values())
    for (t1, sn1), (t2, sn2) in zip(slots, slots[1:]):
        assert t2 - t1 == bag_us
        assert sn2 == (1 if sn1 == 255 else sn1 + 1)

    arrivals = {}
    for f in r:
        arrivals.setdefault(f["logical"], []).append(f["t_us"])
    assert all(max(t) - min(t) <= skew_us for t in arrivals.values())


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("cid", CONFORMING)
def test_conforming_frames_are_delivered_at_most_once(cid, policy):
    """Checked on the receiver's decisions, not only on the fixture's expectations."""
    case = CASES[cid]
    frames = wire_frames(case)
    got = oracle.decisions(frames, vls(case), policy)
    delivered = [r["logical"] for f, r in zip(frames, rows(case)) if got[f["id"]]["rm"] == "deliver"]
    assert len(delivered) == len(set(delivered))


# characterization only: SN 0 is out of model
@pytest.mark.parametrize("policy, arrivals, expected", [
    ("drop_with_resync", [("A", 0), ("B", 0), ("A", 1), ("B", 1)], ["deliver", "discard", "deliver", "discard"]),
    ("drop_without_resync", [("A", 0), ("B", 0), ("A", 1), ("B", 1)], ["deliver", "discard", "deliver", "discard"]),
    ("drop_with_resync", [("A", 100), ("A", 0), ("A", 1), ("A", 2)], ["deliver", "drop", "deliver", "deliver"]),
    ("drop_without_resync", [("A", 100), ("A", 0), ("A", 1), ("A", 2), ("A", 101)],
     ["deliver", "drop", "drop", "drop", "deliver"]),
])
def test_sn0_characterization_of_this_model_not_protocol_truth(policy, arrivals, expected):
    """Pins what our model does with SN 0 so a change is noticed. It is NOT what the protocol says:
    UEI p. 34 exempts SN 0 from the sequence check, while we drop a later SN 0."""
    frames = [{"id": str(i), "net": net, "pos": i, "t": T0_S + i / 1000, "vl_id": 1, "sn": sn}
              for i, (net, sn) in enumerate(arrivals)]
    got = oracle.decisions(frames, {1: {"vl_id": 1, "bag_ms": 16, "skew_max_ms": 4}}, policy)
    assert [got[f["id"]] for f in frames] == [OUTCOMES[e] for e in expected]
