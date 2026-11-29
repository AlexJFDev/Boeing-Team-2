"""AFDX frame layout (review finding F1) and per-network source addressing (F3).

Needs no generated corpus, so nothing here is skipped. Expected bytes come from
reference_frame(), which uses only struct and an RFC 1071 checksum: it never calls
afdx_synth or scapy, so the builder is not checked against itself.

Layout, from secondary sources (UEI DNx-ARINC-664 manual Fig. 1-5; Molina et al. 2020),
not the ARINC 664 Part 7 text:

    Ethernet header | IP header | UDP header | app payload | zero padding | SN | (FCS omitted)
                    |<---------- IP total length --------->|<-- trailer ->|

ASSUMED (no source states it): padding bytes are zero, the UDP checksum is computed, and
TTL 64 / identification 1 (the builder's values) are kept.
"""
from __future__ import annotations

import random
import struct
from pathlib import Path
from typing import cast

import pytest
from scapy.layers.l2 import Ether
from scapy.utils import wrpcap

from bench.afdx import afdx_oracle as oracle
from bench.afdx import afdx_synth as afdx
from bench.afdx import generate_afdx_traces as gen

USER_ID = 0x1234
# Literals on purpose, not derived from afdx_synth: interface ID 1 (A) or 2 (B), shifted left 5.
MAC = {"A": "02:00:00:12:34:20", "B": "02:00:00:12:34:40"}
SRC_MAC_BYTES = range(6, 12)


def build(vl: dict, sn: int, network: str, payload: bytes | None = None) -> bytes:
    return bytes(afdx.build_frame(vl, sn, network, payload))


def make_vl(n_app: int = 64, **kw) -> dict:
    """VL 258 = 0x0102: asymmetric, so a byte swap changes the answer."""
    return {"vl_id": 258, "bag_ms": 16, "lmax_bytes": 1518, "skew_max_ms": 2, "src_ip": "10.1.2.3",
            "src_mac_user_id": USER_ID, "udp_src_port": 5000, "udp_dst_port": 5001,
            "app_payload_bytes": n_app, "networks": ["A", "B"], "initial_sn": 7, **kw}


def make_config(*vls: dict) -> dict:
    return {"schema_version": "2.0",
            "redundancy": {"integrity_check": True, "resync_rule": "drop_with_resync"},
            "virtual_links": list(vls)}


# independent reference (struct + RFC 1071 only)
def rfc1071(data: bytes) -> int:
    if len(data) % 2:
        data += b"\x00"
    total = sum(struct.unpack(f"!{len(data) // 2}H", data))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return ~total & 0xFFFF


def mac_bytes(mac: str) -> bytes:
    return bytes(int(part, 16) for part in mac.split(":"))


def app_bytes(n: int) -> bytes:
    return bytes((258 + i) % 256 for i in range(n))


def reference_datagram(udp_payload: bytes, mac: str) -> bytes:
    """Ethernet header + IPv4 + UDP for VL 258, ending where the IP total length ends."""
    src, dst = bytes([10, 1, 2, 3]), bytes([224, 224, 1, 2])
    udp_len = 8 + len(udp_payload)
    udp = struct.pack("!HHHH", 5000, 5001, udp_len, 0) + udp_payload
    checksum = rfc1071(src + dst + struct.pack("!BBH", 0, 17, udp_len) + udp) or 0xFFFF
    udp = struct.pack("!HHHH", 5000, 5001, udp_len, checksum) + udp_payload
    ip = struct.pack("!BBHHHBBH", 0x45, 0, 20 + udp_len, 1, 0, 64, 17, 0) + src + dst
    ip = ip[:10] + struct.pack("!H", rfc1071(ip)) + ip[12:]
    return bytes([3, 0, 0, 0, 1, 2]) + mac_bytes(mac) + struct.pack("!H", 0x0800) + ip + udp


def reference_frame(n_app: int, sn: int, mac: str) -> bytes:
    datagram = reference_datagram(app_bytes(n_app), mac)
    return datagram + b"\x00" * max(0, 60 - len(datagram) - 1) + bytes([sn])


def reference_old_frame(n_app: int, sn: int, mac: str) -> bytes:
    """The layout before F1: padding and SN inside the UDP payload, no Ethernet trailer."""
    pad = max(0, 60 - (14 + 20 + 8 + n_app) - 1)
    return reference_datagram(app_bytes(n_app) + b"\x00" * pad + bytes([sn]), mac)


def test_reference_checksum_matches_the_rfc_1071_example():
    assert rfc1071(bytes.fromhex("0001f203f4f5f6f7")) == 0x220D    # RFC 1071 section 3: sum 0xddf2


def test_reference_frame_matches_bytes_written_out_by_hand():
    """tshark 4.4.19 reported all four checksums below and called the UDP ones correct."""
    assert reference_frame(0, 7, MAC["A"]).hex() == (
        "030000000102" "020000123420" "0800"
        "4500001c0001000040118cea0a010203e0e00102"
        "138813890008eae6"
        + "00" * 17 + "07")
    raw = reference_frame(64, 7, MAC["A"])
    assert raw[24:26].hex() == "8caa" and raw[40:42].hex() == "c622"   # IP and UDP checksums


# F1: golden frames
@pytest.mark.parametrize("network", ["A", "B"])
@pytest.mark.parametrize("n_app, sn", [(0, 7), (17, 255), (64, 7), (1471, 1)],
                         ids=["minimum", "17B_no_pad", "64B", "maximum"])
def test_built_frame_equals_the_independent_reference(n_app, sn, network):
    got, want = build(make_vl(n_app), sn, network), reference_frame(n_app, sn, MAC[network])
    differing = [i for i, (g, w) in enumerate(zip(got, want)) if g != w]
    assert len(got) == len(want)
    assert differing == [], f"bytes differ at offsets {differing}"


@pytest.mark.parametrize("n_app, udp_len, ip_len, captured",
                         [(0, 8, 28, 60), (64, 72, 92, 107), (1471, 1479, 1499, 1514)])
def test_ip_and_udp_lengths_cover_only_headers_and_app_payload(n_app, udp_len, ip_len, captured):
    raw = build(make_vl(n_app), 7, "A")
    assert len(raw) == captured and raw[-1] == 7
    assert (int.from_bytes(raw[38:40], "big"), int.from_bytes(raw[16:18], "big")) == (udp_len, ip_len)


def test_frame_filling_lmax_is_built_and_one_byte_more_is_refused():
    assert len(build(make_vl(1471), 1, "A")) + 4 == 1518
    with pytest.raises(ValueError, match="exceeds lmax_bytes"):
        build(make_vl(1472), 1, "A")


# F1: the SN is outside IP and UDP
@pytest.mark.parametrize("n_app", [0, 64])
def test_changing_only_the_sn_changes_only_the_last_byte(n_app):
    frames = {sn: build(make_vl(n_app), sn, "A") for sn in (1, 2, 255)}
    assert {raw[-1] for raw in frames.values()} == {1, 2, 255}
    assert len({raw[16:18] for raw in frames.values()}) == 1, "IP total length depends on the SN"
    assert len({raw[38:40] for raw in frames.values()}) == 1, "UDP length depends on the SN"
    assert len({raw[40:42] for raw in frames.values()}) == 1, "UDP checksum depends on the SN"
    assert len({raw[:-1] for raw in frames.values()}) == 1


def test_changing_a_payload_byte_changes_the_udp_checksum():
    """Negative for the test above: the checksum really is computed over the payload."""
    a = build(make_vl(64), 7, "A", app_bytes(64))
    b = build(make_vl(64), 7, "A", app_bytes(63) + b"\xee")
    assert a[40:42] != b[40:42]


# F1: padding
@pytest.mark.parametrize("n_app, pad, captured", [(0, 17, 60), (1, 16, 60), (16, 1, 60), (17, 0, 60), (18, 0, 61)])
def test_padding_sits_between_the_ip_datagram_and_the_sn(n_app, pad, captured):
    raw = build(make_vl(n_app), 9, "A")
    ip_end = 14 + int.from_bytes(raw[16:18], "big")
    assert ip_end == 42 + n_app
    assert raw[ip_end:] == b"\x00" * pad + b"\x09"
    assert len(raw) == captured >= 60


# F1: parse_frame
@pytest.mark.parametrize("n_app", [0, 1, 17, 64, 1471])
def test_parse_frame_reads_back_a_reference_frame(n_app):
    wire = afdx.parse_frame(reference_frame(n_app, 200, MAC["B"]))
    assert (wire["vl_id"], wire["sn"], wire["src_mac"]) == (258, 200, MAC["B"])
    assert wire["frame_len_no_fcs"] == max(60, 43 + n_app)


@pytest.mark.parametrize("n_app", [0, 17, 64, 1471])
def test_parse_frame_rejects_the_old_layout(n_app):
    with pytest.raises(ValueError, match="trailer"):
        afdx.parse_frame(reference_old_frame(n_app, 7, MAC["A"]))


def patched(raw: bytes, offset: int, value: bytes) -> bytes:
    return raw[:offset] + value + raw[offset + len(value):]


PADDED, UNPADDED = reference_frame(0, 7, MAC["A"]), reference_frame(64, 7, MAC["A"])
DATAGRAM_0, DATAGRAM_64 = PADDED[:42], UNPADDED[:106]


@pytest.mark.parametrize("raw, reason", [
    pytest.param(DATAGRAM_0 + b"\x07" + b"\x00" * 17, "padding.*zero", id="padding_after_sn"),
    pytest.param(DATAGRAM_64 + b"\x07" + b"\x00" * 4, "padding length", id="extra_bytes_after_sn"),
    pytest.param(DATAGRAM_64 + b"\x00" * 4 + b"\x07", "padding length", id="unneeded_padding"),
    pytest.param(DATAGRAM_0 + b"\x00" * 18 + b"\x07", "padding length", id="one_pad_byte_too_many"),
    pytest.param(DATAGRAM_0 + b"\x00" * 16 + b"\x07", "minimum", id="one_pad_byte_too_few"),
    pytest.param(DATAGRAM_0 + b"\x00" * 8 + b"\x01" + b"\x00" * 8 + b"\x07", "padding.*zero", id="nonzero_padding"),
    pytest.param(DATAGRAM_64, "trailer", id="no_trailer"),
    pytest.param(patched(UNPADDED, 38, struct.pack("!H", 73)), "UDP length", id="udp_length_counts_sn"),
    pytest.param(patched(UNPADDED, 16, struct.pack("!H", 200)), "IP total length", id="ip_length_past_frame_end"),
    pytest.param(patched(UNPADDED, 16, struct.pack("!H", 27)), "IP total length", id="ip_length_below_headers"),
])
def test_parse_frame_rejects_a_broken_trailer_or_length(raw, reason):
    """Each frame breaks one thing. The unbroken ones are accepted above."""
    with pytest.raises(ValueError, match=reason):
        afdx.parse_frame(raw)


# F3: A and B copies
def test_ab_copies_share_everything_except_the_source_mac():
    records = list(afdx.generate_frames(make_config(make_vl(64), make_vl(0, vl_id=259)), 5))
    pairs: dict = {}
    for rec in records:
        pairs.setdefault((rec.vl_id, rec.sn), {})[rec.network] = bytes(rec.packet)
    assert len(pairs) == 10
    for pair in pairs.values():
        a, b = pair["A"], pair["B"]
        assert a[6:12].hex(":") == MAC["A"] and b[6:12].hex(":") == MAC["B"]
        assert a[6:12] != b[6:12]
        assert a[:6] + a[12:] == b[:6] + b[12:]      # same payload, SN and every other byte


@pytest.mark.parametrize("network", ["A", "B"])
def test_single_network_vl_uses_that_networks_mac(network):
    records = list(afdx.generate_frames(make_config(make_vl(64, networks=[network])), 3))
    assert {r.network for r in records} == {network}
    assert {bytes(r.packet)[6:12].hex(":") for r in records} == {MAC[network]}


# F3: oracle
def analyze(tmp_path: Path, a: list[bytes], b: list[bytes]) -> dict:
    """Run the oracle on two hand-made captures. Frames on a network are one BAG apart."""
    paths = {}
    for net, raws in (("A", a), ("B", b)):
        packets = []
        for i, raw in enumerate(raws):
            pkt = Ether(raw)
            pkt.time = 1000.0 + i * 0.016
            packets.append(pkt)
        paths[net] = tmp_path / f"{net}.pcap"
        wrpcap(str(paths[net]), packets)
    return oracle.analyze(oracle.load_frames(paths["A"], paths["B"]), {258: make_vl(64)})


def test_oracle_accepts_the_expected_mac_on_each_network(tmp_path):
    found = analyze(tmp_path, [reference_frame(64, 7, MAC["A"])], [reference_frame(64, 7, MAC["B"])])
    assert all(not found[k] for k in oracle.DETECTORS), found
    assert found["ab_mismatch_pairs"] == []


@pytest.mark.parametrize("network", ["A", "B"])
@pytest.mark.parametrize("wrong", ["other_network", "no_network", "both_bits", "other_user", "other_constant"])
def test_oracle_flags_a_wrong_source_mac(tmp_path, network, wrong):
    good = MAC[network]
    bad = {"other_network": MAC["B" if network == "A" else "A"],
           "no_network": good[:-2] + "00",                  # the corpus value before F3
           "both_bits": good[:-2] + "60",
           "other_user": good.replace("12:34", "12:35"),
           "other_constant": good.replace("02:00:00", "02:00:01")}[wrong]
    macs = {"A": MAC["A"], "B": MAC["B"], network: bad}
    found = analyze(tmp_path, [reference_frame(64, 7, macs["A"])], [reference_frame(64, 7, macs["B"])])
    assert found["spoofed_source"] == {f"{network}0"}       # that frame, and not its valid partner
    assert found["ab_mismatch_pairs"] == []                 # the comparison ignores the source MAC


def test_ab_comparison_ignores_the_source_mac_and_nothing_else(tmp_path):
    """One pair per byte offset, each with that byte of the A copy changed."""
    # 4-5 (VL ID) and 106 (SN) select which frames are paired, so they cannot differ in a pair.
    offsets = [i for i in range(107) if i not in (4, 5, 106)]
    a, b = [], []
    for k, offset in enumerate(offsets):
        raw = reference_frame(64, k + 1, MAC["A"])
        a.append(patched(raw, offset, bytes([raw[offset] ^ 0x01])))
        b.append(reference_frame(64, k + 1, MAC["B"]))
    found = analyze(tmp_path, a, b)
    mismatched = {offsets[int(a_id[1:])] for a_id, _ in found["ab_mismatch_pairs"]}
    assert mismatched == set(offsets) - set(SRC_MAC_BYTES)


# fault injection (4.2 generator): every possible flip, no corpus
class FixedRng:
    """Stands in for random.Random in render(): one flip, at a chosen position and bit."""

    def __init__(self, index: int, bit: int):
        self.index, self.bit, self.population = index, bit, range(0)

    def randint(self, low: int, high: int) -> int:
        return low

    def randrange(self, stop: int) -> int:
        return self.bit

    def sample(self, population: range, k: int) -> list[int]:
        # render() draws again only if the flip left the UDP checksum valid
        assert not self.population, f"a flip at position {self.index} is not covered by the UDP checksum"
        self.population = population
        return [population[self.index]]


@pytest.mark.parametrize("n_app", [1, 16, 64], ids=["1B_padded", "16B_padded", "64B"])
def test_every_possible_fault_flip_lands_in_the_checksummed_app_payload(n_app):
    vl = make_vl(n_app)
    frame = {**gen.new_frame("A", 0.0, vl, 7), "mod": "fault"}
    clean = reference_frame(n_app, 7, MAC["A"])
    probe = FixedRng(0, 0)
    gen.render(frame, cast(random.Random, probe))
    flipped = set()
    for index in range(len(probe.population)):
        for bit in range(8):
            raw = gen.render(frame, cast(random.Random, FixedRng(index, bit)))
            assert not oracle.udp_checksum_ok(raw)
            flipped |= {(i, x ^ y) for i, (x, y) in enumerate(zip(raw, clean, strict=True)) if x != y}
    # exactly the app payload: not the headers, the padding or the SN, and no app byte left out
    assert flipped == {(42 + i, 1 << bit) for i in range(n_app) for bit in range(8)}
