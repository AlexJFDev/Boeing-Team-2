"""ARINC 664 Part 7 (AFDX) synthetic frame / virtual-link tooling.

- validate_config(): JSON Schema (afdx_schema.json) + cross-field spec rules
- SequenceCounter:   AFDX sequence numbers (1..255, wraps 255 -> 1, 0 reserved)
- build_frame():     scapy frame for one VL / sequence number
- generate_frames(): schedule frames per VL at BAG spacing on networks A/B
- parse_frame():     recover VL ID and SN from raw bytes (used as the test oracle)

Frame layout (LAYOUT_VERSION 2.0):

    Ethernet | IP | UDP | application payload | zero padding | 1-byte SN | (FCS omitted)

The IP and UDP lengths and the UDP checksum end with the application payload. Padding and
the SN are an Ethernet trailer. The source MAC names the network: 02:00:00, 16-bit user
ID, then interface ID << 5, with interface ID 1 on network A (0x20) and 2 on B (0x40).

These come from secondary sources, not the ARINC 664 Part 7 text (paywalled, not read):
  * UEI DNx-ARINC-664 manual (Nov 2023): Fig. 1-5 (order, lengths, padding outside IP),
    p. 12 (padding to 64 bytes with FCS), pp. 8 and 36 (source MAC, "20 is A, 40 is B").
  * Molina et al. 2020, doi 10.5755/j01.eie.26.5.26008: interface ID 001 is network A and
    010 is network B; the SN is just in front of the MAC CRC.
ASSUMED (stated by no source we read, or our own profile choice):
  * Padding bytes are zero, and padding is exactly what the 60-byte minimum needs.
  * The UDP checksum is computed. Real AFDX typically sends 0 (UEI: "not used").
Known limit: IP TTL is scapy's default 64. UEI says it must be 1.
Cross-check against Wireshark/tshark (separate task).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from jsonschema import Draft202012Validator
from scapy.layers.inet import IP, UDP
from scapy.layers.l2 import Ether
from scapy.packet import Packet, Padding, Raw

SCHEMA_PATH = Path(__file__).with_name("afdx_schema.json")

LAYOUT_VERSION = "2.0"   # 1.0 had padding and SN inside UDP, and one source MAC for A and B

VALID_BAG_MS = (1, 2, 4, 8, 16, 32, 64, 128)
SKEW_MAX_BAG_MULTIPLE = 253          # catalogue C2: SkewMax <= 253 x BAG

SN_RESET, SN_MIN, SN_MAX = 0, 1, 255

ETH_HDR, IP_HDR, UDP_HDR, SN_LEN, FCS_LEN = 14, 20, 8, 1, 4
MIN_FRAME_NO_FCS = 60                # 64-byte minimum Ethernet frame minus FCS

DST_MAC_PREFIX = bytes([0x03, 0x00, 0x00, 0x00])   # constant field + 16-bit VL ID
SRC_MAC_PREFIX = bytes([0x02, 0x00, 0x00])         # constant field
NETWORK_INTERFACE_ID = {"A": 1, "B": 2}            # 3-bit field, top of the last source MAC byte


# validation
@dataclass(frozen=True)
class ValidationIssue:
    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


class SchemaValidationError(ValueError):
    def __init__(self, issues: list[ValidationIssue]):
        self.issues = issues
        super().__init__("; ".join(str(i) for i in issues))


@lru_cache(maxsize=1)
def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


def _path(parts) -> str:
    return "/".join(str(p) for p in parts) or "(root)"


def max_app_payload(lmax_bytes: int) -> int:
    """Largest application payload that fits in Lmax (FCS and 1-byte SN included)."""
    return lmax_bytes - FCS_LEN - ETH_HDR - IP_HDR - UDP_HDR - SN_LEN


def validate_config(cfg: dict) -> list[ValidationIssue]:
    """Return all issues; an empty list means the config is valid."""
    validator = Draft202012Validator(load_schema())
    issues = [
        ValidationIssue(_path(e.absolute_path), e.message)
        for e in sorted(validator.iter_errors(cfg), key=lambda e: _path(e.absolute_path))
    ]
    if issues:  # cross-field checks assume a structurally sound config
        return issues

    seen: set[int] = set()
    for i, vl in enumerate(cfg["virtual_links"]):
        base = f"virtual_links/{i}"
        if vl["vl_id"] in seen:
            issues.append(ValidationIssue(f"{base}/vl_id", f"duplicate vl_id {vl['vl_id']}"))
        seen.add(vl["vl_id"])
        limit = SKEW_MAX_BAG_MULTIPLE * vl["bag_ms"]
        if vl["skew_max_ms"] > limit:
            issues.append(ValidationIssue(
                f"{base}/skew_max_ms",
                f"skew_max_ms {vl['skew_max_ms']} exceeds {SKEW_MAX_BAG_MULTIPLE} x BAG = {limit}"))
        cap = max_app_payload(vl["lmax_bytes"])
        if vl["app_payload_bytes"] > cap:
            issues.append(ValidationIssue(
                f"{base}/app_payload_bytes",
                f"{vl['app_payload_bytes']} bytes does not fit lmax_bytes={vl['lmax_bytes']} (max {cap})"))
    return issues


def assert_valid(cfg: dict) -> None:
    issues = validate_config(cfg)
    if issues:
        raise SchemaValidationError(issues)


# sequence numbers
class SequenceCounter:
    """AFDX sequence numbers: 1..255, wrapping 255 -> 1. 0 is reserved for reset."""

    def __init__(self, initial_sn: int = SN_MIN):
        if not SN_MIN <= initial_sn <= SN_MAX:
            raise ValueError(f"initial_sn must be {SN_MIN}..{SN_MAX}, got {initial_sn}")
        self._next = initial_sn

    def next(self) -> int:
        sn = self._next
        self._next = SN_MIN if sn == SN_MAX else sn + 1
        return sn


# frame building
def vl_dst_mac(vl_id: int) -> str:
    return ":".join(f"{b:02x}" for b in DST_MAC_PREFIX + vl_id.to_bytes(2, "big"))


def vl_dst_ip(vl_id: int) -> str:
    return f"224.224.{vl_id >> 8}.{vl_id & 0xFF}"


def src_mac(user_id: int, network: str) -> str:
    """Source MAC of an end system on network "A" or "B" (secondary sources, see module docstring)."""
    if network not in NETWORK_INTERFACE_ID:
        raise ValueError(f"unknown network: {network!r}")
    raw = SRC_MAC_PREFIX + user_id.to_bytes(2, "big") + bytes([NETWORK_INTERFACE_ID[network] << 5])
    return ":".join(f"{b:02x}" for b in raw)


def _default_payload(vl_id: int, n: int) -> bytes:
    return bytes((vl_id + i) % 256 for i in range(n))  # deterministic, no RNG


def build_frame(vl: dict, sn: int, network: str, payload: bytes | None = None) -> Packet:
    """Build the copy of one AFDX frame sent on `network` ("A" or "B").

    Zero padding (ASSUMED) and the SN go in scapy's Padding layer, which is appended after
    the IP datagram and left out of the IP/UDP lengths and the UDP checksum.
    """
    if not SN_RESET <= sn <= SN_MAX:
        raise ValueError(f"sequence number out of range: {sn}")
    app = payload if payload is not None else _default_payload(vl["vl_id"], vl["app_payload_bytes"])
    pad = max(0, MIN_FRAME_NO_FCS - (ETH_HDR + IP_HDR + UDP_HDR + len(app) + SN_LEN))
    pkt = (
        Ether(dst=vl_dst_mac(vl["vl_id"]), src=src_mac(vl["src_mac_user_id"], network), type=0x0800)
        / IP(src=vl["src_ip"], dst=vl_dst_ip(vl["vl_id"]))
        / UDP(sport=vl["udp_src_port"], dport=vl["udp_dst_port"])
        / Raw(app)
        / Padding(b"\x00" * pad + bytes([sn]))
    )
    if len(pkt) + FCS_LEN > vl["lmax_bytes"]:
        raise ValueError(f"frame of {len(pkt) + FCS_LEN} bytes exceeds lmax_bytes={vl['lmax_bytes']}")
    return Ether(bytes(pkt))  # round-trip so lengths and checksums are populated


@dataclass(frozen=True)
class FrameRecord:
    network: str
    t_s: float
    vl_id: int
    sn: int
    packet: Packet


def generate_frames(cfg: dict, frames_per_vl: int) -> Iterator[FrameRecord]:
    """Frames per VL at BAG spacing. A and B copies share time and sequence number
    and differ only in the source MAC."""
    assert_valid(cfg)
    records: list[FrameRecord] = []
    for vl in cfg["virtual_links"]:
        counter = SequenceCounter(vl["initial_sn"])
        for i in range(frames_per_vl):
            sn = counter.next()
            for net in vl["networks"]:
                # built per network: own source MAC, and altering one copy never changes the other
                records.append(FrameRecord(net, i * vl["bag_ms"] / 1000.0, vl["vl_id"], sn, build_frame(vl, sn, net)))
    yield from sorted(records, key=lambda r: (r.t_s, r.vl_id, r.network))


def parse_frame(frame: bytes | Packet) -> dict:
    """Independent of the builder's inputs: reads VL ID and SN back from the wire bytes.

    The datagram ends where the IP total length says. What follows must be exactly the
    padding the 60-byte minimum needs, all zero (ASSUMED), then the SN as the last byte.
    Frames in the old layout (IP and UDP lengths running to the last byte) are rejected.
    The source MAC is returned but not judged; that is the oracle's job.

    Limitation: with SN 0 (reset, never sent in normal traffic) a padded frame with the
    padding after the SN has the same bytes as a correct one, so it cannot be told apart.
    """
    raw = bytes(frame)
    if len(raw) < MIN_FRAME_NO_FCS:
        raise ValueError(f"frame is {len(raw)} bytes, below the {MIN_FRAME_NO_FCS}-byte minimum (without FCS)")
    if raw[:4] != DST_MAC_PREFIX:
        raise ValueError("destination MAC lacks the AFDX constant field 03:00:00:00")
    if raw[12:14] != b"\x08\x00":
        raise ValueError("EtherType is not IPv4 (0x0800)")
    if raw[14] != 0x45:
        raise ValueError("expected IPv4 with a 20-byte header (version 4, IHL 5)")
    if raw[23] != 17:
        raise ValueError("IP protocol is not UDP (17)")
    ip_len = int.from_bytes(raw[16:18], "big")
    ip_end = ETH_HDR + ip_len
    if ip_len < IP_HDR + UDP_HDR or ip_end > len(raw):
        raise ValueError(f"IP total length {ip_len} does not fit a {len(raw)}-byte frame")
    if int.from_bytes(raw[38:40], "big") != ip_len - IP_HDR:
        raise ValueError("UDP length is not the IP total length minus the IP header")
    if ip_end == len(raw):
        raise ValueError("no trailer for the sequence number: IP runs to the last byte (old layout)")
    padding = raw[ip_end:-SN_LEN]
    expected_pad = max(0, MIN_FRAME_NO_FCS - ip_end - SN_LEN)
    if len(padding) != expected_pad:
        raise ValueError(f"padding length is {len(padding)}, expected {expected_pad}")
    if any(padding):
        raise ValueError("padding bytes before the sequence number are not all zero")
    return {
        "vl_id": int.from_bytes(raw[4:6], "big"),
        "sn": raw[-1],
        "dst_mac": raw[0:6].hex(":"),
        "src_mac": raw[6:12].hex(":"),
        "dst_ip": ".".join(str(b) for b in raw[30:34]),
        "udp_dport": int.from_bytes(raw[36:38], "big"),
        "frame_len_no_fcs": len(raw),
    }