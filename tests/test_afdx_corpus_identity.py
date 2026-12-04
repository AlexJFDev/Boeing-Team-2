"""AFDX corpus identity (review finding F7).

Premises shared by every test here:
- The corpora are small and hand-built (or generated with reduced settings) in tmp_path, the
  registry is a temporary file, and expected hashes come from hashlib in this file. Nothing
  writes data/afdx or the committed registry; REGISTRY_PATH, DATA_ROOT and CORPUS_VERSION are
  monkeypatched, and the generator is never called without an explicit directory.
- PCAPs in hand-built corpora are arbitrary bytes: identity checks never parse packets.
- The trusted reference is the registry, which lives outside the corpus. Whoever edits the
  registry too can make local verification pass; only the base check (or review) sees that.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from bench.afdx import afdx_oracle as oracle
from bench.afdx import anomaly_scorer as sc
from bench.afdx import corpus_identity as ci
from bench.afdx import generate_afdx_traces as gen

REPO = Path(__file__).resolve().parents[1]
# Captured at import, before the autouse fixture patches them.
REAL_VERSION, REAL_REGISTRY_PATH, REAL_DATA_ROOT = ci.CORPUS_VERSION, ci.REGISTRY_PATH, ci.DATA_ROOT
V = "9.9.9"
SIDS = ("S001_bag", "C001_clean")
PCAP = "pcap/S001_bag_netA.pcap"
PCAP_B = "pcap/S001_bag_netB.pcap"
TRUTH = "truth/S001_bag.json"
FLIPPABLE = (PCAP, TRUTH)
# Literals on purpose: the identities the generated manifest must carry.
IDENTITY = {"generator": "bench.afdx.generate_afdx_traces", "generator_version": "1.0.0",
            "packet_library": "scapy==2.8.0", "receiver_reference": "bench.afdx.afdx_oracle",
            "receiver_model_version": "2.0"}


# --- independent helpers (hashlib and json only) -------------------------------------------


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def dump(doc) -> bytes:
    return (json.dumps(doc, indent=1) + "\n").encode()


def truth_doc(sid: str) -> dict:
    return {"scenario_id": sid, "pcap": {n: f"pcap/{sid}_net{n}.pcap" for n in "AB"},
            "anomalies": [], "violations": [], "benign_oddities": [],
            "frames": [{"id": "A0", "sn": 7, "labels": []}]}


def list_files(d: Path) -> dict:
    return {k: {"sha256": sha(b), "size": len(b)} for k, b in tree(d).items() if k != "manifest.json"}


def manifest_doc(d: Path, version: str = V) -> dict:
    return {"corpus": {"name": "afdx-traces", "version": version},
            "generator": {"schema_version": "2.0", "layout_version": "2.0", **IDENTITY},
            "files": list_files(d),
            "scenarios": [{"id": s, "kind": "clean", "category": "clean", "violations_by_kind": {}} for s in SIDS]}


def build(parent: Path, version: str = V, salt: str = "", name: str | None = None) -> Path:
    d = parent / (name or f"v{version}")
    (d / "pcap").mkdir(parents=True)
    (d / "truth").mkdir()
    for s in SIDS:
        for n in "AB":
            (d / "pcap" / f"{s}_net{n}.pcap").write_bytes(f"{s}{n}{salt}".encode() * 9)
        (d / "truth" / f"{s}.json").write_bytes(dump(truth_doc(s)))
    (d / "manifest.json").write_bytes(dump(manifest_doc(d, version)))
    return d


def edit_manifest(d: Path, change) -> None:
    doc = json.loads((d / "manifest.json").read_bytes())
    change(doc)
    (d / "manifest.json").write_bytes(dump(doc))


def relist(d: Path) -> None:
    """Edit the manifest so it agrees with the files on disk."""
    edit_manifest(d, lambda m: m.update(files=list_files(d)))


def entry(d: Path, status: str = "draft") -> dict:
    return {"status": status, "manifest_sha256": sha((d / "manifest.json").read_bytes()),
            "file_count": len(tree(d)) - 1}


def registry_doc(versions: dict) -> dict:
    return {"registry_version": "1", "corpus": "afdx-traces", "versions": versions}


def write_registry(path: Path, versions: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dump(registry_doc(versions)))


def pin(d: Path, version: str = V, status: str = "draft") -> None:
    """Make the registry trust whatever manifest is in d, so only the rule under test can fail."""
    write_registry(ci.REGISTRY_PATH, {version: entry(d, status)})


def link_dir(link: Path, target: Path) -> None:
    if os.name == "nt":          # a junction needs no privilege
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def refused(directory: Path, *names: str) -> str:
    """Verification fails, names each of `names`, and changes no file."""
    registry = ci.REGISTRY_PATH
    before = tree(directory), registry.read_bytes() if registry.is_file() else None
    with pytest.raises(ci.CorpusIdentityError) as info:
        ci.verify_corpus(directory)
    assert (tree(directory), registry.read_bytes() if registry.is_file() else None) == before
    for name in names:
        assert name in str(info.value)
    return str(info.value)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(ci, "REGISTRY_PATH", tmp_path / "ref" / "registry.json")
    monkeypatch.setattr(ci, "DATA_ROOT", tmp_path / "default_root")
    monkeypatch.setattr(ci, "CORPUS_VERSION", V)


@pytest.fixture
def corpus(tmp_path) -> Path:
    d = build(tmp_path / "c")
    pin(d)
    return d


# --- clean corpora -------------------------------------------------------------------------


def test_unchanged_corpus_passes_and_reports_its_identity(corpus):
    """Premise: files, manifest and registry agree. Nothing is written by verifying."""
    before = tree(corpus), ci.REGISTRY_PATH.read_bytes()
    got = ci.verify_corpus(corpus)
    assert (got.version, got.status) == (V, "draft")
    assert got.manifest_sha256 == sha(before[0]["manifest.json"])
    assert got.manifest == json.loads(before[0]["manifest.json"])
    assert (tree(corpus), ci.REGISTRY_PATH.read_bytes()) == before


def test_frozen_corpus_passes_and_reports_frozen(corpus):
    """Premise: status lives only in the registry, so freezing changes no corpus byte."""
    pin(corpus, status="frozen")
    assert ci.verify_corpus(corpus).status == "frozen"


def test_older_version_verifies_without_current_code_values(tmp_path, monkeypatch):
    """Premise (A2): an old registered version carries the identities of its own time."""
    d = build(tmp_path / "old", "0.0.1")
    edit_manifest(d, lambda m: m["generator"].update(
        generator_version="0.0.1", packet_library="scapy==1.0", receiver_model_version="1.0"))
    pin(d, "0.0.1", "frozen")
    monkeypatch.setattr(ci, "CORPUS_VERSION", "0.2.0")
    assert ci.verify_corpus(d).version == "0.0.1"


# --- changed content -----------------------------------------------------------------------


@pytest.mark.parametrize("rel", FLIPPABLE)
def test_one_flipped_byte_fails(corpus, rel):
    """Premise: one bit of one byte changes, so the size stays the same."""
    raw = bytearray((corpus / rel).read_bytes())
    raw[-3] ^= 1
    (corpus / rel).write_bytes(bytes(raw))
    assert "sha256" in refused(corpus, rel)


def test_one_truth_field_fails(corpus):
    """Premise: one number changes to another of the same length; the JSON stays valid."""
    doc = json.loads((corpus / TRUTH).read_bytes())
    doc["frames"][0]["sn"] = 8
    (corpus / TRUTH).write_bytes(dump(doc))
    assert "sha256" in refused(corpus, TRUTH)


def test_manifest_changed_alone_fails(corpus):
    """Premise: the JSON value is equal; only whitespace differs."""
    raw = (corpus / "manifest.json").read_bytes()
    (corpus / "manifest.json").write_bytes(raw + b"\n")
    assert "sha256" in refused(corpus, "manifest.json")


def test_manifest_edited_to_agree_with_a_changed_artifact_fails(corpus):
    """Premise: manifest and files agree with each other; only the outside registry disagrees."""
    (corpus / PCAP).write_bytes(b"replaced")
    relist(corpus)
    refused(corpus, "manifest.json")


def test_artifact_manifest_and_registry_edited_together_pass_locally(corpus):
    """Premise: documents a limit. test_base_check_catches_artifact_and_registry_edited_together
    makes the same edit and is caught by the base."""
    (corpus / PCAP).write_bytes(b"replaced")
    relist(corpus)
    pin(corpus)
    assert ci.verify_corpus(corpus).manifest_sha256 == sha((corpus / "manifest.json").read_bytes())


@pytest.mark.parametrize("rel", ["manifest.json", TRUTH])
def test_line_ending_conversion_fails(corpus, rel):
    """Premise: the text is equal after newline translation; only the bytes differ."""
    raw = (corpus / rel).read_bytes()
    assert b"\r" not in raw
    (corpus / rel).write_bytes(raw.replace(b"\n", b"\r\n"))
    refused(corpus, rel)


def test_wrong_size_in_a_pinned_manifest_fails(corpus):
    """Premise: the listed hash is right, so only the size rule can fail."""
    edit_manifest(corpus, lambda m: m["files"][PCAP].update(size=1))
    pin(corpus)
    assert "size" in refused(corpus, PCAP)


def test_every_problem_is_reported(corpus):
    """Premise: two unrelated files are wrong at once."""
    (corpus / PCAP).write_bytes(b"x")
    (corpus / TRUTH).unlink()
    refused(corpus, PCAP, TRUTH)


# --- file set ------------------------------------------------------------------------------


@pytest.mark.parametrize("rel", FLIPPABLE)
def test_missing_file_fails(corpus, rel):
    """Premise: the manifest still lists the file."""
    (corpus / rel).unlink()
    assert "missing" in refused(corpus, rel)


@pytest.mark.parametrize("rel", ["notes.txt", "pcap/extra.pcap", "truth/sub/x.json", ".hidden"])
def test_extra_file_fails(corpus, rel):
    """Premise: every listed file is intact."""
    (corpus / rel).parent.mkdir(exist_ok=True)
    (corpus / rel).write_bytes(b"x")
    refused(corpus, rel)


def test_stale_scenario_left_from_an_older_corpus_fails(corpus):
    """Premise: a whole, well-formed scenario that the manifest does not list."""
    stale = ["truth/S999_old.json", "pcap/S999_old_netA.pcap", "pcap/S999_old_netB.pcap"]
    (corpus / stale[0]).write_bytes(dump(truth_doc("S999_old")))
    for rel in stale[1:]:
        (corpus / rel).write_bytes(b"old")
    refused(corpus, *stale)


def test_renamed_file_fails(corpus):
    """Premise: same bytes, new name: one missing and one extra."""
    (corpus / PCAP).rename(corpus / "pcap/renamed_netA.pcap")
    refused(corpus, PCAP, "pcap/renamed_netA.pcap")


def test_swapped_files_fail(corpus):
    """Premise: the two PCAPs have the same size, so only hashes can tell."""
    a, b = corpus / PCAP, corpus / PCAP_B
    ra, rb = a.read_bytes(), b.read_bytes()
    assert len(ra) == len(rb) and ra != rb
    a.write_bytes(rb)
    b.write_bytes(ra)
    refused(corpus, PCAP, PCAP_B)


def test_linked_directory_fails(corpus, tmp_path):
    """Premise: the link's target holds exactly the right files."""
    moved = tmp_path / "moved_truth"
    (corpus / "truth").rename(moved)
    link_dir(corpus / "truth", moved)
    refused(corpus, "truth")


def test_corpus_directory_that_is_itself_a_link_fails(corpus, tmp_path):
    """Premise: the target verifies under its own path; the link has the right name and reaches the
    same files, so only the link rule can fail. Regression guard."""
    (tmp_path / "links").mkdir()
    link = tmp_path / "links" / corpus.name
    link_dir(link, corpus)
    ci.verify_corpus(corpus)
    assert tree(link) == tree(corpus)
    assert refused(link) == f"{link}: links are not allowed"
    with pytest.raises(ci.CorpusIdentityError, match="links are not allowed"):
        ci.verify_staged(link, V)


def test_listed_file_without_a_scenario_fails(corpus):
    """Premise: manifest, disk and registry agree; only the scenario list does not."""
    (corpus / "truth/X.json").write_bytes(dump(truth_doc("X")))
    relist(corpus)
    pin(corpus)
    refused(corpus, "truth/X.json")


def test_flat_layout_fails(tmp_path):
    """Premise: the pre-F7 layout, with the manifest bytes pinned under a real version."""
    flat = build(tmp_path, name="afdx")
    pin(flat)
    refused(flat, "afdx")


@pytest.mark.parametrize("which", ["id", "pcap"])
def test_truth_that_disagrees_with_its_name_fails(corpus, which):
    """Premise: manifest and registry pin the wrong truth, so only the agreement rule can fail."""
    doc = truth_doc("S001_bag")
    if which == "id":
        doc["scenario_id"] = "other"
    else:
        doc["pcap"] = truth_doc("C001_clean")["pcap"]
    (corpus / TRUTH).write_bytes(dump(doc))
    relist(corpus)
    pin(corpus)
    refused(corpus, TRUTH)


# --- versions and registry -----------------------------------------------------------------


def test_missing_manifest_version_fails(corpus):
    """Premise: the registry pins the manifest without a version."""
    edit_manifest(corpus, lambda m: m.pop("corpus"))
    pin(corpus)
    refused(corpus, "corpus")


def test_unknown_version_fails(tmp_path):
    """Premise: directory and manifest agree on a version the registry does not have."""
    d = build(tmp_path / "c", "9.9.8")
    write_registry(ci.REGISTRY_PATH, {V: entry(d)})
    refused(d, "9.9.8")


@pytest.mark.parametrize("name", ["unversioned", "v9.9", "9.9.9", "v9.9.9-copy", "V9.9.9"])
def test_directory_name_without_the_version_fails(tmp_path, name):
    """Premise: content and registry are right; only the directory name is wrong."""
    d = build(tmp_path / "c", name=name)
    pin(d)
    refused(d, name)


def test_directory_version_disagrees_with_manifest_and_registry(tmp_path):
    """Premise: manifest and registry say 9.9.9, the directory says 9.9.8."""
    d = build(tmp_path / "c", V, name="v9.9.8")
    pin(d)
    refused(d, "9.9.8")


def test_manifest_version_disagrees_with_directory_and_registry(corpus):
    """Premise: the registry pins these manifest bytes under 9.9.9, but they say 9.9.8."""
    edit_manifest(corpus, lambda m: m["corpus"].update(version="9.9.8"))
    pin(corpus)
    refused(corpus, "9.9.8")


def test_registry_entry_for_another_version_fails(corpus):
    """Premise: directory and manifest say 9.9.9, the registry has these bytes under 9.9.8."""
    pin(corpus, "9.9.8")
    refused(corpus, V)


def test_missing_registry_fails(corpus):
    """Premise: the corpus is clean; the registry file is gone."""
    ci.REGISTRY_PATH.unlink()
    refused(corpus, "registry.json")


GOOD = {"status": "draft", "manifest_sha256": "a" * 64, "file_count": 6}


def without(key: str) -> dict:
    return {k: v for k, v in GOOD.items() if k != key}


BAD_REGISTRIES = {
    "empty": b"", "not_json": b"{", "not_utf8": b"\xff\xfe", "list": b"[]",
    "no_versions": dump({"registry_version": "1", "corpus": "afdx-traces"}),
    "versions_is_list": dump(registry_doc({}) | {"versions": []}),
    "other_corpus": dump(registry_doc({V: GOOD}) | {"corpus": "adsb"}),
    "other_registry_version": dump(registry_doc({V: GOOD}) | {"registry_version": "2"}),
    "no_status": dump(registry_doc({V: without("status")})),
    "no_hash": dump(registry_doc({V: without("manifest_sha256")})),
    "no_count": dump(registry_doc({V: without("file_count")})),
    "unknown_field": dump(registry_doc({V: GOOD | {"note": "x"}})),
    "bad_status": dump(registry_doc({V: GOOD | {"status": "Frozen"}})),
    "short_hash": dump(registry_doc({V: GOOD | {"manifest_sha256": "a" * 63}})),
    "upper_hash": dump(registry_doc({V: GOOD | {"manifest_sha256": "A" * 64}})),
    "zero_count": dump(registry_doc({V: GOOD | {"file_count": 0}})),
    "bool_count": dump(registry_doc({V: GOOD | {"file_count": True}})),
    "text_count": dump(registry_doc({V: GOOD | {"file_count": "6"}})),
    "bad_version_key": dump(registry_doc({V: GOOD, "nine": GOOD})),
}


@pytest.mark.parametrize("raw", BAD_REGISTRIES.values(), ids=BAD_REGISTRIES.keys())
def test_malformed_registry_fails(corpus, raw):
    """Premise: where the entry is otherwise usable it carries the right hash and count, so only
    the malformed part can fail."""
    ci.REGISTRY_PATH.write_bytes(raw.replace(b"a" * 64, entry(corpus)["manifest_sha256"].encode()))
    refused(corpus, "registry.json")


def test_duplicate_registry_key_fails(corpus):
    """Premise: the last duplicate is the correct one, so plain json.loads would accept it."""
    raw = ci.REGISTRY_PATH.read_bytes().replace(b'"status": "draft"', b'"status": "frozen",\n   "status": "draft"')
    ci.REGISTRY_PATH.write_bytes(raw)
    assert "duplicate" in refused(corpus, "status")


def test_duplicate_manifest_key_fails(corpus):
    """Premise: the last duplicate is the correct one and the registry pins the bytes."""
    raw = (corpus / "manifest.json").read_bytes()
    assert raw.count(b'"version": "9.9.9"') == 1
    (corpus / "manifest.json").write_bytes(
        raw.replace(b'"version": "9.9.9"', b'"version": "1.0.0",\n  "version": "9.9.9"'))
    pin(corpus)
    assert "duplicate" in refused(corpus, "version")


def test_duplicate_file_path_in_the_manifest_fails(corpus):
    """Premise: one path listed twice, the last time correctly; the registry pins the bytes."""
    raw = (corpus / "manifest.json").read_bytes()
    key = f'"{PCAP}": '.encode()
    assert raw.count(key) == 1
    (corpus / "manifest.json").write_bytes(
        raw.replace(key, key + b'{"sha256": "x", "size": 1},\n  ' + key))
    pin(corpus)
    assert "duplicate" in refused(corpus, PCAP)


@pytest.mark.parametrize("delta", [-1, 1])
def test_wrong_file_count_fails(corpus, delta):
    """Premise: the manifest hash is right; only the registry's count is wrong."""
    e = entry(corpus)
    write_registry(ci.REGISTRY_PATH, {V: e | {"file_count": e["file_count"] + delta}})
    refused(corpus, "file_count")


def test_missing_manifest_fails(corpus):
    """Premise: the registry still has the version; the manifest file is gone."""
    (corpus / "manifest.json").unlink()
    refused(corpus, "manifest.json")


@pytest.mark.parametrize("raw", [b"", b"{", b"[]", b"\xff\xfe", b"null"],
                         ids=["empty", "cut", "list", "not_utf8", "null"])
def test_malformed_manifest_fails(corpus, raw):
    """Premise: the registry pins the malformed bytes."""
    (corpus / "manifest.json").write_bytes(raw)
    pin(corpus)
    refused(corpus, "manifest.json")


@pytest.mark.parametrize("files", [{}, [], None], ids=["empty", "list", "null"])
def test_empty_or_malformed_file_list_fails(corpus, files):
    """Premise: the registry pins the manifest."""
    edit_manifest(corpus, lambda m: m.update(files=files))
    pin(corpus)
    refused(corpus, "files")


def test_empty_file_list_in_an_empty_corpus_fails(tmp_path):
    """Premise: no files on disk either, so an exact file set alone would accept it."""
    d = tmp_path / "c" / f"v{V}"
    d.mkdir(parents=True)
    doc = {"corpus": {"name": "afdx-traces", "version": V}, "generator": dict(IDENTITY), "files": {}, "scenarios": []}
    (d / "manifest.json").write_bytes(dump(doc))
    write_registry(ci.REGISTRY_PATH, {V: entry(d)})
    refused(d)


# --- identities ----------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "", 1], ids=["missing", "empty", "not_text"])
@pytest.mark.parametrize("field", IDENTITY)
def test_verify_requires_each_identity(corpus, field, value):
    """Premise: the registry pins the bad manifest, so only the identity rule can fail."""
    edit_manifest(corpus, lambda m: m["generator"].pop(field) if value is None
                  else m["generator"].update({field: value}))
    pin(corpus)
    refused(corpus, field)


@pytest.mark.parametrize("value", [None, [], "x"], ids=["missing", "list", "text"])
def test_verify_requires_the_generator_block(corpus, value):
    """Premise: the registry pins a manifest without any identity."""
    edit_manifest(corpus, lambda m: m.pop("generator") if value is None else m.update(generator=value))
    pin(corpus)
    refused(corpus, "generator")


@pytest.mark.parametrize("change", ["missing", "mismatched"])
@pytest.mark.parametrize("field", IDENTITY)
def test_register_requires_each_identity_to_match_the_code(tmp_path, field, change):
    """Premise: both directories carry the same wrong identity and are otherwise clean."""
    dirs = [build(tmp_path / n) for n in "ab"]
    for d in dirs:
        edit_manifest(d, lambda m: m["generator"].pop(field) if change == "missing"
                      else m["generator"].update({field: "other"}))
    with pytest.raises(ci.CorpusIdentityError, match=field):
        ci.register(*dirs, init=True)
    assert not ci.REGISTRY_PATH.exists()


def test_real_paths_are_the_committed_registry_and_the_default_root():
    """Premise: exact paths under the repo, read before patching; nothing is opened or written."""
    assert REAL_REGISTRY_PATH == REPO / "data" / "afdx_reference" / "registry.json"
    assert REAL_DATA_ROOT == REPO / "data" / "afdx"


def test_identity_constants_are_the_stated_ones():
    """Premise: literals here; scapy comes from requirements.txt, not from the code."""
    assert (ci.GENERATOR, ci.GENERATOR_VERSION, ci.RECEIVER_REFERENCE) == (
        IDENTITY["generator"], IDENTITY["generator_version"], IDENTITY["receiver_reference"])
    assert oracle.RECEIVER_MODEL_VERSION == IDENTITY["receiver_model_version"]
    assert IDENTITY["packet_library"] in (REPO / "requirements.txt").read_text(encoding="utf-8").split()


# --- unsafe paths --------------------------------------------------------------------------

_OPENED: list[str] | None = None


def _hook(event, args):
    if _OPENED is not None and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        _OPENED.append(os.path.normcase(os.path.abspath(os.fsdecode(args[0]))))


sys.addaudithook(_hook)


def opened_during(call) -> list[str]:
    global _OPENED
    _OPENED = []
    try:
        call()
        return _OPENED
    finally:
        _OPENED = None


def outside_forms(corpus: Path) -> dict[str, tuple[str, Path]]:
    out = corpus.parent / "outside.json"
    out.write_bytes(dump(truth_doc("outside")))
    drive = out.drive or "C:"
    return {
        "parent": ("../outside.json", out), "nested_parent": ("truth/../../outside.json", out),
        "absolute": (out.as_posix(), out), "absolute_native": (str(out), out),
        "drive_relative": (f"{drive}outside.json", out), "root_relative": ("/outside.json", out),
        "unc": ("//localhost/none/outside.json", out), "backslash_parent": ("..\\outside.json", out),
        "backslash": ("truth\\S001_bag.json", corpus / TRUTH), "dot": ("./truth/S001_bag.json", corpus / TRUTH),
        "double_slash": ("truth//S001_bag.json", corpus / TRUTH), "empty": ("", out),
        "stream": ("truth/S001_bag.json:x", corpus / TRUTH), "trailing_dot": ("truth/S001_bag.json.", corpus / TRUTH),
        "case_duplicate": ("truth/s001_BAG.json", corpus / TRUTH), "device": ("truth/NUL", corpus / TRUTH),
        "manifest": ("manifest.json", corpus / "manifest.json"),
    }


FORM_NAMES = ["parent", "nested_parent", "absolute", "absolute_native", "drive_relative", "root_relative", "unc",
              "backslash_parent", "backslash", "dot", "double_slash", "empty", "stream", "trailing_dot",
              "case_duplicate", "device", "manifest"]


@pytest.mark.parametrize("form", FORM_NAMES)
def test_unsafe_manifest_path_is_rejected_unread(corpus, form):
    """Premise: the listed hash and size are the target's real ones and the registry pins the
    manifest, so a check that just opened the path would accept it. An audit hook records every
    file opened; nothing outside the corpus and the registry may be."""
    path, target = outside_forms(corpus)[form]
    raw = target.read_bytes()
    edit_manifest(corpus, lambda m: m["files"].update({path: {"sha256": sha(raw), "size": len(raw)}}))
    write_registry(ci.REGISTRY_PATH, {V: entry(corpus) | {"file_count": len(tree(corpus))}})
    norm = os.path.normcase
    outside = norm(str(corpus.parent / "outside.json"))
    assert outside in opened_during(lambda: Path(outside).read_bytes())      # the probe sees reads
    message: list[str] = []
    opened = opened_during(lambda: message.append(refused(corpus)))
    assert (path and (path in message[0] or repr(path)[1:-1] in message[0])) or (not path and "''" in message[0])
    allowed = norm(str(ci.REGISTRY_PATH))
    assert [p for p in opened if p.startswith(norm(str(corpus.parent.parent)))
            and not p.startswith(norm(str(corpus)) + os.sep) and p not in (allowed, norm(str(corpus)))] == []


@pytest.mark.parametrize("sid", ["../outside", "..", ".", "", "a/b", "a\\b", "C:x", "/abs", "S001 bag",
                                 "S001_bag\n", 7, None])
def test_unsafe_scenario_id_is_rejected_unread(corpus, sid):
    """Premise: the registry pins the manifest; the ID would be used to build a truth path."""
    outside_forms(corpus)
    edit_manifest(corpus, lambda m: m["scenarios"].append({"id": sid, "category": "clean"}))
    pin(corpus)
    opened = opened_during(lambda: refused(corpus, "scenario"))
    assert os.path.normcase(str(corpus.parent / "outside.json")) not in opened


DEVICES = ["CON", "con", "Prn", "AUX", "NUL", "nul", "COM1", "com9", "LPT1", "lpt9"]


@pytest.mark.parametrize("sid", DEVICES)
def test_device_name_as_a_scenario_id_is_rejected(corpus, sid):
    """Premise: the ID has only allowed characters and the registry pins the manifest. The control
    ID differs by one letter and is not called unsafe, so the device-name rule is what fails here.
    No file with a device name is created. Regression guard."""
    assert re.fullmatch(r"[A-Za-z0-9_]+", sid)
    clean = (corpus / "manifest.json").read_bytes()
    edit_manifest(corpus, lambda m: m["scenarios"].append({"id": sid, "category": "clean"}))
    pin(corpus)
    assert refused(corpus) == f"manifest.json: scenario 2 has an unsafe id {sid!r}"
    (corpus / "manifest.json").write_bytes(clean)
    edit_manifest(corpus, lambda m: m["scenarios"].append({"id": sid + "X", "category": "clean"}))
    pin(corpus)
    message = refused(corpus, f"files does not list truth/{sid}X.json")
    assert "unsafe" not in message


@pytest.mark.parametrize("name", DEVICES)
def test_device_name_as_a_listed_file_is_rejected(corpus, name):
    """Premise: folder, characters and extension are valid, and the registry pins the manifest and
    its file count. The control path differs by one letter and is not called unsafe. No file with
    a device name is created. Regression guard."""
    clean = (corpus / "manifest.json").read_bytes()

    def list_one(path: str) -> None:
        (corpus / "manifest.json").write_bytes(clean)
        edit_manifest(corpus, lambda m: m["files"].update({path: {"sha256": "a" * 64, "size": 1}}))
        write_registry(ci.REGISTRY_PATH, {V: entry(corpus) | {"file_count": 7}})

    list_one(f"truth/{name}.json")
    assert refused(corpus) == f"manifest.json: unsafe path 'truth/{name}.json' in files"
    list_one(f"truth/{name}X.json")
    assert refused(corpus) == f"manifest.json: truth/{name}X.json belongs to no listed scenario"


@pytest.mark.parametrize("path", ["../outside.pcap", "/outside.pcap", "pcap\\S001_bag_netA.pcap",
                                  "pcap/C001_clean_netA.pcap"])
def test_unsafe_path_inside_a_truth_file_is_rejected(corpus, path):
    """Premise: manifest and registry pin the truth file; trace tests would open the path."""
    doc = truth_doc("S001_bag")
    doc["pcap"]["A"] = path
    (corpus / TRUTH).write_bytes(dump(doc))
    relist(corpus)
    pin(corpus)
    refused(corpus, TRUTH)


def test_duplicate_scenario_id_fails(corpus):
    """Premise: the registry pins a manifest that lists one scenario twice."""
    edit_manifest(corpus, lambda m: m["scenarios"].append({"id": "S001_bag", "category": "clean"}))
    pin(corpus)
    refused(corpus, "S001_bag")


# --- register ------------------------------------------------------------------------------


@pytest.fixture
def pair(tmp_path) -> tuple[Path, Path]:
    return build(tmp_path / "a"), build(tmp_path / "b")


def test_register_adds_a_draft_entry_and_nothing_else(pair):
    """Premise: two separate, identical, clean trees. Not proof of two independent runs."""
    old = {"1.0.0": GOOD | {"status": "frozen"}}
    write_registry(ci.REGISTRY_PATH, old)
    before = [tree(d) for d in pair]
    got = ci.register(*pair)
    raw = ci.REGISTRY_PATH.read_bytes()
    assert json.loads(raw) == registry_doc(old | {V: entry(pair[0])})
    assert got == entry(pair[0]) and got["status"] == "draft"
    assert b"\r" not in raw and [tree(d) for d in pair] == before
    assert ci.verify_corpus(pair[0]).status == "draft"


def test_register_creates_the_first_registry_only_when_told_to(pair):
    """Premise: a missing registry fails closed, so the first one needs an explicit init."""
    with pytest.raises(ci.CorpusIdentityError, match="registry.json"):
        ci.register(*pair)
    assert not ci.REGISTRY_PATH.exists()
    ci.register(*pair, init=True)
    assert json.loads(ci.REGISTRY_PATH.read_bytes()) == registry_doc({V: entry(pair[0])})


@pytest.mark.parametrize("raw", [None, b"", b"{", b"[]"], ids=["valid", "empty", "malformed", "list"])
def test_register_init_refuses_an_existing_registry(pair, raw):
    """Premise: a registry file exists, valid or not, so init must not start over."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    if raw is not None:
        ci.REGISTRY_PATH.write_bytes(raw)
    before = ci.REGISTRY_PATH.read_bytes()
    with pytest.raises(ci.CorpusIdentityError, match="exists"):
        ci.register(*pair, init=True)
    assert ci.REGISTRY_PATH.read_bytes() == before


class PartialWrite:
    """A file handle that writes a few bytes and then fails, as a full disk would."""

    def __init__(self, handle, error):
        self.handle, self.error = handle, error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.close()

    def close(self):
        self.handle.close()

    def write(self, data):
        self.handle.write(data[:10])
        self.handle.flush()
        raise self.error


@pytest.fixture
def break_writes(monkeypatch):
    """break_writes[name] = error makes creating a file of that name fail after a partial write.
    Remove the key to let it work again. break_writes["reached"] counts the failures."""
    state: dict = {"reached": 0}
    real = Path.open

    def fake(self, mode="r", *args, **kw):
        handle = real(self, mode, *args, **kw)
        if "x" in mode and self.name in state:
            state["reached"] += 1
            return PartialWrite(handle, state[self.name])
        return handle

    monkeypatch.setattr(Path, "open", fake)
    return state


FAILURES = [OSError("disk full"), KeyboardInterrupt("disk full")]


@pytest.mark.parametrize("error", FAILURES, ids=["error", "interrupt"])
def test_register_survives_a_failed_temporary_write(pair, break_writes, error):
    """Premise: the registry is valid and the write stops after a few bytes. The registry keeps its
    bytes, this call leaves no temporary file, and a later registration works."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    before = ci.REGISTRY_PATH.read_bytes()
    break_writes["registry.json.tmp"] = error
    with pytest.raises(type(error), match="disk full"):
        ci.register(*pair)
    assert break_writes["reached"] == 1
    assert ci.REGISTRY_PATH.read_bytes() == before
    assert os.listdir(ci.REGISTRY_PATH.parent) == ["registry.json"]
    del break_writes["registry.json.tmp"]
    ci.register(*pair)
    assert json.loads(ci.REGISTRY_PATH.read_bytes()) == registry_doc({"1.0.0": GOOD, V: entry(pair[0])})


@pytest.mark.parametrize("error", FAILURES, ids=["error", "interrupt"])
def test_register_survives_a_failed_replace(pair, monkeypatch, error):
    """Premise: the temporary file is complete and moving it into place fails, as when another
    program holds the registry open."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    before = ci.REGISTRY_PATH.read_bytes()
    state = {"fail": True, "reached": 0}
    real = os.replace

    def fake(src, dst, **kw):
        if state["fail"]:
            state["reached"] += 1
            assert Path(src).is_file()
            raise error
        return real(src, dst, **kw)

    monkeypatch.setattr(os, "replace", fake)
    with pytest.raises(type(error), match="disk full"):
        ci.register(*pair)
    assert state["reached"] == 1
    assert ci.REGISTRY_PATH.read_bytes() == before
    assert os.listdir(ci.REGISTRY_PATH.parent) == ["registry.json"]
    state["fail"] = False
    ci.register(*pair)
    assert json.loads(ci.REGISTRY_PATH.read_bytes()) == registry_doc({"1.0.0": GOOD, V: entry(pair[0])})


def test_register_never_touches_a_temporary_file_it_did_not_create(pair, capsys):
    """Premise: registry.json.tmp already exists, for example after a hard crash. It may belong to
    another run, so the call refuses, names it and changes nothing."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    before = ci.REGISTRY_PATH.read_bytes()
    leftover = ci.REGISTRY_PATH.with_name("registry.json.tmp")
    leftover.write_bytes(b"someone else's")
    with pytest.raises((ci.CorpusIdentityError, OSError), match="registry.json.tmp"):
        ci.register(*pair)
    assert ci.main(["register", str(pair[0]), "--repeat", str(pair[1])]) == 1
    assert "registry.json.tmp" in capsys.readouterr().err
    assert leftover.read_bytes() == b"someone else's"
    assert ci.REGISTRY_PATH.read_bytes() == before
    assert sorted(os.listdir(ci.REGISTRY_PATH.parent)) == ["registry.json", "registry.json.tmp"]


@pytest.mark.parametrize("error", FAILURES, ids=["error", "interrupt"])
def test_register_init_survives_a_failed_write(pair, break_writes, error):
    """Premise: no registry yet and the write stops after a few bytes. A partial registry would
    block both init and normal registration."""
    break_writes["registry.json"] = error
    with pytest.raises(type(error), match="disk full"):
        ci.register(*pair, init=True)
    assert break_writes["reached"] == 1
    assert os.listdir(ci.REGISTRY_PATH.parent) == []
    del break_writes["registry.json"]
    ci.register(*pair, init=True)
    assert json.loads(ci.REGISTRY_PATH.read_bytes()) == registry_doc({V: entry(pair[0])})


def test_register_init_never_removes_a_registry_created_meanwhile(pair, monkeypatch):
    """Premise: another program creates the registry after init found none. Creating it fails, and
    the file is not ours to remove."""
    real = Path.open

    def fake(self, mode="r", *args, **kw):
        if "x" in mode and self == ci.REGISTRY_PATH:
            with real(self, "wb") as handle:
                handle.write(b"someone else's")
        return real(self, mode, *args, **kw)

    monkeypatch.setattr(Path, "open", fake)
    with pytest.raises((ci.CorpusIdentityError, OSError), match="registry.json"):
        ci.register(*pair, init=True)
    assert ci.REGISTRY_PATH.read_bytes() == b"someone else's"
    assert os.listdir(ci.REGISTRY_PATH.parent) == ["registry.json"]


def register_refused(a, b, match: str) -> None:
    before = ci.REGISTRY_PATH.read_bytes()
    with pytest.raises(ci.CorpusIdentityError, match=match):
        ci.register(a, b)
    assert ci.REGISTRY_PATH.read_bytes() == before


@pytest.mark.parametrize("same_hash", [True, False])
def test_register_refuses_to_replace_an_entry(pair, same_hash):
    """Premise: the version is registered, with the same hash or with another one."""
    write_registry(ci.REGISTRY_PATH, {V: entry(pair[0]) if same_hash else GOOD})
    register_refused(*pair, match=V)


@pytest.mark.parametrize("name", ["malformed", "duplicate"])
def test_register_refuses_a_bad_registry(pair, name):
    """Premise: both directories are clean; only the registry is malformed or has a duplicate key."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    raw = b"{" if name == "malformed" else ci.REGISTRY_PATH.read_bytes().replace(
        b'"status": "draft"', b'"status": "draft", "status": "draft"')
    ci.REGISTRY_PATH.write_bytes(raw)
    register_refused(*pair, match="registry.json")


def test_register_refuses_a_version_other_than_the_codes(pair, monkeypatch):
    """Premise: the directories say 9.9.9, the code says 9.9.10."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    monkeypatch.setattr(ci, "CORPUS_VERSION", "9.9.10")
    register_refused(*pair, match="9.9.10")


def test_register_refuses_a_repeat_with_different_bytes(tmp_path):
    """Premise: both trees are self-consistent; only their content differs."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    register_refused(build(tmp_path / "a"), build(tmp_path / "b", salt="!"), match=re.escape(PCAP))


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("bad", ["extra", "byte", "path", "duplicate", "empty", "name", "no_manifest",
                                 "malformed", "absent"])
def test_register_applies_every_check_to_both_directories(pair, which, bad):
    """Premise: exactly one of the two directories breaks one rule."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    dirs = list(pair)
    d = dirs[which]
    if bad == "extra":
        (d / "x.txt").write_bytes(b"x")
    elif bad == "byte":
        (d / PCAP).write_bytes(b"x")
    elif bad == "path":
        edit_manifest(d, lambda m: m["files"].update({"../x": {"sha256": "a" * 64, "size": 1}}))
    elif bad == "duplicate":
        raw = (d / "manifest.json").read_bytes()
        (d / "manifest.json").write_bytes(raw.replace(b'"name"', b'"name": "z", "name"', 1))
    elif bad == "empty":
        edit_manifest(d, lambda m: m.update(files={}))
    elif bad == "no_manifest":
        (d / "manifest.json").unlink()
    elif bad == "malformed":
        (d / "manifest.json").write_bytes(b"{")
    elif bad == "absent":
        dirs[which] = d.parent / "nowhere" / d.name
    else:
        dirs[which] = d.rename(d.parent / "renamed")
    needle = {"extra": "x.txt", "byte": re.escape(PCAP), "path": r"\.\./x", "duplicate": "duplicate",
              "empty": "files", "name": "renamed", "no_manifest": "manifest.json", "malformed": "manifest.json",
              "absent": "nowhere"}[bad]
    register_refused(*dirs, match=needle)


SPELLINGS = ["same", "dotted", "relative", "link", "parent_link"] + (["case"] if os.name == "nt" else [])


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_register_refuses_the_same_directory_twice(tmp_path, monkeypatch, spelling):
    """Premise (A3): one clean directory under two spellings, so a byte comparison would pass."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    d = build(tmp_path / "a")
    other = d
    if spelling == "dotted":
        other = d.parent / ".." / "a" / d.name
    elif spelling == "relative":
        monkeypatch.chdir(tmp_path)
        other = Path("a") / d.name
    elif spelling == "case":
        other = Path(str(d.parent).swapcase()) / d.name
    elif spelling == "link":
        (tmp_path / "l").mkdir()
        other = tmp_path / "l" / d.name
        link_dir(other, d)
    elif spelling == "parent_link":
        link_dir(tmp_path / "pl", d.parent)
        other = tmp_path / "pl" / d.name
    register_refused(d, other, match="distinct")


@pytest.mark.parametrize("order", [0, 1])
def test_register_refuses_nested_directories(tmp_path, order):
    """Premise (A3): one directory is inside the other, in either argument order."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    outer = build(tmp_path / "a")
    inner = build(outer / "inner")
    register_refused(*((outer, inner) if order == 0 else (inner, outer)), match="distinct")


# --- registry rules against the base branch --------------------------------------------------


def git(repo: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false",
                    *args], cwd=repo, env=env, check=True, capture_output=True)


@pytest.fixture
def base_repo(tmp_path, monkeypatch):
    """base_repo(base, pr): a throwaway Git repo in tmp_path whose branch `base` holds the base
    registry and whose working tree holds the PR's. None means the file is absent."""
    def put(registry: Path, content) -> None:
        if isinstance(content, bytes):
            registry.parent.mkdir(parents=True, exist_ok=True)
            registry.write_bytes(content)
        elif content is not None:
            write_registry(registry, content)
        elif registry.exists():
            registry.unlink()

    def make(base, pr) -> Path:
        repo = tmp_path / "repo"
        repo.mkdir()
        registry = repo / "data" / "afdx_reference" / "registry.json"
        monkeypatch.setattr(ci, "REPO_ROOT", repo)
        monkeypatch.setattr(ci, "REGISTRY_PATH", registry)
        for k in [k for k in os.environ if k.startswith("GIT_")]:
            monkeypatch.delenv(k)
        (repo / "readme.txt").write_text("x")
        put(registry, base)
        git(repo, "init", "-q", "-b", "base")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "base")
        put(registry, pr)
        return repo
    return make


def run_base(capsys, ref: str = "base") -> tuple[int, str]:
    code = ci.main(["check-registry", "--base-ref", ref])
    cap = capsys.readouterr()
    return code, cap.out + cap.err


DRAFT, FROZEN = dict(GOOD), GOOD | {"status": "frozen"}
OTHER = GOOD | {"manifest_sha256": "b" * 64}
ALLOWED = {
    "unchanged": ({"1.0.0": DRAFT}, {"1.0.0": DRAFT}),
    "new_draft": ({"1.0.0": FROZEN}, {"1.0.0": FROZEN, "1.1.0": OTHER}),
    "draft_to_frozen": ({"1.0.0": DRAFT}, {"1.0.0": FROZEN}),
    "frozen_stays": ({"1.0.0": FROZEN}, {"1.0.0": FROZEN}),
}
FORBIDDEN = {
    "hash_changed": ({"1.0.0": DRAFT}, {"1.0.0": OTHER}),
    "count_changed": ({"1.0.0": DRAFT}, {"1.0.0": DRAFT | {"file_count": 7}}),
    "removed": ({"1.0.0": DRAFT, "1.1.0": OTHER}, {"1.1.0": OTHER}),
    "frozen_to_draft": ({"1.0.0": FROZEN}, {"1.0.0": DRAFT}),
    "frozen_hash_changed": ({"1.0.0": FROZEN}, {"1.0.0": OTHER | {"status": "frozen"}}),
    "freeze_with_hash_change": ({"1.0.0": DRAFT}, {"1.0.0": OTHER | {"status": "frozen"}}),
    "new_entry_already_frozen": ({"1.0.0": DRAFT}, {"1.0.0": DRAFT, "1.1.0": FROZEN}),
}


@pytest.mark.parametrize("name", ALLOWED)
def test_base_check_allows(base_repo, capsys, name):
    """Premise: base and PR registries are well formed; the change is one the rules allow."""
    base_repo(*ALLOWED[name])
    code, out = run_base(capsys)
    assert code == 0, out
    assert "first registration" not in out


@pytest.mark.parametrize("name", FORBIDDEN)
def test_base_check_refuses(base_repo, capsys, name):
    """Premise: base and PR registries are well formed; one rule is broken and the version named."""
    base_repo(*FORBIDDEN[name])
    code, out = run_base(capsys)
    assert code == 1 and ("1.0.0" in out or "1.1.0" in out), out


def test_base_check_catches_artifact_and_registry_edited_together(base_repo, tmp_path, capsys):
    """Premise: the edited corpus passes local verification; only the base tells."""
    d = build(tmp_path / "c")
    base = entry(d)
    (d / PCAP).write_bytes(b"replaced")
    relist(d)
    base_repo({V: base}, {V: entry(d)})
    ci.verify_corpus(d)
    code, out = run_base(capsys)
    assert code == 1 and V in out


def test_first_registration_is_reported(base_repo, capsys):
    """Premise: the base commit is readable and confirmed to lack the file."""
    base_repo(None, {"0.1.0": DRAFT})
    code, out = run_base(capsys)
    assert code == 0 and "first registration" in out


def test_first_registration_cannot_start_frozen(base_repo, capsys):
    """Premise: the base has no registry; a new entry must be a draft."""
    base_repo(None, {"0.1.0": FROZEN})
    assert run_base(capsys)[0] == 1


def test_base_check_fails_when_the_pr_deletes_the_registry(base_repo, capsys):
    """Premise (A6): the base has a registry and the PR's working tree does not."""
    base_repo({"1.0.0": DRAFT}, None)
    code, out = run_base(capsys)
    assert code == 1 and "registry.json" in out


def test_base_check_fails_when_neither_side_has_a_registry(base_repo, capsys):
    """Premise: the base commit is readable; there is nothing to call a registration."""
    base_repo(None, None)
    assert run_base(capsys)[0] == 1


def test_base_check_exits_2_without_the_base_commit(base_repo, capsys):
    """Premise (A6): the ref cannot be resolved, as in a shallow checkout."""
    base_repo({"1.0.0": DRAFT}, {"1.0.0": DRAFT})
    code, out = run_base(capsys, "no-such-ref")
    assert code == 2 and "no-such-ref" in out


def test_base_check_exits_2_outside_a_repository(tmp_path, monkeypatch, capsys):
    """Premise: a valid registry in a directory that is not a Git repository."""
    monkeypatch.setattr(ci, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    write_registry(ci.REGISTRY_PATH, {"1.0.0": DRAFT})
    assert run_base(capsys)[0] == 2


def test_base_check_exits_2_without_git(base_repo, monkeypatch, capsys):
    """Premise: the git program cannot be found."""
    base_repo({"1.0.0": DRAFT}, {"1.0.0": DRAFT})
    monkeypatch.setenv("PATH", "")
    monkeypatch.chdir(ci.REPO_ROOT)
    assert run_base(capsys)[0] == 2


@pytest.mark.parametrize("raw", [b"{", b'{"versions": {}, "versions": {}}'], ids=["malformed", "duplicate"])
def test_base_check_exits_2_on_an_unreadable_base_registry(base_repo, capsys, raw):
    """Premise: the file exists in the base commit, so this is not a first registration."""
    base_repo(raw, {"1.0.0": DRAFT})
    assert run_base(capsys)[0] == 2


def test_base_check_exits_2_on_duplicate_keys_in_the_base_registry(base_repo, capsys):
    """Premise: the base is well formed and its last duplicate equals the PR's entry, so plain
    json.loads sees the PR's own registry and only the duplicate rule can refuse it."""
    intended = registry_doc({"1.0.0": DRAFT})
    raw = dump(intended).replace(b'"status": "draft"', b'"status": "frozen", "status": "draft"')
    assert raw != dump(intended)
    assert json.loads(raw) == intended
    base_repo(raw, {"1.0.0": DRAFT})
    code, out = run_base(capsys)
    assert code == 2 and "duplicate" in out


def test_base_check_refuses_duplicate_keys_in_the_pr_registry(base_repo, capsys):
    """Premise: the last duplicate equals the base, so plain json.loads would accept it."""
    raw = dump(registry_doc({"1.0.0": DRAFT})).replace(b'"status": "draft"', b'"status": "frozen", "status": "draft"')
    base_repo({"1.0.0": DRAFT}, raw)
    code, out = run_base(capsys)
    assert code == 1 and "duplicate" in out


def test_base_check_refuses_a_malformed_pr_registry(base_repo, capsys):
    """Premise (A4): the base is fine; the PR's file is not JSON."""
    base_repo({"1.0.0": DRAFT}, b"{")
    code, out = run_base(capsys)
    assert code == 1 and "registry.json" in out


def test_base_check_writes_nothing(base_repo, capsys):
    """Premise: a refused change; the working tree must be left as it was."""
    repo = base_repo(*FORBIDDEN["hash_changed"])
    before = {k: v for k, v in tree(repo).items() if not k.startswith(".git/")}
    assert run_base(capsys)[0] == 1
    assert {k: v for k, v in tree(repo).items() if not k.startswith(".git/")} == before


# --- command line ----------------------------------------------------------------------------


def test_cli_verify_exit_codes(corpus, capsys):
    """Premise: the same corpus before and after one change."""
    assert ci.main(["verify", str(corpus)]) == 0
    (corpus / PCAP).write_bytes(b"x")
    assert ci.main(["verify", str(corpus)]) == 1
    assert PCAP in capsys.readouterr().err


def test_cli_verify_fails_on_a_missing_default_corpus(capsys):
    """Premise: CI runs this after generating; a missing corpus must not pass."""
    write_registry(ci.REGISTRY_PATH, {V: GOOD})
    assert ci.main(["verify"]) == 1


def test_cli_register_prints_the_entry(pair, capsys):
    """Premise: the command line takes the same two directories as register()."""
    assert ci.main(["register", str(pair[0]), "--repeat", str(pair[1]), "--init"]) == 0
    assert entry(pair[0])["manifest_sha256"] in capsys.readouterr().out
    assert ci.main(["register", str(pair[0]), "--repeat", str(pair[1])]) == 1


def test_no_freeze_command_exists():
    """Premise: freezing is a hand edit the user approves."""
    with pytest.raises(SystemExit):
        ci.main(["freeze", V])


# --- generator -----------------------------------------------------------------------------
# Reduced settings (8 scenarios) unless stated. main() always gets an explicit directory.


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(gen, "EVENTS", {k: gen.EVENTS[k] for k in ("bag_violation", "clean")})
    for name, value in (("SEEDS_PER_KIND", 1), ("N_MIXED", 0), ("N_MIXED_BENIGN", 0)):
        monkeypatch.setattr(gen, name, value)


def generated(root: Path) -> Path:
    gen.main(str(root))
    d = root / f"v{V}"
    assert d.is_dir(), f"expected {d.name} in {sorted(p.name for p in root.iterdir())}"
    return d


def test_generated_manifest_records_version_hashes_and_identities(small, tmp_path):
    """Premise: 2 kinds x 4 BAGs = 8 scenarios, so 24 files. Hashes are recomputed here."""
    d = generated(tmp_path / "g")
    doc = json.loads((d / "manifest.json").read_bytes())
    assert doc["corpus"] == {"name": "afdx-traces", "version": V}
    assert doc["files"] == list_files(d) and len(doc["files"]) == 24
    assert {k: doc["generator"][k] for k in IDENTITY} == IDENTITY
    assert sorted(p.name for p in d.iterdir()) == ["manifest.json", "pcap", "truth"]


def test_generated_files_are_portable(small, tmp_path):
    """Premise: the same code runs on every OS, so LF and "/" must hold on this one."""
    gen.main(str(tmp_path / "g"))
    files = list((tmp_path / "g").rglob("*.json"))
    assert len(files) == 9
    for path in files:
        raw = path.read_bytes()
        assert b"\r" not in raw, path.name
        if path.parent.name == "truth":
            assert json.loads(raw)["pcap"] == {n: f"pcap/{path.stem}_net{n}.pcap" for n in "AB"}


def test_generated_truth_paths_are_portable(small, tmp_path):
    """Premise: separate from line endings, so each cause fails on its own."""
    gen.main(str(tmp_path / "g"))
    for path in (tmp_path / "g").rglob("truth/*.json"):
        assert json.loads(path.read_bytes())["pcap"] == {n: f"pcap/{path.stem}_net{n}.pcap" for n in "AB"}


def test_generated_files_hold_no_machine_details(small, tmp_path):
    """Premise: the output directory has a name that appears nowhere else."""
    gen.main(str(tmp_path / "machine_root"))
    for path in (tmp_path / "machine_root").rglob("*.json"):
        text = path.read_text(encoding="utf-8").lower()
        assert "machine_root" not in text and "python" not in text and "win32" not in text


def test_generating_twice_gives_identical_bytes(small, tmp_path):
    """Premise: one environment, two output directories."""
    gen.main(str(tmp_path / "a"))
    gen.main(str(tmp_path / "b"))
    assert tree(tmp_path / "a") == tree(tmp_path / "b") and len(tree(tmp_path / "a")) == 25


def test_generated_corpus_verifies_when_registered(small, tmp_path):
    """Premise: generate, register and verify agree with each other end to end."""
    a, b = generated(tmp_path / "a"), generated(tmp_path / "b")
    ci.register(a, b, init=True)
    assert json.loads(ci.REGISTRY_PATH.read_bytes())["versions"] == {V: entry(a)}
    assert ci.verify_corpus(b).manifest_sha256 == entry(a)["manifest_sha256"]


def test_changed_content_under_the_same_version_fails(small, tmp_path, monkeypatch):
    """Premise: a generator setting changes but the corpus version does not."""
    pin(generated(tmp_path / "a"))
    monkeypatch.setattr(gen, "T0", 2000.0)
    refused(generated(tmp_path / "b"), "manifest.json")


def test_current_code_generates_the_registered_corpus(tmp_path, monkeypatch):
    """Full generation against the committed registry's bytes, through a temporary copy. Premise:
    code whose output changes without a new version must fail here, on any machine. The default
    root and the registry stay redirected, so nothing real can be written."""
    committed = REPO / "data" / "afdx_reference" / "registry.json"
    assert committed.is_file(), "no committed registry"
    before = committed.read_bytes()
    ci.REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    ci.REGISTRY_PATH.write_bytes(before)
    monkeypatch.setattr(ci, "CORPUS_VERSION", REAL_VERSION)
    gen.main(str(tmp_path / "full"))
    ci.verify_corpus(tmp_path / "full" / f"v{REAL_VERSION}")
    assert committed.read_bytes() == before
    assert ci.REGISTRY_PATH.read_bytes() == before


def generation_refused(root: Path, match: str) -> None:
    with pytest.raises((ci.CorpusIdentityError, SystemExit), match=match):
        gen.main(str(root))


@pytest.mark.parametrize("existing", ["files", "empty", "file", "link", "dangling_link"])
def test_existing_target_is_never_replaced(small, tmp_path, existing):
    """Premise (A1): even an empty target is refused, so Windows and Linux agree."""
    root = tmp_path / "g"
    root.mkdir()
    target = root / f"v{V}"
    if existing == "files":
        target.mkdir()
        (target / "keep.txt").write_bytes(b"keep")
    elif existing == "empty":
        target.mkdir()
    elif existing == "file":
        target.write_bytes(b"keep")
    else:
        (tmp_path / "elsewhere").mkdir()
        link_dir(target, tmp_path / "elsewhere")
        if existing == "dangling_link":
            (tmp_path / "elsewhere").rmdir()

    def content():                # a link is compared by name only: rglob cannot walk a broken one
        return None if "link" in existing else tree(root)

    before = content()
    generation_refused(root, re.escape(V))
    assert content() == before and os.listdir(root) == [target.name]


def test_frozen_version_is_not_overwritten(small):
    """Premise: the frozen version is already at the default root."""
    root = ci.DATA_ROOT
    d = build(root)
    pin(d, status="frozen")
    before = tree(root)
    generation_refused(root, re.escape(V))
    assert tree(root) == before
    assert ci.verify_corpus(d).status == "frozen"


def test_new_version_leaves_the_frozen_one_intact_and_verifiable(tmp_path, monkeypatch):
    """Premise: changed content is registered under a new version."""
    old = build(tmp_path / "a")
    pin(old, status="frozen")
    before = tree(old)
    monkeypatch.setattr(ci, "CORPUS_VERSION", "9.10.0")
    ci.register(build(tmp_path / "a", "9.10.0", salt="n"), build(tmp_path / "b", "9.10.0", salt="n"))
    versions = json.loads(ci.REGISTRY_PATH.read_bytes())["versions"]
    assert set(versions) == {V, "9.10.0"}
    assert versions[V] == entry(old, "frozen") and versions["9.10.0"]["status"] == "draft"
    assert tree(old) == before
    assert ci.verify_corpus(old).status == "frozen"
    assert ci.verify_corpus(tmp_path / "a" / "v9.10.0").status == "draft"


def test_default_root_accepts_the_registered_bytes(small, tmp_path):
    """Premise: the registry pins what an explicit-root run of the same code produced."""
    pin(generated(tmp_path / "a"))
    d = generated(ci.DATA_ROOT)
    assert ci.verify_corpus(d).manifest_sha256 == entry(d)["manifest_sha256"]
    assert [p.name for p in ci.DATA_ROOT.iterdir()] == [d.name]


def test_default_root_keeps_the_flat_files(small, tmp_path):
    """Premise: pre-F7 flat files sit beside the versioned directory."""
    pin(generated(tmp_path / "a"))
    (ci.DATA_ROOT / "pcap").mkdir(parents=True)
    (ci.DATA_ROOT / "manifest.json").write_bytes(b"old")
    generated(ci.DATA_ROOT)
    assert (ci.DATA_ROOT / "manifest.json").read_bytes() == b"old"


def test_default_root_refuses_an_unregistered_version(small):
    """Premise: a readable registry without this version."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    generation_refused(ci.DATA_ROOT, re.escape(V))
    assert not (ci.DATA_ROOT / f"v{V}").exists() and not (ci.DATA_ROOT / "manifest.json").exists()


def test_default_root_refuses_without_a_registry(small):
    """Premise: no registry file at all, so nothing can be trusted."""
    generation_refused(ci.DATA_ROOT, "registry.json")
    assert not (ci.DATA_ROOT / f"v{V}").exists() and not (ci.DATA_ROOT / "manifest.json").exists()


def root_spelling(name: str, tmp_path: Path, monkeypatch) -> Path:
    root = ci.DATA_ROOT
    if name == "relative":
        monkeypatch.chdir(tmp_path)
        return Path(root.name)
    if name == "dotted":
        return root / ".." / root.name
    if name in ("case", "case_existing"):
        if name == "case_existing":
            root.mkdir()
        return Path(str(root).swapcase())
    if name == "link":
        root.mkdir()
        link_dir(tmp_path / "rl", root)
        return tmp_path / "rl"
    if name == "parent_link":
        link_dir(tmp_path.parent / f"{tmp_path.name}_pl", tmp_path)
        return tmp_path.parent / f"{tmp_path.name}_pl" / root.name
    return root


ROOTS = ["plain", "relative", "dotted", "link", "parent_link"] + (["case", "case_existing"] if os.name == "nt" else [])


@pytest.mark.parametrize("spelling", ROOTS)
def test_different_bytes_for_a_registered_version_are_refused_however_the_root_is_spelled(
        small, tmp_path, monkeypatch, spelling):
    """Premise (A1): the version is registered, its directory is missing, the generated bytes differ."""
    write_registry(ci.REGISTRY_PATH, {V: GOOD | {"file_count": 24}})
    generation_refused(root_spelling(spelling, tmp_path, monkeypatch), "manifest.json")
    left = [p.name for p in ci.DATA_ROOT.iterdir()] if ci.DATA_ROOT.exists() else []
    assert left == []


def test_explicit_root_still_accepts_candidates(small, tmp_path):
    """Premise: candidates for a new version are generated outside the default root."""
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    generated(tmp_path / "candidate")


def test_no_argument_means_the_default_root():
    """Not run through main(): with the pre-F7 generator that would write data/afdx."""
    assert hasattr(gen, "resolve_root"), "generator has no resolve_root"
    assert gen.resolve_root(None) == ci.DATA_ROOT


@pytest.mark.parametrize("bad", ["byte", "extra", "missing", "truth", "manifest"])
def test_staged_content_that_disagrees_with_its_manifest_is_refused(tmp_path, bad):
    """Premise (A1): the staged manifest is the registered one (except in `manifest`); the staging
    name is not the version, and that alone is allowed."""
    staged = build(tmp_path / "c", name=".staging-x")
    write_registry(ci.REGISTRY_PATH, {V: entry(staged)})
    ci.verify_staged(staged, V)
    if bad == "byte":
        (staged / PCAP).write_bytes(b"x")
    elif bad == "extra":
        (staged / "x.txt").write_bytes(b"x")
    elif bad == "missing":
        (staged / PCAP).unlink()
    elif bad == "truth":
        (staged / TRUTH).write_bytes(dump(truth_doc("other")))
    else:
        (staged / "manifest.json").write_bytes((staged / "manifest.json").read_bytes() + b"\n")
    with pytest.raises(ci.CorpusIdentityError):
        ci.verify_staged(staged, V)


def test_staged_check_compares_the_registrys_file_count(tmp_path):
    """Premise (A1): manifest hash right, count wrong."""
    staged = build(tmp_path / "c", name=".staging-x")
    write_registry(ci.REGISTRY_PATH, {V: entry(staged) | {"file_count": 5}})
    with pytest.raises(ci.CorpusIdentityError, match="file_count"):
        ci.verify_staged(staged, V)


@pytest.mark.parametrize("bad", ["byte", "extra"])
def test_generator_verifies_all_staged_content_before_publishing(small, tmp_path, monkeypatch, bad):
    """Premise (A1): the staged manifest is the registered one, but a file changes after it was
    written. A manifest-hash comparison alone would publish it."""
    pin(generated(tmp_path / "a"))
    real = ci.verify_staged

    def tamper(staged, *args, **kw):
        if bad == "byte":
            next(Path(staged).rglob("*.pcap")).write_bytes(b"x")
        else:
            (Path(staged) / "x.txt").write_bytes(b"x")
        return real(staged, *args, **kw)

    monkeypatch.setattr(ci, "verify_staged", tamper)
    generation_refused(ci.DATA_ROOT, "pcap|x.txt")
    assert [p.name for p in ci.DATA_ROOT.iterdir()] == []


@pytest.mark.parametrize("default", [True, False])
def test_failed_generation_leaves_nothing_under_the_final_name(small, tmp_path, monkeypatch, default):
    """Premise: generation stops after two scenarios. A leftover from an earlier crash is not ours
    to delete or reuse."""
    root = ci.DATA_ROOT if default else tmp_path / "g"
    if default:
        pin(generated(tmp_path / "a"))
    leftover = root / ".staging-old"
    leftover.mkdir(parents=True)
    (leftover / "x").write_bytes(b"old")
    real, calls = gen.write_scenario, []

    def stop(*args, **kw):
        calls.append(1)
        if len(calls) > 2:
            raise OSError("disk full")
        return real(*args, **kw)

    monkeypatch.setattr(gen, "write_scenario", stop)
    with pytest.raises(OSError, match="disk full"):
        gen.main(str(root))
    assert tree(root) == {".staging-old/x": b"old"}
    assert [p.name for p in root.iterdir()] == [".staging-old"]


def test_staging_directory_cannot_pass_verification(tmp_path):
    """Premise: complete, registered content under a staging name."""
    staged = build(tmp_path / "c", name=".staging-x")
    pin(staged)
    refused(staged, ".staging-x")


# --- consumers -----------------------------------------------------------------------------

BAD = ["pcap", "truth", "extra", "unregistered", "no_registry"]


def spoil(d: Path, how: str) -> str:
    """Break one thing and return what the error must name."""
    if how == "pcap":
        (d / PCAP).write_bytes(b"x")
        return PCAP
    if how == "truth":
        (d / TRUTH).write_bytes((d / TRUTH).read_bytes() + b" ")
        return TRUTH
    if how == "extra":
        (d / "x.txt").write_bytes(b"x")
        return "x.txt"
    if how == "unregistered":
        write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
        return V
    ci.REGISTRY_PATH.unlink()
    return "registry.json"


@pytest.mark.parametrize("how", BAD)
def test_load_corpus_stops_on_a_failing_corpus(corpus, how):
    """Premise: every truth file still parses, so without verification loading would succeed."""
    name = spoil(corpus, how)
    with pytest.raises(ci.CorpusIdentityError, match=re.escape(name)):
        sc.load_corpus(corpus / "manifest.json")


@pytest.mark.parametrize("how", BAD)
def test_demo_stops_and_prints_no_scores(corpus, how, capsys, monkeypatch):
    """Premise: the demo is run through its command line, as a user would."""
    name = spoil(corpus, how)
    monkeypatch.setattr(sys, "argv", ["anomaly_scorer", "--demo", "--manifest", str(corpus / "manifest.json")])
    with pytest.raises((SystemExit, ci.CorpusIdentityError)) as info:
        sc.main()
    out = capsys.readouterr()
    assert name in f"{info.value}{out.err}" and info.value.args != (0,)
    assert "event P=" not in out.out and "==" not in out.out


def test_demo_reports_version_status_and_full_manifest_hash(corpus, capsys):
    """Premise: 3 canned runs x (all + 5 groups) = 18 score lines."""
    sc.demo(corpus / "manifest.json")
    out = capsys.readouterr().out
    assert out.count("event P=") == 18
    assert V in out and "draft" in out and entry(corpus)["manifest_sha256"] in out


def test_manifest_option_still_uses_the_committed_registry(tmp_path):
    """Premise: a registry placed beside the corpus must not be picked up."""
    d = build(tmp_path / "c")
    write_registry(d.parent / "registry.json", {V: entry(d)})
    write_registry(d.parent / "afdx_reference" / "registry.json", {V: entry(d)})
    write_registry(ci.REGISTRY_PATH, {"1.0.0": GOOD})
    with pytest.raises(ci.CorpusIdentityError, match=re.escape(V)):
        sc.load_corpus(d / "manifest.json")


def test_consumers_offer_no_way_around_the_registry():
    """Premise: API and source shape. Monkeypatching, as these tests do, is the only override."""
    for fn, allowed in ((sc.load_corpus, {"manifest_path"}), (sc.demo, {"manifest_path", "tolerance_us"}),
                        (ci.verify_corpus, {"directory"})):
        assert set(inspect.signature(fn).parameters) == allowed
    options = set(re.findall(r'add_argument\("(--[a-z-]+)"', inspect.getsource(sc.main)))
    assert options == {"--demo", "--manifest", "--tolerance-us"}
    for module in (sc, ci, gen):
        assert "environ" not in inspect.getsource(module) and "getenv" not in inspect.getsource(module)


def test_scorer_default_is_the_versioned_manifest():
    """Premise: 0.1.0 is the first version; nothing may default to the flat files."""
    assert sc.DEFAULT_MANIFEST == REPO / "data" / "afdx" / "v0.1.0" / "manifest.json"


def trace_run(tmp_path: Path, data_root: Path, *args: str) -> subprocess.CompletedProcess:
    """Run tests/test_afdx_traces.py in a child pytest against a temporary root and registry."""
    plugin = tmp_path / "plug"
    plugin.mkdir()
    (plugin / "afdx_guard_plugin.py").write_text(
        "from pathlib import Path\nfrom bench.afdx import corpus_identity as ci\n"
        f"ci.DATA_ROOT = Path({str(data_root)!r})\nci.REGISTRY_PATH = Path({str(ci.REGISTRY_PATH)!r})\n"
        f"ci.CORPUS_VERSION = {V!r}\n")
    (plugin / "test_other_file.py").write_text("def test_other_runs():\n    pass\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(plugin), str(REPO)]), PYTHONDONTWRITEBYTECODE="1",
               COLUMNS="2000")                                # so the summary keeps the whole reason
    return subprocess.run([sys.executable, "-m", "pytest", "tests/test_afdx_traces.py",
                           str(plugin / "test_other_file.py"), "-p", "afdx_guard_plugin",
                           "-p", "no:cacheprovider", "-q", "-rA", "--color=no", "--rootdir", str(REPO), *args],
                          cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")


def outcomes(run) -> dict[str, list[str]]:
    got: dict[str, list[str]] = {}
    for line in run.stdout.splitlines():
        m = re.match(r"(PASSED|FAILED|SKIPPED|ERROR) (.*)", line)
        if m and ("::" in m.group(2) or m.group(1) in ("SKIPPED", "ERROR")):
            got.setdefault(m.group(1), []).append(m.group(2))
    return got


TRACE_TESTS = sorted(n.name for n in ast.parse((REPO / "tests/test_afdx_traces.py").read_text(encoding="utf-8")).body
                     if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))


def test_trace_tests_all_fail_on_a_failing_corpus(tmp_path):
    """Premise (A5): the versioned directory exists and one PCAP byte differs. Every trace test
    fails with the reason, none skips, and the rest of the run continues."""
    d = build(ci.DATA_ROOT)
    pin(d)
    raw = bytearray((d / PCAP).read_bytes())
    raw[0] ^= 1
    (d / PCAP).write_bytes(bytes(raw))
    run = trace_run(tmp_path, ci.DATA_ROOT)
    got = outcomes(run)
    failed = sorted({m.group(1) for f in got.get("FAILED", []) if (m := re.search(r"::(test_\w+)", f))})
    assert failed == TRACE_TESTS, run.stdout[-3000:]
    assert all(PCAP in f for f in got["FAILED"]), got["FAILED"][:3]
    assert "SKIPPED" not in got and "ERROR" not in got
    assert [p for p in got["PASSED"] if "test_afdx_traces" in p] == []
    assert any("test_other_runs" in p for p in got["PASSED"])


@pytest.mark.parametrize("how", ["pcap", "manifest_missing", "empty_dir", "no_registry"])
def test_only_parametrized_trace_tests_selected_still_fail(tmp_path, how):
    """Premise (A5): no scenario IDs are known, so parametrization alone would collect nothing."""
    d = build(ci.DATA_ROOT)
    pin(d)
    if how == "pcap":
        (d / PCAP).write_bytes(b"x")
    elif how == "manifest_missing":
        (d / "manifest.json").unlink()
    elif how == "empty_dir":
        shutil.rmtree(d)
        d.mkdir()
    else:
        ci.REGISTRY_PATH.unlink()
    reason = {"pcap": PCAP, "no_registry": "registry.json"}.get(how, "manifest.json")
    run = trace_run(tmp_path, ci.DATA_ROOT, "-k", "test_sn_is_an_ethernet_trailer or test_other_runs")
    got = outcomes(run)
    assert got.get("FAILED") and all(reason in f for f in got["FAILED"]), run.stdout[-3000:]
    assert "SKIPPED" not in got and "ERROR" not in got and len(got.get("PASSED", [])) == 1


def test_trace_tests_skip_only_when_the_versioned_directory_is_missing(tmp_path):
    """Premise: flat pre-F7 files exist and must not be read in place of the missing version."""
    build(ci.DATA_ROOT.parent, name=ci.DATA_ROOT.name)
    run = trace_run(tmp_path, ci.DATA_ROOT)
    got = outcomes(run)
    assert "FAILED" not in got and "ERROR" not in got, run.stdout[-3000:]
    assert got.get("SKIPPED") and [p for p in got["PASSED"] if "test_afdx_traces" in p] == []


def test_trace_tests_run_on_a_verified_corpus(tmp_path):
    """Premise: guards against a module that always fails. The selected test reads no PCAP."""
    pin(build(ci.DATA_ROOT))
    got = outcomes(trace_run(tmp_path, ci.DATA_ROOT, "-k", "test_nxt_wraps"))
    assert len(got.get("PASSED", [])) == 1 and "FAILED" not in got


# --- CI ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def steps() -> list[dict]:
    doc = yaml.safe_load((REPO / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    return doc["jobs"]["pytest"]["steps"]


def step_index(steps, needle: str) -> int:
    found = [i for i, s in enumerate(steps) if needle in s.get("run", "")]
    assert len(found) == 1, f"expected one step running {needle!r}, found {len(found)}"
    return found[0]


def test_ci_generates_then_verifies_then_tests(steps):
    """Premise: the job stops at the first failing step, so order and no soft-fail matter."""
    order = [step_index(steps, n) for n in ("bench.afdx.generate_afdx_traces", "corpus_identity verify")]
    order += [i for i, s in enumerate(steps) if s.get("run", "").strip() == "pytest"]
    assert len(order) == 3 and order == sorted(order)
    for i in order:
        assert "continue-on-error" not in steps[i] and "if" not in steps[i] and "||" not in steps[i]["run"]


def test_ci_checks_the_registry_against_the_base_branch(steps):
    """Premise: a shallow checkout has no base, so the step fetches its tip; the branch name
    arrives through env, not by interpolation into the script."""
    s = steps[step_index(steps, "check-registry")]
    assert "git fetch" in s["run"] and "$BASE_REF" in s["run"] and "${{" not in s["run"]
    assert s["env"]["BASE_REF"] == "${{ github.base_ref }}"
    assert "continue-on-error" not in s and "if" not in s and "||" not in s["run"]


# Literals on purpose, never read from the workflow.
CI_STEPS = [
    {"name": "Check the AFDX registry against the base branch",
     "env": {"BASE_REF": "${{ github.base_ref }}"},
     "run": 'if ! git fetch --no-tags --depth=1 origin "refs/heads/$BASE_REF"; then\n'
            '  echo "::error::Could not fetch the base branch, so the AFDX registry was not checked."\n'
            '  exit 2\n'
            'fi\n'
            'python -m bench.afdx.corpus_identity check-registry --base-ref FETCH_HEAD\n'},
    {"name": "Generate AFDX traces", "run": "python -m bench.afdx.generate_afdx_traces"},
    {"name": "Verify the AFDX corpus", "run": "python -m bench.afdx.corpus_identity verify"},
]


@pytest.mark.parametrize("expected", CI_STEPS, ids=["base_check", "generate", "verify"])
def test_ci_f7_step_is_exactly_this(steps, expected):
    """Premise: this reads the workflow's text and does not execute it. The whole step is compared,
    so an added if, continue-on-error, shell, env or any other key fails too. GitHub's default
    shell stops at the first failing command, so nothing in the script may hide its exit code."""
    found = [s for s in steps if s.get("name") == expected["name"]]
    assert found == [expected]
    for hides in ("|", "&", "set +e", "exit 0", "trap", "; true"):
        assert hides not in found[0]["run"]


def test_ci_f7_steps_run_in_order_right_before_the_tests(steps):
    """Premise: workflow text only. Nothing sits between the F7 steps and the tests."""
    names = [s.get("name") for s in steps]
    assert names[-4:] == [*(s["name"] for s in CI_STEPS), "Run unit tests"]


def test_ci_job_cannot_skip_or_hide_the_f7_steps():
    """Premise: workflow text only. Exact job and workflow keys, so no job-level if,
    continue-on-error, needs, defaults or env, no workflow-level defaults or env, and no path
    filter on the trigger. YAML 1.1 reads the key `on` as true."""
    doc = yaml.safe_load((REPO / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    assert set(doc) == {"name", True, "permissions", "jobs"}
    assert doc[True] == {"pull_request": {"branches": ["development", "production"]}}
    assert set(doc["jobs"]) == {"pytest"}
    assert set(doc["jobs"]["pytest"]) == {"runs-on", "steps"}


def test_ci_never_registers(steps):
    """Premise: trusted hashes are never regenerated by CI."""
    assert not any("corpus_identity register" in s.get("run", "") for s in steps)
