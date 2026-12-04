"""AFDX corpus identity: version, file hashes and a trusted reference (review finding F7).

A corpus is the directory ``v<version>`` that bench.afdx.generate_afdx_traces writes: PCAPs,
truth files and manifest.json. The manifest lists the SHA-256 and size of every other file.
The trusted reference is data/afdx_reference/registry.json, outside the corpus and committed:
it pins, per version, the SHA-256 of the manifest's raw bytes, so it pins every file.

Verification reads and never writes. It raises CorpusIdentityError naming every file or field
that failed and why; it never repairs, skips or downgrades a failure to a warning. Only
``register`` writes the registry. Freezing has no command: see bench/afdx/README.md.

    python -m bench.afdx.corpus_identity verify [directory]
    python -m bench.afdx.corpus_identity register <directory> --repeat <directory> [--init]
    python -m bench.afdx.corpus_identity check-registry --base-ref <ref>

Exit codes: 0 ok; 1 a check failed; 2 the command line is wrong or, for check-registry, the
base could not be read.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import re
import stat
import subprocess
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CORPUS_NAME = "afdx-traces"
# The one source of the default version: the generator, the scorer and the trace tests use it.
# Any changed corpus byte needs a new version and a new registry entry.
CORPUS_VERSION = "0.1.0"
GENERATOR = "bench.afdx.generate_afdx_traces"
GENERATOR_VERSION = "1.0.0"     # a label set by hand; the registry, not this, detects changed output
RECEIVER_REFERENCE = "bench.afdx.afdx_oracle"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "afdx"
REGISTRY_PATH = REPO_ROOT / "data" / "afdx_reference" / "registry.json"

MANIFEST_NAME = "manifest.json"
REGISTRY_VERSION = "1"
STATUSES = ("draft", "frozen")
IDENTITY_FIELDS = ("generator", "generator_version", "packet_library", "receiver_reference",
                   "receiver_model_version")

_VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SCENARIO_ID = re.compile(r"[A-Za-z0-9_]+")
_FILE_PATH = re.compile(r"pcap/[A-Za-z0-9_]+_net[AB]\.pcap|truth/[A-Za-z0-9_]+\.json")
# Windows opens these as devices whatever the extension.
_DEVICE_NAMES = frozenset({"con", "prn", "aux", "nul", *(f"{d}{n}" for d in ("com", "lpt") for n in range(1, 10))})
_JUNCTION_TAG = 0xA0000003


class CorpusIdentityError(ValueError):
    """The corpus, its manifest or the registry failed a check."""


class BaseUnavailableError(RuntimeError):
    """The base branch's registry could not be read."""


@dataclass(frozen=True)
class VerifiedCorpus:
    """A corpus that passed, with the manifest and truth parsed from the bytes that were hashed."""

    root: Path
    version: str
    status: str
    manifest_sha256: str
    manifest: dict[str, Any]
    truth: dict[str, dict[str, Any]]      # scenario ID -> truth file


def corpus_dir(version: str | None = None, root: Path | None = None) -> Path:
    return (root or DATA_ROOT) / f"v{version or CORPUS_VERSION}"


# --- reading --------------------------------------------------------------------------------


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_link(path: Path | str) -> bool:
    """A symlink, or a Windows junction (which is_symlink() does not report)."""
    st = os.lstat(path)
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) == _JUNCTION_TAG


def _read_file(path: Path, what: str) -> bytes:
    try:
        if _is_link(path) or not stat.S_ISREG(os.lstat(path).st_mode):
            raise CorpusIdentityError(f"{what}: not a regular file")
        return path.read_bytes()
    except FileNotFoundError:
        raise CorpusIdentityError(f"{what}: missing") from None
    except OSError as exc:
        raise CorpusIdentityError(f"{what}: cannot be read ({exc})") from None


def _parse_json(raw: bytes, what: str) -> Any:
    """Strict JSON: UTF-8, and no key twice in one object (json.loads keeps only the last)."""
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in items:
            if key in out:
                raise CorpusIdentityError(f"{what}: duplicate key {key!r}")
            out[key] = value
        return out

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs)
    except CorpusIdentityError:
        raise
    except (ValueError, RecursionError) as exc:
        raise CorpusIdentityError(f"{what}: not valid JSON ({exc})") from None


def _fail(problems: list[str]) -> None:
    if problems:
        raise CorpusIdentityError("; ".join(problems))


# --- registry -------------------------------------------------------------------------------


def _parse_registry(raw: bytes, what: str) -> dict[str, dict[str, Any]]:
    doc = _parse_json(raw, what)
    if not isinstance(doc, dict) or set(doc) != {"registry_version", "corpus", "versions"}:
        raise CorpusIdentityError(f"{what}: must be an object with registry_version, corpus and versions")
    if doc["registry_version"] != REGISTRY_VERSION or doc["corpus"] != CORPUS_NAME:
        raise CorpusIdentityError(f"{what}: must have registry_version {REGISTRY_VERSION!r} and corpus {CORPUS_NAME!r}")
    versions = doc["versions"]
    if not isinstance(versions, dict) or not versions:
        raise CorpusIdentityError(f"{what}: versions must be a non-empty object")
    problems = []
    for version, entry in versions.items():
        where = f"{what}: version {version!r}"
        if not _VERSION.fullmatch(version):
            problems.append(f"{where} is not X.Y.Z")
        if not isinstance(entry, dict) or set(entry) != {"status", "manifest_sha256", "file_count"}:
            problems.append(f"{where} must have exactly status, manifest_sha256 and file_count")
            continue
        if entry["status"] not in STATUSES:
            problems.append(f"{where}: status {entry['status']!r} is not one of {', '.join(STATUSES)}")
        if not (isinstance(entry["manifest_sha256"], str) and _SHA256.fullmatch(entry["manifest_sha256"])):
            problems.append(f"{where}: manifest_sha256 is not 64 lowercase hex characters")
        if type(entry["file_count"]) is not int or entry["file_count"] < 1:
            problems.append(f"{where}: file_count is not a positive integer")
    _fail(problems)
    return versions


def load_registry() -> dict[str, dict[str, Any]]:
    """Version -> entry from the trusted registry. A missing or malformed file is an error."""
    what = f"registry {REGISTRY_PATH.name}"
    return _parse_registry(_read_file(REGISTRY_PATH, what), what)


def registry_entry(version: str) -> dict[str, Any]:
    entry = load_registry().get(version)
    if entry is None:
        raise CorpusIdentityError(f"corpus version {version} is not in the registry {REGISTRY_PATH.name}")
    return entry


# --- corpus content -------------------------------------------------------------------------


def _safe_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_SCENARIO_ID.fullmatch(value)) and value.lower() not in _DEVICE_NAMES


def _scenario_files(sid: str) -> dict[str, str]:
    return {"A": f"pcap/{sid}_netA.pcap", "B": f"pcap/{sid}_netB.pcap", "truth": f"truth/{sid}.json"}


def _manifest_problems(manifest: Any, version: str, count: int | None) -> list[str]:
    """Everything wrong with the manifest itself. Opens no file: nothing listed is read until
    every path and scenario ID has passed."""
    m = MANIFEST_NAME
    if not isinstance(manifest, dict):
        return [f"{m}: must be an object"]
    problems = []
    if manifest.get("corpus") != {"name": CORPUS_NAME, "version": version}:
        problems.append(f"{m}: corpus is {manifest.get('corpus')!r}, expected name {CORPUS_NAME!r} and version {version!r}")
    generator = manifest.get("generator")
    if not isinstance(generator, dict):
        problems.append(f"{m}: generator must be an object")
        generator = dict.fromkeys(IDENTITY_FIELDS, "-")          # already reported
    for field in IDENTITY_FIELDS:
        if not (isinstance(generator.get(field), str) and generator[field]):
            problems.append(f"{m}: generator.{field} is missing or not a non-empty string")

    needed: set[str] = set()
    scenarios = manifest.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        problems.append(f"{m}: scenarios must be a non-empty list")
        scenarios = []
    seen: set[str] = set()
    for i, row in enumerate(scenarios):
        sid = row.get("id") if isinstance(row, dict) else None
        if not _safe_id(sid):
            problems.append(f"{m}: scenario {i} has an unsafe id {sid!r}")
            continue
        assert isinstance(sid, str)
        if sid.lower() in seen:
            problems.append(f"{m}: scenario id {sid!r} is listed twice")
        seen.add(sid.lower())
        needed |= set(_scenario_files(sid).values())

    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return [*problems, f"{m}: files must be a non-empty object"]
    folded: set[str] = set()
    for path, info in files.items():
        if not _FILE_PATH.fullmatch(path) or Path(path).stem.lower() in _DEVICE_NAMES:
            problems.append(f"{m}: unsafe path {path!r} in files")
            continue
        if path.lower() in folded:
            problems.append(f"{m}: path {path!r} in files differs from another only by case")
        folded.add(path.lower())
        if not (isinstance(info, dict) and set(info) == {"sha256", "size"} and isinstance(info["sha256"], str)
                and _SHA256.fullmatch(info["sha256"]) and type(info["size"]) is int and info["size"] >= 0):
            problems.append(f"{m}: files entry {path!r} must have a sha256 and a size")
        if path not in needed:
            problems.append(f"{m}: {path} belongs to no listed scenario")
    problems += [f"{m}: files does not list {path}" for path in sorted(needed - set(files))]
    if count is not None and len(files) != count:
        problems.append(f"registry file_count is {count}, but {m} lists {len(files)} files")
    return problems


def _walk(root: Path, rel: str = "") -> tuple[set[str], list[str]]:
    """(relative paths of all files, problems). Links are reported and never followed."""
    files: set[str] = set()
    problems: list[str] = []
    for item in sorted(os.scandir(root / rel if rel else root), key=lambda e: e.name):
        path = f"{rel}/{item.name}" if rel else item.name
        mode = os.lstat(item.path).st_mode
        if _is_link(item.path):
            problems.append(f"{path}: links are not allowed")
        elif stat.S_ISDIR(mode):
            if path not in ("pcap", "truth"):
                problems.append(f"{path}/: unexpected directory")
            inner, more = _walk(root, path)
            files |= inner
            problems += more
        elif stat.S_ISREG(mode):
            files.add(path)
        else:
            problems.append(f"{path}: not a regular file")
    return files, problems


def _truth_problems(path: str, sid: str, truth: Any) -> list[str]:
    if not isinstance(truth, dict):
        return [f"{path}: must be an object"]
    problems = []
    names = _scenario_files(sid)
    if truth.get("scenario_id") != sid:
        problems.append(f"{path}: scenario_id is {truth.get('scenario_id')!r}, expected {sid!r}")
    expected = {net: names[net] for net in ("A", "B")}
    if truth.get("pcap") != expected:
        problems.append(f"{path}: pcap is {truth.get('pcap')!r}, expected {expected!r}")
    return problems


def _inspect(directory: Path, version: str, entry: Mapping[str, Any] | None) -> tuple[dict, str, dict[str, dict]]:
    """Every check except the directory's name: (manifest, manifest sha256, truth by scenario).

    With a registry `entry`, the manifest bytes must match it before anything in them is
    trusted. Without one (register), the manifest is only checked for self-consistency.
    """
    if not directory.is_dir():
        raise CorpusIdentityError(f"{directory}: not a directory")
    if _is_link(directory):
        raise CorpusIdentityError(f"{directory}: links are not allowed")
    raw = _read_file(directory / MANIFEST_NAME, MANIFEST_NAME)
    digest = _sha256(raw)
    if entry is not None and digest != entry["manifest_sha256"]:
        raise CorpusIdentityError(
            f"{MANIFEST_NAME}: sha256 is {digest}, the registry expects {entry['manifest_sha256']} for {version}")
    manifest = _parse_json(raw, MANIFEST_NAME)
    _fail(_manifest_problems(manifest, version, entry["file_count"] if entry is not None else None))

    files: dict[str, dict[str, Any]] = manifest["files"]
    on_disk, problems = _walk(directory)
    problems += [f"{p}: missing" for p in sorted(set(files) - on_disk)]
    problems += [f"{p}: extra file, not in {MANIFEST_NAME}" for p in sorted(on_disk - set(files) - {MANIFEST_NAME})]
    truth: dict[str, dict] = {}
    for path in sorted(set(files) & on_disk):
        try:
            data = _read_file(directory / path, path)
        except CorpusIdentityError as exc:
            problems.append(str(exc))
            continue
        info = files[path]
        if len(data) != info["size"]:
            problems.append(f"{path}: size is {len(data)} bytes, {MANIFEST_NAME} lists {info['size']}")
        actual = _sha256(data)
        if actual != info["sha256"]:
            problems.append(f"{path}: sha256 is {actual}, {MANIFEST_NAME} lists {info['sha256']}")
        elif path.startswith("truth/"):
            sid = Path(path).stem
            try:
                doc = _parse_json(data, path)
            except CorpusIdentityError as exc:
                problems.append(str(exc))
                continue
            wrong = _truth_problems(path, sid, doc)
            problems += wrong
            if not wrong:
                truth[sid] = doc
    _fail(problems)
    return manifest, digest, truth


def _version_from_name(directory: Path) -> str:
    name = Path(os.path.abspath(directory)).name
    if not (name.startswith("v") and _VERSION.fullmatch(name[1:])):
        raise CorpusIdentityError(f"directory name {name!r} is not v<version> (for example v{CORPUS_VERSION})")
    return name[1:]


def _verified(directory: Path, version: str) -> VerifiedCorpus:
    entry = registry_entry(version)
    manifest, digest, truth = _inspect(directory, version, entry)
    return VerifiedCorpus(directory, version, entry["status"], digest, manifest, truth)


def verify_corpus(directory: Path | str) -> VerifiedCorpus:
    """Check a whole corpus directory against the committed registry. Raises CorpusIdentityError."""
    directory = Path(directory)
    return _verified(directory, _version_from_name(directory))


def verify_staged(directory: Path | str, version: str) -> VerifiedCorpus:
    """As verify_corpus, for content that does not have its final directory name yet."""
    return _verified(Path(directory), version)


# --- registering ----------------------------------------------------------------------------


def current_identity() -> dict[str, str]:
    """The identities the current code would record."""
    from bench.afdx import afdx_oracle

    return {"generator": GENERATOR, "generator_version": GENERATOR_VERSION,
            "packet_library": f"scapy=={importlib.metadata.version('scapy')}",
            "receiver_reference": RECEIVER_REFERENCE,
            "receiver_model_version": afdx_oracle.RECEIVER_MODEL_VERSION}


def _require_distinct(a: Path, b: Path) -> None:
    for d in (a, b):
        if not d.is_dir():
            raise CorpusIdentityError(f"{d}: not a directory")
    real_a, real_b = Path(os.path.realpath(a)), Path(os.path.realpath(b))
    for inner, outer in ((real_a, real_b), (real_b, real_a)):
        if any(os.path.samefile(p, outer) for p in (inner, *inner.parents)):
            raise CorpusIdentityError(f"register needs two distinct, non-nested directories, got {a} and {b}")


def register(directory: Path | str, repeat: Path | str, init: bool = False) -> dict[str, Any]:
    """Add the current version to the registry as a draft, from two identical directories.

    It cannot prove the directories came from two independent generator runs; a copy would pass.
    `init` creates the first registry and refuses if any file is already there. Deleting the
    registry and using `init` again is caught only by the base check (when the base has one)
    or by review.
    """
    dirs = (Path(directory), Path(repeat))
    if init:
        if os.path.lexists(REGISTRY_PATH):
            raise CorpusIdentityError(f"registry {REGISTRY_PATH.name} already exists; --init is only for the first one")
        versions: dict[str, dict[str, Any]] = {}
    else:
        versions = load_registry()
    _require_distinct(*dirs)
    if CORPUS_VERSION in versions:
        raise CorpusIdentityError(f"version {CORPUS_VERSION} is already registered; entries are never replaced")

    results = []
    for d in dirs:
        version = _version_from_name(d)
        if version != CORPUS_VERSION:
            raise CorpusIdentityError(f"{d} is version {version}, but the code's corpus version is {CORPUS_VERSION}")
        results.append(_inspect(d, version, None))
    for d, (manifest, _, _) in zip(dirs, results):
        _fail([f"{d.name}/{MANIFEST_NAME}: generator.{k} is {manifest['generator'][k]!r}, the code's is {v!r}"
               for k, v in current_identity().items() if manifest["generator"][k] != v])
    manifest, digest, _ = results[0]
    paths = sorted({MANIFEST_NAME, *manifest["files"], *results[1][0]["files"]})
    _fail([f"{p}: differs between the two directories" for p in paths
           if _read_or_none(dirs[0] / p) != _read_or_none(dirs[1] / p)])

    entry = {"status": "draft", "manifest_sha256": digest, "file_count": len(manifest["files"])}
    doc = {"registry_version": REGISTRY_VERSION, "corpus": CORPUS_NAME, "versions": {**versions, CORPUS_VERSION: entry}}
    raw = (json.dumps(doc, indent=1) + "\n").encode("utf-8")
    _parse_registry(raw, "new registry")
    if init:
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        _create(REGISTRY_PATH, raw)
    else:
        temporary = REGISTRY_PATH.with_name(REGISTRY_PATH.name + ".tmp")
        _create(temporary, raw)
        with _removed_on_failure(temporary):
            os.replace(temporary, REGISTRY_PATH)
    return entry


@contextlib.contextmanager
def _removed_on_failure(path: Path) -> Iterator[None]:
    """Remove a file this call created if the block fails. A failed removal does not hide why."""
    try:
        yield
    except BaseException:
        with contextlib.suppress(OSError):
            path.unlink()
        raise


def _create(path: Path, raw: bytes) -> None:
    """Write a new file, or leave none. Never touches a file that already exists."""
    handle = path.open("xb")         # outside the cleanup: if this fails, the file is not ours
    with _removed_on_failure(path), handle:
        handle.write(raw)


def _read_or_none(path: Path) -> bytes | None:
    return path.read_bytes() if path.is_file() else None


# --- base-branch check ----------------------------------------------------------------------


def _git(*args: str) -> bytes:
    try:
        done = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True)
    except OSError as exc:
        raise BaseUnavailableError(f"cannot run git ({exc})") from None
    if done.returncode != 0:
        raise BaseUnavailableError(f"git {' '.join(args)} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def _base_versions(base_ref: str) -> dict[str, dict[str, Any]] | None:
    """The base's registry, or None only if a readable base commit is confirmed not to have it."""
    relative = REGISTRY_PATH.relative_to(REPO_ROOT).as_posix()
    if _git("rev-parse", "--show-prefix").strip():
        raise BaseUnavailableError(f"{REPO_ROOT} is not the top of a Git repository")
    commit = _git("rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}").decode().strip()
    listing = _git("ls-tree", "--full-tree", "-z", commit, "--", relative)
    if not listing:
        return None
    mode, kind, blob = listing.split(b"\t")[0].decode().split(" ")
    if kind != "blob" or not mode.startswith("100"):
        raise BaseUnavailableError(f"{relative} in {base_ref} is not a regular file")
    try:
        return _parse_registry(_git("cat-file", "blob", blob), f"base registry {relative} at {base_ref}")
    except CorpusIdentityError as exc:
        raise BaseUnavailableError(str(exc)) from None


def check_registry(base_ref: str) -> str:
    """Compare the working tree's registry with the base's. Raises CorpusIdentityError if an entry
    was changed or removed, a status moved other than draft -> frozen, or a new entry is not a draft."""
    base = _base_versions(base_ref)
    current = load_registry()
    old = base or {}
    problems = []
    for version, entry in old.items():
        new = current.get(version)
        if new is None:
            problems.append(f"registered version {version} was removed")
            continue
        problems += [f"version {version}: {k} changed from {entry[k]!r} to {new[k]!r}"
                     for k in ("manifest_sha256", "file_count") if new[k] != entry[k]]
        if (entry["status"], new["status"]) not in (("draft", "draft"), ("draft", "frozen"), ("frozen", "frozen")):
            problems.append(f"version {version}: status went from {entry['status']} to {new['status']}")
    added = sorted(set(current) - set(old))
    problems += [f"new version {v} must start as a draft, not {current[v]['status']}"
                 for v in added if current[v]["status"] != "draft"]
    _fail(problems)
    if base is None:
        return f"first registration: {base_ref} has no registry, so there was nothing to compare ({', '.join(added)})"
    return f"registry agrees with {base_ref}; new versions: {', '.join(added) or 'none'}"


# --- command line ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.afdx.corpus_identity",
                                     description="Verify and register AFDX corpora.")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("verify", help="check a corpus against the committed registry")
    p.add_argument("directory", nargs="?", help="corpus directory (default: the current version under data/afdx)")
    p = commands.add_parser("register", help="add the current version to the registry as a draft")
    p.add_argument("directory")
    p.add_argument("--repeat", required=True, help="a second, separately generated copy")
    p.add_argument("--init", action="store_true", help="create the first registry; refused if one exists")
    p = commands.add_parser("check-registry", help="compare the registry with the base branch's")
    p.add_argument("--base-ref", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            got = verify_corpus(args.directory or corpus_dir())
            print(f"verified {CORPUS_NAME} {got.version} ({got.status}): {len(got.manifest['files'])} files, "
                  f"manifest sha256 {got.manifest_sha256}")
        elif args.command == "register":
            entry = register(args.directory, args.repeat, args.init)
            print(f"registered {CORPUS_NAME} {CORPUS_VERSION}:\n{json.dumps(entry, indent=1)}")
        else:
            print(check_registry(args.base_ref))
    except BaseUnavailableError as exc:
        print(f"error: base registry unavailable: {exc}", file=sys.stderr)
        return 2
    except (CorpusIdentityError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
