# AFDX synthetic schema (ARINC 664 Part 7)

This README explains the schema used to describe synthetic AFDX traffic, plus the code that checks configs against it and builds frames from it. It covers Sprint 01 item 4.1.

The ARINC 664 spec is paywalled, so none of this comes from the spec itself. It is built from secondary sources, not the ARINC 664 Part 7 text. The sources behind the frame layout are listed under "What a built frame looks like".

## What's in here

| File | What it does |
|---|---|
| `afdx_schema.json` | The rules. A JSON Schema describing a valid config: virtual links, BAG, Lmax, SkewMax, sequence numbers, networks A/B, and the resync rule. |
| `afdx_synth.py` | The engine. Validates configs, hands out sequence numbers, builds scapy frames, and parses frames back. |
| `generate_schema_cases.py` | Writes the test cases. Each one takes a good config and breaks exactly one thing. |
| `cases/schema_cases.json` | The 39 cases it writes (6 valid, 33 invalid). Plain data. |
| `cases/receiver_cases.json` | 20 hand-written receiver fixtures (task 4.2). No script writes it. |

The tests live in `tests/test_afdx_schema.py`.

## How the pieces fit together

```
generate_schema_cases.py ──writes──▶ cases/schema_cases.json ──┐
                                                               ├──▶ tests/test_afdx_schema.py
afdx_schema.json ──loaded by──▶ afdx_synth.py ─────────────────┘
```

The schema says what's allowed. `afdx_synth.py` enforces it and builds frames. The cases are the test inputs, and the test file checks all of it.

## Running it

From the repo root:

```
pip install -r requirements.txt
python -m pytest tests/test_afdx_schema.py -v
```

You should see 84 tests pass. `tests/test_afdx_layout.py` (59 tests) checks the frame layout and source addresses, and `tests/test_afdx_receiver.py` (97 tests) checks the receiver model. Neither needs a generated corpus. Plain `pytest` and `python -m pytest` both work (`pyproject.toml` puts the repo on the path).

To change or add cases, edit `generate_schema_cases.py` and rerun it:

```
python bench/afdx/generate_schema_cases.py
```

Then run the tests again.

## What the rules are

The schema checks one field at a time:

- **VL ID:** 1 to 65535. We reject 0 on purpose.
- **BAG:** 1, 2, 4, 8, 16, 32, 64 or 128 ms. Nothing else.
- **Lmax:** 64 to 1518 bytes, including the 4-byte FCS.
- **Sequence number start:** 1 to 255. 0 is reserved for reset.
- **Networks:** A, B, or both, no repeats. The source MAC's interface ID is derived from the network, so it is not a config field (removed in schema version 2.0).
- **Resync rule:** required, either `drop_with_resync` or `drop_without_resync`.

`afdx_synth.py` adds the rules that need more than one field:

- SkewMax can't be more than 253 times the BAG.
- No two virtual links can share a VL ID.
- The payload has to fit inside Lmax.

## What a built frame looks like

- Destination MAC is `03:00:00:00` followed by the VL ID, so VL 258 becomes `03:00:00:00:01:02`.
- Destination IP is `224.224.<VL ID high byte>.<VL ID low byte>`.
- Source MAC is `02:00:00`, the 16-bit user ID, then the interface ID shifted left 5 bits. The interface ID is 1 on network A and 2 on network B, so user ID `0x1234` is `02:00:00:12:34:20` on A and `02:00:00:12:34:40` on B.
- The order is Ethernet header, IP header, UDP header, application payload, zero padding, sequence number. The FCS is omitted.
- The IP and UDP lengths and the UDP checksum end with the application payload. Padding and the sequence number are an Ethernet trailer, so changing the sequence number changes nothing else.
- The sequence number is the very last byte. Padding goes before it and is only as long as the 60-byte minimum (without FCS) needs: `max(0, 60 - (14 + IP total length) - 1)`.
- Sequence numbers count 1 to 255, then wrap back to 1.
- The A and B copies of a frame differ only in the source MAC and are spaced one BAG apart. Each network gets its own packet object, so changing one copy never changes the other.

| App payload | UDP length | IP total length | Padding | Captured length |
|---|---|---|---|---|
| 0 | 8 | 28 | 17 | 60 |
| 17 | 25 | 45 | 0 | 60 |
| 64 | 72 | 92 | 0 | 107 |
| 1471 | 1479 | 1499 | 0 | 1514 |

This is layout version 2.0 (`LAYOUT_VERSION`). Layout 1.0 had padding and the sequence number inside UDP and the same source MAC on A and B; `parse_frame()` rejects it.

### Where the layout comes from

Secondary sources, not the ARINC 664 Part 7 text:

- [UEI DNx-ARINC-664 manual](https://www.ueidaq.com/uploads/DNx-ARINC-664-Manual.pdf) (Nov 2023): Fig. 1-5 (field order, lengths, padding outside IP), p. 12 (padding), pp. 8 and 36 (source MAC, "20 is A, 40 is B").
- [Molina et al. 2020](https://doi.org/10.5755/j01.eie.26.5.26008): interface ID `001` is network A and `010` is network B; the sequence number is just in front of the MAC CRC.

ASSUMED (stated by neither source, or our own choice):

- Padding bytes are zero and the padding length is exact. `parse_frame()` enforces both. With sequence number 0, padding placed after it cannot be told apart from a correct frame.
- The UDP checksum is computed. Real AFDX typically sends 0, but the bus-fault anomaly needs it.

Known limit: the IP TTL is 64 (scapy's default). UEI says it must be 1.

## What the tests check

1. The schema file exists and is a valid JSON Schema.
2. **Frames from the schema have a valid VL ID and sequence number.** We build frames, read the fields back from the raw bytes, and check them, including the 255 to 1 wrap.
3. **Hand-computed golden frames.** Expected header bytes are written out by hand in the tests, so the builder isn't only being checked against itself.
4. **Frame structure.** The IP and UDP length fields cover only the headers and the application payload, `parse_frame()` rejects broken frames (wrong EtherType, IP options, not UDP, bad length fields, old layout, wrong padding, runt frames), and the A and B copies are separate objects. `tests/test_afdx_layout.py` compares whole frames with an independent reference that uses only `struct` and an RFC 1071 checksum.
5. **Bad values get rejected.** A BAG that isn't a power of 2 (and 16 other bad values) fails, every legal BAG passes, and each of the 39 cases gets the right verdict at the right field.

The tests have also been checked by breaking the code on purpose (wrong byte order, wrong wrap, removed checks) and making sure the tests failed each time. 

## Other things to know and limitations
The spec is paywalled, so the frame layout (MAC and IP encoding, where the sequence number sits, padding, the source MAC fields) comes from secondary sources.

The independent check for that is a Wireshark/tshark cross-check of the frames, which is issue #71 (open). Until it's done, treat "valid frame" as "valid according to our reading of those sources."



The schema describes configs, not packets. Frames get built from a config that passes validation.

Anomalies here are config-level. The invalid cases are configs that break the spec. Traffic anomalies (frames arriving too fast, sequence gaps, spoofed sources) belong to the pcap trace work, which is a separate task.

No pcap writing here. `generate_frames()` returns packet objects. Writing them to pcap files comes with the trace work.


&nbsp;
---
&nbsp;
---
&nbsp;
---
&nbsp;

## AFDX traces with labeled anomalies (task 4.2)

This tool makes fake AFDX network traffic with known problems hidden in it, and writes down exactly where each problem is. Use it to test anything that should spot AFDX problems.

### Quick start

From the repo root:

```
python -m bench.afdx.generate_afdx_traces
pytest tests/test_afdx_traces.py
```

The first command creates the traces in `data/afdx/v<version>/` (not committed to git). It gives the same output every time, because each scenario is seeded and the seed is recorded, and it refuses output that does not match the committed registry. It never replaces an existing directory. The current corpus is version 0.1.0 (draft): 176 scenarios and about 37,000 frames.

The second command checks that the labels are correct.

### What you get

```
data/afdx/v0.1.0/
  pcap/      the traffic: two files per scenario, one per network (A and B)
  truth/     the answers: one label file (JSON) per scenario
  manifest.json   version, identities, a summary, an index of every scenario, and a hash of every file
```

There are 176 scenarios. Scenario names tell you what is inside:

| Name | What it is |
|---|---|
| `S001_bag_violation_bag2_s0` | One kind of event on two virtual links |
| `M01_mixed` | Four virtual links, with two anomalies plus normal-but-odd traffic |
| `MB01_mixed_benign` | Four virtual links, odd-looking traffic but **no anomalies** |

### How the labels work

The pcap files only contain normal packets. If you open one in Wireshark, nothing marks the bad ones. **The labels are in the matching `truth/` file.**

Each `truth/<id>.json` has:
- `anomalies_requested`: the injected anomaly kinds (empty when none were requested)
- `violations`: one entry per labeled frame, in time order, with its exact timestamp
- `frames`: every frame with its labels, benign tags and receiver decisions
- `anomalies` and `benign_oddities`: the same labels grouped by kind and VL
- `config`, `preamble`, `seed`

Each entry in the `violations` list says which packet is bad, why, and when:

```json
{"kind": "bag_violation", "frame_id": "A33", "network": "A", "vl_id": 100,
 "sn": 31, "t_s": 0.051, "t_us": 51000}
```
- `t_s` is seconds from the start of the trace and `t_us` is the same instant as integer microseconds. The pcap clock is `t0_epoch_s + t_s`; `t0_epoch_s` is recorded in the `generator` block of `manifest.json`.
- A scenario with no anomalies has an empty `violations` list and an empty `anomalies_requested`.

`manifest.json` lists every scenario with its seed, counts and violation counts, and records the generator settings. It also records the corpus version, the generator and receiver identities, and the SHA-256 and size of every PCAP and truth file (see "Corpus identity" below).

### Problems injected

- **BAG violation**: two frames on one link sent closer together than allowed
- **SkewMax violation**: the A and B copies of a frame arrive too far apart
- **Sequence-number gap and replay**: numbers jump forward or repeat
- **Unknown virtual link**: a frame on a link that does not exist
- **Lmax exceeded**: a frame bigger than the link allows
- **Spoofed source**: a frame from the wrong sender address (the checker expects the address for the network the frame was captured on)
- **Bus fault**: a few flipped bits, so the checksum is wrong
- **Injected payload**: contents changed, checksum fixed up to hide it

We also add traffic that looks wrong but is allowed, and none of it is labeled as a problem: a late frame, a skipped sequence number, a wrap from 255 to 1, a steady delay on B inside the limit, and network B going quiet and coming back.

### The receiver model

Each truth file records, for every frame and under both resync rules, whether a receiver accepts or drops it (integrity check, `ic`) and delivers or discards it (redundancy management, `rm`). This is receiver model 2.0 (`RECEIVER_MODEL_VERSION` in `afdx_oracle.py`, `receiver_model_version` in the manifest). Model 1.0 compared each frame only with the last delivered sequence number (SN), so a late copy could be delivered twice. Bump the version when a receiver rule or a receiver premise in the preamble changes.

The sources are secondary; the ARINC 664 Part 7 text was not read. Pages are printed page numbers. CONFIRMED means a source we read states it.

| Rule | Status and source |
|---|---|
| Integrity check, per VL and network: accept only the previous SN +1 or +2 | CONFIRMED: UEI p. 34 |
| The first frame on a VL and network is accepted | ASSUMED. UEI p. 34 has an undefined "Receiver Initialized" exemption. Molina p. 14 rejected a nonzero first frame |
| Two resync rules after a drop | ASSUMED. UEI does not say. Molina p. 14 is one resynchronizing example |
| Integrity check first; a dropped frame never reaches redundancy management | CONFIRMED: UEI p. 34 |
| A repeat of a delivered SN is discarded, whichever network it arrives on | CONFIRMED: arXiv p. 16, TUM p. 73. UEI p. 34 says only "Already Received On Other Bus" |
| That discard lasts for SkewMax after the latest delivery of the SN | ASSUMED (see below) |
| Exactly SkewMax is inside. Discards and drops never start, extend or enter a window | ASSUMED |
| Delivery after expiry starts a new window | ASSUMED |
| Whole microseconds: arrivals round to nearest (ties up), SkewMax rounds down | ASSUMED |
| SkewMax is the maximum arrival difference over the redundant ports, 0 to 253 x BAG | CONFIRMED: UEI pp. 30 and 8 |
| 255 wraps to 1 | CONFIRMED: Molina p. 12, arXiv p. 15, UEI p. 36 |
| A wrap does not clear the remembered SNs, so a late 255 is still discarded | ASSUMED |
| The window rule and length are the same under both resync rules | ASSUMED. The remembered SNs can differ, because integrity lets different frames through |

Sources: the [UEI DNx-ARINC-664 manual](https://www.ueidaq.com/uploads/DNx-ARINC-664-Manual.pdf) (Nov 2023), [Molina et al. 2020](https://eejournal.ktu.lt/index.php/elt/article/view/26008/14473), [TUM NET-2012-08-1](https://www.net.in.tum.de/fileadmin/TUM/NET/NET-2012-08-1/NET-2012-08-1_09.pdf) and [arXiv:1805.09256](https://arxiv.org/pdf/1805.09256).

**Expiry is the least certain rule.** No source gives a retention time. UEI p. 34 lists "SkewMax exceeded: rdnd_skewmax++ (continue)" and then "Already Received On Other Bus: rdnd_drop++ (done)". "(continue)" is ambiguous:

- If it means "go to the next line", as the checksum lines on p. 33 suggest, the late copy is counted and still dropped. That conflicts with our expiry.
- If it means "leave this stage", as it must for "Sequence Number is 0" in the integrity check, the late copy is accepted. That fits our expiry.

A literal reading of arXiv p. 16 ("any other frame with the same sequence number is discarded") and TUM p. 73 has no time limit, so it also conflicts with expiry, although SNs repeat after 255 frames and cannot be remembered forever.

**At-most-once delivery** is claimed only for conforming traffic whose repeats all arrive within SkewMax of the latest delivery. A B copy labeled `skew_violation` arrives after the window, so its frame shows `deliver` twice. That is the model, not a labeling error.

**Sequence number reuse** (ASSUMED premise): `255 x BAG - J - D > SkewMax`.

- J is the maximum delay of emission after the start of a BAG slot. The limit is 500 us (CONFIRMED: arXiv p. 14, Molina p. 12).
- D is the largest minus the smallest transit delay, from actual emission to arrival, over both networks and all frames of the VL. It starts at emission, so it does not count J twice.
- It is a premise about a conforming sender with consecutive SNs. Anomaly traffic may break it: replays repeat an SN, a BAG violation shortens the cycle, an SN gap skips ahead and a reset restarts the count.
- The schema allows configurations that break it (SkewMax near 253 x BAG with a large D). A new frame can then be discarded as a repeat.

Limits:

- SN 0 (reset) is out of model. A later SN 0 always fails our integrity check, while UEI p. 34 exempts it. With resync the next 1 or 2 is then accepted; without resync it is dropped unless it fits the old previous SN.
- Frames over Lmax and frames with a bad checksum reach redundancy management. UEI p. 33 drops the first and continues on the second. A bad copy can be delivered and suppress the good one. TUM p. 73 uses the first frame with a valid checksum.
- The skew detector has a 2 us tolerance and the receiver has none, so a copy 1 to 2 us past SkewMax is outside the window but not labeled `skew_violation`.
- The corpus does not exercise SkewMax above BAG (it uses 25% of BAG), a copy at the SkewMax boundary, or SN reuse by a conforming sender. The fixtures do.
- `single_frame_loss` skips an SN without leaving an empty send slot, so that SN cycle is 254 slots instead of 255.
- Corpora generated before version 0.1.0 have backslashes in the truth files' `pcap` paths and CRLF line endings when made on Windows. Since 0.1.0 the generator writes `/` and LF everywhere.

**The fixtures** in `cases/receiver_cases.json` check the model without the corpus. Their expected decisions were written by hand, each with its premises and reasoning, and never come from `oracle.decisions()` (the ones in the truth files do). Where a rule is ASSUMED, they test our stated model, not ARINC 664 Part 7.

```
python -m pytest tests/test_afdx_receiver.py
```

### How we know the labels are right

`afdx_oracle.py` is a separate checker that reads only the pcap files, finds the problems on its own, and must agree with the labels. This includes the timestamp of every BAG and SkewMax violation. The tests also check that scenarios with no anomalies contain none.

### Good to know

- The packet layout comes from secondary sources, not the ARINC 664 Part 7 text (see "Where the layout comes from" above). The manifest records it as `layout_version`.
- A corpus generated before version 0.1.0 is a flat `data/afdx/` with no version. Nothing reads it any more and it fails verification.
- Corrupted and injected frames are altered only in the application payload, never in the trailer, so the UDP checksum covers every altered byte. Injection also recomputes that checksum.
- The checker is our own code, so it is a cross-check but not independent proof. Wireshark or tshark would be an independent one.
- Sequence-number gaps and replays are checked by whether the receiver rejects the frame, not by a separate detector.
- The receiver decisions in the truth files come from our own receiver model. The independent check is the fixtures.
- Jitter and sequence-number reset (0) are not covered.
- Known issues, not yet fixed: tshark decodes payloads starting `02 03` as `tapa`; in 11 scenarios the spoofed user ID equals a neighboring VL's registered ID; fixture R07's `delay_spread_us` and R10's title need review; the preamble does not mark "either network" or the SN 0 exclusion as ASSUMED. Results on corpora from before layout 2.0 are not comparable with current ones.
- Open questions for the mentor, not yet answered: how long a delivered SN is remembered (the SkewMax expiry above), how SN 0 (reset) should be handled, and whether a repeat on the same network is discarded like one from the other network. The current answers in the model are ours and ASSUMED.


&nbsp;
---
&nbsp;
---
&nbsp;
---
&nbsp;



## Corpus identity (review finding F7)

`corpus_identity.py` answers one question: are these exactly the files that were registered under this version? Seeds alone do not identify files, because a code change can produce different bytes from the same seeds.

### Commands

```
python -m bench.afdx.corpus_identity verify                  # data/afdx/v<current version>
python -m bench.afdx.corpus_identity verify <dir>/v0.1.0
python -m bench.afdx.corpus_identity check-registry --base-ref origin/development
python -m bench.afdx.corpus_identity register <dir1>/v0.1.0 --repeat <dir2>/v0.1.0
```

Exit codes: 0 ok, 1 a check failed, 2 wrong command line or (for `check-registry`) the base could not be read.

### What pins what

- `manifest.json` lists the SHA-256 and size of every PCAP and truth file (raw bytes).
- `data/afdx_reference/registry.json` is committed, outside the corpus, and pins each version's manifest SHA-256 (raw bytes), file count and status. So it pins every file.
- The default version is `CORPUS_VERSION` in `corpus_identity.py`. The generator, the scorer and the trace tests all use it.

Verification fails, naming each file or field and the reason, when the registry or manifest is missing, malformed or has a duplicate key; the version is unknown, or the directory, manifest and registry disagree; a file is missing, extra, stale, renamed, swapped or changed (line endings included); a path or scenario ID is unsafe (checked before any listed file is opened); anything is a link; an identity field is missing; or a truth file disagrees with its name. It never writes, repairs or continues.

### Versions

| Change | Corpus version |
|---|---|
| Any PCAP, truth or manifest byte: layout, schema, receiver model, preamble, scapy, settings, generator label | new version |
| Scorer version, comments, refactoring with identical output | unchanged |

To release a changed corpus: bump `CORPUS_VERSION`, generate twice into two directories outside `data/afdx`, compare with the old corpus (PCAPs must be byte-identical; list and justify every other difference; no comparison script is committed), `register`, and commit the registry. `register` needs two distinct, non-nested, byte-identical directories whose identities match the code. It cannot prove they came from independent runs.

`GENERATOR_VERSION` is a label set by hand. If it is not bumped and the output changed, the bytes no longer match the registry, so checks fail anyway; after a new corpus version the stale label would go unnoticed. If the output did not change, nothing fails and the label is stale. The manifest also records the scapy version and the receiver reference and model version. The Python version is left out, so that different Python versions can produce the same bytes.

`register --init` creates the first registry and refuses if any file is already there, valid or not. Without it, a missing registry is an error. Someone could still delete the registry and use `--init` again: only the base check (and only when the base branch has a registry) or review catches that.

If writing fails, `register` removes the file it was creating and leaves the registry as it was. A hard crash (power loss, a killed process) or a file that cannot be deleted can still leave one behind:

- `data/afdx_reference/registry.json.tmp`: later registrations refuse and name it. It is never deleted or overwritten automatically, because it may belong to another run. Check that no `register` is running and that `registry.json` is the committed one (`git status`, `git diff`), then delete the `.tmp` file and register again. Never rename it into place, and never commit it.
- After `--init`, a partial `registry.json`: everything fails closed and names it. If the base branch has no registry and the file was never committed, delete it and run `--init` again. Otherwise get the committed file back from Git.

### Draft and frozen

- A registered version's hash and file count never change and entries are never removed, whether draft or frozen.
- Every version starts as `draft`. It becomes `frozen` by a hand edit of that one word in a pull request, with explicit approval. There is no freeze command, and it never goes back.
- Frozen means allowed for reported results. That meaning is policy: code cannot prove approval or that results used only frozen data.
- Nothing is frozen yet. Blockers: where frozen files are kept (`data/afdx` is git-ignored), the open receiver questions (expiry, SN 0), the preamble gap, `single_frame_loss`, and the Linux result.

### Who verifies, and when

| Consumer | When |
|---|---|
| `load_corpus` and the 4.3 demo | before any scenario is returned |
| `tests/test_afdx_traces.py` | at import. Directory missing: skipped. Present but failing: every test fails |
| The generator, at the default root | all staged content, before the final rename |
| CI (`tests.yml`) | after generating; a missing corpus fails |
| `tests/test_afdx_corpus_identity.py` | generates to a temporary directory and checks it against the registry |

CI also compares the registry with the base branch's: entries may be added as drafts or go from draft to frozen, nothing else. If the base has no registry, confirmed by reading its commit, that is reported as a first registration. None of these checks blocks a merge today (checked 2026-11-29), and they do not run on a pull request into a branch other than `development` or `production`.

### The old flat files

`data/afdx/manifest.json`, `pcap/` and `truth/` from before version 0.1.0 can stay beside `v0.1.0/`. The generator does not touch them, no consumer reads them, and they fail verification. Branches from before this change still need them.

### What hashes do and do not protect against

They detect changed, missing, extra or swapped files and an edited manifest. They do not show that the content is correct, who made or approved it, or that two people did not edit it on purpose:

- Whoever changes a corpus and its registry entry in one pull request passes local verification. The base check fails for a version the base already has; a pull request can also edit the checker, the workflow or the registry path, and then only review helps.
- The first pull request has no base registry to compare with.
- Files can change after verification. `load_corpus` uses the same bytes it hashed for the manifest and truth; the trace tests read PCAPs again later.
- Monkeypatching `REGISTRY_PATH`, as the tests do, is the only override.
- `sample_fields` called directly, the Inspect scorer (which sees only sample metadata) and future tasks do not verify anything themselves.

### Partly met

- An evaluation identifies its corpus: the 4.3 demo and score metadata report the version and manifest SHA-256. No AFDX task or EvalLog records them yet. The task metadata key `afdx_corpus` is reserved for that.
- A missing or unknown version stops the AFDX consumers above. `bench run` checks only that `metadata.corpus_version` is present, not what it says.
- Changed content under a registered version fails locally and in CI unless the registry is edited too (see above).
- A frozen version stays verifiable only as long as its files are kept; storage is not decided.
- The same bytes on every OS: the code writes one form, but only Windows with Python 3.11 has been compared. Linux with Python 3.14 is untested until a completed CI run verifies its output against the registered hash. A mismatch must fail; it is never normalized away.


&nbsp;
---
&nbsp;
---
&nbsp;
---
&nbsp;



## Scoring BAG and SkewMax findings (task 4.3)

`anomaly_scorer.py` scores a model's AFDX anomaly findings against the BAG and SkewMax violations labeled in the truth files, and reports precision and recall.

```
python -m bench.afdx.generate_afdx_traces          # only needed for the demo
python -m bench.afdx.anomaly_scorer --demo         # canned answers against the corpus
python -m pytest tests/test_afdx_anomaly_scorer.py # unit tests, no corpus needed
```

### What the model answers

```json
{"findings": [{"kind": "bag_violation", "vl_id": 203, "sn": 39, "network": "A", "t_s": 2.496}]}
```

Key order and spacing do not matter. The first JSON object with a `findings` key is used, even inside prose or a code fence. If there is none, or `findings` is not a list, the answer is `unparseable`: every event counts as missed and nothing counts as a false positive.

`parse_status` is `ok` when the whole answer is that object and `ok_extracted` when it was pulled out of surrounding text.

### How it matches

- Ground truth is each truth file's `anomalies` (only `bag_violation` and `skew_violation`) joined to `violations` for the sequence number and time. The corpus is found through `manifest.json`. Benign look-alikes are never ground truth, so flagging one costs precision.
- The A and B copies of a frame are one *logical frame*. A BAG event is one logical frame; a skew event is six (the delayed B copies).
- A finding matches when kind, VL and sequence number agree and its time is within the tolerance (default 1 ms, `tolerance_us`), compared in whole microseconds with the bound included. `network` is recorded but not used for matching.
- Repeated findings, and several findings on one event, count once.
- An in-scope finding with no timestamp, or with a bad `vl_id`, `sn`, `t_s` or `kind`, is one false positive and never matches.
- Other kinds (`sn_gap`, `spoofed_source`, ...) are counted as out of scope and do not change the score.

### What it reports

Each sample's score holds TP, FP and FN at two levels: **event** (the headline: an event is found if any of its frames is hit) and **frame** (each logical frame). The Inspect metrics `event_precision`, `event_recall`, `frame_precision` and `frame_recall` add the counts up across samples before dividing, so false alarms on clean and benign traces count. A zero denominator gives NaN in Inspect and "n/a" in the demo. `unparseable_count` counts unparseable answers. Precision and recall are never combined into one number or with other scores.

The score metadata records the scorer version, tolerance, matching rule, unmatched findings and events, malformed findings, parse status, out-of-scope and network-mismatch counts, and the corpus version and manifest hash. The corpus is verified before it is loaded (scorer 1.1.0; scoring is the same as 1.0.0). `answer` keeps the raw model output so it can be rescored.

### For task authors

`sample_fields(scenario, truth, manifest_hash, corpus_schema_version, corpus_version)` returns `family`, `target` and `metadata` for a `bench.loader` task record. Add `id`, `preamble`, `source` and `input`, and state the resync rule as a premise.

### Writing an AFDX task

No AFDX task or reference implementation exists yet: C1 to C3 and the arithmetic scorer are unfinished (issues #72 to #75). This guidance is provisional. It is based on the current scorer and corpus code and will change as those tasks are built. The three points that hold already: verify the corpus through `load_corpus()`, record `afdx_corpus_version` and `corpus_manifest_sha256`, and set `metadata.corpus_version` by hand.

1. Load scenarios with `load_corpus()`, which verifies the whole corpus first. Never read `data/afdx` directly.
2. Build records with `sample_fields(..., corpus_schema_version, corpus_version)`, so each sample carries `afdx_corpus_version` and `corpus_manifest_sha256`. A per-task identity key, `Task(metadata={"afdx_corpus": {"version": ..., "manifest_sha256": ...}})`, is reserved but not implemented; the C-task authors still have to settle it.
3. Put `record_provenance(<manifest sha256>, <template>)` first in the solver chain; `bench.provenance.validate_log` requires the corpus hash.
4. Keep the raw answer (`afdx_anomaly_scorer` stores it in `Score.answer`; `bench.scorers.rescore_raw_output` reproduces the score).
5. Use family `C`, source `spec-synthesized`, and a task file listed with `python -m bench.corpus --add`. Convention (confirm with the C-task authors): a versioned AFDX preamble listed in `data/preambles/MANIFEST.json`. Each truth file also carries its own scenario preamble.
6. Let the model reach PCAPs only through the sandbox tools in `bench/packet_tools.py`.
7. Run it with `bench run`, and set `metadata.corpus_version` by hand to the AFDX corpus version (for example `afdx-traces-0.1.0`). Nothing checks that it matches.


&nbsp;
---
&nbsp;
---
&nbsp;
---
&nbsp;



## Triage failure-mode analysis (task 4.4)

`triage_failures.py` reads finished Inspect logs scored by `afdx_anomaly_scorer` (4.3) and puts every scored failure into one of three categories, each linked to its EvalLog. It only reads logs; it never changes the scorer, the corpus or a log. Logs are loaded with `inspect_ai.analysis.samples_df` and `evals_df` (the same pattern as `bench/safety_telemetry.py`); `inspect view` is still the way to browse a single log.

```
python -m pytest tests/test_afdx_triage_failures.py      # no corpus or server needed
python scripts/demo_afdx_triage_failures.py              # SYNTHETIC demo on real Inspect logs
python -m bench.afdx.triage_failures logs/<run dir>      # real logs, once an AFDX task exists
python -m bench.afdx.triage_failures logs/ --min-examples 10 --list-failures --no-write
```

Exit codes: 0 report written, 1 nothing AFDX-scored, 2 no logs, a bad path or a bad option. Outputs go to `logs/afdx_triage_failures/` (git-ignored): `<stem>.csv` and `<stem>.jsonl` with one row per failure, and `<stem>_summary.json` with the summary, groups, reconciliation, warnings, excluded samples and input logs.

### Categories

The unit of failure is one expected event from the sample target (frame-level detail is in each record).

| Category | Reason values | Definition |
|---|---|---|
| `miss` | `no_matching_finding`, `unparseable_output` | An expected event with no matching finding and no wrong-cause partner. When the answer was unparseable, every expected event is a miss with reason `unparseable_output`. |
| `false_alarm` | `clean_trace`, `benign_lookalike_trace`, `mixed_trace`, `anomaly_trace`, `unknown_trace`, `malformed_finding` | An entry of `unmatched_findings` with no wrong-cause partner (reason: the scenario group), or an entry of `malformed_findings` (reason `malformed_finding`, the 4.3 reason kept in `malformed_reason`). 4.3 counts both as false positives. |
| `wrong_cause` | `wrong_kind` | An unmatched finding and an unmatched expected event with the same VL ID and sequence number, time within the scorer's recorded `tolerance_us`, but a different kind. One failure per pair; it is not also a miss and a false alarm. |

- Pairing calls 4.3's own `match_findings` with the finding relabeled to the event's kind, so tolerance, rounding and the inclusive bound are the scorer's. Expected events come from the sample target, because `unmatched_events` has no sequence number or time and `event_id` is only a position within one sample. Findings are taken in recorded order; each takes the nearest open event and consumes it. A malformed finding never pairs.
- The false-alarm reason comes from the scenario group in the score metadata, because benign-oddity frames are not in the log. `benign` and `mixed_benign` traces are `benign_lookalike_trace`; a `mixed` trace has anomalies and look-alikes, so it is `mixed_trace` and cannot be attributed further.
- **Not categorized:** out-of-scope findings (kinds 4.3 does not score, such as `sn_gap` or `injected_payload`). 4.3 keeps only their count, which is reported per group and in total.
- **Reconciliation**, per sample and in total, against `Score.value`: `misses + wrong_cause == event_fn` and `false_alarms + wrong_cause == event_fp`. A violation is reported as a warning (on each failure of that sample and in the report), never a crash.

### Low confidence

A category with fewer than `MIN_EXAMPLES` failures within one group is flagged `low_confidence`. The default, 5, is a **placeholder pending a team decision**; override it with `--min-examples`. All three categories are always shown, including those with 0.

### Linking and provenance

Each failure records `eval_id`, `run_id`, `task_id`, sample `id`, `epoch`, sample `uuid`, log path and model, plus `afdx_corpus_version`, `corpus_manifest_sha256` and `scorer_version` from the sample's score metadata, the raw answer (`Score.answer`) and `triage_analysis_version` (`TRIAGE_ANALYSIS_VERSION`; bump it when categories, pairing, grouping, exclusions or the output change).

- The per-sample corpus identity is trusted. The eval-level `metadata.corpus_version` matches when it equals the sample's `afdx_corpus_version` or `afdx-traces-` followed by it; otherwise, or when it is missing, the failure carries `corpus_version_warning`.
- Groups are (model, scorer version, corpus version, manifest hash). Logs with different scorer versions or corpora are never merged.
- Excluded, with a reason and a warning: samples without an `afdx_anomaly_scorer` score (`no_afdx_score`, or `sample_error` if the sample errored), without a link (`missing_eval_link`) or without the score metadata or target the analysis needs (`missing_metadata`).
- The sample uuid is read from the sample itself. `samples_df`'s own `sample_id` column invents a new uuid when a sample has none, which would link to nothing; such a sample is excluded instead. An empty `eval_id` cannot reach a log: `write_eval_log` assigns one.
- Capability only: the report has no safety, combined or composite field (CLAUDE.md rule 2).

### Limits

- **Bus fault versus injection cannot be categorized yet.** 4.3 scores only `bag_violation` and `skew_violation` and keeps no detail of other findings, so a confusion between `bus_fault_corruption` and `injected_payload` is invisible here. That needs the C3 scorer (issue #74) to record each finding's kind and cause in its score metadata.
- No AFDX task (C1 to C3) exists, so the analysis has only run on SYNTHETIC logs: hand-built EvalLogs and in-test or in-demo mockllm tasks scored by the real 4.3 scorer. Recheck on the first real logs: the scorer name in `EvalSample.scores` is `afdx_anomaly_scorer`, the target is the canonical events JSON from `sample_fields`, the score metadata keys listed in `REQUIRED_METADATA` are present, `group` and `scenario_id` are filled, sample uuids are present, and `metadata.corpus_version` is set by `bench run`.
- `MIN_EXAMPLES` is a placeholder.
