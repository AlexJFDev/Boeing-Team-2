# Refreshing the regression baseline

WBS 1.29, issue #37. How to record a new regression baseline when scoring changes on
purpose, and how a reviewer approves it.

## How the gate works

Two required checks guard scoring on every PR into `development`:

| Check | Fails when | Code |
| --- | --- | --- |
| `regression` | any score from the regression set differs from the current baseline, or a scorer version, task-file hash, response kind or reference config differs from what the baseline recorded | `bench/regression.py`, `.github/workflows/regression.yml` |
| `baseline-approval` | the PR changes anything under `data/regression/` and does not carry the `baseline-approved` label, or it rewrites an existing baseline (with or without the label) | `bench/baseline_guard.py`, `.github/workflows/baseline-approval.yml` |

The **current baseline** is the newest `baseline_vX.Y.Z.json` listed in
`data/regression/MANIFEST.json`. Nothing else names it, so recording a new file is the
whole refresh, and every refresh shows up as a change under `data/regression/`.

Because `regression` fails on any score change, **a scorer change and its new baseline
go in the same PR**. A scorer change cannot merge first with the refresh following later.

The regression set covers the A1 and A2 v1.0.0 tasks scored by
`deterministic_exact_match` and `adsb_field_capability_scorer`. A change to any other
scorer does not move it, and needs no refresh until the set is extended.

## When to refresh

Only when the PR is meant to change scoring: a scorer edit (with its version bump,
CLAUDE.md rule 4), a new regression-set version, or a new reference config. If
`regression` fails on a PR that was not meant to change scoring, that is a bug in the
PR. Fix the code; do not refresh.

## Steps for the author

1. **Make the change and bump the version.** For a scorer, edit `bench/scorers.py` and
   raise its version constant (for example `ADSB_SCORER_VERSION = "2.0.1"`).

2. **See what it moves.**

   ```bash
   python -m bench.regression check
   ```

   It prints `SETUP CHANGED` for the version bump and `CHANGED` for every score that
   moved, then `FAIL`. Read every line. Each changed score must follow from the change
   you made. If one doesn't, stop: that is a bug, not a refresh.

3. **Record the new baseline** with the next version and the reason:

   ```bash
   python -m bench.regression record 1.0.1 --reason "adsb_field_capability_scorer 2.0.0 -> 2.0.1: <what changed> (PR #NN)"
   ```

   Choose the version by what changed:

   | Bump | When | Example |
   | --- | --- | --- |
   | patch | setup changed, no score moved (a version bump only) | 1.0.0 → 1.0.1 |
   | minor | scores moved | 1.0.1 → 1.1.0 |
   | major | the regression set itself changed (`REGRESSION_VERSION`, task files, response kinds) | 1.1.0 → 2.0.0 |

   `record` runs the set, writes `data/regression/baseline_v<version>.json` with the
   reason and the version it replaces, lists it in `MANIFEST.json`, and prints what
   changed. It refuses a version that is not higher than the current one, an empty
   reason, and a run that matches the current baseline exactly.

4. **Confirm.**

   ```bash
   python -m bench.regression check     # PASS against the new baseline
   python -m bench.regression diff      # what the refresh changed, for the PR description
   pytest
   ```

   If the scorer's behaviour changed on purpose, a few tests that describe the
   baseline's behaviour will fail and need updating in the same PR:
   `test_baseline_characterizes_the_scorers`, `test_a_silently_loosened_scorer_is_flagged`
   (tests/test_regression.py) and `test_a_lowered_score_is_reported_as_fail_and_lower`
   (tests/test_regression_workflow.py). No test names a baseline version, so a refresh
   alone breaks none of them.

5. **Commit the change, the new baseline file and `MANIFEST.json` together**, and open
   the PR. Paste the `diff` output into the Summary. On the PR, `regression` passes and
   `baseline-approval` fails until a reviewer adds the label. That failure is expected.

## Steps for the reviewer

1. Open the `baseline-approval` check's summary. It shows the recorded reason, the setup
   changes, every changed score, and the mean score per response kind before and after.
   `python -m bench.regression diff` prints the same thing locally.
2. Check that the scorer version was bumped, every changed score follows from the
   change, and the PR adds a new baseline file without touching an existing one.
3. Approve the review and add the **`baseline-approved`** label. The check runs again
   and passes. Do not label your own PR.
4. If later commits change `data/regression/` again, remove the label, review the new
   diff, and add it back. The label stays on the PR across pushes.

## Refused even with the label

A label approves a new version, never a rewrite (CLAUDE.md rule 4). `baseline-approval`
fails, whatever the labels, when the PR:

- edits, deletes or renames an existing `baseline_vX.Y.Z.json`,
- changes or removes an entry already in `data/regression/MANIFEST.json`,
- leaves the current baseline at a lower version than on `development`.

To undo a refresh, record a new, higher version from the old behaviour.

## Commands

| Command | What it does |
| --- | --- |
| `python -m bench.regression show` | print the current baseline's scores, scorers and corpus hashes |
| `python -m bench.regression check` | run the regression set and compare with the current baseline (exit 0 pass, 1 differs, 2 no or edited baseline) |
| `python -m bench.regression record <X.Y.Z> --reason "..."` | save a new, higher baseline, which becomes the current one |
| `python -m bench.regression diff [OLD [NEW]]` | what changed between two baselines (default: the current one and the one before it) |
| `python -m bench.baseline_guard --base origin/development [--labels baseline-approved]` | run the approval check locally (exit 0 pass, 1 rejected, 2 could not run) |

On Windows PowerShell the commands are the same, run from the repo root with the
`.venv` active.

## Repository settings (admin)

- The `baseline-approved` label must exist (Issues → Labels → New label).
- `baseline-approval` becomes a required status check on `development` in branch
  protection. It can be selected there only after it has run once.
- Recommended: "Dismiss stale pull request approvals when new commits are pushed".

## Known limits

- The workflow runs on `pull_request`, which uses the PR's own copy of the workflow and
  of `bench/baseline_guard.py`. A PR that edits either one could weaken the check for
  itself, so a reviewer has to catch it.
- CI checks only that the label is present, not who added it. "Not the author" is a team
  rule.
- The check runs on PRs into `development` only. Release PRs into `production` carry
  changes that were already approved on `development`.
