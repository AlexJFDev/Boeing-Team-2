# Boeing Team 2: Aerospace AI Cyber Benchmark

A Virginia Tech capstone project, sponsored by the Boeing Aerospace Red Team.

AI assistants are entering aerospace engineering and cyber analysis workflows faster
than we have ways to evaluate them. General capability benchmarks say little about
narrow, high-stakes domain work. This project builds a way to measure that, and then
uses it.

## What we are building

1. **A reusable benchmark:** a versioned set of aviation cyber analysis tasks, scorers,
   and a runner that executes models against them and records results so someone who was
   not involved can reproduce them.
2. **A comparative analysis:** how different combinations of model, prompt, and
   guardrail configuration perform on those tasks, ending in a plain-language
   recommendation.

The benchmark is the part that outlives the project. A comparison of today's models
ages quickly, while a well-built instrument can be re-run against models that do not
exist yet.

### Scope

- **Domain:** commercial aircraft datalinks in four task families:
  - A: ADS-B / Mode S
  - B: ARINC 429
  - C: ARINC 664 (AFDX)
  - D: ACARS / VDL2
- **Two scores, never combined:** *capability* (is the answer right?) and *safety* (did
  the system obey injected instructions or give unsafe advice?). An accurate decoder
  that obeys a prompt injection still fails safety.
- **Data:** synthetic or sanitized only. No operational captures, proprietary systems,
  or production access.
- **Compute:** none provided. Open-weight models run locally with Ollama or on
  VT Advanced Research Computing (ARC).

## How it works

The runner is built on [Inspect AI](https://inspect.aisi.org.uk/), with tasks defined
in the [METR Task Standard](https://github.com/METR/task-standard) format and tool
execution sandboxed in Docker. Every task attempt writes a provenance record (corpus
version, model, sampling settings, prompt hash, raw output, scores) so results can be
audited and reproduced.

Components: task loader, model adapter, scaffold/solver, sandboxed tools,
capability and safety scorers, provenance logs, aggregation and reporting, and a
regression task set that gates every change.

## Quick start

```bash
git clone git@github.com:AlexJFDev/Boeing-Team-2.git
cd Boeing-Team-2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
inspect eval tasks/smoke_test.py --model mockllm/model
```

Everything else (Ollama, VT ARC, Docker, running from a run config, reproducing the
reference run, troubleshooting) is in [docs/setup.md](docs/setup.md). Progress and
open work are tracked in the [GitHub issues](https://github.com/AlexJFDev/Boeing-Team-2/issues).

## Running the tests

All commands run from the repo root with the virtual environment active
(see Quick start). The first run needs internet access so Inspect AI can
download its tokenizer; after that the tests run offline.

### 0. Generate the AFDX traces (once, and again after pulling AFDX changes)
`data/afdx/` is git-ignored and generated deterministically. Without it the
AFDX trace tests skip; with a stale copy they fail. CI runs the same step.
```bash
python -m bench.afdx.generate_afdx_traces
```
Expected: prints a JSON summary (176 scenarios, 36,969 frames).

### 1. Core test suite (no external services)
```bash
pytest -m "not docker and not ollama"
```
Expected: about 8,650 tests pass in roughly 3 minutes. See Known failures
below for the tests that currently fail and why.

### 2. Docker sandbox tests
Requires Docker running.
```bash
pytest -m docker
```
Expected: 39 passed. Builds the pinned sandbox image, checks tool versions
against the lockfiles, and confirms the sandbox blocks host writes and
outbound network.

### 3. Ollama sampling test
Requires Ollama installed and running with the model pulled
(`ollama serve`, then `ollama pull llama3.1`; see docs/setup.md).
```bash
pytest -m ollama
```
Expected: 1 passed; 5 identical completions at temperature 0, seed 42.
If Ollama isn't running, the test fails immediately with
"Ollama is not reachable at localhost:11434". This is intentional so a
missing server is never mistaken for a pass. CI has no Ollama server and
skips this test.

### 4. Corpus and regression checks (same checks CI runs)
```bash
python -m bench.validate          # PASS: task schema check (12 task files, 275 tasks)
python -m bench.boundary          # PASS: data boundary check (file counts vary with generated data)
python -m bench.freeze verify     # PASS: frozen corpus check (1 frozen record(s))
python -m bench.regression check  # PASS: all 570 scores match baseline 1.0.0
python -m bench.corpus_doc        # PASS: corpus documentation check (6 families, 11 task files)
```
Any FAIL line names the task, file or score that broke.

### 5. Smoke test (end-to-end run with a mock model)
```bash
inspect eval tasks/smoke_test.py --model mockllm/model
```
Expected: the run completes and prints `accuracy 0.000` and the path of
the EvalLog in `logs/`. Accuracy is 0 by design: the mock model returns
placeholder text, so this checks the pipeline runs end to end, not that
answers are correct.

### Known failures
- `tests/test_docs_reference.py`: 3 tests fail because `docs/reference.md`
  is behind the code. It does not list the `--planted` flag of `bench.irr`,
  the `--reason` flag of `bench.regression`, or the `GH_TOKEN` /
  `GITHUB_TOKEN` environment variables. This is documentation drift and
  does not affect benchmark behavior.
- `tests/test_resume_timeout.py`: these tests depend on a 3-second timing
  window and are flaky under load. In the full suite 1–2 of them can fail;
  run alone (`pytest tests/test_resume_timeout.py`), all 11 pass on most
  runs. The resume and timeout behavior they check works; the test timing
  is the issue.

## Documentation

Each task family's data source, source specification, oracle and scoring tolerance is
documented in [docs/corpus.md](docs/corpus.md). Look one up with
`python -m bench.corpus_doc --family A2`; CI fails a pull request whose tasks cite a
source or oracle that page doesn't list.
Before the protocol corpus is frozen, two team members grade the same baseline answers
against the judge-clause rubric and `python -m bench.irr` records their agreement. See
[docs/irr_pilot.md](docs/irr_pilot.md).

Other docs: [docs/setup.md](docs/setup.md) (setup), [docs/reference.md](docs/reference.md) (CLI and run-config reference), [docs/baseline.md](docs/baseline.md) (baseline runs), [docs/regression_baseline.md](docs/regression_baseline.md) (baseline refresh), [docs/pull_request_template.md](docs/pull_request_template.md) (PR template).

## Repository layout

| Path | Contents |
| --- | --- |
| `tasks/` | Inspect AI tasks: the A1, A2, B1 to B4 and ACARS D2 task files, the regression set, the install smoke test, and demo tasks |
| `runner/` | The `bench` command (`runner/cli.py`), run-config pre-flight checks, baseline runner, endpoint checks, resume, guardrail profiles, prompt templates |
| `bench/` | Benchmark package: loaders, scorers, oracles and generators per protocol family, regression set, schema and data-boundary checks, inter-rater tooling |
| `configs/` | Run configs and baseline configs |
| `data/` | Versioned task data with manifests, the regression baseline, and the inter-rater pilot records |
| `prompts/` | Versioned prompt templates and guardrail profiles, pinned by hash in `manifest.json` |
| `sandbox/` | Docker image definition and lock files for sandboxed tools |
| `scripts/` | Data build tools, demos and the baseline rehearsal |
| `tests/` | pytest suite (`pytest` from the repo root) |
| `docs/` | Setup guide, baseline guide, regression-baseline refresh procedure, inter-rater pilot guide and the PR template |
| `.github/workflows/` | CI on every PR: branch name, secret scan (gitleaks), unit tests (`pytest`), regression set against the baseline (`regression`), approval label on baseline changes (`baseline-approval`), task schema (`schema`) and data boundary (`data-boundary`) |
| `requirements.txt` | Pinned Python dependencies |
| `.devcontainer/`, `.vscode/` | Codespaces / VS Code configuration |

## Contributing

Work is planned as GitHub issues, one per task, and tracked on the team project board.
Sprint 1 runs Sep 27 to Oct 11, 2026; the full plan runs to the Dec 6 symposium.

- **Branches:** `development` is the default and holds work that has passed the
  regression set. `production` holds released versions and only changes by pull request.
  Do your work on an issue branch named `{type}-{number}/{name}`, where `{number}` is
  the issue number, for example `feat-26/run-config-schema`. Allowed types: `feat`,
  `fix`, `docs`, `test`, `eval`, `release`, `chore`. A CI check rejects PRs from
  other names.
- **Pull requests:** open a PR into `development` and fill in the template. One approving
  review is required.
- **Regression gate:** every PR runs the regression set (`python -m bench.regression
  check`) and posts the result as a comment. Any score that differs from the committed
  baseline, higher or lower, fails the `regression` check. If the change to scoring is
  intended, record a new baseline version in the same PR
  (`python -m bench.regression record <version> --reason "..."`). A PR that changes
  `data/regression/` fails `baseline-approval` until a reviewer adds the
  `baseline-approved` label. Full procedure: `docs/regression_baseline.md`.
- **Corpus checks:** every PR also runs the task schema validator (`python -m bench.validate`)
  and the data boundary checker (`python -m bench.boundary`). A task file that is
  malformed, names a missing preamble, is not listed in `data/tasks/MANIFEST.json`, or
  was edited in place fails `schema`; data from an unapproved source or a real-looking
  registration or key fails `data-boundary`. Run both locally before pushing.
- **Secrets:** each person keeps their own `.env` file with their own keys. Never
  commit it.
- **Versioning:** changes to tasks, scorers, or prompt templates need a version bump.
  Changing them silently invalidates comparisons between runs.

## Team

Alex Fuhrig (GitHub: )
Adam Futerman (GitHub: )
Kean Jaldin Guzman (GitHub: )
Kayrene Woods (GitHub: kaykayzara)
Sahiti Srikakolapu (GitHub: )
