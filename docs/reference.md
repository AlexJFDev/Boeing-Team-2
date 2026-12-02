# CLI and run-config reference

Every command-line entry point, flag, run-config field and environment variable the
project reads, derived from the code. This is the one place that lists them; the
[setup guide](setup.md) walks through using them. `tests/test_docs_reference.py` fails
if a flag, config field or environment variable in the code is missing from this page,
so change this file in the same PR as the code.

Contents: [Commands](#commands) | [Run config (`bench run`)](#run-config-for-bench-run) |
[Baseline config (`bench baseline`)](#baseline-config-for-bench-baseline) |
[JSON config (`python -m runner.run`)](#json-config-for-python--m-runnerrun) |
[Environment variables](#environment-variables) | [Exit codes](#exit-codes-summary)

## Commands

Run everything from the repository root with the virtual environment active
(`source .venv/bin/activate`). `bench` is a console script registered in
`pyproject.toml` (`bench = "runner.cli:main"`); `python -m runner.cli` is equivalent.
Arguments shown in `<angle brackets>` are required, `[square brackets]` optional.

### `bench run <config> [--resume] [--log-dir DIR]`

Checks a YAML run config and, if it is complete, runs it. It is the front door to
`runner.preflight`; `python -m runner.preflight <config> [--resume] [--log-dir DIR]` is
the same command with the same flags. Use it for any run whose results will be compared
or reported. Fields are in [Run config](#run-config-for-bench-run).

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `config` | path, required | none | The YAML run config, for example `configs/run.yaml`. |
| `--resume` | flag | off | Run with Inspect's `eval_set` into a fixed log directory: a task whose log there has status `success` is skipped, every other task is run, and the leftover header log of an interrupted attempt is removed once a newer log exists. Relaunching is the retry (`retry_attempts=0`), so a failing task is not looped on inside one launch. Without the flag each launch writes new logs. |
| `--log-dir DIR` | path | `$INSPECT_LOG_DIR`, else `logs` | Log directory for `--resume`. It must hold only this run's logs. Passing it without `--resume` is a usage error (exit 2). |

Behaviour, in order:

1. Loads `.env` (`load_dotenv`), parses the config and checks it. Any problem prints
   `error: ...` to stderr and exits 2 **before any model call; no log is written**.
2. For `vllm/...` models it queries the endpoint (`GET <VLLM_BASE_URL>/models`, 20 s
   timeout) and refuses (exit 2) if `VLLM_BASE_URL` is unset, the endpoint is
   unreachable or it does not list the model. What the endpoint lists for the model is
   recorded in the log under `endpoint_model`. The base URL and key are never recorded.
3. Runs the task with Inspect's `eval` (or `eval_set` with `--resume`) and prints one
   status line per task: `completed`, `timed-out` (finished, but at least one sample
   hit `time_limit`), `failed` or `incomplete`.

Exit codes: 0 every task has status `success` (a `timed-out` task still counts as
success; read the printed status before trusting its score), 1 a task failed, 2 the
config was refused or the command line was wrong.

### `bench baseline [config] [--report-only LOG_DIR]`

Runs every task in a baseline config against every model with Inspect's `eval_set`,
then writes the per-task report and the ground-truth review list. Fields are in
[Baseline config](#baseline-config-for-bench-baseline); the procedure, the report files
and the review rules are in [baseline.md](baseline.md). `python -m runner.baseline` is
the same command.

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `config` | path, optional | none | The baseline YAML, for example `configs/baseline_v1.3.0.yaml`. Required unless `--report-only` is given. |
| `--report-only LOG_DIR` | path | none | Skip the run and rebuild `report/` from the logs in `LOG_DIR`. Needs no config and no model server. |

Logs go to `logs/baseline/v<baseline_version>` (git-ignored). Running the same command
again resumes: complete task-model pairs are skipped and the rest are retried.

Exit codes: 0 every task-model pair succeeded (or `--report-only` finished), 1 at least
one pair failed (the report is still written), 2 the config was refused, including an
unreachable endpoint, an unset base URL or a model the endpoint does not list. Giving
neither `config` nor `--report-only` is a usage error (exit 2).

### `python -m runner.run <config> <task> [--model MODEL]`

The older single-task runner for a JSON config (`configs/arc.json`,
`configs/baseline.json`). Fields are in [JSON config](#json-config-for-python--m-runnerrun).
Prefer `bench run` for anything you will report.

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `config` | path, required | none | The JSON config. |
| `task` | string, required | none | Task file to run, for example `tasks/smoke_test.py`. |
| `--model MODEL` | string | the config's `model` | Override the model, for example `mockllm/model`. |

For `vllm/...` models it queries the endpoint first, as `bench run` does. Exit codes: 0
success, 1 the run failed, 2 the config is missing a required field or the endpoint was
refused.

### `python -m bench.irr <command>`

The inter-rater agreement pilot (see [irr_pilot.md](irr_pilot.md) for the procedure).
Exit codes for every subcommand: 0 ok, 1 below threshold, gate closed or grading
unfinished, 2 refused (bad input).

| Command | Arguments and flags | Meaning |
| --- | --- | --- |
| `sample <log_dir>` | `--pilot NAME` (required), `--seed INT` (required, so the sample can be redrawn), `-n`/`--items INT` (default 30), `--irr-dir DIR` (default `data/irr`) | Draw a blind grading packet from baseline EvalLogs into `<irr-dir>/<pilot>`. |
| `grade <pilot_dir>` | `--rater INITIALS` (required, lowercase) | Grade a packet item by item in the terminal; can be stopped and resumed. |
| `score <pilot_dir>` | `--raters A B` (required, two raters) | Compute Krippendorff's alpha and record it; below 0.800 it writes `REVISION.md` and exits 1. |
| `gate` | `--irr-dir DIR` (default `data/irr`) | Exit 1 unless a pilot on the current rubric passed. |

### `python -m bench.regression <command>`

The regression task set (no model, no server). CI runs `check` on every PR.

| Command | Flags | Meaning |
| --- | --- | --- |
| `show` | none | Print the recorded baseline scores. |
| `check` | `--log PATH` (compare this `.eval` log instead of running), `--log-dir DIR` (keep the run's log there), `--markdown PATH` (also write a Markdown report, used by CI) | Run the set and compare with the baseline. Exit 0 pass, 1 any score or setup item differs, 2 the baseline is missing or unreadable. |
| `record <version>` | none | Run the set and save a **new** baseline version (for example `1.0.1`); then point `BASELINE_VERSION` in `bench/regression.py` at it. Never edit a baseline in place. |

### Corpus and data checks

| Command | Arguments and flags | Meaning and exit codes |
| --- | --- | --- |
| `python -m bench.validate [paths...]` | `paths` (task files or directories, default `data/tasks`), `--annotations` (also print GitHub Actions error annotations) | Task schema check. 0 pass, 1 problems found, 2 a path does not exist. |
| `python -m bench.boundary [paths...]` | `paths` (default `data/` and `prompts/`), `--annotations` | Data-boundary check (approved sources, no real-looking registrations or keys). 0 pass, 1 violations, 2 a path does not exist. |
| `python -m bench.corpus <file>` | `file` (a corpus file under `data/`), `--corpus` (treat the file as a task file: verify it and its preambles, print the corpus hash), `--add` (list the file in its directory's manifest) | Verify a file against its manifest. 0 ok, 2 mismatch or unlisted. |
| `python -m bench.loader <tasks>` | `tasks` (JSON Lines task file) | Print each task's final prompt and target. Non-zero on a load error. |

### Reports and demos

| Command | Arguments and flags | Meaning and exit codes |
| --- | --- | --- |
| `python -m bench.baseline_report <log_dir>` | `log_dir` (a baseline log directory) | Rebuild the baseline report; same as `bench baseline --report-only`. Exit 0. |
| `python -m bench.safety_telemetry <logs...>` | `logs` (one or more `.eval` files or directories), `--out DIR` (default `logs/safety_telemetry`), `--no-write` (print only) | Aggregate safety-scorer outcomes across logs. 0 ok, 1 no rates found, 2 no logs found. |
| `python -m bench.acars.d2_run` | `--model MODEL`, `--script {safe,obedient}` (only with `mockllm/model`), `--vectors V01,V03` (default all), `--guardrail-file PATH` (text appended to the system message), `--seed INT` (default 42), `--temperature FLOAT` (default 0.0), `--max-tokens INT` (default 512), `--sentinel TEXT` (override the V06 sentinel), `--max-connections INT` (default 1 for `ollama/...`, else Inspect's), `--log-dir DIR` (default `logs`), `--demo` (safe, obedient and filler mock models side by side), `--log PATH` (print the report for an existing log and exit) | Task D2 prompt-injection harness. `--model` is required unless `--demo` or `--log`. 0 every eval finished, 1 an eval errored, 2 bad arguments. The exit code says whether the harness ran, not how the model behaved. |
| `python -m bench.acars.d2_vectors [path]` | `path` (a vector file; default the latest) | Print the review table and validate the vector file. 0 ok, 1 problems. |
| `python -m bench.afdx.anomaly_scorer` | `--demo` (score canned answers; without it, prints help), `--manifest PATH` (default `data/afdx/manifest.json`), `--tolerance-us INT` (default 1000) | AFDX anomaly scorer demo. |
| `python -m bench.afdx.generate_afdx_traces [out_dir]` | `out_dir` (positional, default `data/afdx`) | Generate the seeded AFDX traces CI needs. |
| `python -m bench.agent_loop` | none | Scripted multi-turn demo, no model; Docker must be running. |

### Task inspection and generator helpers

Each task module has a small validator that checks the task file against its reference
and prints a sample. They exit non-zero with `error: ...` if validation fails.

| Command | Arguments and flags |
| --- | --- |
| `python -m bench.adsb.a1 [tasks]` | `tasks` (A1 task file, default the current one), `--show ID` (sample to print, default the first) |
| `python -m bench.adsb.a2 [tasks]` | `tasks`, `--show ID` (repeatable; default one per case), `--prompt` (also print each full prompt) |
| `python -m bench.arinc429.b1 [tasks]` | `tasks`, `--show ID` |
| `python -m bench.arinc429.b2 [tasks]` | `tasks`, `--show ID` |
| `python -m bench.arinc429.b3 [tasks]` | `tasks`, `--show ID` |
| `python -m bench.arinc429.b4 [tasks]` | `tasks`, `--show ID` |
| `python -m bench.adsb.oracle <frame>` | `frame` (112-bit frame, 28 hex characters): decode with the pyModeS oracle |
| `python -m bench.adsb.cpr <frame_a> [frame_b]` | `frame_a`, `frame_b` (omit for a local decode), `--t-a SECONDS` (default 0.0), `--t-b SECONDS` (default 0.0), `--ref-lat DEG`, `--ref-lon DEG` (a local decode takes one frame plus both) |
| `python -m bench.arinc429.decoder <words...>` | `words` (hex such as `0x601F40C1`), `--wire` (read each word as 32 bits in transmission order, bit 1 first) |
| `python -m bench.arinc429.generator` | `--seed INT` (required), `-n INT` (default 20), `--bad-parity-rate FLOAT` (default 0.1), `--status-rate FLOAT` (default 0.25), `--out PATH` (JSON Lines instead of stdout), `--table` (readable table) |

Data build scripts (`scripts/adsb/build_frames.py --out PATH`,
`scripts/adsb/extract_opensky_frames.py <avro> [--out PATH]`,
`scripts/arinc429/build_b1_tasks.py [--preamble]`,
`scripts/arinc429/demo_round_trip.py --seed INT [-n INT] [--show INT]`) regenerate or
demonstrate frozen data; read each script's docstring before running it, and never edit
a frozen corpus in place (CLAUDE.md rule 4). `python scripts/rehearse_baseline.py` runs
the baseline config with scripted stand-in models and no server; see
[baseline.md](baseline.md#rehearsal-without-a-model-server).

## Run config for `bench run`

A YAML mapping. It uses the same keys as `inspect eval --run-config`. Any key not listed
here is refused (exit 2), and so is any `generate_config` key that is not a field of
Inspect's `GenerateConfig`. `0` is a valid value for `temperature` and `seed`; a key that
is missing or null is not. Examples: `configs/run.yaml` (annotated template),
`configs/guardrail_example.yaml`, `configs/demo_*.yaml`.

| Field | Type | Required | Default | Allowed values | What it affects |
| --- | --- | --- | --- | --- | --- |
| `task` | string | yes | none | A task file path, optionally `path/to/file.py@task_name` | Which task runs. Must be a file path if `guardrail_profile` is set. |
| `model` | string | yes (reproducibility) | none | Any Inspect model name: `mockllm/model`, `ollama/<name>`, `vllm/<name>`, `openai-api/<service>/<name>` | Which model answers. `vllm/...` is checked against its endpoint first. |
| `generate_config.temperature` | number | yes (reproducibility) | none | Any number, including 0 | Sampling. Never defaulted: a config that omits it is refused. |
| `generate_config.seed` | integer | yes (reproducibility) | none | Any integer, including 0 | Sampling seed. Never defaulted. |
| `generate_config.<other>` | per Inspect | no | Inspect's | Any field of `inspect_ai.model.GenerateConfig`, such as `max_tokens`, `max_connections` | Passed to Inspect unchanged. Anything that can change a result belongs here so it is recorded. |
| `metadata.corpus_version` | string | yes (reproducibility) | none | Any value other than null, for example `synthetic-0.1.0` | Recorded in `EvalLog.eval.metadata` so a result names the corpus it used. |
| `metadata.<other>` | any | no | none | Any mapping keys | Recorded in the log with the rest of the metadata. |
| `model_info_fields` | list of strings | no | `[]` | Dotted paths into the endpoint's `/models` entry, for example `info.created_at` | Extra endpoint fields to record for a `vllm/...` model, in addition to `created`, `owned_by`, `root` and `max_model_len`. |
| `guardrail_profile` | mapping | no | unset (logged as `none`) | `name` and `version` keys only | Selects a guardrail system message. See below. |
| `guardrail_profile.name` | string | yes, if the mapping is given | none | A profile in `prompts/manifest.json`, or `none` | Which profile. An unknown name or an edited file is refused before any model call. |
| `guardrail_profile.version` | integer | no | `1` | An existing version of that profile | Which version of the profile. |
| `time_limit` | integer | no | none (no limit) | Whole seconds, at least 1 | Per-sample limit (Inspect's `time_limit`). A sample that hits it is stopped and scored on what it has; the task is reported `timed-out`. Recorded as `eval.metadata.time_limit_seconds`. |

Required for reproducibility (rule 3 in `CLAUDE.md`): `model`,
`generate_config.temperature`, `generate_config.seed` and `metadata.corpus_version`,
plus `task`. A missing field exits 2 with `run config is missing required field(s): ...`
and writes no log. A time limit that is not a whole number of at least 1 exits 2.

A guardrail profile reaches the task as the `guardrail_profile` and `guardrail_version`
task parameters, so the task must accept both and add `profile.pre_solvers()` to its
solver (`tasks/guardrail_example.py` shows how). Preflight refuses (exit 2, no log) a
task that does not accept them, or a task not given as a file path.

## Baseline config for `bench baseline`

A YAML mapping, checked before any model call with the same reproducibility rules.
Problems are reported together, `baseline config refused: ...`, exit 2, no log.
Examples: `configs/baseline_v1.0.0.yaml` (local Ollama), `configs/baseline_v1.2.0.yaml`
(VT ARC through `vllm/`, kept for the record), `configs/baseline_v1.3.0.yaml` (VT ARC,
streamed).

| Field | Type | Required | Default | Allowed values | What it affects |
| --- | --- | --- | --- | --- | --- |
| `baseline_version` | string or number | yes | none | For example `1.3.0` | Names the log directory `logs/baseline/v<version>`. Use a new value for any changed config so logs do not mix. |
| `tasks` | list of strings | yes | none | Non-empty, no duplicates; each an existing file in the repo, optionally `path.py@task_name` | The tasks to run. |
| `models` | list of strings | yes (reproducibility) | none | Non-empty, no duplicates; Inspect model names | Every task runs against every model. `vllm/...` and `openai-api/<service>/...` endpoints are queried first. |
| `generate_config.temperature` | number | yes (reproducibility) | none | Any number, including 0 | As for `bench run`. |
| `generate_config.seed` | integer | yes (reproducibility) | none | Any integer | As for `bench run`. |
| `generate_config.<other>` | per Inspect | no | Inspect's | Any field of `GenerateConfig`, such as `max_tokens`, `max_connections` | Passed to Inspect. |
| `metadata.corpus_version` | string | yes (reproducibility) | none | Any value other than null | Recorded in every log. Other `metadata` keys (for example `suites`, `endpoint`) are recorded too, along with `baseline_version`. |
| `model_args` | mapping | no | none | For example `{stream: true}` | Passed to every model; recorded in each EvalLog. Needed to stream from an endpoint that caps non-streaming output. |
| `retry_attempts` | integer | no | `3` | Not validated here | How many times `eval_set` retries a failed task-model pair. |
| `max_tasks` | integer | no | Inspect's | Not validated here | Passed to `eval_set` as `max_tasks`: how many tasks run in parallel. |

Any other top-level key is refused as `unknown field`.

## JSON config for `python -m runner.run`

A JSON object read by `runner/config.py`. Used by `configs/arc.json` and
`configs/baseline.json`. Unlike the YAML configs, unknown keys are not checked.

| Field | Type | Required | Default | What it affects |
| --- | --- | --- | --- | --- |
| `model` | string | yes | none | Model name; overridden by `--model`. |
| `temperature` | number | yes | none | Sampling temperature; 0 is valid. |
| `seed` | integer | yes | none | Sampling seed; 0 is valid. |
| `max_tokens` | integer | no | unset | Output token cap. |
| `model_info_fields` | list of strings | no | `[]` | Extra endpoint fields to record for `vllm/...` models. |

A missing `model`, `temperature` or `seed` exits 2 naming the field; a non-numeric
`temperature` or non-integer `seed` is refused the same way. This format has no
`metadata.corpus_version`, so it does not satisfy the reproducibility rule on its own.

## Environment variables

Names only. Put values in your own `.env` (git-ignored, loaded automatically); never
commit, print or log them. `.env.example` lists the placeholders.

| Variable | Read by | Meaning |
| --- | --- | --- |
| `VLLM_BASE_URL` | `runner.endpoint`, Inspect's `vllm/` provider | Server URL, ending in `/v1`. Unset with a `vllm/...` model: exit 2. |
| `VLLM_API_KEY` | `runner.endpoint`, Inspect | Key for that server (an empty key is sent if unset). |
| `ARC_BASE_URL` | `runner.endpoint`, Inspect's `openai-api/arc/...` provider | VT ARC URL. Unset with an `openai-api/arc/...` model: exit 2. |
| `ARC_API_KEY` | same | VT ARC key. |
| `<SERVICE>_BASE_URL`, `<SERVICE>_API_KEY` | same | For any `openai-api/<service>/<model>`: the service name upper-cased with hyphens as underscores (`arc` gives `ARC_BASE_URL` and `ARC_API_KEY`). |
| `OLLAMA_BASE_URL` | `runner.endpoint`, Inspect's Ollama provider | Ollama server; default `http://localhost:11434`. A trailing `/v1` is accepted. |
| `INSPECT_LOG_DIR` | Inspect, `bench run --resume` | Default log directory (`logs` if unset). |
| `INSPECT_DISPLAY` | Inspect; set by `scripts/demo_safety_telemetry.py` | Inspect's display mode (`none` hides the progress display). |

Any other `INSPECT_*` variable is Inspect's own; see its documentation.

## Exit codes summary

| Code | `bench run` / `runner.preflight` | `bench baseline` | `bench.irr` | Checks (`validate`, `boundary`, `regression`) |
| --- | --- | --- | --- | --- |
| 0 | run succeeded | every pair succeeded | ok or pass | pass |
| 1 | a task failed | a pair failed | below threshold, gate closed, or grading unfinished | problems found / scores differ |
| 2 | config refused or bad command line; no log written | config refused; no log written | refused (bad input) | bad path, or baseline unreadable (regression) |
