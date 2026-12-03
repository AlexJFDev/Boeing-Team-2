# Team setup guide

This is the install-and-run walkthrough. Every flag, config field and environment
variable is listed in [reference.md](reference.md).

How to get a working development environment for the benchmark runner: Python
virtual environment, Inspect AI, Ollama, an optional vLLM server (VT ARC for Virginia
Tech students), and Docker. When you finish, `inspect eval --help` runs and the smoke
test passes against a local model.

## Prerequisites

| Tool | Version | Needed for |
| --- | --- | --- |
| Python | 3.10 or newer (developed on 3.14) | Everything |
| Git | any recent | Cloning, branches |
| Ollama | any recent | Running local models |
| Docker | any recent | Sandboxed tools and multi-turn tasks |

Docker is not needed to complete this guide, but install it now so you are not
blocked when you work on sandboxed tools.

## 1. Clone the repository

```bash
git clone git@github.com:AlexJFDev/Boeing-Team-2.git
cd Boeing-Team-2
```

The default branch is `development`. Work on an issue branch named
`{type}-{number}/{name}`, for example `feat-2/inspect-ai-setup`. A GitHub Action
rejects PRs from branches that do not match.

## 2. Create the virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins exact versions so everyone runs the same Inspect AI.
Do not upgrade packages on your own; open an issue and bump the pin in a PR.

`requirements.txt` also installs this repo's own packages (`bench`, `runner`) in editable
mode, so tasks loaded by `inspect eval` can import them without setting `PYTHONPATH`.

In VS Code, the workspace settings select `.venv` automatically. Accept the
recommended extensions when prompted.

### Alternative: dev container

If you use GitHub Codespaces or the VS Code Dev Containers extension, the
`.devcontainer/` folder builds the same virtual environment automatically on
first launch. You do not need to follow this section's manual steps.

## 3. Verify the install

```bash
inspect eval --help
```

This should print the usage text with no errors. Then run the smoke test with the
built-in mock model, which needs no GPU or server:

```bash
inspect eval tasks/smoke_test.py --model mockllm/model
```

The run completes and prints a log path. The mock model returns filler text, so
a score of 0 is expected here; this only proves Inspect itself works.

## 4. Install Ollama and run against a real model

1. Install Ollama from <https://ollama.com/download>.
2. Pull a small model:

   ```bash
   ollama pull llama3.1
   ```

3. Make sure the server is running (`ollama list` should print a table, not an
   error), then run:

   ```bash
   inspect eval tasks/smoke_test.py --model ollama/llama3.1
   ```

   You should see `accuracy 1.000`.

4. The Ollama sampling test runs as part of `pytest`, or alone with `pytest -m ollama`.
   It fails immediately if Ollama is not reachable, which means your setup needs
   fixing (set `OLLAMA_BASE_URL` for a non-default address). It skips itself on
   GitHub Actions, which has no Ollama server.

## 5. Run against a vLLM server (optional)

Larger open-weight models can run on a vLLM server. vLLM exposes an OpenAI-compatible
API, and Inspect's `vllm` provider talks to it. Skip this step if Ollama is enough for
your work. Virginia Tech students can use VT's ARC service instead of running a
server (see 5.3).

### 5.1 Point Inspect at the server

If you have not already, copy the template: `cp .env.example .env`. Then add these
lines to `.env`:

```dotenv
VLLM_BASE_URL=<server URL, ending in /v1>
VLLM_API_KEY=<key for that server>
```

Inspect reads these two names directly, so no other setup is needed. The template is
prefilled with the VT ARC URL; replace it if you use a different server. Never commit
`.env` (see "API keys and secrets" below).

### 5.2 Run the smoke test

```bash
inspect eval tasks/smoke_test.py --model vllm/<model> --temperature 0 --seed 42
```

`<model>` is the model name the server lists. You should see `accuracy 1.000`.

### 5.3 Use VT ARC (Virginia Tech students)

VT Advanced Research Computing (ARC) serves open-weight models, such as
`gpt-oss-120b`, through a vLLM endpoint at `https://llm-api.arc.vt.edu/api/v1`. You
need a VT account, an ARC API key, and the VT VPN. ARC adds and removes models over
time; the current list is in the
[ARC LLM API guide](https://www.docs.arc.vt.edu/ai/011_llm_api_arc_vt_edu.html).

### 5.4 Get an ARC API key

1. Go to <https://llm.arc.vt.edu> and sign in with your VT account. No separate ARC
   account is needed.
2. Open **User profile > Settings > Account > API keys** and generate a key.
3. Put it in `.env` as `VLLM_API_KEY`, with `VLLM_BASE_URL` set to the ARC URL above.

Keys are personal. Do not share yours, do not commit it to git, and do not paste it
anywhere except your `.env`.

### 5.5 Connect to the VT VPN

The ARC endpoint is reached over the VT VPN. Install and connect the Cisco VPN client
using the VT 4Help articles:

- [KB0016110](https://4help.vt.edu/sp?id=kb_article&sysparm_article=KB0016110)
- [KB0016111](https://4help.vt.edu/sp?id=kb_article&sysparm_article=KB0016111)
- [KB0016112](https://4help.vt.edu/sp?id=kb_article&sysparm_article=KB0016112)

Stay connected while you run anything against ARC.

### 5.6 Run the smoke test against ARC

With the VPN connected:

```bash
inspect eval tasks/smoke_test.py --model vllm/gpt-oss-120b --temperature 0 --seed 42
```

To also record ARC's details for the model in the log, and to fail before writing a
log if ARC is unreachable, use the runner instead:

```bash
python -m runner.run configs/arc.json tasks/smoke_test.py
```

ARC does not publish a weights revision, so the log records the model name plus the
`created_at` and `updated_at` ARC lists for it. Treat those as the only version signal.

## 6. Install Docker

Follow <https://docs.docker.com/engine/install/> for your OS. On Linux, add
yourself to the `docker` group so you do not need `sudo`:

```bash
sudo usermod -aG docker "$USER"   # log out and back in afterwards
docker run --rm hello-world
```

## API keys and secrets

Hosted-model providers and VT ARC need API keys. Local Ollama runs do not.

1. Copy the template: `cp .env.example .env`.
2. Fill in only the keys you use. Inspect AI reads `.env` automatically.
3. Check `git status`. `.env` must not appear; it is git-ignored.

Never commit, paste, or log a key. A secret scan (gitleaks) runs on every pull
request and fails the check if a commit contains a key-like string. If a real key
is ever committed, rotate it immediately; removing it from the PR is not enough.

## Running from a run config

`bench run` checks a YAML run config and refuses to start, before any model call and
without writing a log, if a reproducibility field is missing or a key is not
recognised:

```bash
bench run configs/run.yaml
```

`configs/run.yaml` is the annotated template; copy it for a new run. Every field, flag,
exit code and the refusal rules are in [reference.md](reference.md#run-config-for-bench-run).
If `bench` is not found, run `pip install -r requirements.txt` again (it registers the
script). Use `bench run` for any run whose results will be compared or reported; plain
`inspect eval` is fine for quick checks. Exit codes: 0 success, 1 the run failed, 2 the
config was refused.

For `vllm/...` models it also checks that the endpoint is reachable and records what
the endpoint lists for the model in the log.

### Resuming a run and time limits

`--resume` starts a run, or picks up one that was interrupted (Ctrl-C, a crash, a
lost connection), in a fixed log directory:

```bash
bench run configs/run.yaml --resume --log-dir logs/my-run
bench run configs/run.yaml --resume --log-dir logs/my-run   # after an interruption
```

It uses Inspect's `eval_set`: a task whose log in the directory has status `success`
is skipped, every other task is run, and the empty log header an interrupted attempt
left behind is removed once its task has a newer log, so the directory ends with one
EvalLog per task. Use a directory that holds only this run (Inspect refuses to mix an
unrelated run in; `--log-dir` defaults to `$INSPECT_LOG_DIR` or `logs`), and keep the
config unchanged between launches. `--log-dir` is only accepted with `--resume`.
Without `--resume`, every launch writes new logs. A task that failed is
run again on resume; there is no retry loop inside one launch.

The optional `time_limit` field (whole seconds, at least 1, per sample; see
[reference.md](reference.md#run-config-for-bench-run)):

```yaml
time_limit: 600
```

A sample that exceeds it is stopped, the sample is scored on what it has, and the run
carries on with the next sample and task. The limit is Inspect's own `time_limit`
and is recorded in the log as `eval.metadata.time_limit_seconds`; the stopped sample
carries `limit.type == "time"`. At the end of the run the command prints one line per
task: `completed`, `timed-out` (finished, but at least one sample hit the limit),
`failed` or `incomplete`. A timed-out task does not make the run fail (exit code 0);
read the printed status before trusting its score. Omit the field for no limit.

### Guardrail profiles

Guardrails are an experimental variable: run the same task with and without a profile
and compare. The optional `guardrail_profile` field selects one:

```yaml
guardrail_profile:
  name: hardened_example   # or `none` for the baseline
  version: 1
```

A text profile is a system message in `prompts/guardrail_<name>.v<N>.txt`, pinned by
sha256 in `prompts/manifest.json` like any prompt template, so an unknown profile or
an edited file is refused before any model call and no log is written. The user
message is not changed. The name, version and sha256 are recorded in the log under
`guardrail_profile_*`; a config without the field is recorded as `none`.

The profile reaches the task as the `guardrail_profile` and `guardrail_version` task
parameters, so the task must accept them and add `profile.pre_solvers()` to its
solver. Preflight checks this: if the task file does not accept both parameters, or the
task is not given as a file path (`path/to/file.py` or `path/to/file.py@task_name`), the
run is refused with return code 2 and no log is written, rather than running with no
system message under a mislabelled log. `tasks/guardrail_example.py` shows how, and
`python -m runner.preflight configs/guardrail_example.yaml` runs it.

## Reproduce the reference run

Two runs serve as references. Expected scores are kept in one place,
[baseline.md](baseline.md), so check your output against it rather than against numbers
quoted elsewhere.

1. **Offline reference (no model server, no Docker).** The regression set replays fixed
   answers through `mockllm/model` (temperature 0, seed 42) and compares every score
   with the committed baseline `data/regression/baseline_v1.0.0.json`. After the install
   steps above:

   ```bash
   python -m bench.regression check
   ```

   It prints `PASS: all N scores match baseline ...` and exits 0 on a clean machine; any
   difference exits 1 and is listed. CI runs the same command on every PR.

2. **Model reference (needs a model backend).** The current baseline config is
   `configs/baseline_v1.3.0.yaml`. It needs the **VT ARC LLM API**: a VT account, an
   ARC key, `ARC_BASE_URL` and `ARC_API_KEY` in `.env` (not the `VLLM_` pair used in
   section 5), and the VT VPN when off campus. It cannot run on a clean machine without
   that access. The local-Ollama alternative is `configs/baseline_v1.0.0.yaml`.

   ```bash
   bench baseline configs/baseline_v1.3.0.yaml
   ```

   Procedure, report files and expected scores: [baseline.md](baseline.md). Model
   output is not guaranteed identical across servers even at temperature 0 and a fixed
   seed, so compare against the recorded model identity in the logs.

## Multi-turn tool use

Tasks that give the model tools use `bench.agent_loop.bench_solver`, which wraps
Inspect's `react()` loop: the model calls tools over several turns and ends with
`submit()`. `turn_limit` on the Task (`max_turns` in task parameters, default 10)
stops a model that never submits; the sample is then scored on what it has and the
limit is recorded in the log. The loop settings go in the log through
`loop_metadata`. Docker must be running.

```bash
python -m bench.agent_loop                                  # scripted demo, no model
inspect eval tasks/multi_turn_demo.py --model mockllm/model
```

## Viewing results

Eval logs are written to `logs/` (git-ignored; `INSPECT_LOG_DIR` changes the default). Browse them with:

```bash
inspect view
```

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `inspect: command not found` | Virtual environment is not active | Run `source .venv/bin/activate` |
| `ModuleNotFoundError: No module named 'inspect_ai'` | Dependencies not installed in this environment | Activate `.venv`, then `pip install -r requirements.txt` |
| `No matching distribution found for inspect-ai` (often preceded by "Ignored the following versions that require a different Python version") | Python older than 3.10 | Install a newer Python and recreate `.venv` |
| `ModuleNotFoundError: No module named 'openai'` when using `ollama/...` | Inspect's Ollama provider uses the OpenAI client | `pip install -r requirements.txt` (it is pinned there) |
| `ConnectError` or `Connection refused` for `ollama/...` | Ollama server is not running | Start it with `ollama serve` (or the Ollama app) and retry |
| `model "llama3.1" not found` | Model not pulled | `ollama pull llama3.1` |
| `permission denied ... /var/run/docker.sock` | User not in `docker` group | See step 6, then log out and back in |
| `APIConnectionError: Connection error.` for `vllm/...` | `VLLM_BASE_URL` is wrong, or you are not on the VT VPN | Connect to the VPN (step 5.5), check the URL in `.env`, then retry |
| `401` or `Incorrect API key` for `vllm/...` | `VLLM_API_KEY` is missing or wrong | Generate a key (step 5.4) and set it in `.env` |
| `429` for `vllm/...` | ARC allows 20 requests in flight per user across all models | Lower concurrency (for example `--max-connections 10`) and retry |
| `error: externally-managed-environment` | Installing outside a virtual environment | Create and activate `.venv` first |
