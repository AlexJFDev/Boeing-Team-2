import json
import os
import socket
from urllib.parse import urlparse

import pytest
from inspect_ai import eval as inspect_eval

from runner.config import RunConfigError, load_run_config, parse_run_config
from runner.run import main

TASK = "tasks/smoke_test.py"


def _write(tmp_path, data):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(data))
    return p


@pytest.mark.parametrize("missing", ["temperature", "seed"])
def test_missing_field_is_refused_and_named(missing):
    data = {"model": "mockllm/model", "temperature": 0, "seed": 42}
    del data[missing]
    with pytest.raises(RunConfigError, match=missing):
        parse_run_config(data)


def test_runner_refuses_to_start_without_seed(tmp_path, capsys):
    cfg = _write(tmp_path, {"model": "mockllm/model", "temperature": 0})
    assert main([str(cfg), TASK]) == 2
    assert "seed" in capsys.readouterr().err


def test_baseline_config_loads():
    cfg = load_run_config("configs/baseline.json")
    assert (cfg.temperature, cfg.seed) == (0.0, 42)


def test_settings_recorded_in_evallog(tmp_path):
    cfg = load_run_config("configs/baseline.json")
    [log] = inspect_eval(
        TASK,
        model="mockllm/model",
        temperature=cfg.temperature,
        seed=cfg.seed,
        log_dir=str(tmp_path),
    )
    assert log.eval.model_generate_config.temperature == 0
    assert log.eval.model_generate_config.seed == 42


def test_mockllm_five_identical_completions(tmp_path):
    cfg = load_run_config("configs/baseline.json")
    [log] = inspect_eval(
        TASK,
        model="mockllm/model",
        temperature=cfg.temperature,
        seed=cfg.seed,
        epochs=5,
        log_dir=str(tmp_path),
    )
    outputs = [s.output.completion for s in log.samples]
    assert len(outputs) == 5 and len(set(outputs)) == 1


def _require_ollama(timeout: float = 2.0) -> None:
    """Fail fast locally, skip on GitHub Actions, when Ollama is unreachable.

    CI has no Ollama server and cannot get one, so there the test can never pass and
    a failure would only be noise. Locally an unreachable daemon means your setup is
    broken, so it must fail rather than skip silently.
    """
    base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    u = urlparse(base if "//" in base else f"//{base}")
    host, port = u.hostname or "localhost", u.port or 11434
    try:
        socket.create_connection((host, port), timeout=timeout).close()
    except OSError as e:
        msg = (
            f"Ollama is not reachable at {host}:{port} ({e}). Start it with "
            "`ollama serve` (and `ollama pull llama3.1`), or set OLLAMA_BASE_URL."
        )
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.skip(f"{msg} (skipped on GitHub Actions: no Ollama server there)")
        pytest.fail(msg, pytrace=False)


@pytest.mark.ollama
def test_ollama_five_identical_completions(tmp_path):
    _require_ollama()
    cfg = load_run_config("configs/baseline.json")
    [log] = inspect_eval(
        TASK,
        model=cfg.model,
        temperature=cfg.temperature,
        seed=cfg.seed,
        epochs=5,
        log_dir=str(tmp_path),
        # Bound the run so a dead or stalled endpoint can never hang the suite.
        max_retries=0,
        timeout=120,
        time_limit=600,
    )
    assert log.status == "success"
    outputs = [s.output.completion for s in log.samples]
    assert len(outputs) == 5 and len(set(outputs)) == 1
