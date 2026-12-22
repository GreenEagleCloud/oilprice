"""Tests des Wächters: Das Skript steckt in k8s/pipeline-watch-cronjob.yaml und wird von dort geladen."""

import datetime
import io
import json
import pathlib
import urllib.error

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOW = datetime.datetime(2026, 12, 22, 15, 30, tzinfo=datetime.timezone.utc)
NAME = "oil_price_forward_model"


def _manifest(name: str) -> list[dict]:
    return list(yaml.safe_load_all((ROOT / "k8s" / name).read_text(encoding="utf-8")))


@pytest.fixture
def watch():
    script = next(d for d in _manifest("pipeline-watch-cronjob.yaml") if d["kind"] == "ConfigMap")
    namespace = {"__name__": "pipeline_watch"}
    exec(compile(script["data"]["pipeline_watch.py"], "pipeline_watch.py", "exec"), namespace)
    return namespace


def _problems(watch, monkeypatch, answer):
    def urlopen(url, timeout):
        assert url == watch["MODELS_URL"]
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(json.dumps({NAME: answer}).encode())

    monkeypatch.setattr(watch["urllib"].request, "urlopen", urlopen)
    return watch["model_problems"](NOW)


def _info(loaded=76, latest=76, created="2026-12-22T01:02:00+00:00", error=None):
    return {
        "loaded_version": loaded, "latest_version": latest, "latest_created": created, "error": error,
    }


def test_last_nights_model_is_fine(watch, monkeypatch):
    assert _problems(watch, monkeypatch, _info()) == []


def test_two_blocked_nights_are_tolerated_the_third_is_reported(watch, monkeypatch):
    assert _problems(watch, monkeypatch, _info(created="2026-12-20T01:02:00+00:00")) == []
    problems = _problems(watch, monkeypatch, _info(created="2026-12-19T01:02:00+00:00"))
    assert len(problems) == 1
    assert "kein Modell freigegeben" in problems[0]


def test_an_outdated_loaded_version_is_reported(watch, monkeypatch):
    problems = _problems(watch, monkeypatch, _info(loaded=57, error="kaputt"))
    assert len(problems) == 1
    assert "v57" in problems[0] and "v76" in problems[0] and "kaputt" in problems[0]


def test_an_unloaded_model_is_reported(watch, monkeypatch):
    assert _problems(watch, monkeypatch, _info(loaded=None, latest=None, created=None))


def test_an_unreachable_service_is_a_warning_not_an_alarm(watch, monkeypatch, capsys):
    """Der alte Dienst kennt /models noch nicht und antwortet mit 404."""
    error = urllib.error.HTTPError("url", 404, "NOT FOUND", None, None)
    assert _problems(watch, monkeypatch, error) == []
    assert "WARNUNG" in capsys.readouterr().out


@pytest.mark.parametrize(("pipeline_exit", "job_exit"), [(0, 0), (2, 0), (1, 1), (137, 137)])
def test_only_a_blocked_gate_counts_as_success(pipeline_exit, job_exit, tmp_path):
    """Führt den Befehl des Nachtjobs mit einem Ersatz für python aus."""
    import os
    import subprocess

    job = _manifest("training-cronjob.yaml")[0]["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\nexit {pipeline_exit}\n")
    fake.chmod(0o755)
    run = subprocess.run(
        job["containers"][0]["command"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True, text=True, check=False,
    )
    assert run.returncode == job_exit
    assert f"forward_exit={pipeline_exit}" in run.stdout
