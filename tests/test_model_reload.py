"""Tests des Nachladens: neue Versionen ohne Neustart, kein Ausfall bei Störungen."""

import pathlib
import sys
from types import SimpleNamespace

import joblib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "inference"))

import hw_app  # noqa: E402
from hw_config import FORWARD_MODEL_FILE_NAME, FORWARD_MODEL_NAME, MODEL_FILE_NAME, MODEL_NAME  # noqa: E402
from model_artifact import write_model_features  # noqa: E402
from model_contract import forward_contract  # noqa: E402

CASES = {
    MODEL_NAME: (hw_app._load_model, MODEL_FILE_NAME),
    FORWARD_MODEL_NAME: (hw_app._load_forward_model, FORWARD_MODEL_FILE_NAME),
}


class FakeRegistry:
    """Registry mit austauschbarem Bestand; zählt Abfragen und Downloads."""

    def __init__(self, file_name: str):
        self.file_name = file_name
        self.versions = [57]
        self.queries = 0
        self.downloads = []
        self.down = False

    # get_models() fehlt mit Absicht: Alle Versionen aufzulisten dauert länger, als
    # gunicorn eine Anfrage laufen lässt.
    def get_best_model(self, name, metric, direction):
        assert (metric, direction) == ("version", "max")
        self.queries += 1
        if self.down:
            raise ConnectionError("Registry nicht erreichbar")
        return self._model(name, max(self.versions)) if self.versions else None

    def _model(self, name, version):
        def download(local_path):
            self.downloads.append(version)
            joblib.dump(f"Modell {version}", pathlib.Path(local_path) / self.file_name)
            contract = forward_contract([f"merkmal_{version}"])
            write_model_features(local_path, name, contract.features, contract)
            return local_path

        # 1795741337000 ms = 2026-11-27 01:02:17 UTC
        return SimpleNamespace(version=version, created=1795741337000, download=download)


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(value=1000.0)
    monkeypatch.setattr(hw_app.time, "monotonic", lambda: now.value)
    return now


@pytest.fixture(params=list(CASES))
def app(request, monkeypatch, clock):
    name = request.param
    load, file_name = CASES[name]
    registry = FakeRegistry(file_name)
    logins = []

    def login():
        logins.append(1)
        return SimpleNamespace(get_model_registry=lambda: registry)

    monkeypatch.setattr(hw_app, "login", login)
    monkeypatch.setattr(hw_app, "_registry", None)
    monkeypatch.setattr(
        hw_app, "_registry_status", {n: hw_app._RegistryStatus() for n in CASES}
    )
    for var in ("_model", "_model_features", "_model_contract"):
        monkeypatch.setattr(hw_app, var, None)
        monkeypatch.setattr(hw_app, f"_forward{var}", None)
    return SimpleNamespace(name=name, load=load, registry=registry, logins=logins, clock=clock)


def _later(app):
    app.clock.value += hw_app.MODEL_CHECK_INTERVAL_SECONDS


def test_a_new_version_is_served_without_a_restart(app):
    assert app.load() == "Modell 57"
    app.registry.versions.append(76)
    assert app.load() == "Modell 57"  # Prüfabstand noch nicht erreicht
    _later(app)
    assert app.load() == "Modell 76"
    # Merkmalsliste und Vertrag müssen zum neuen Modell gehören, nicht zum alten.
    prefix = "_forward_model" if app.name == FORWARD_MODEL_NAME else "_model"
    assert getattr(hw_app, f"{prefix}_features") == ["merkmal_76"]
    assert getattr(hw_app, f"{prefix}_contract").features == ["merkmal_76"]


def test_the_registry_is_asked_once_per_interval_and_never_logs_in_again(app):
    for _ in range(5):
        app.load()
    assert app.registry.queries == 1
    _later(app)
    app.load()
    assert app.registry.queries == 2
    assert app.registry.downloads == [57]
    assert len(app.logins) == 1


def test_an_outage_keeps_the_loaded_model(app):
    app.load()
    app.registry.versions.append(76)
    app.registry.down = True
    _later(app)
    assert app.load() == "Modell 57"
    assert "nicht erreichbar" in hw_app._registry_status[app.name].error
    app.load()
    assert app.registry.queries == 2  # auch im Störfall nicht bei jeder Anfrage

    app.registry.down = False
    _later(app)
    assert app.load() == "Modell 76"
    assert hw_app._registry_status[app.name].error is None


def test_a_broken_download_keeps_the_loaded_model_and_shows_the_gap(app):
    app.load()
    app.registry.versions.append(76)
    app.registry.file_name = "falscher_name.pkl"
    _later(app)
    assert app.load() == "Modell 57"
    status = hw_app._registry_status[app.name]
    assert (status.loaded_version, status.latest_version) == (57, 76)
    assert status.error


@pytest.mark.parametrize("outage", [True, False], ids=["gestört", "leer"])
def test_a_model_from_s3_is_replaced_once_the_registry_has_one(app, monkeypatch, outage):
    import io

    import boto3

    body = io.BytesIO()
    joblib.dump("Modell aus S3", body)

    def get_object(Bucket, Key):
        if Key != app.registry.file_name:
            raise KeyError(Key)
        return {"Body": io.BytesIO(body.getvalue())}

    monkeypatch.setattr(boto3, "client", lambda *_: SimpleNamespace(get_object=get_object))
    app.registry.down = outage
    app.registry.versions = []
    assert app.load() == "Modell aus S3"
    assert hw_app._registry_status[app.name].loaded_version is None
    app.registry.down = False
    app.registry.versions = [57]
    _later(app)
    assert app.load() == "Modell 57"


def test_models_endpoint_reports_loaded_and_latest(app):
    if app.name != FORWARD_MODEL_NAME:
        pytest.skip("der Endpunkt meldet nur das Vorwärtsmodell")
    client = hw_app.app.test_client()
    assert client.get("/models").get_json() == {
        FORWARD_MODEL_NAME: {
            "loaded_version": 57,
            "latest_version": 57,
            "latest_created": "2026-11-27T01:02:17+00:00",
            "error": None,
        }
    }
