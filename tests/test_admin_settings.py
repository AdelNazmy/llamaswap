"""The admin dashboard's runtime switches: GET/PUT /admin/settings apply and
persist overrides without touching the container's environment."""

import json

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # Point the overrides file at the test's tmp dir so the repo's data/
    # is never written, and start every test from a clean layer.
    monkeypatch.setenv("LLAMASWAP_OVERRIDES_FILE", str(tmp_path / "overrides.json"))
    config.set_runtime_overrides({})
    with TestClient(app) as c:
        yield c
    config.set_runtime_overrides({})


def _inner(client):
    """The middleware-wrapped module app hides the FastAPI instance, whose
    state the live-apply path mutates."""
    return client.app.app


def test_get_carries_specs_settings_defaults_and_boot(client):
    body = client.get("/admin/settings").json()
    spec_keys = {s["key"] for s in body["specs"]}
    assert spec_keys == set(body["settings"]) == set(body["defaults"])
    assert "tool_reconcile" in spec_keys and "max_concurrency" in spec_keys
    # Nothing is overridden on a fresh boot.
    assert body["overrides"] == {}
    # Boot-only facts, no secret values.
    assert body["boot"]["api_key_set"] is False
    assert "api_key" not in body["boot"]
    assert body["boot"]["overrides_file"].endswith("overrides.json")


def test_put_applies_and_persists(client):
    body = client.put("/admin/settings", json={
        "tool_reconcile": False, "idle_unload_seconds": 60,
    }).json()
    assert body["settings"]["tool_reconcile"] is False
    assert body["settings"]["idle_unload_seconds"] == 60.0
    assert body["overrides"] == {"tool_reconcile": False, "idle_unload_seconds": 60.0}
    # Live on the request path: the cached settings layer answers False now.
    assert config.get_settings().tool_reconcile is False
    # The layer app.state snapshots (the GPU guards read it) is refreshed too.
    assert _inner(client).state.settings.tool_reconcile is False
    # And it persisted.
    stored = json.loads(config.overrides_path().read_text())["overrides"]
    assert stored["tool_reconcile"] is False


def test_put_reaches_the_managers_idle_windows(client):
    client.put("/admin/settings", json={"idle_unload_seconds": 120})
    assert _inner(client).state.manager._idle_unload_seconds == 120.0
    client.put("/admin/settings", json={"idle_unload_image_seconds": 45})
    assert _inner(client).state.image_manager._idle_unload_seconds == 45.0
    # A per-role override of null falls back to the chat value.
    client.put("/admin/settings", json={"idle_unload_audio_seconds": None})
    assert _inner(client).state.audio_managers["tts"]._idle_unload_seconds == 120.0


def test_put_coerces_and_drops_baseline_restatements(client):
    # Strings the UI could send coerce to real types.
    body = client.put("/admin/settings", json={"tool_reconcile": "false"}).json()
    assert body["settings"]["tool_reconcile"] is False
    # Setting a switch back to its env baseline removes the override.
    body = client.put("/admin/settings", json={"tool_reconcile": True}).json()
    assert body["overrides"] == {}
    assert config.get_settings().tool_reconcile is True


def test_put_validates(client):
    r = client.put("/admin/settings", json={"not_a_setting": 1})
    assert r.status_code == 400
    assert "not a runtime-editable setting" in r.json()["error"]["message"]
    r = client.put("/admin/settings", json={"tool_reconcile_min_ratio": 5})
    assert r.status_code == 400
    r = client.put("/admin/settings", json={"context_trim_margin": "soon"})
    assert r.status_code == 400
    r = client.put("/admin/settings", json={"log_level": "LOUD"})
    assert r.status_code == 400
    # Nothing applied along the way.
    assert config.get_settings().log_level == "INFO"


def test_nullable_role_idle_accepts_empty_string(client):
    body = client.put("/admin/settings", json={"idle_unload_music_seconds": ""}).json()
    assert body["settings"]["idle_unload_music_seconds"] is None


def test_reset_returns_to_env_defaults(client):
    client.put("/admin/settings", json={"max_concurrency": 7, "context_trim": False})
    assert config.get_settings().max_concurrency == 7
    body = client.post("/admin/settings/reset").json()
    assert body["overrides"] == {}
    assert body["settings"]["max_concurrency"] == 0
    assert config.get_settings().context_trim is True
    # The persisted file is emptied too, so a restart stays clean.
    assert json.loads(config.overrides_path().read_text())["overrides"] == {}


def test_overrides_survive_a_reboot(client):
    client.put("/admin/settings", json={"context_trim_margin": 2048})
    # A fresh process would call load_runtime_overrides() at boot.
    config.get_settings.cache_clear()
    assert config.load_runtime_overrides() == 1
    assert config.get_settings().context_trim_margin == 2048
