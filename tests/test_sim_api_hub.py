"""API hub regressions use synthetic credentials only."""

from sim_support.sandbox_base import SandboxSimAdapter

import json
import os
import subprocess
import pytest
from starlette.testclient import TestClient
from freefall.config import Config
from freefall.providers import get_provider
from freefall.sim import api_keys as hub
from freefall.sim.cockpit_server import create_cockpit_app


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(hub, "_RUNTIME_KEYS", {})
    monkeypatch.setattr(hub, "_RUNTIME_URLS", {})
    monkeypatch.setattr(hub, "KEYS_PATH", tmp_path / "keys.json")


@pytest.mark.parametrize(
    "vendor,env,url",
    [
        ("qwen", "DASHSCOPE_API_KEY", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        ("siliconflow", "SILICONFLOW_API_KEY", "https://api.siliconflow.cn/v1"),
        ("kimi", "MOONSHOT_API_KEY", "https://api.moonshot.cn/v1"),
    ],
)
def test_presets(vendor, env, url):
    cfg = Config()
    p = get_provider(vendor, cfg)
    assert p.base_url == url
    assert cfg.key_envs[vendor] == [env]


@pytest.mark.parametrize("vendor", ["ollama", "lmstudio", "vllm"])
def test_local_presets_isolate_bearer_keys(monkeypatch, vendor):
    def authorization(name):
        provider = get_provider(f"{name}:vision", hub.build_sim_config(Config()))
        return provider.headers().get("authorization")

    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "custom-env")
    assert authorization(vendor) is None
    hub.set_runtime_credential("openai-compatible", "custom-session")
    assert authorization(vendor) is None
    hub.set_runtime_credential(vendor, "local-session")
    assert authorization(vendor) == "Bearer local-session"
    assert authorization("openai-compatible") == "Bearer custom-session"
    hub.clear_runtime_credential(vendor)
    assert authorization(vendor) is None


def test_runtime():
    secret = "synthetic-hub-credential"
    hub.set_runtime_credential("dashscope", secret)
    if os.name != "posix":
        assert hub.build_sim_config().api_key("qwen") == secret
        with pytest.raises(ValueError, match="session-only"):
            hub.set_runtime_credential("dashscope", secret, persist=True)
        assert not hub.KEYS_PATH.exists()
        return
    hub.set_runtime_credential("dashscope", secret, persist=True)
    assert hub.build_sim_config().api_key("qwen") == secret
    assert secret not in json.dumps(hub.provider_status_catalog())
    assert hub.KEYS_PATH.stat().st_mode & 0o777 == 0o600
    assert secret not in repr(hub.build_sim_config())
    hub.clear_runtime_credential("qwen", persist=True)
    assert secret not in hub.KEYS_PATH.read_text()


def test_endpoints(monkeypatch):
    secret = "synthetic-endpoint-credential"
    with TestClient(create_cockpit_app(adapter=SandboxSimAdapter())) as c:
        assert len(c.get("/api/providers").json()["providers"]) == 14
        r = c.post("/api/providers/configure", json=dict(vendor="qwen", api_key=secret))
        assert r.status_code == 200 and secret not in r.text

        async def respond(*args, **kwargs):
            yield "ok"

        from types import SimpleNamespace

        monkeypatch.setattr(hub, "get_provider", lambda *args: SimpleNamespace(stream=respond))
        assert c.post("/api/providers/test", json=dict(provider="qwen:test")).json()["ok"]

        def fail(*args):
            raise ValueError(secret)

        monkeypatch.setattr(hub, "get_provider", fail)
        r = c.post("/api/providers/test", json=dict(provider="qwen:test", api_key=secret))
        assert not r.json()["ok"] and secret not in r.text
        assert c.post("/api/providers/clear", json=dict(vendor="qwen")).json()["ok"]


def test_cli_help():
    import sys

    r = subprocess.run([sys.executable, "-m", "freefall.sim.cli", "start", "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    for flag in ("--api-key", "--base-url", "--open", "--provider"):
        assert flag in r.stdout


def test_cli_launch(monkeypatch, sim_fixtures):
    import sys
    import uvicorn
    from freefall.sim.cli import main

    captured = {}

    def run(app, **kwargs):
        captured["provider"] = app.state.controller.agent_state["provider"]
        app.state.controller.adapter.close()

    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "anyrua",
            "start",
            "--backend",
            "real",
            "--provider",
            "qwen:vision",
            "--api-key",
            "synthetic-cli-credential",
            "--base-url",
            "https://example.invalid/v1",
        ],
    )
    main()
    assert captured["provider"] == "qwen:vision"
    assert hub.build_sim_config().api_key("qwen") == "synthetic-cli-credential"
    assert hub.build_sim_config().base_url("qwen") == "https://example.invalid/v1"


@pytest.mark.skipif(os.name != "posix", reason="Persistent keys require POSIX file permissions")
def test_remember_only_saves_explicit_fields_for_selected_provider():
    hub.set_runtime_credential("qwen", "saved-qwen", persist=True)
    hub.set_runtime_credential("qwen", "temporary-override")
    hub.set_runtime_credential("kimi", "session-only", "https://example.invalid/private")
    hub.set_runtime_credential("zhipu", "saved-glm", persist=True)
    assert json.loads(hub.KEYS_PATH.read_text()) == {"keys": {"qwen": "saved-qwen", "zhipu": "saved-glm"}, "urls": {}}
    hub.clear_runtime_credential("zhipu", persist=True)
    assert hub.build_sim_config().api_key("qwen") == "temporary-override"
    hub._RUNTIME_KEYS.clear()
    hub._RUNTIME_URLS.clear()
    hub._load()
    assert hub._RUNTIME_KEYS == {"qwen": "saved-qwen"}
    assert hub._RUNTIME_URLS == {}


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_refuse_to_overwrite_unsafe_credentials(tmp_path):
    original = tmp_path / "private"
    original.write_text("{}")
    hub.KEYS_PATH.symlink_to(original)
    with pytest.raises(OSError):
        hub.set_runtime_credential("qwen", "do-not-save", persist=True)
    assert original.read_text() == "{}"
    assert not hub._RUNTIME_KEYS


def test_custom_host_is_preserved_without_disclosing_its_url():
    hub.set_runtime_credential("openai-compatible", base_url="https://vision.example.invalid/private-path")
    catalog = hub.provider_status_catalog()
    assert next(row for row in catalog if row["vendor"] == "openai-compatible")["custom_base_url"]
    assert "private-path" not in json.dumps(catalog)
