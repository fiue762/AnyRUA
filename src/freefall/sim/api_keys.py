"""Process-local credentials with explicit, private persistence."""

import asyncio
import copy
import json
import os
import stat
import tempfile
import time
from dataclasses import fields
from pathlib import Path
from ..config import Config, DEFAULT_BASE_URLS, DEFAULT_KEY_ENVS, check_base_url, load_config, split_spec
from ..providers import get_provider, Message
from ..redact import redact

ALIASES = dict(glm="zhipu", dashscope="qwen", moonshot="kimi", claude="anthropic", google="gemini", codex="chatgpt")
_MODELS = dict(
    zhipu="glm-4.6v",
    openai="gpt-4.1",
    anthropic="claude-sonnet-4-5",
    gemini="gemini-3.1-flash-lite",
    qwen="qwen2.5-vl-72b-instruct",
    siliconflow="Qwen/Qwen2.5-VL-72B-Instruct",
    deepseek="deepseek-flash",
    kimi="moonshot-v1-8k-vision-preview",
    openrouter="google/gemini-3.1-flash-lite",
    **{"openai-compatible": "vision-model"},
    ollama="qwen2.5vl",
    vllm="vision-model",
    lmstudio="vision-model",
    chatgpt="",
)
PROVIDER_CATALOG = [
    dict(
        vendor=v,
        display_name=v,
        default_model=m,
        default_base_url=DEFAULT_BASE_URLS.get(v, ""),
        env_var=DEFAULT_KEY_ENVS.get(v, [""])[0],
        needs_key=v not in ("ollama", "vllm", "lmstudio", "chatgpt"),
        category="local" if v in ("ollama", "vllm", "lmstudio", "chatgpt") else "cloud",
        note="",
    )
    for v, m in _MODELS.items()
]
_RUNTIME_KEYS: dict[str, str] = {}
_RUNTIME_URLS: dict[str, str] = {}
KEYS_PATH = Path.home() / ".config/freefall/anyrua_keys.json"


def normalize_vendor(vendor):
    vendor = ALIASES.get(vendor.strip().lower(), vendor.strip().lower())
    if vendor not in _MODELS:
        raise ValueError("Unknown provider")
    return vendor


def _read_saved():
    if os.name != "posix":
        return {}, {}
    try:
        fd = os.open(KEYS_PATH, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return {}, {}
    with os.fdopen(fd) as f:
        info = os.fstat(f.fileno())
        if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError("Refusing to read a non-private credential file")
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Invalid credential file")
    keys, urls = data.get("keys", {}), data.get("urls", {})
    for values in (keys, urls):
        if not isinstance(values, dict) or any(k not in _MODELS or not isinstance(v, str) for k, v in values.items()):
            raise ValueError("Invalid credential file")
    return keys, urls


def _save(vendor, api_key=None, base_url=None, *, clear=False):
    # Merge only fields the user explicitly supplied. Other runtime keys
    # (including temporary overrides of saved keys) must stay in memory.
    if os.name != "posix":
        raise ValueError("Remember key requires POSIX file permissions. Use session-only credentials here.")
    keys, urls = _read_saved()
    if clear:
        keys.pop(vendor, None)
        urls.pop(vendor, None)
    else:
        if api_key is not None:
            keys[vendor] = api_key
        if base_url is not None:
            urls[vendor] = base_url
    KEYS_PATH.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(dir=KEYS_PATH.parent)
    try:
        with os.fdopen(fd, "w") as f:
            os.fchmod(f.fileno(), 0o600)
            json.dump(dict(keys=keys, urls=urls), f)
        os.replace(name, KEYS_PATH)
    finally:
        Path(name).unlink(missing_ok=True)


def set_runtime_credential(vendor, api_key=None, base_url=None, persist=False):
    vendor = normalize_vendor(vendor)
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError("Invalid API key")
    if base_url is not None:
        if not isinstance(base_url, str):
            raise ValueError("Invalid base URL")
        check_base_url(vendor, base_url)
    if persist:
        _save(vendor, api_key, base_url)
    if api_key is not None:
        _RUNTIME_KEYS[vendor] = api_key
    if base_url is not None:
        _RUNTIME_URLS[vendor] = base_url


def clear_runtime_credential(vendor, persist=False):
    vendor = normalize_vendor(vendor)
    if persist:
        _save(vendor, clear=True)
    _RUNTIME_KEYS.pop(vendor, None)
    _RUNTIME_URLS.pop(vendor, None)


class _RuntimeConfig(Config):
    def api_key(self, vendor):
        return self._keys.get(ALIASES.get(vendor, vendor)) or super().api_key(vendor)

    def base_url(self, vendor):
        url = self._urls.get(ALIASES.get(vendor, vendor))
        if url:
            check_base_url(vendor, url)
            return url.rstrip("/")
        return super().base_url(vendor)


def build_sim_config(base_config=None):
    base = base_config if base_config is not None else load_config()
    cfg = _RuntimeConfig(**{f.name: copy.deepcopy(getattr(base, f.name)) for f in fields(Config)})
    object.__setattr__(cfg, "_keys", dict(_RUNTIME_KEYS))
    object.__setattr__(cfg, "_urls", dict(_RUNTIME_URLS))
    return cfg


def provider_status_catalog():
    cfg = build_sim_config()
    # Never send a saved custom URL back to the browser. Let it preserve
    # an existing override instead of silently reverting to the preset host.
    return [
        dict(
            p,
            configured=not p["needs_key"] or bool(cfg.api_key(p["vendor"])),
            custom_base_url=bool(
                (cfg._urls.get(p["vendor"]) or cfg.base_url_unchecked(p["vendor"])).rstrip("/")
                != p["default_base_url"].rstrip("/")
            ),
        )
        for p in PROVIDER_CATALOG
    ]


def scrub(text, extra=()):
    secrets = [*_RUNTIME_KEYS.values(), *extra]
    for secret in sorted(filter(None, secrets), key=len, reverse=True):
        text = text.replace(secret, "[redacted]")
    return redact(text)


async def test_provider_connection(provider_spec, api_key=None, base_url=None):
    start = time.perf_counter()
    result = dict(ok=False, provider="unknown", latency_ms=0.0, reply="", error=None)
    try:
        vendor, model = split_spec(provider_spec)
        vendor = normalize_vendor(vendor)
        cfg = build_sim_config()
        if api_key is not None:
            cfg._keys[vendor] = api_key
        if base_url is not None:
            check_base_url(vendor, base_url)
            cfg._urls[vendor] = base_url
        result["provider"] = scrub(vendor + ":" + (model or _MODELS[vendor]), [api_key])
        provider = get_provider(vendor + ":" + (model or _MODELS[vendor]), cfg)
        async with asyncio.timeout(30):
            reply = "".join([part async for part in provider.stream([Message("user", "Reply with ok")], max_tokens=16)])
        result.update(ok=True, reply=scrub(reply, [api_key])[:500])
    except Exception as exc:
        result["error"] = scrub(str(exc), [api_key])[:500]
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result


def _load():
    try:
        keys, urls = _read_saved()
        for vendor in keys.keys() | urls.keys():
            set_runtime_credential(vendor, keys.get(vendor), urls.get(vendor))
    except (OSError, ValueError):
        return


_load()
