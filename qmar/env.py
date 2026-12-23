"""Environment variable & home-directory resolution for QMAR v2.0.0.

Precedence chain (highest to lowest):
  1. QMAR_HOME      -> QMARS_LSAR_HOME -> LSAR_HOME
  2. QMAR_CONFIG    -> LSAR_CONFIG
  3. QMAR_CONTACT   -> LSAR_CONTACT
  4. QMAR_LOG_LEVEL -> LSAR_LOG_LEVEL
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path

import yaml
from dotenv import load_dotenv

ENV_PRECEDENCE_CHAINS: dict[str, tuple[str, ...]] = {
    "QMAR_HOME": ("QMAR_HOME", "QMARS_LSAR_HOME", "LSAR_HOME"),
    "QMAR_CONFIG": ("QMAR_CONFIG", "LSAR_CONFIG"),
    "QMAR_CONTACT": ("QMAR_CONTACT", "LSAR_CONTACT"),
    "QMAR_LOG_LEVEL": ("QMAR_LOG_LEVEL", "LSAR_LOG_LEVEL"),
}


def get_qmar_env(
    canonical_key: str,
    default: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve an environment variable through QMAR -> QMARS_LSAR -> LSAR fallback."""
    env = os.environ if environ is None else environ
    chain = ENV_PRECEDENCE_CHAINS.get(canonical_key, (canonical_key,))
    for key in chain:
        val = env.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return default


def sync_qmar_legacy_env(environ: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Synchronize QMAR_* and legacy QMARS_LSAR_HOME / LSAR_* variables in-place."""
    env = os.environ if environ is None else environ
    synced: dict[str, str] = {}
    for canonical, chain in ENV_PRECEDENCE_CHAINS.items():
        winner = get_qmar_env(canonical, environ=env)
        if winner is None:
            continue
        for alias in chain:
            if env.get(alias) != winner:
                env[alias] = winner
                synced[alias] = winner
    return synced


def get_qmar_root(environ: Mapping[str, str] | None = None) -> Path:
    """Return the QMAR repository root directory."""
    explicit = get_qmar_env("QMAR_HOME", environ=environ)
    if explicit:
        candidate = Path(os.path.expandvars(explicit)).expanduser().resolve()
        if (candidate / "qmar_config.yaml").exists() or (candidate / "config.yaml").exists():
            return candidate
    current = Path(__file__).resolve().parent
    for _ in range(8):
        if (current / "qmar_config.yaml").exists() or (current / "config.yaml").exists():
            return current
        current = current.parent
    raise FileNotFoundError("Could not locate QMAR project root (missing qmar_config.yaml).")


def load_qmar_config(
    config_path: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    load_env_file: bool = True,
) -> dict:
    """Load `qmar_config.yaml` (or an explicit config YAML) and optionally `.env`."""
    root = get_qmar_root(environ=environ)
    if config_path is None:
        env_cfg = get_qmar_env("QMAR_CONFIG", environ=environ)
        if env_cfg:
            resolved = Path(os.path.expandvars(env_cfg)).expanduser()
        elif (root / "qmar_config.yaml").is_file():
            resolved = root / "qmar_config.yaml"
        else:
            resolved = root / "config.yaml"
    else:
        resolved = Path(config_path)

    if load_env_file:
        for env_candidate in (resolved.parent / ".env", root / ".env"):
            if env_candidate.exists():
                load_dotenv(env_candidate, override=False)
                break

    with open(resolved, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data if isinstance(data, dict) else {}
