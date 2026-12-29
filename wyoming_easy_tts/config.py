"""Layered configuration with source tracking and UI metadata."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

_LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "wyoming-easy-tts" / "config.yaml"
CONFIG_ENV = "WYOMING_TTS_CONFIG"


class ConfigError(ValueError):
    """Raised when configuration input is invalid."""


@dataclass(frozen=True)
class Setting:
    key: str
    cli: str
    env: str
    yaml: str
    default: Any
    ui_editable: bool = True
    kind: str = "str"


SETTINGS = (
    Setting("uri", "--uri", "WYOMING_TTS_URI", "uri", "tcp://0.0.0.0:10200", False),
    Setting("device", "--device", "WYOMING_TTS_DEVICE", "device", "auto"),
    Setting("model_slots", "--model-slots", "WYOMING_TTS_MODEL_SLOTS", "model_slots", 1, kind="int"),
    Setting("history_limit", "--history-limit", "WYOMING_TTS_HISTORY_LIMIT", "history_limit", 20, kind="int"),
    Setting("log_limit", "--log-limit", "WYOMING_TTS_LOG_LIMIT", "log_limit", 1000, kind="int"),
    Setting("models_dir", "--models-dir", "WYOMING_TTS_MODELS_DIR", "models_dir", "~/.cache/wyoming-easy-tts/models", False, "path"),
    Setting("audio_dir", "--audio-dir", "WYOMING_TTS_AUDIO_DIR", "audio_dir", "~/.cache/wyoming-easy-tts/audio", False, "path"),
    Setting("db_path", "--db-path", "WYOMING_TTS_DB_PATH", "db_path", "~/.cache/wyoming-easy-tts/history.db", False, "path"),
    Setting("web_ui", "--web-ui", "WYOMING_TTS_WEB_UI", "web_ui", False, kind="bool"),
    Setting("web_ui_host", "--web-ui-host", "WYOMING_TTS_WEB_UI_HOST", "web_ui_host", "0.0.0.0", False),
    Setting("web_ui_port", "--web-ui-port", "WYOMING_TTS_WEB_UI_PORT", "web_ui_port", 8080, False, "int"),
    Setting("zeroconf", "--zeroconf", "WYOMING_TTS_ZEROCONF", "zeroconf", True, False, "bool"),
    Setting("zeroconf_name", "--zeroconf-name", "WYOMING_TTS_ZEROCONF_NAME", "zeroconf_name", "wyoming-easy-tts", False),
    Setting("auto_port", "--auto-port", "WYOMING_TTS_AUTO_PORT", "auto_port", False, False, "bool"),
    Setting("ha_auth", "--ha-auth", "WYOMING_TTS_HA_AUTH", "ha_auth", False, kind="bool"),
    Setting("local_files_only", "--local-files-only", "WYOMING_TTS_LOCAL_FILES_ONLY", "local_files_only", None, kind="optional_bool"),
    Setting("diffusion_steps", "--diffusion-steps", "WYOMING_TTS_DIFFUSION_STEPS", "diffusion_steps", 5, kind="int"),
)
_SETTING_BY_KEY = {setting.key: setting for setting in SETTINGS}
_SETTING_BY_CLI = {setting.cli: setting for setting in SETTINGS}
_SETTING_BY_ENV = {setting.env: setting for setting in SETTINGS}
_SETTING_BY_YAML = {setting.yaml: setting for setting in SETTINGS}


def _parse_bool(value: Any, setting: Setting) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    text = str(value).strip().casefold()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{setting.env} must be a boolean, got {value!r}")


def _coerce(value: Any, setting: Setting) -> Any:
    if setting.kind in {"bool", "optional_bool"}:
        return _parse_bool(value, setting)
    if setting.kind == "int":
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{setting.env} must be an integer, got {value!r}") from exc
    return str(value)


def _argument_type(setting: Setting):
    if setting.kind == "int":
        return int
    return str


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wyoming Easy TTS")
    parser.add_argument("--config", dest="config_file", default=argparse.SUPPRESS)
    for setting in SETTINGS:
        if setting.kind in {"bool", "optional_bool"}:
            parser.add_argument(
                setting.cli,
                dest=setting.key,
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
            )
        else:
            parser.add_argument(
                setting.cli,
                dest=setting.key,
                type=_argument_type(setting),
                default=argparse.SUPPRESS,
            )
    return parser


@dataclass(frozen=True)
class ResolvedConfig:
    values: dict[str, Any]
    sources: dict[str, str]
    origins: dict[str, str]
    path: str | None = None

    def ui_settings(self) -> list[dict[str, Any]]:
        result = []
        for setting in SETTINGS:
            source = self.sources[setting.key]
            editable = setting.ui_editable and source in {"default", "file"}
            result.append(
                {
                    "key": setting.key,
                    "value": self.values[setting.key],
                    "source": source,
                    "origin": self.origins[setting.key],
                    "editable": editable,
                    "overridden_by": "" if editable else self.origins[setting.key],
                    "kind": setting.kind,
                    "ui_editable": setting.ui_editable,
                    "cli": setting.cli,
                    "env": setting.env,
                }
            )
        return result


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration file {path} must contain a mapping")
    values = {}
    for key, value in data.items():
        setting = _SETTING_BY_YAML.get(key)
        if setting is None:
            raise ConfigError(f"Unknown configuration key {key!r} in {path}")
        values[setting.key] = _coerce(value, setting)
    return values


def update_config_file(path: str | Path, updates: dict[str, Any]) -> dict[str, Any]:
    """Atomically save validated values to the YAML configuration file."""
    path = Path(path).expanduser()
    existing = _read_yaml(path)
    raw = {_SETTING_BY_KEY[key].yaml: value for key, value in existing.items()}
    saved = {}
    for key, value in updates.items():
        setting = _SETTING_BY_KEY.get(key)
        if setting is None:
            raise ConfigError(f"Unknown configuration key {key!r}")
        saved[key] = _coerce(value, setting)
        raw[setting.yaml] = saved[key]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(raw, handle, sort_keys=True)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return saved


def load_config(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
    config_path: str | Path | None = None,
) -> ResolvedConfig:
    """Resolve CLI > environment > YAML > default values."""
    environ = os.environ if environ is None else environ
    cli_args = get_parser().parse_args(argv)
    if config_path is None:
        if hasattr(cli_args, "config_file"):
            config_path = cli_args.config_file
        elif CONFIG_ENV in environ:
            config_path = environ[CONFIG_ENV]
        else:
            config_path = DEFAULT_CONFIG_PATH
    path = Path(config_path).expanduser()

    file_values = _read_yaml(path)
    env_values = {}
    for setting in SETTINGS:
        if setting.env in environ:
            env_values[setting.key] = _coerce(environ[setting.env], setting)
    cli_values = {
        setting.key: getattr(cli_args, setting.key)
        for setting in SETTINGS
        if hasattr(cli_args, setting.key)
    }

    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    origins: dict[str, str] = {}
    for setting in SETTINGS:
        value = setting.default
        source = "default"
        origin = "built-in default"
        present = []
        if setting.key in file_values:
            present.append(("file", file_values[setting.key], str(path)))
        if setting.key in env_values:
            present.append(("env", env_values[setting.key], setting.env))
        if setting.key in cli_values:
            present.append(("cli", cli_values[setting.key], setting.cli))
        for present_source, present_value, present_origin in present:
            value = present_value
            source = present_source
            origin = present_origin
        if len(present) > 1:
            highest = present[-1]
            for lower in present[:-1]:
                _LOGGER.warning(
                    "Setting %s is overridden by %s; ignoring %s value from %s",
                    setting.key,
                    highest[2],
                    lower[0],
                    lower[2],
                )
        values[setting.key] = value
        sources[setting.key] = source
        origins[setting.key] = origin
    return ResolvedConfig(values, sources, origins, str(path))
