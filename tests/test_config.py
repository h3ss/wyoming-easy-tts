from __future__ import annotations

import logging

from wyoming_easy_tts.config import load_config, update_config_file


def test_defaults_are_resolved(tmp_path):
    config = load_config(argv=[], environ={}, config_path=tmp_path / "missing.yaml")

    assert config.values["uri"] == "tcp://0.0.0.0:10200"
    assert config.values["device"] == "auto"
    assert config.values["model_slots"] == 1
    assert config.values["history_limit"] == 20
    assert config.sources["uri"] == "default"


def test_cli_environment_and_file_precedence_with_warnings(tmp_path, caplog):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("device: file-device\nhistory_limit: 10\n")
    environ = {
        "WYOMING_TTS_DEVICE": "env-device",
        "WYOMING_TTS_HISTORY_LIMIT": "20",
    }

    with caplog.at_level(logging.WARNING):
        config = load_config(
            argv=["--device", "cli-device"],
            environ=environ,
            config_path=config_path,
        )

    assert config.values["device"] == "cli-device"
    assert config.sources["device"] == "cli"
    assert config.values["history_limit"] == 20
    assert config.sources["history_limit"] == "env"
    assert "overridden" in caplog.text.lower()
    assert "WYOMING_TTS_DEVICE" in caplog.text


def test_ui_settings_identify_overridden_controls(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("device: file-device\nmodel_slots: 2\n")
    config = load_config(
        argv=[],
        environ={"WYOMING_TTS_DEVICE": "env-device"},
        config_path=config_path,
    )

    settings = {item["key"]: item for item in config.ui_settings()}
    assert settings["device"]["editable"] is False
    assert "WYOMING_TTS_DEVICE" in settings["device"]["overridden_by"]
    assert settings["model_slots"]["editable"] is True


def test_update_config_file_creates_and_validates_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    saved = update_config_file(path, {"model_slots": "2", "device": "cpu"})

    assert saved == {"model_slots": 2, "device": "cpu"}
    config = load_config(argv=[], environ={}, config_path=path)
    assert config.values["model_slots"] == 2
    assert config.values["device"] == "cpu"
    assert config.path == str(path)
