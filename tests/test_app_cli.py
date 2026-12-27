"""Tests for app.py CLI wiring including --two-hand mode."""

import sys
from pathlib import Path

from music_hands import app


def test_app_main_dispatches_two_hand_mode(monkeypatch, tmp_path: Path) -> None:
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(b"fake")
    called: dict[str, object] = {}

    def _fake_run_two_hand(
        camera_index: int,
        model: Path,
        threshold: float,
        stable_ms: int,
        classifier: object,
        min_confidence: float,
        mapping: object,
        *,
        mirror_input: bool = False,
    ) -> None:
        called["camera_index"] = camera_index
        called["model"] = model
        called["threshold"] = threshold
        called["stable_ms"] = stable_ms
        called["classifier"] = classifier
        called["min_confidence"] = min_confidence
        called["mapping"] = mapping
        called["mirror_input"] = mirror_input

    monkeypatch.setattr(app, "run_two_hand", _fake_run_two_hand)
    monkeypatch.setattr(
        sys,
        "argv",
        ["music-hands", "--model", str(model_path), "--two-hand", "--stable-ms", "80"],
    )

    app.main()
    assert called["model"] == model_path
    assert called["stable_ms"] == 80
    assert called["mapping"] is None


def test_app_main_preserves_single_hand_mode(monkeypatch, tmp_path: Path) -> None:
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(b"fake")
    called: dict[str, object] = {}

    def _fake_run(
        camera_index: int,
        model: Path,
        threshold: float,
        stable_ms: int,
        classifier: object,
        min_confidence: float,
        mapping: object,
        *,
        mirror_input: bool = False,
    ) -> None:
        called["single_hand"] = True
        called["model"] = model

    monkeypatch.setattr(app, "run", _fake_run)
    monkeypatch.setattr(sys, "argv", ["music-hands", "--model", str(model_path)])

    app.main()
    assert called["single_hand"] is True
    assert called["model"] == model_path
