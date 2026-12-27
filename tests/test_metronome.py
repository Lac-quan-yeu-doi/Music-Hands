"""Tests for the configurable metronome, live audio mixing, and CLI wiring."""

import numpy as np
import pytest

from music_hands.core.metronome import MetronomeConfig, MetronomeSynth


def test_metronome_config_defaults_and_validation() -> None:
    cfg = MetronomeConfig()
    assert cfg.bpm == 100.0
    assert cfg.beats_per_bar == 4
    assert cfg.volume == 0.5

    MetronomeConfig(bpm=40.0, beats_per_bar=1, volume=0.0)
    MetronomeConfig(bpm=240.0, beats_per_bar=12, volume=1.0)

    with pytest.raises(ValueError, match="bpm"):
        MetronomeConfig(bpm=39.9)
    with pytest.raises(ValueError, match="bpm"):
        MetronomeConfig(bpm=240.1)
    with pytest.raises(ValueError, match="beats_per_bar"):
        MetronomeConfig(beats_per_bar=0)
    with pytest.raises(ValueError, match="beats_per_bar"):
        MetronomeConfig(beats_per_bar=13)
    with pytest.raises(ValueError, match="volume"):
        MetronomeConfig(volume=-0.01)
    with pytest.raises(ValueError, match="volume"):
        MetronomeConfig(volume=1.01)


def test_metronome_synth_accented_beat_one_and_bar_beat_tracking() -> None:
    sample_rate = 44100
    bpm = 120.0  # 22050 samples per beat
    samples_per_beat = int(sample_rate * 60.0 / bpm)
    synth = MetronomeSynth(MetronomeConfig(bpm=bpm, beats_per_bar=3, volume=0.8), sample_rate)

    assert synth.current_bar_beat() == (1, 1)

    beat1 = synth.render(samples_per_beat)
    assert beat1.dtype == np.float32
    assert beat1.shape == (samples_per_beat,)
    assert synth.current_bar_beat() == (1, 2)

    beat2 = synth.render(samples_per_beat)
    assert synth.current_bar_beat() == (1, 3)

    beat3 = synth.render(samples_per_beat)
    assert synth.current_bar_beat() == (2, 1)

    beat4_accent = synth.render(samples_per_beat)
    assert synth.current_bar_beat() == (2, 2)

    # Beat 1 (accented) has higher peak amplitude than regular beats 2 and 3.
    assert np.max(np.abs(beat1)) > np.max(np.abs(beat2))
    assert np.max(np.abs(beat1)) > np.max(np.abs(beat3))
    assert np.allclose(beat1, beat4_accent)


def test_metronome_synth_block_size_invariance_and_zero_frames() -> None:
    cfg = MetronomeConfig(bpm=100.0, beats_per_bar=4, volume=0.5)
    full = MetronomeSynth(cfg, sample_rate=44100).render(44100)
    chunked_synth = MetronomeSynth(cfg, sample_rate=44100)
    assert chunked_synth.render(0).shape == (0,)
    chunks = [chunked_synth.render(256) for _ in range(44100 // 256)]
    rem = 44100 % 256
    if rem:
        chunks.append(chunked_synth.render(rem))
    assert np.allclose(full, np.concatenate(chunks))


def test_live_chord_synth_mixes_metronome_and_clips() -> None:
    from music_hands.core.events import ChordChanged
    from music_hands.core.outputs.audio import AudioConfig
    from music_hands.core.outputs.live_audio import LiveChordSynth

    cfg = AudioConfig(sample_rate=44100)
    metro = MetronomeConfig(bpm=120.0, beats_per_bar=4, volume=0.8)
    synth = LiveChordSynth(cfg, metronome=metro)

    # With no chord active, output equals the metronome click track.
    block = synth.render(1024)
    assert block.dtype == np.float32
    assert block.shape == (1024,)
    assert np.max(np.abs(block)) > 0.0
    assert np.all(block >= -1.0) and np.all(block <= 1.0)

    # With an active chord, output mixes chord + metronome and stays within [-1.0, 1.0].
    synth.handle_event(
        ChordChanged(
            chord_name="C", notes=("C4", "E4", "G4"), midi_notes=(60, 64, 67), timestamp_ms=0
        )
    )
    mixed = synth.render(1024)
    assert mixed.dtype == np.float32
    assert np.all(mixed >= -1.0) and np.all(mixed <= 1.0)


def test_play_cli_metronome_flags(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import argparse
    from contextlib import contextmanager

    from music_hands.chords import DEFAULT_MAPPING
    from music_hands.tasks.performance import play

    parser = argparse.ArgumentParser()
    play.configure(parser)
    args = parser.parse_args(["--metronome", "--bpm", "132", "--beats-per-bar", "3"])
    assert args.metronome is True
    assert args.bpm == 132.0
    assert args.beats_per_bar == 3

    model_file = tmp_path / "hand_landmarker.task"
    model_file.write_bytes(b"stub")
    args.model = model_file

    captured: dict[str, object] = {}

    class _DummyClassifier:
        labels = tuple(DEFAULT_MAPPING.keys())

    @contextmanager
    def _fake_open_live_audio(config, rhythm=None, metronome=None):
        captured["metronome"] = metronome
        yield object()

    monkeypatch.setattr(play, "resolve_workspace_path", lambda p: p)
    monkeypatch.setattr(play, "resolve_active_model_path", lambda: tmp_path / "cls.json")
    monkeypatch.setattr(play.ChordClassifier, "load", lambda p: _DummyClassifier())
    monkeypatch.setattr(play, "open_live_audio", _fake_open_live_audio)
    monkeypatch.setattr(play.app, "run", lambda **kwargs: None)

    assert play.run(args) == 0
    assert captured["metronome"] == MetronomeConfig(bpm=132.0, beats_per_bar=3)
