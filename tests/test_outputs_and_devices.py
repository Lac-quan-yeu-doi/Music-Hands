"""Unit tests for output adapters, device discovery, and `msh` CLI workflows."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from music_hands import cli
from music_hands.core.events import (
    ChordChanged,
    ChordReleased,
    NoteOff,
    NoteOn,
    chord_to_midi_notes,
    midi_to_freq,
    note_name_to_midi,
)
from music_hands.core.outputs import (
    BUILTIN_INSTRUMENTS,
    AudioConfig,
    LoopbackMidiPort,
    MidiConfig,
    MidiOutputAdapter,
    NullAudioBackend,
    OutputRouter,
    RecordingAudioBackend,
    SynthesizerAudioAdapter,
    all_notes_off_message,
    note_off_message,
    note_on_message,
    write_wav,
)
from music_hands.core.workspace import resolve_workspace_path, workspace_root
from music_hands.tasks.audio.configure import save_audio_config
from music_hands.tasks.device.list import (
    DeviceInfo,
    discover_all_devices,
    discover_audio_devices,
    discover_cameras,
    discover_midi_ports,
)
from music_hands.tasks.interface.connect import save_interface_config
from music_hands.tasks.testing.audio import run_audio_test
from music_hands.tasks.testing.interface import run_interface_test


def test_note_conversion_and_frequency() -> None:
    assert note_name_to_midi("C") == 60
    assert note_name_to_midi("A4") == 69
    assert note_name_to_midi("F#3") == 54
    assert note_name_to_midi("Bb4") == 70
    assert chord_to_midi_notes(("C", "E", "G")) == (60, 64, 67)
    assert midi_to_freq(69) == pytest.approx(440.0)

    with pytest.raises(ValueError):
        note_name_to_midi("")
    with pytest.raises(ValueError):
        note_name_to_midi("H4")
    with pytest.raises(ValueError):
        note_name_to_midi("C12")


@pytest.mark.parametrize("instrument", tuple(BUILTIN_INSTRUMENTS))
def test_synthesizer_renders_all_builtin_instruments(instrument: str) -> None:
    cfg = AudioConfig(instrument=instrument, sample_rate=22050, volume=0.6, duration_ms=100)
    backend = RecordingAudioBackend()
    adapter = SynthesizerAudioAdapter(config=cfg, backend=backend)

    chord_event = ChordChanged("C", ("C", "E", "G"), (60, 64, 67), velocity=100)
    samples = adapter.handle_event(chord_event)
    assert samples is not None
    assert samples.dtype == np.float32
    assert len(samples) == 2205
    assert float(np.max(np.abs(samples))) > 0.0
    assert float(np.max(np.abs(samples))) <= 1.0
    assert adapter.active_notes == {60, 64, 67}

    adapter.handle_event(ChordReleased())
    assert adapter.active_notes == set()

    single = adapter.handle_event(NoteOn(69, velocity=90))
    assert single is not None
    assert adapter.active_notes == {69}
    adapter.handle_event(NoteOff(69))
    assert adapter.active_notes == set()
    adapter.close()
    assert backend.closed is True


def test_write_wav_creates_valid_pcm_file(tmp_path: Path) -> None:
    cfg = AudioConfig(instrument="sine", sample_rate=16000, volume=0.5, duration_ms=50)
    adapter = SynthesizerAudioAdapter(config=cfg, backend=NullAudioBackend())
    samples = adapter.synthesize_notes((60, 64, 67))
    wav_path = write_wav(tmp_path / "chord.wav", samples, cfg.sample_rate)
    assert wav_path.is_file()

    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == len(samples)


def test_midi_messages_and_adapter_lifecycle() -> None:
    assert note_on_message(60, velocity=100, channel=1) == bytes((0x91, 60, 100))
    assert note_off_message(60, velocity=0, channel=1) == bytes((0x81, 60, 0))
    assert all_notes_off_message(channel=2) == bytes((0xB2, 123, 0))

    with pytest.raises(ValueError):
        note_on_message(128)
    with pytest.raises(ValueError):
        note_on_message(60, channel=16)

    port = LoopbackMidiPort(name="mock-port")
    adapter = MidiOutputAdapter(port=port, config=MidiConfig(port_name="mock-port", channel=0))

    sent_c = adapter.handle_event(ChordChanged("C", ("C", "E", "G"), (60, 64, 67), velocity=90))
    assert len(sent_c) == 3
    assert adapter.active_notes == {60, 64, 67}

    # Changing chord must release active notes before sending new note-ons.
    sent_g = adapter.handle_event(ChordChanged("G", ("G", "B", "D"), (67, 71, 62), velocity=90))
    assert len(sent_g) == 6
    assert all((msg[0] & 0xF0) == 0x80 for msg in sent_g[:3])
    assert all((msg[0] & 0xF0) == 0x90 for msg in sent_g[3:])
    assert adapter.active_notes == {67, 71, 62}

    adapter.handle_event(ChordReleased())
    assert adapter.active_notes == set()

    adapter.handle_event(NoteOn(60, velocity=80))
    assert adapter.active_notes == {60}
    adapter.close()
    assert adapter.active_notes == set()
    assert port.is_open is False
    assert port.sent_messages[-1] == all_notes_off_message(0)


def test_output_router_dispatches_to_audio_and_midi() -> None:
    audio_backend = RecordingAudioBackend()
    audio_adapter = SynthesizerAudioAdapter(
        config=AudioConfig(instrument="sine", sample_rate=16000, duration_ms=50),
        backend=audio_backend,
    )
    midi_port = LoopbackMidiPort(name="router-loopback")
    midi_adapter = MidiOutputAdapter(port=midi_port)

    with OutputRouter(audio=audio_adapter, midi=midi_adapter) as router:
        assert router.enabled_outputs == ("audio", "midi")
        res = router.dispatch(ChordChanged("C", ("C", "E", "G"), (60, 64, 67)))
        assert "audio" in res and "midi" in res
        assert len(audio_backend.buffers) == 1
        assert len(midi_port.sent_messages) == 3

    assert audio_backend.closed is True
    assert midi_port.is_open is False
    assert midi_port.sent_messages[-1] == all_notes_off_message(0)


def test_workspace_containment_rejects_escaping_paths(tmp_path: Path) -> None:
    inside = resolve_workspace_path("artifacts/configs/audio.json", root=tmp_path)
    assert inside == (tmp_path / "artifacts" / "configs" / "audio.json").resolve()

    with pytest.raises(ValueError, match="escapes workspace"):
        resolve_workspace_path("../outside.json", root=tmp_path)

    outside_abs = tmp_path.parent / "outside.json"
    with pytest.raises(ValueError, match="escapes workspace"):
        resolve_workspace_path(outside_abs, root=tmp_path)

    with pytest.raises(ValueError, match="escapes workspace"):
        save_audio_config(AudioConfig(), "../escape_audio.json", root=tmp_path)

    with pytest.raises(ValueError, match="escapes workspace"):
        save_interface_config(MidiConfig(), "../escape_interface.json", root=tmp_path)


def test_device_discovery_handles_mocks_and_missing_hardware() -> None:
    cams = discover_cameras(max_indices=3, probe=lambda idx: idx == 1)
    assert [c.id for c in cams] == ["1"]

    def failing_probe(_: int) -> bool:
        raise RuntimeError("no camera driver")

    assert discover_cameras(max_indices=2, probe=failing_probe) == []

    mock_audio = [DeviceInfo(kind="audio", id="0", name="Virtual Speaker", details="channels=2")]
    mock_midi = [DeviceInfo(kind="midi", id="0", name="IAC Driver Bus 1")]
    discovered = discover_all_devices(
        max_cameras=2,
        camera_probe=lambda idx: idx == 0,
        audio_provider=lambda: mock_audio,
        midi_provider=lambda: mock_midi,
    )
    assert len(discovered["camera"]) == 1
    assert discovered["audio"] == mock_audio
    assert discovered["midi"] == mock_midi

    # Direct calls without hardware/optional packages must not raise.
    assert isinstance(discover_audio_devices(), list)
    assert isinstance(discover_midi_ports(), list)


def test_cli_device_audio_interface_and_testing_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. msh device list --json (with mocked discovery)
    monkeypatch.setattr(
        "music_hands.tasks.device.list.discover_all_devices",
        lambda max_cameras=4: {
            "camera": [DeviceInfo(kind="camera", id="0", name="MockCam")],
            "audio": [],
            "midi": [DeviceInfo(kind="midi", id="0", name="MockMIDI")],
        },
    )
    assert cli.main(["device", "list", "--json"]) == 0
    device_payload = json.loads(capsys.readouterr().out)
    assert device_payload["camera"][0]["name"] == "MockCam"
    assert device_payload["midi"][0]["name"] == "MockMIDI"

    # 2. msh audio instruments --json
    assert cli.main(["audio", "instruments", "--json"]) == 0
    instruments_payload = json.loads(capsys.readouterr().out)
    assert {item["name"] for item in instruments_payload} == {"sine", "electric_piano", "pad"}

    # 3. msh audio configure & msh interface connect inside code/artifacts/
    rel_dir = Path("artifacts/test_tmp_cli")
    audio_cfg_rel = rel_dir / "audio.json"
    iface_cfg_rel = rel_dir / "interface.json"
    wav_rel = rel_dir / "test_output.wav"

    root = workspace_root()
    try:
        assert (
            cli.main(
                [
                    "audio",
                    "configure",
                    "--instrument",
                    "pad",
                    "--sample-rate",
                    "22050",
                    "--volume",
                    "0.4",
                    "--duration-ms",
                    "80",
                    "--output",
                    str(audio_cfg_rel),
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert (root / audio_cfg_rel).is_file()

        assert (
            cli.main(
                [
                    "interface",
                    "connect",
                    "--port",
                    "MockSynth",
                    "--channel",
                    "2",
                    "--velocity",
                    "110",
                    "--dry-run",
                    "--output",
                    str(iface_cfg_rel),
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert (root / iface_cfg_rel).is_file()

        # 4. msh test audio --config ... --dry-run --render-wav ...
        assert (
            cli.main(
                [
                    "test",
                    "audio",
                    "--config",
                    str(audio_cfg_rel),
                    "--dry-run",
                    "--render-wav",
                    str(wav_rel),
                    "--json",
                ]
            )
            == 0
        )
        audio_test_payload = json.loads(capsys.readouterr().out)
        assert audio_test_payload["instrument"] == "pad"
        assert audio_test_payload["chords_played"] == ["C", "G", "Am", "F"]
        assert audio_test_payload["total_samples"] > 0
        assert (root / wav_rel).is_file()

        # 5. msh test interface --config ... --dry-run --loopback --json
        assert (
            cli.main(
                [
                    "test",
                    "interface",
                    "--config",
                    str(iface_cfg_rel),
                    "--dry-run",
                    "--loopback",
                    "--json",
                ]
            )
            == 0
        )
        iface_test_payload = json.loads(capsys.readouterr().out)
        assert iface_test_payload["port_name"] == "MockSynth"
        assert iface_test_payload["channel"] == 2
        assert iface_test_payload["chords_dispatched"] == ["C", "G", "Am", "F"]
        assert iface_test_payload["note_on_count"] == 12
        assert iface_test_payload["note_off_count"] == 12

        # 6. Escaping path via CLI returns non-zero exit code 1
        assert cli.main(["audio", "configure", "--output", "../outside.json"]) == 1
        capsys.readouterr()
    finally:
        for p in (root / audio_cfg_rel, root / iface_cfg_rel, root / wav_rel):
            if p.exists():
                p.unlink()
        test_dir = root / rel_dir
        if test_dir.exists():
            test_dir.rmdir()


def test_run_audio_and_interface_tests_directly(tmp_path: Path) -> None:
    audio_res = run_audio_test(
        AudioConfig(instrument="electric_piano", sample_rate=16000, duration_ms=40),
        dry_run=True,
        render_wav="artifacts/direct_test.wav",
        root=tmp_path,
    )
    assert audio_res.chords_played == ("C", "G", "Am", "F")
    assert (tmp_path / "artifacts" / "direct_test.wav").is_file()

    iface_res = run_interface_test(
        MidiConfig(port_name="DirectLoopback", channel=3, velocity=95, dry_run=True),
        dry_run=True,
        loopback=True,
    )
    assert iface_res.port_name == "DirectLoopback"
    assert iface_res.note_on_count == 12
    assert iface_res.note_off_count == 12


def test_config_loading_accepts_bom_and_rejects_malformed_types(tmp_path: Path) -> None:
    bom_audio = tmp_path / "bom_audio.json"
    bom_audio.write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"instrument": "sine", "duration_ms": 50}).encode()
    )
    audio_cfg = AudioConfig.load(bom_audio)
    assert audio_cfg.instrument == "sine"
    assert audio_cfg.duration_ms == 50

    bom_midi = tmp_path / "bom_midi.json"
    bom_midi.write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"port_name": "BomPort", "channel": 3}).encode()
    )
    midi_cfg = MidiConfig.load(bom_midi)
    assert midi_cfg.port_name == "BomPort"
    assert midi_cfg.channel == 3

    bad_audio_payloads = (
        {"sample_rate": "44100"},
        {"sample_rate": True},
        {"volume": "0.5"},
        {"duration_ms": None},
        {"instrument": 5},
        {"device": 12},
    )
    for index, payload in enumerate(bad_audio_payloads):
        path = tmp_path / f"bad_audio_{index}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            AudioConfig.load(path)

    bad_midi_payloads = (
        {"channel": "2"},
        {"channel": True},
        {"velocity": "100"},
        {"port_name": 123},
        {"protocol": 7},
        {"dry_run": "false"},
    )
    for index, payload in enumerate(bad_midi_payloads):
        path = tmp_path / f"bad_midi_{index}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            MidiConfig.load(path)

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid audio config JSON"):
        AudioConfig.load(malformed)
    with pytest.raises(ValueError, match="Invalid MIDI config JSON"):
        MidiConfig.load(malformed)


def test_midi_adapter_tracks_active_note_channels() -> None:
    port = LoopbackMidiPort(name="channel-lifecycle")
    adapter = MidiOutputAdapter(port=port, config=MidiConfig(channel=0))

    adapter.handle_event(ChordChanged("C", ("C",), (60,), velocity=90, channel=5))
    assert adapter.active_notes == {60}
    released = adapter.release_all()
    assert released == [note_off_message(60, channel=5), all_notes_off_message(5)]
    assert port.sent_messages[-1] == all_notes_off_message(5)
    assert adapter.active_notes == set()

    adapter.handle_event(ChordChanged("C", ("C",), (60,), velocity=90, channel=2))
    changed = adapter.handle_event(ChordChanged("G", ("G",), (67,), velocity=90, channel=3))
    assert changed == [
        note_off_message(60, channel=2),
        note_on_message(67, velocity=90, channel=3),
    ]

    released = adapter.handle_event(ChordReleased(midi_notes=(67,)))
    assert released == [note_off_message(67, channel=3)]

    adapter.handle_event(ChordChanged("C", ("C",), (60,), channel=4))
    released = adapter.handle_event(ChordReleased(midi_notes=(60,)))
    assert released == [note_off_message(60, channel=4)]
