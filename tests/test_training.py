import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from music_hands.app import format_legend_lines, run
from music_hands.chords import GESTURES_BY_LABEL, LABELS, NO_CHORD, load_mapping
from music_hands.classifier import ChordClassifier, extract_features
from music_hands.cli import main as msh_main
from music_hands.collect import collect, gesture_labels
from music_hands.core.events import ChordChanged, ChordReleased
from music_hands.core.outputs.live_audio import LiveChordSynth
from music_hands.dataset import Sample, append_take, load_samples, split_by_take
from music_hands.gestures import FINGERTIPS, Point
from music_hands.train import main as train_main
from music_hands.train import train_and_evaluate


def pose(label: str, offset: float = 0.0) -> tuple[Point, ...]:
    points = [(0.0, 0.0, 0.0)] * 21
    points[0] = (0.0, -1.0, 0.0)
    points[9] = (0.0, 0.0, 0.0)
    points[5] = (-0.5, 0.0, 0.0)
    points[17] = (0.5, 0.0, 0.0)
    for index, tip in enumerate(FINGERTIPS.values(), start=1):
        points[tip] = (index * 0.4, 1.0, 0.0)
    gesture = GESTURES_BY_LABEL.get(label)
    if gesture is not None:
        x, y, z = points[FINGERTIPS[gesture]]
        points[4] = (x + offset, y, z)
    else:
        points[4] = (-1.0 + offset, 0.0, 0.0)
    return tuple(points)


@pytest.fixture
def samples() -> list[Sample]:
    return [
        Sample(label, f"{label}-{take}", pose(label, offset=take * 0.01 + frame * 0.001))
        for label in LABELS
        for take in range(4)
        for frame in range(3)
    ]


def test_features_are_invariant_to_pose_orientation_scale_and_translation() -> None:
    landmarks = pose("Am")
    transformed = [(-3 * y + 10, 3 * x - 2, -3 * z + 1) for x, y, z in landmarks]
    original_features = extract_features(landmarks)
    assert len(original_features) == 210
    assert np.allclose(original_features, extract_features(transformed))
    assert extract_features([]) is None


def test_dataset_round_trip_and_take_split(tmp_path: Path, samples: list[Sample]) -> None:
    path = tmp_path / "samples.jsonl"
    for sample in samples:
        append_take(path, sample.label, sample.take, [sample.landmarks])
    assert load_samples(path) == samples
    training, validation = split_by_take(samples)
    assert {sample.take for sample in training}.isdisjoint(sample.take for sample in validation)
    assert {sample.label for sample in training} == set(LABELS)
    assert {sample.label for sample in validation} == set(LABELS)
    assert split_by_take(samples) == (training, validation)


def test_invalid_annotation_and_missing_label_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    path.write_text(
        json.dumps({"label": "wrong", "take": "1", "landmarks": pose("C")}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid dataset record"):
        load_samples(path)
    with pytest.raises(ValueError, match="two independent takes"):
        split_by_take([Sample("C", "first", pose("C"))])


def test_classifier_trains_evaluates_and_round_trips(tmp_path: Path, samples: list[Sample]) -> None:
    classifier, report = train_and_evaluate(samples)
    assert report["classifier"]["macro_f1"] == pytest.approx(1.0)
    assert report["geometry_baseline"]["macro_f1"] == pytest.approx(1.0)
    assert set(report["training_takes"]).isdisjoint(report["validation_takes"])
    assert len(report["classifier"]["confusion_matrix"]) == len(LABELS)
    path = tmp_path / "model.json"
    classifier.save(path)
    loaded = ChordClassifier.load(path)
    for label in LABELS:
        prediction = loaded.predict(pose(label))
        assert prediction.label == label
        original = classifier.predict(pose(label))
        assert original.label == prediction.label
        assert original.confidence == pytest.approx(prediction.confidence)
    assert loaded.predict(pose("C"), min_confidence=1.0).label == NO_CHORD
    assert loaded.predict([]).label == NO_CHORD


def test_classifier_rejects_invalid_model(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"feature_version":"wrong","labels":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid chord classifier"):
        ChordClassifier.load(path)


def test_collector_writes_the_manually_selected_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = [
        SimpleNamespace(points=pose("C"), image=None, timestamp=t) for t in (0, 10, 310, 410, 420)
    ]
    keys = iter((ord("1"), ord(" "), 255, 255, ord("q")))

    @contextmanager
    def fake_camera(camera_index, model):
        yield iter(frames)

    camera = SimpleNamespace(open_hand_camera=fake_camera, show_frame=lambda *args: next(keys))
    monkeypatch.setitem(sys.modules, "music_hands.camera", camera)
    path = tmp_path / "captured.jsonl"
    collect(0, Path("unused.task"), path, samples_per_take=2)
    captured = load_samples(path)
    assert [sample.label for sample in captured] == ["C", "C"]
    assert len({sample.take for sample in captured}) == 1


def test_training_command_saves_classifier_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, samples: list[Sample]
) -> None:
    dataset = tmp_path / "samples.jsonl"
    output = tmp_path / "classifier.json"
    report = tmp_path / "report.json"
    for sample in samples:
        append_take(dataset, sample.label, sample.take, [sample.landmarks])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "music-hands-train",
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--report",
            str(report),
        ],
    )
    train_main()
    assert ChordClassifier.load(output).predict(pose("F")).label == "F"
    metrics = json.loads(report.read_text(encoding="utf-8"))
    assert metrics["classifier"]["accuracy"] == pytest.approx(1.0)


def test_live_recognition_uses_trained_classifier(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, samples: list[Sample]
) -> None:
    classifier, _ = train_and_evaluate(samples)
    frames = [
        SimpleNamespace(points=pose("Am"), image=None, timestamp=0),
        SimpleNamespace(points=(), image=None, timestamp=100),
    ]
    keys = iter((255, ord("q")))

    @contextmanager
    def fake_camera(camera_index, model):
        yield iter(frames)

    monkeypatch.setitem(
        sys.modules,
        "music_hands.camera",
        SimpleNamespace(open_hand_camera=fake_camera, show_frame=lambda *args: next(keys)),
    )
    run(0, Path("unused.task"), threshold=0.25, stable_ms=0, classifier=classifier)
    output = capsys.readouterr().out
    assert "Chord: Am  A C E" in output
    assert "Chord: None" in output


def test_msh_play_streams_live_classifier_chords(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, samples: list[Sample]
) -> None:
    classifier, _ = train_and_evaluate(samples)
    classifier_path = tmp_path / "classifier.json"
    classifier.save(classifier_path)
    camera_model = tmp_path / "camera.task"
    camera_model.touch()
    frames = [
        SimpleNamespace(points=points, image=None, timestamp=index * 100)
        for index, points in enumerate(
            (pose("C"), pose("C"), pose("Am"), pose(NO_CHORD), pose("Am"), (), pose("C"))
        )
    ]
    events = []
    blocks = []
    closed = []
    handle_event = LiveChordSynth.handle_event

    def capture_event(synth, event):
        events.append(event)
        handle_event(synth, event)

    monkeypatch.setattr(LiveChordSynth, "handle_event", capture_event)

    @contextmanager
    def fake_camera(_index, model, *, reject_multiple):
        assert model == camera_model
        assert reject_multiple
        yield iter(frames)

    @contextmanager
    def output_stream(*, samplerate, channels, callback, **_):
        assert samplerate == 44100
        assert channels == 1
        fake_sounddevice.callback = callback
        try:
            yield
        finally:
            closed.append(True)

    def show_frame(*_):
        for _ in range(2):
            block = np.zeros((22050, 1), dtype=np.float32)
            fake_sounddevice.callback(block, len(block), None, None)
            blocks.append(block)
        return ord("q") if len(blocks) == 2 * len(frames) else 255

    fake_sounddevice = SimpleNamespace(OutputStream=output_stream, PortAudioError=OSError)
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)
    monkeypatch.setitem(
        sys.modules,
        "music_hands.camera",
        SimpleNamespace(open_hand_camera=fake_camera, show_frame=show_frame),
    )

    assert (
        msh_main(
            [
                "play",
                "--model",
                str(camera_model),
                "--classifier",
                str(classifier_path),
                "--stable-ms",
                "0",
            ]
        )
        == 0
    )
    assert [(type(event), event.chord_name) for event in events] == [
        (ChordChanged, "C"),
        (ChordChanged, "Am"),
        (ChordReleased, None),
        (ChordChanged, "Am"),
        (ChordReleased, None),
        (ChordChanged, "C"),
    ]
    assert events[0].midi_notes == (60, 64, 67)
    assert np.any(blocks[3])  # Same chord still audible after two seconds of output.
    assert np.any(blocks[6]) and not np.any(blocks[7])  # Neutral fades to silence.
    assert np.any(blocks[10]) and not np.any(blocks[11])  # Tracking loss also releases.
    assert np.any(blocks[13]) and closed  # Quitting while a chord is held closes output.


def test_custom_gesture_collection_training_and_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    classes = gesture_labels(["my-pose"])
    frames = [
        SimpleNamespace(points=pose("C"), image=None, timestamp=t) for t in (0, 10, 310, 410, 420)
    ]
    keys = iter((ord("1"), ord(" "), 255, 255, ord("q")))

    @contextmanager
    def fake_camera(camera_index, model):
        yield iter(frames)

    camera = SimpleNamespace(open_hand_camera=fake_camera, show_frame=lambda *args: next(keys))
    monkeypatch.setitem(sys.modules, "music_hands.camera", camera)
    dataset = tmp_path / "gestures.jsonl"
    collect(0, Path("unused.task"), dataset, 2, classes)
    assert [sample.label for sample in load_samples(dataset, classes)] == ["my-pose"] * 2
    append_take(dataset, "my-pose", "second-pose", [pose("C")], classes)
    for take in ("neutral-one", "neutral-two"):
        append_take(dataset, NO_CHORD, take, [pose(NO_CHORD)], classes)
    classifier, report = train_and_evaluate(load_samples(dataset, classes), classes=classes)
    assert report["classifier"]["accuracy"] == pytest.approx(1.0)
    assert report["geometry_baseline"] is None
    model = tmp_path / "classifier.json"
    classifier.save(model)
    classifier = ChordClassifier.load(model)
    assert classifier.predict(pose("C")).label == "my-pose"

    mapping_file = tmp_path / "mapping.json"
    mapping_file.write_text('{"my-pose": "G"}', encoding="utf-8")
    frames = [SimpleNamespace(points=pose("C"), image=None, timestamp=0)]
    keys = iter((ord("q"),))
    run(0, Path("unused.task"), 0.25, 0, classifier, mapping=load_mapping(mapping_file, classes))
    assert "Gesture: my-pose | Chord: G  G B D" in capsys.readouterr().out

    mapping_file.write_text(
        '{"my-pose": {"name": "Dm", "notes": ["D", "F", "A"]}}', encoding="utf-8"
    )
    keys = iter((ord("Q"),))
    run(0, Path("unused.task"), 0.25, 0, classifier, mapping=load_mapping(mapping_file, classes))
    assert "Gesture: my-pose | Chord: Dm  D F A" in capsys.readouterr().out


def test_legend_wraps_nine_poses_and_mapping_reports_unknown_preset(tmp_path: Path) -> None:
    nine_labels = (
        "count_1",
        "count_2",
        "count_3",
        "count_4",
        "count_5",
        "pinch_index",
        "pinch_middle",
        "pinch_ring",
        "pinch_pinky",
        NO_CHORD,
    )
    bank = load_mapping(Path("docs/chord-bank-c-major.json"), nine_labels)
    lines = format_legend_lines(nine_labels, bank)
    assert len(lines) == 3
    assert all(len(line) < 80 for line in lines)

    bad_mapping = tmp_path / "bad_mapping.json"
    bad_mapping.write_text('{"count_1": "Dm"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown preset chord 'Dm'"):
        load_mapping(bad_mapping, nine_labels)
