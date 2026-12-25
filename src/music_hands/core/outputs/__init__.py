"""Audio and external MIDI output adapters and routing."""

from music_hands.core.events import (
    ChordChanged,
    ChordReleased,
    MusicalEvent,
    NoteOff,
    NoteOn,
    chord_to_midi_notes,
    midi_to_freq,
    note_name_to_midi,
)
from music_hands.core.outputs.audio import (
    BUILTIN_INSTRUMENTS,
    AudioBackend,
    AudioConfig,
    InstrumentSpec,
    NullAudioBackend,
    RecordingAudioBackend,
    SoundDeviceAudioBackend,
    SynthesizerAudioAdapter,
    write_wav,
)
from music_hands.core.outputs.midi import (
    LoopbackMidiPort,
    MidiConfig,
    MidiOutputAdapter,
    MidiPort,
    MidoMidiPort,
    all_notes_off_message,
    note_off_message,
    note_on_message,
)
from music_hands.core.outputs.router import OutputRouter

__all__ = [
    "AudioBackend",
    "AudioConfig",
    "BUILTIN_INSTRUMENTS",
    "ChordChanged",
    "ChordReleased",
    "InstrumentSpec",
    "LoopbackMidiPort",
    "MidiConfig",
    "MidiOutputAdapter",
    "MidiPort",
    "MidoMidiPort",
    "MusicalEvent",
    "NoteOff",
    "NoteOn",
    "NullAudioBackend",
    "OutputRouter",
    "RecordingAudioBackend",
    "SoundDeviceAudioBackend",
    "SynthesizerAudioAdapter",
    "all_notes_off_message",
    "chord_to_midi_notes",
    "midi_to_freq",
    "note_name_to_midi",
    "note_off_message",
    "note_on_message",
    "write_wav",
]
