"""Discover available cameras, audio output devices, and MIDI ports."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DeviceInfo:
    """Normalized description of a discovered hardware or virtual device."""

    kind: str
    id: str
    name: str
    available: bool = True
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _probe_cv2_camera(index: int) -> bool:
    try:
        import cv2
    except Exception:
        return False
    cap = None
    try:
        if hasattr(cv2, "setLogLevel"):
            cv2.setLogLevel(0)
        cap = cv2.VideoCapture(index)
        return bool(cap is not None and cap.isOpened())
    except Exception:
        return False
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def discover_cameras(
    max_indices: int = 4,
    probe: Callable[[int], bool] | None = None,
) -> list[DeviceInfo]:
    """Discover available camera indices without failing if no camera is attached."""
    if max_indices < 0:
        raise ValueError(f"max_indices must be nonnegative, got {max_indices}")
    probe_fn = probe or _probe_cv2_camera
    devices: list[DeviceInfo] = []
    for idx in range(max_indices):
        try:
            opened = bool(probe_fn(idx))
        except Exception:
            opened = False
        if opened:
            devices.append(
                DeviceInfo(
                    kind="camera",
                    id=str(idx),
                    name=f"Camera {idx}",
                    available=True,
                    details="OpenCV VideoCapture",
                )
            )
    return devices


def discover_audio_devices(
    provider: Callable[[], list[DeviceInfo]] | None = None,
) -> list[DeviceInfo]:
    """Discover available audio output devices, returning [] if drivers are unavailable."""
    if provider is not None:
        return list(provider())
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except Exception:
        return []
    try:
        raw_devices = sd.query_devices()
    except Exception:
        return []
    devices: list[DeviceInfo] = []
    for idx, dev in enumerate(raw_devices):
        max_out = int(dev.get("max_output_channels", 0))
        if max_out > 0:
            name = str(dev.get("name", f"Audio Device {idx}"))
            sr = dev.get("default_samplerate", "")
            devices.append(
                DeviceInfo(
                    kind="audio",
                    id=str(idx),
                    name=name,
                    available=True,
                    details=f"channels={max_out}, default_sr={sr}",
                )
            )
    return devices


def discover_midi_ports(
    provider: Callable[[], list[DeviceInfo]] | None = None,
) -> list[DeviceInfo]:
    """Discover available MIDI output ports, returning [] if drivers are unavailable."""
    if provider is not None:
        return list(provider())
    try:
        import mido  # type: ignore[import-not-found]
    except Exception:
        return []
    try:
        port_names = mido.get_output_names()
    except Exception:
        return []
    return [
        DeviceInfo(
            kind="midi",
            id=str(idx),
            name=str(port_name),
            available=True,
            details="MIDI output port",
        )
        for idx, port_name in enumerate(port_names)
    ]


def discover_all_devices(
    *,
    max_cameras: int = 4,
    camera_probe: Callable[[int], bool] | None = None,
    audio_provider: Callable[[], list[DeviceInfo]] | None = None,
    midi_provider: Callable[[], list[DeviceInfo]] | None = None,
) -> dict[str, list[DeviceInfo]]:
    """Discover cameras, audio output devices, and MIDI ports."""
    return {
        "camera": discover_cameras(max_indices=max_cameras, probe=camera_probe),
        "audio": discover_audio_devices(provider=audio_provider),
        "midi": discover_midi_ports(provider=midi_provider),
    }


def run(args: argparse.Namespace) -> int:
    """Execute `msh device list`."""
    discovered = discover_all_devices(max_cameras=args.max_cameras)
    selected_kinds = ("camera", "audio", "midi") if args.kind == "all" else (args.kind,)
    filtered = {kind: discovered[kind] for kind in selected_kinds}

    if args.json:
        payload = {kind: [dev.to_dict() for dev in devs] for kind, devs in filtered.items()}
        print(json.dumps(payload, indent=2))
        return 0

    for kind in selected_kinds:
        devs = filtered[kind]
        print(f"[{kind}] ({len(devs)} found)")
        if not devs:
            print("  (none)")
            continue
        for dev in devs:
            detail_suffix = f" - {dev.details}" if dev.details else ""
            print(f"  {dev.id}: {dev.name}{detail_suffix}")
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure `msh device list` arguments."""
    subparser.add_argument(
        "--kind",
        choices=("all", "camera", "audio", "midi"),
        default="all",
        help="Device category to list",
    )
    subparser.add_argument(
        "--max-cameras",
        type=int,
        default=4,
        help="Maximum number of camera indices to probe",
    )
    subparser.add_argument("--json", action="store_true", help="Print output as JSON")
    subparser.set_defaults(handler=run)
