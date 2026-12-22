"""Local recording-to-profile bindings for checkout-based playback and export."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import cv2

from .ice import IceCleaner

REGISTRY = Path(__file__).resolve().parents[2] / "out" / "league" / "registry.json"


def _read() -> dict:
    if not REGISTRY.exists():
        return {}
    records = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if not isinstance(records, dict):
        raise ValueError("Invalid ice registry")
    return records


def recording_directory() -> str:
    """Open local file pickers near this checkout's recordings, including after a restart."""
    try:
        for name in reversed(_read()):
            folder = Path(name).parent
            if folder.is_absolute() and not str(folder).startswith(("//", "\\\\")) and folder.is_dir():
                return str(folder)
    except (OSError, ValueError, TypeError):
        pass
    return os.getcwd()


def _stamp(path: Path) -> list[int]:
    stat = path.stat()
    if not path.is_file():
        raise ValueError("Expected a regular file")
    return [stat.st_size, stat.st_mtime_ns]


def _profile(name: str) -> Path:
    folder = REGISTRY.parent / "profiles"
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() != ".npz":
        raise ValueError("Expected a local .npz filename")
    path = (folder / name).resolve(strict=True)
    if path.parent != folder.resolve() or path.name != name:
        raise ValueError("Expected a file inside the local profiles directory")
    return path


def register(video: Path, profile: Path) -> None:
    """Bind an existing calibration to one recording. Never guess from a basename."""
    video = video.resolve(strict=True)
    profile = profile.resolve(strict=True)
    if profile.parent != (REGISTRY.parent / "profiles").resolve():
        raise ValueError("Place the .npz inside out/league/profiles before registering it")
    IceCleaner.load(_profile(profile.name))
    records = _read()
    records[os.path.normcase(str(video))] = {
        "recording": _stamp(video), "profile": profile.name, "calibration": _stamp(profile),
    }
    with NamedTemporaryFile(mode="w", dir=REGISTRY.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(records, tmp, indent=2, ensure_ascii=False)
    Path(tmp.name).replace(REGISTRY)


def load_registered(source: str | Path | None) -> IceCleaner | None:
    """Return a fresh tracker. Missing, changed or broken bindings leave ice untouched."""
    if not source:
        return None
    try:
        video = Path(source).resolve(strict=True)
        row = _read().get(os.path.normcase(str(video)))
        if not isinstance(row, dict) or row.get("recording") != _stamp(video):
            return None
        profile = _profile(row.get("profile"))
        if row.get("calibration") == _stamp(profile):
            return IceCleaner.load(profile)
    except (OSError, ValueError, TypeError, RuntimeError, BadZipFile, EOFError, KeyError, cv2.error):
        pass
    return None
