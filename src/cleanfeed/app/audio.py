"""Playback clocks. The audio clock is the master: video frames are presented against it.

PySide6-Essentials ships without QtMultimedia, so audio goes straight to the Windows waveOut API
through ctypes (no extra packages). FFmpeg decodes the file's audio to 48 kHz stereo s16 PCM in a
subprocess; a feeder thread keeps a few short buffers queued in the device, and the clock is the
device's played-sample counter (``waveOutGetPosition``), so it advances exactly as fast as sound
leaves the speakers. Where waveOut is unavailable (other OS, no device, no audio stream) the clock
falls back to a wall clock with the same interface.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
import time
from ctypes import wintypes

from ..video import FFMPEG

RATE = 48000
CHANNELS = 2
BYTES_PER_FRAME = 2 * CHANNELS
CHUNK_FRAMES = RATE // 50          # 20 ms per device buffer
QUEUED_BUFFERS = 8                 # ~160 ms queued in the device


class WallClock:
    """Media clock driven by ``perf_counter``. Also the fallback when there is no audio."""

    kind = "wall"

    def __init__(self) -> None:
        self._base = 0.0
        self._t0 = time.perf_counter()
        self._playing = False

    def start(self, position: float, playing: bool) -> None:
        self._base, self._t0, self._playing = position, time.perf_counter(), playing

    def position(self) -> float:
        if not self._playing:
            return self._base
        return self._base + time.perf_counter() - self._t0

    def play(self) -> None:
        if not self._playing:
            self._t0, self._playing = time.perf_counter(), True

    def pause(self) -> None:
        if self._playing:
            self._base, self._playing = self.position(), False

    @property
    def playing(self) -> bool:
        return self._playing

    def set_muted(self, muted: bool) -> None:
        pass

    def close(self) -> None:
        self._playing = False


# --- waveOut via ctypes --------------------------------------------------------------------------

WAVE_MAPPER = 0xFFFFFFFF
WHDR_DONE = 0x1
TIME_SAMPLES = 0x2


class _WAVEFORMATEX(ctypes.Structure):
    _fields_ = [("wFormatTag", wintypes.WORD), ("nChannels", wintypes.WORD), ("nSamplesPerSec", wintypes.DWORD),
                ("nAvgBytesPerSec", wintypes.DWORD), ("nBlockAlign", wintypes.WORD),
                ("wBitsPerSample", wintypes.WORD), ("cbSize", wintypes.WORD)]


class _WAVEHDR(ctypes.Structure):
    pass


_WAVEHDR._fields_ = [("lpData", ctypes.c_void_p), ("dwBufferLength", wintypes.DWORD),
                     ("dwBytesRecorded", wintypes.DWORD), ("dwUser", ctypes.c_size_t),
                     ("dwFlags", wintypes.DWORD), ("dwLoops", wintypes.DWORD),
                     ("lpNext", ctypes.POINTER(_WAVEHDR)), ("reserved", ctypes.c_size_t)]


class _MMTIME(ctypes.Structure):
    _fields_ = [("wType", wintypes.UINT), ("u", wintypes.DWORD * 2)]


def _winmm():
    if sys.platform != "win32":
        return None
    try:
        mm = ctypes.WinDLL("winmm")
    except OSError:
        return None
    h, p, u = wintypes.HANDLE, ctypes.c_void_p, wintypes.UINT
    mm.waveOutGetNumDevs.argtypes = []
    mm.waveOutOpen.argtypes = [ctypes.POINTER(wintypes.HANDLE), u, p, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD]
    for name in ("waveOutPrepareHeader", "waveOutUnprepareHeader", "waveOutWrite", "waveOutGetPosition"):
        getattr(mm, name).argtypes = [h, p, u]
    for name in ("waveOutPause", "waveOutRestart", "waveOutReset", "waveOutClose"):
        getattr(mm, name).argtypes = [h]
    mm.waveOutSetVolume.argtypes = [h, wintypes.DWORD]
    for name in ("waveOutGetNumDevs", "waveOutOpen", "waveOutPrepareHeader", "waveOutUnprepareHeader", "waveOutWrite",
                 "waveOutGetPosition", "waveOutPause", "waveOutRestart", "waveOutReset", "waveOutClose",
                 "waveOutSetVolume"):
        getattr(mm, name).restype = u
    return mm


class _Buffer:
    def __init__(self, size: int):
        self.data = ctypes.create_string_buffer(size)
        self.hdr = _WAVEHDR()
        self.hdr.lpData = ctypes.cast(self.data, ctypes.c_void_p)
        self.prepared = False
        self.busy = False


class WaveOutClock:
    """Audio playback whose played-sample counter is the media clock."""

    kind = "audio"

    def __init__(self, path: str):
        self.path = path
        self._mm = _winmm()
        if self._mm is None or self._mm.waveOutGetNumDevs() == 0:
            raise RuntimeError("no waveOut device")
        self._lock = threading.RLock()
        self._handle = wintypes.HANDLE()
        self._base = 0.0
        self._playing = False
        self._muted = False
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._eof_at: float | None = None      # wall time when the last buffer finished playing
        self._eof_pos = 0.0
        self._open_device()

    # device -------------------------------------------------------------------------------------
    def _open_device(self) -> None:
        fmt = _WAVEFORMATEX(1, CHANNELS, RATE, RATE * BYTES_PER_FRAME, BYTES_PER_FRAME, 16, 0)
        rc = self._mm.waveOutOpen(ctypes.byref(self._handle), WAVE_MAPPER, ctypes.byref(fmt), 0, 0, 0)
        if rc != 0:
            raise RuntimeError(f"waveOutOpen failed ({rc})")
        self._mm.waveOutPause(self._handle)
        self._buffers = [_Buffer(CHUNK_FRAMES * BYTES_PER_FRAME) for _ in range(QUEUED_BUFFERS)]
        self._apply_volume()

    def _apply_volume(self) -> None:
        self._mm.waveOutSetVolume(self._handle, 0 if self._muted else 0xFFFFFFFF)

    def _device_seconds(self) -> float:
        t = _MMTIME()
        t.wType = TIME_SAMPLES
        self._mm.waveOutGetPosition(self._handle, ctypes.byref(t), ctypes.sizeof(t))
        if t.wType != TIME_SAMPLES:   # driver could not give samples; it filled bytes instead
            return t.u[0] / (RATE * BYTES_PER_FRAME)
        return t.u[0] / RATE

    def _reset_device(self) -> None:
        self._mm.waveOutReset(self._handle)     # returns all buffers, position back to 0
        for b in self._buffers:
            if b.prepared:
                self._mm.waveOutUnprepareHeader(self._handle, ctypes.byref(b.hdr), ctypes.sizeof(b.hdr))
                b.prepared = False
            b.busy = False

    # feeder -------------------------------------------------------------------------------------
    def _feed(self, proc: subprocess.Popen, stop: threading.Event) -> None:
        assert proc.stdout is not None
        size = CHUNK_FRAMES * BYTES_PER_FRAME
        eof = False
        while not stop.is_set():
            idle = True
            with self._lock:
                if stop.is_set():
                    break
                for b in self._buffers:
                    if b.busy and b.hdr.dwFlags & WHDR_DONE:
                        b.busy = False
                pending = [b for b in self._buffers if not b.busy]
                if eof and len(pending) == len(self._buffers):
                    self._eof_pos = self._base + self._device_seconds()
                    self._eof_at = time.perf_counter()
                    break
            if not eof and pending:
                b = pending[0]
                chunk = proc.stdout.read(size)
                if not chunk:
                    eof = True
                    continue
                with self._lock:
                    if stop.is_set():
                        break
                    ctypes.memmove(b.data, chunk, len(chunk))
                    b.hdr.dwBufferLength = len(chunk)
                    b.hdr.dwFlags = 0
                    self._mm.waveOutPrepareHeader(self._handle, ctypes.byref(b.hdr), ctypes.sizeof(b.hdr))
                    b.prepared = True
                    b.busy = True
                    self._mm.waveOutWrite(self._handle, ctypes.byref(b.hdr), ctypes.sizeof(b.hdr))
                idle = False
            if idle:
                time.sleep(0.004)

    def _stop_feeder(self) -> None:
        self._stop.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._proc is not None:
            self._proc.wait()
        self._proc = self._thread = None

    # public API (same as WallClock) --------------------------------------------------------------
    def start(self, position: float, playing: bool) -> None:
        self._stop_feeder()
        with self._lock:
            self._reset_device()
            self._mm.waveOutPause(self._handle)
            self._base = position
            self._eof_at = None
            self._playing = False
        cmd = [FFMPEG, "-v", "error", "-nostdin"]
        if position > 0:
            cmd += ["-ss", f"{position:.6f}"]
        cmd += ["-i", self.path, "-vn", "-f", "s16le", "-ac", str(CHANNELS), "-ar", str(RATE), "-"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._feed, args=(self._proc, self._stop), daemon=True,
                                        name="cleanfeed-audio")
        self._thread.start()
        if playing:
            self.play()

    def position(self) -> float:
        with self._lock:
            if self._eof_at is not None:    # audio ran out: keep time moving on the wall clock
                return self._eof_pos + (time.perf_counter() - self._eof_at if self._playing else 0.0)
            return self._base + self._device_seconds()

    def play(self) -> None:
        with self._lock:
            if not self._playing:
                if self._eof_at is not None:
                    self._eof_at = time.perf_counter()
                self._mm.waveOutRestart(self._handle)
                self._playing = True

    def pause(self) -> None:
        with self._lock:
            if self._playing:
                if self._eof_at is not None:
                    self._eof_pos = self.position()
                self._mm.waveOutPause(self._handle)
                self._playing = False

    @property
    def playing(self) -> bool:
        return self._playing

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = muted
            self._apply_volume()

    def close(self) -> None:
        self._stop_feeder()
        with self._lock:
            if self._handle:
                self._reset_device()
                self._mm.waveOutClose(self._handle)
                self._handle = wintypes.HANDLE()
            self._playing = False


def make_clock(path: str | None, has_audio: bool, enable_audio: bool = True) -> WallClock | WaveOutClock:
    """Audio-master clock when the file has audio and a device is available, else a wall clock."""
    if path and has_audio and enable_audio:
        try:
            return WaveOutClock(path)
        except Exception:
            pass
    return WallClock()
