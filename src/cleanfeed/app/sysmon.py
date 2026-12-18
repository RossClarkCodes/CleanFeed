"""System monitor for the diagnostics overlay: GPU (nvidia-smi), torch VRAM, CPU. Polls at most 1 Hz."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def query_nvidia_smi(timeout: float = 2.0) -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=timeout, creationflags=_NO_WINDOW).stdout
        util, used, total = (float(x) for x in out.strip().splitlines()[0].split(","))
        return {"util": util, "mem_used": used, "mem_total": total}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class SystemMonitor:
    """Background poller; ``snapshot`` is replaced atomically, read it from any thread."""

    def __init__(self, interval: float = 1.0):
        self.interval = max(1.0, interval)
        self.snapshot: dict = {}
        self._enabled = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="cleanfeed-sysmon")
        self._thread.start()
        try:
            import psutil

            self._proc = psutil.Process(os.getpid())
            self._psutil = psutil
            self._proc.cpu_percent(None)
            psutil.cpu_percent(None)
        except Exception:
            self._psutil = None

    def set_enabled(self, on: bool) -> None:
        self._enabled.set() if on else self._enabled.clear()

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._enabled.wait(0.5):
                continue
            snap: dict = {"gpu": query_nvidia_smi()}
            torch = sys.modules.get("torch")
            try:
                if torch is not None and torch.cuda.is_available():
                    snap["torch_mb"] = torch.cuda.memory_allocated() / 2**20
            except Exception:
                pass
            if self._psutil is not None:
                try:
                    snap["cpu_proc"] = self._proc.cpu_percent(None) / (os.cpu_count() or 1)
                    snap["cpu_sys"] = self._psutil.cpu_percent(None)
                except Exception:
                    pass
            self.snapshot = snap
            self._stop.wait(self.interval)

    def close(self) -> None:
        self._stop.set()
        self._enabled.set()
