"""An encoder can return the previous packet after reading the next input."""

from collections import deque
from io import BytesIO
from types import SimpleNamespace

import pytest


def test_delayed_packets_hold_distinct_surfaces(monkeypatch):
    torch = pytest.importorskip("torch")
    from cleanfeed.gpu_video import GpuVideoWriter

    class DelayedEncoder:
        def __init__(self):
            self.pending = deque()

        def Encode(self, surface):
            self.pending.append(surface)
            if len(self.pending) > 3:
                ready = self.pending.popleft()
                yield {"data": bytes(ready[0, 0].tolist())}

    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    writer = object.__new__(GpuVideoWriter)
    writer.enc = DelayedEncoder()
    writer.es = BytesIO()
    writer.frames = 0
    writer._free = deque()
    writer._submitted = deque()
    for j in range(18):
        writer.write(torch.full((3, 7, 3), j, dtype=torch.uint8))
    assert writer.es.getvalue() == b"".join(bytes((j, j, j, 255)) for j in range(15))
    assert len(writer._free) == 1 and len(writer._submitted) == 3
    assert [int(t[0, 0, 0]) for t in writer._submitted] == [15, 16, 17]
