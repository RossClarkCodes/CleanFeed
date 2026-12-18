import subprocess

from cleanfeed.gpu_video import GpuVideoReader, GpuVideoWriter

src = "data/footage/dev/synthetic_pan_from_still.mp4"
r = GpuVideoReader(src, max_frames=120)
w = GpuVideoWriter("out/gw_test.mp4", r.width, r.height, r.info.fps, audio_from=src)
orig = subprocess.call
def spy(cmd, *a, **k):
    print("CMD:", " ".join(map(str, cmd)))
    return orig(cmd, *a, **k)
subprocess.call = spy
for f in r:
    w.write(f)
print("rc", w.close())
