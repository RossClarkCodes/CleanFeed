"""Probe: GPU-resident decode -> torch -> encode with PyNvVideoCodec (MIT). Measures throughput."""
import time

import PyNvVideoCodec as nvc
import torch

SRC = "data/footage/dev/synthetic_pan_from_still.mp4"
dec = nvc.ThreadedDecoder(SRC, buffer_size=8, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)
meta = dec.get_stream_metadata()
print("meta:", {k: getattr(meta, k) for k in dir(meta) if not k.startswith("_")})
frames = []
t = time.perf_counter()
n = 0
while True:
    batch = dec.get_batch_frames(4)
    if not batch:
        break
    for fr in batch:
        x = torch.from_dlpack(fr) if hasattr(fr, "__dlpack__") else torch.as_tensor(fr, device="cuda")
        if n == 0:
            print("frame tensor:", x.shape, x.dtype, x.device, x.stride())
        frames.append(x.clone())   # decoder surfaces are recycled; clone into our own buffer
        n += 1
torch.cuda.synchronize()
dt = time.perf_counter() - t
print(f"decode -> torch (RGB HWC, cloned): {n} frames, {n / dt:.1f} fps")

h, w = frames[0].shape[:2]
enc = nvc.CreateEncoder(w, h, "ABGR", False, codec="h264", preset="P4", tuning_info="low_latency",
                        rc="vbr", cq=20, fps=60, gop=120, bf=0)
out = open("out/pnvc_probe.h264", "wb")
rgba = torch.empty((h, w, 4), dtype=torch.uint8, device="cuda")
rgba[..., 3] = 255
t = time.perf_counter()
for x in frames:
    rgba[..., :3] = x
    for pkt in enc.Encode(rgba):
        out.write(bytes(pkt["data"]) if isinstance(pkt, dict) else bytearray(pkt))
for pkt in enc.EndEncode():
    out.write(bytes(pkt["data"]) if isinstance(pkt, dict) else bytearray(pkt))
out.close()
dt = time.perf_counter() - t
print(f"torch -> NVENC h264: {len(frames)} frames, {len(frames) / dt:.1f} fps")
