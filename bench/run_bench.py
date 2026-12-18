"""GPU benchmark: measured, not theoretical. Never part of CI.

    python bench/run_bench.py --input CLIP [--frames N] [--modes cuda,cpu]

For each mode it measures, separately:
  decode     NVDEC -> BGR frames via FFmpeg pipe, nothing else (frames/s)
  process    pipeline.process() per frame: mean/p50/p95/p99/max and per stage
  encode     NVENC from BGR frames via FFmpeg pipe, nothing else (frames/s)
  end2end    threaded decode -> process -> encode, the way the app/CLI run it: wall fps,
             per-frame latency from "decoded frame available" to "handed to encoder",
             frames that missed the 1/60 s real-time deadline
plus peak VRAM (torch allocator and nvidia-smi), GPU utilisation (nvidia-smi samples),
process CPU % and RSS. Writes bench/results/<timestamp>_<sha>.json and .md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cleanfeed.pipeline import build_default  # noqa: E402
from cleanfeed.video import VideoReader, VideoWriter  # noqa: E402


def stats(a: list[float]) -> dict[str, float]:
    x = np.asarray(a, dtype=np.float64)
    if x.size == 0:
        return {}
    return {"mean": round(float(x.mean()), 3), "p50": round(float(np.median(x)), 3),
            "p95": round(float(np.percentile(x, 95)), 3), "p99": round(float(np.percentile(x, 99)), 3),
            "max": round(float(x.max()), 3), "n": int(x.size)}


class GpuSampler(threading.Thread):
    def __init__(self, period: float = 0.25):
        super().__init__(daemon=True)
        self.period, self.samples, self.stop_flag = period, [], threading.Event()

    def run(self) -> None:
        while not self.stop_flag.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,utilization.encoder,utilization.decoder",
                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2).stdout
                u, m, enc, dec = (float(v) for v in out.strip().split(",")[:4])
                self.samples.append((u, m, enc, dec))
            except Exception:
                pass
            self.stop_flag.wait(self.period)

    def summary(self) -> dict:
        if not self.samples:
            return {}
        a = np.array(self.samples)
        return {"gpu_util_mean": round(float(a[:, 0].mean()), 1), "gpu_util_max": float(a[:, 0].max()),
                "vram_used_mb_max": float(a[:, 1].max()), "nvenc_util_mean": round(float(a[:, 2].mean()), 1),
                "nvdec_util_mean": round(float(a[:, 3].mean()), 1), "samples": len(self.samples)}


def load_frames(path: str, n: int) -> list[np.ndarray]:
    return [f.copy() for f, _ in zip(VideoReader(path), range(n), strict=False)]


def bench_decode(path: str, n: int) -> dict:
    t = time.perf_counter()
    k = sum(1 for _, _ in zip(VideoReader(path), range(n), strict=False))
    dt_ = time.perf_counter() - t
    return {"frames": k, "fps": round(k / dt_, 1)}


def bench_encode(frames: list[np.ndarray], fps, out: Path) -> dict:
    h, w = frames[0].shape[:2]
    wr = VideoWriter(str(out), w, h, fps)
    t = time.perf_counter()
    for f in frames:
        wr.write(f)
    wr.close()
    dt_ = time.perf_counter() - t
    return {"frames": len(frames), "fps": round(len(frames) / dt_, 1)}


def bench_process(frames: list[np.ndarray], device: str) -> dict:
    p = build_default(device=device, debug_masks=False)
    for f in frames[:15]:
        p.process(f)          # warm-up (CUDA context, allocator, kernels)
    p.reset()
    totals, stages, edited = [], {}, 0
    for f in frames:
        r = p.process(f)
        edited += r.edited
        totals.append(r.timings_ms["total"])
        for k, v in r.timings_ms.items():
            stages.setdefault(k, []).append(v)
    return {"pipeline": p.name, "frame_ms": stats(totals),
            "stages_ms": {k: stats(v) for k, v in stages.items() if k != "total"},
            "edited_frames": edited, "frames": len(frames),
            "deadline_misses_16_67ms": int(sum(t > 1000 / 60 for t in totals))}


def bench_end2end(path: str, n: int, device: str, out: Path) -> dict:
    """Decode thread -> process (this thread) -> encode thread, bounded queues (2 frames)."""
    reader = VideoReader(path)
    w, h, fps = reader.width, reader.height, reader.info.fps
    writer = VideoWriter(str(out), w, h, fps, audio_from=path)
    p = build_default(device=device, debug_masks=False)
    qin: queue.Queue = queue.Queue(maxsize=2)
    qout: queue.Queue = queue.Queue(maxsize=2)
    lat: list[float] = []

    def dec() -> None:
        for f, _ in zip(reader, range(n), strict=False):
            qin.put((time.perf_counter(), f))
        qin.put(None)

    def enc() -> None:
        while (item := qout.get()) is not None:
            t_dec, frame = item
            writer.write(frame)
            lat.append((time.perf_counter() - t_dec) * 1e3)

    td, te = threading.Thread(target=dec), threading.Thread(target=enc)
    proc = psutil.Process()
    proc.cpu_percent(None)
    t0 = time.perf_counter()
    td.start()
    te.start()
    k = 0
    while (item := qin.get()) is not None:
        t_dec, f = item
        r = p.process(f)
        qout.put((t_dec, r.output))
        k += 1
    qout.put(None)
    td.join()
    te.join()
    writer.close()
    wall = time.perf_counter() - t0
    return {"frames": k, "wall_s": round(wall, 2), "fps": round(k / wall, 1),
            "latency_decode_to_encoder_ms": stats(lat), "cpu_percent_of_one_core": round(proc.cpu_percent(None), 1),
            "rss_mb": round(proc.memory_info().rss / 2**20, 1), "realtime_60fps": k / wall >= 59.5}


def bench_gpu_resident(path: str, n: int, out: Path) -> dict:
    """NVDEC -> process_gpu -> NVENC, frames never leave the GPU. Single thread: the decoder is
    already threaded internally and NVENC is asynchronous, so Python only orchestrates."""
    import torch

    from cleanfeed.gpu_video import GpuVideoReader, GpuVideoWriter

    reader = GpuVideoReader(path, max_frames=n)
    w, h, fps = reader.width, reader.height, reader.info.fps
    writer = GpuVideoWriter(str(out), w, h, fps, audio_from=path)
    p = build_default(device="cuda", debug_masks=False)
    lat, proc_ms, edited = [], [], 0
    proc = psutil.Process()
    proc.cpu_percent(None)
    t0 = time.perf_counter()
    k = 0
    t_prev = time.perf_counter()
    for f in reader:
        t_dec = time.perf_counter()
        r = p.process_gpu(f)
        edited += r.edited
        proc_ms.append(r.timings_ms["total"])
        writer.write(r.output)
        torch.cuda.current_stream().synchronize()
        lat.append((time.perf_counter() - t_dec) * 1e3)
        k += 1
        t_prev = t_dec
    del t_prev
    wall = time.perf_counter() - t0
    rc = writer.close()
    return {"pipeline": p.name + "-resident", "frames": k, "edited_frames": edited, "wall_s": round(wall, 2),
            "fps": round(k / wall, 1), "process_ms": stats(proc_ms),
            "deadline_misses_16_67ms": int(sum(x > 1000 / 60 for x in proc_ms)),
            "latency_decoded_to_encoded_ms": stats(lat), "cpu_percent_of_one_core": round(proc.cpu_percent(None), 1),
            "rss_mb": round(proc.memory_info().rss / 2**20, 1), "realtime_60fps": k / wall >= 59.5,
            "mux_rc": rc}


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip() or "nogit"
    except Exception:
        return "nogit"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--modes", default="cuda,cpu")
    args = ap.parse_args()
    out_dir = ROOT / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "out" / "bench"
    tmp.mkdir(parents=True, exist_ok=True)
    reader = VideoReader(args.input)
    info = reader.info
    reader.close()
    result: dict = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "git": git_sha(),
        "input": Path(args.input).name, "resolution": [info.width, info.height], "fps": float(info.fps),
        "machine": {"cpu": psutil.cpu_count(logical=True), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)},
        "note": "processing timings exclude decode/encode; end2end includes them (threaded).",
        "modes": {},
    }
    try:
        import torch
        result["machine"]["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        result["machine"]["torch"] = torch.__version__
    except Exception:
        pass
    frames = load_frames(args.input, args.frames)
    result["decode_only"] = bench_decode(args.input, args.frames)
    result["encode_only_nvenc"] = bench_encode(frames, info.fps, tmp / "enc_only.mp4")
    for mode in args.modes.split(","):
        if mode == "resident":
            sampler = GpuSampler()
            sampler.start()
            import torch
            torch.cuda.reset_peak_memory_stats()
            e = bench_gpu_resident(args.input, args.frames, tmp / "e2e_resident.mp4")
            sampler.stop_flag.set()
            sampler.join()
            e["gpu"] = sampler.summary()
            e["gpu"]["torch_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            result["gpu_resident"] = e
            continue
        sampler = GpuSampler()
        sampler.start()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            torch = None
        entry = {"process": bench_process(frames, mode),
                 "end2end": bench_end2end(args.input, args.frames, mode, tmp / f"e2e_{mode}.mp4")}
        sampler.stop_flag.set()
        sampler.join()
        entry["gpu"] = sampler.summary()
        if torch is not None and torch.cuda.is_available():
            entry["gpu"]["torch_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        result["modes"][mode] = entry
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    jpath = out_dir / f"{stamp}_{result['git']}.json"
    jpath.write_text(json.dumps(result, indent=2))
    md = [f"# Benchmark {stamp} ({result['git']})", "",
          f"Input `{result['input']}` {info.width}x{info.height} @ {float(info.fps):.2f} fps, {len(frames)} frames. "
          f"GPU: {result['machine'].get('gpu')}.", "",
          f"- Decode only (NVDEC -> BGR pipe): {result['decode_only']['fps']} fps",
          f"- Encode only (BGR pipe -> NVENC): {result['encode_only_nvenc']['fps']} fps", "",
          "| mode | proc p50 | proc p95 | proc max | misses >16.67ms | e2e fps | e2e latency p50 | p95 "
          "| VRAM peak (smi) | GPU util |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for e in result["modes"].values():
        pr, ee, g = e["process"]["frame_ms"], e["end2end"], e["gpu"]
        lat = ee["latency_decode_to_encoder_ms"]
        md.append(f"| {e['process']['pipeline']} | {pr['p50']} | {pr['p95']} | {pr['max']} | "
                  f"{e['process']['deadline_misses_16_67ms']}/{e['process']['frames']} | {ee['fps']} | {lat.get('p50')} | "
                  f"{lat.get('p95')} | {g.get('vram_used_mb_max')} MB | {g.get('gpu_util_mean')}% |")
    if "gpu_resident" in result:
        e = result["gpu_resident"]
        pr, lat, g = e["process_ms"], e["latency_decoded_to_encoded_ms"], e["gpu"]
        md.append(f"| {e['pipeline']} (NVDEC->GPU->NVENC) | {pr['p50']} | {pr['p95']} | {pr['max']} | "
                  f"{e['deadline_misses_16_67ms']}/{e['frames']} | {e['fps']} | {lat['p50']} | {lat['p95']} | "
                  f"{g.get('vram_used_mb_max')} MB | {g.get('gpu_util_mean')}% |")
    md += ["", "Per-stage p50 / p95 (ms):", ""]
    for e in result["modes"].values():
        md.append(f"- {e['process']['pipeline']}: " + ", ".join(
            f"{k} {v['p50']}/{v['p95']}" for k, v in e["process"]["stages_ms"].items()))
    jpath.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {jpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
