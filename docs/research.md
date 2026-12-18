# Research notes (2026-12-18)

Web research by the CV-research subagent; nothing below was benchmarked yet. [V] = checked against the cited page, [U] = unverified / estimate.

## Commercial systems and what they imply
- NHL "Digitally Enhanced Dasherboards" (Supponor AIR) debuted 2022-23: "AI-based keying" overlays ads on camera-visible boards, operated remotely, composited after the vision mixer. [V] https://www.sportsvideo.org/2022/10/03/nhl-supponor-set-to-debut-dynamic-signage-initiative-during-2022-23-season/ ; earlier generations used IR film on boards. [V] https://sports.yahoo.com/how-espn-rogers-virtual-board-ads-are-changing-hockey-on-tv-123029616.html
- uniqFEED AdApt does vision-only foreground/background separation from the camera signal; vision-only systems mostly limited to the main camera. [V] https://www.svgeurope.org/blog/technology/adapt-brings-ai-and-machine-learning-to-advertising/ , https://heise.de/-9794857
- Implication: in the feed we receive, ad pixels are a rigid texture locked to board geometry with occluders keyed on top, so **difference keying in rectified board coordinates** is natural. Their weak spots (snow spray, motion blur, non-main cameras, replays, transitions) will be ours.
- Rink priors: boards 40-48 in high (42 ideal), yellow kick plate, white boards, 28 ft corner radius. [V] https://en.wikipedia.org/wiki/Ice_hockey_rink

## Academic
- Hockey rink registration: Shang et al. 2023 https://arxiv.org/abs/2401.01003 ; Waterloo NHL homography dataset (4,262 frames). Registration solves the ice plane; the boards are vertical/curved, so direct board-band detection is simpler.
- Banner replacement: Gaspar et al. CVPR-W 2025 (Mask2Former + SoccerNet-Banner) https://github.com/SoccerNet/sn-banner ; ilMassy advertising-panel SegFormer-B1 (board IoU 76%, upstream SegFormer is non-commercial).
- Hockey sticks: COCO has no stick class; Waterloo stick dataset (4k annotations) https://uwspace.uwaterloo.ca/items/1fec81cb-a8b7-477a-bc70-a2bab8a6467d
- Video inpainting (ProPainter) is non-commercial and ~19 GB VRAM: rejected; analytic white-board synthesis instead.

## Models (licenses matter: product may ship)
| Model | License | Use |
|---|---|---|
| RF-DETR-Seg N/S | Apache-2.0 | best permissive real-time instance seg (T4 TRT ~3-4 ms) [V] |
| RTMDet-Ins | Apache-2.0 [U] | alternative |
| torchvision DeepLabV3/LR-ASPP MobileNetV3 | BSD-3 [U] | fine-tune as board segmenter |
| SAM 2.1 / EdgeTAM | Apache-2.0 | offline ground-truth labelling only |
| Ultralytics YOLO-seg | **AGPL** | avoid |
| SegFormer | **non-commercial** | avoid |
| RVM | **GPL-3** | avoid |
| XMem / Cutie | MIT | offline only; too slow live |

## Classical
- Main broadcast cameras are fixed-position PTZ: frame-to-frame motion is one global homography for every surface (boards included). Propagate geometry, re-detect periodically/on cut.
- NVIDIA Optical Flow SDK runs on a dedicated engine (3090: 4x4 grid 1080p ~400-600 fps) [V]; OpenCV pip wheels have no CUDA (measured: `cv2.cuda.getCudaEnabledDeviceCount() == 0`).
- Shot cuts: TransNetV2 needs ~25 future frames (latency) -> offline only; live: histogram + homography-residual detector.

## GPU stack candidates on Windows
PyNvVideoCodec (NVDEC/NVENC, DLPack zero-copy), TorchCodec CUDA, TensorRT 10 pip wheels (CUDA 12.x; driver 591.86 / CUDA 13.1 is backward compatible), ONNX Runtime CUDA/TRT-RTX EP. PySide6 QOpenGLWidget for display. Keep kernel launches per frame low; fuse compositing.

## Candidate pipelines
1. **Classical**: kick-plate/top-edge detection + global motion + residual keying, no ML (~4-6 ms est.).
2. **Lightweight ML**: per-frame board + instance segmentation (sticks/puck lost without custom class) - ablation.
3. **Hybrid (expected winner)**: geometry + rectified ad-mosaic difference keying + permissive person/stick segmenter unioned into the keep-mask (~9-12 ms est.).
