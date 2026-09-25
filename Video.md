# Video

Three loaders, one numerically-validated conversion: YUV 4:2:0 → RGB with correct MPEG chroma siting (horizontally co-sited, vertically centered), BT.601 for SD / BT.709 for HD (container tag wins, resolution heuristic otherwise), video range, bilinear resize, normalize — fused into one kernel on both Metal and CUDA, validated against numpy references computed from the raw planes.

## `MetalVideoLoader` — Apple Silicon, in the pip wheel

```python
MetalVideoLoader(path, image_size=224, batch_size=32, *, frame_step=1, mean=IMAGENET, std=IMAGENET, return_indices=False)
```

AVFoundation/VideoToolbox decodes H.264/HEVC on the media engine (system frameworks only — **no FFmpeg dependency**), and a fused Metal kernel converts NV12 → normalized `(B, 3, H, W)` float32 batches. Yields zero-copy views valid until the next batch. `frame_step=N` keeps every Nth frame (skipped frames are still decoded — inter-frame codecs require it). Sequential streaming only; rotation-safe; per-file failures raise.

**2,556 f/s** on real 1080p H.264 → 224px on an M4 Max = **3.9× the best industry standard** (OpenCV 657, PyAV 535, torchcodec 173; decord ships no macOS arm64 wheel), at 97–99% of the media engine's decode ceiling (decode-only 2,637 f/s; 1→4 concurrent streams all plateau at ~2.6k aggregate — hardware, not software headroom). Resolution is the lever: ~4,970 f/s on 720p sources.

## `CudaVideoLoader` — NVIDIA, CUDA build

```python
CudaVideoLoader(path, image_size=224, batch_size=32, *, decode='cpu', frame_step=1, mean=..., std=..., return_indices=False, gpu_id=0)
```

Two decode backends feeding the same fused CUDA kernel:
- `decode='cpu'` (default): threaded FFmpeg decode via PyAV on the host (plane-direct copies into reused pinned staging — no `to_ndarray()` allocation), one H2D per batch, conversion + resize + normalize on the GPU. Default because CPU decode is **faster than NVDEC on some stacks**: under WSL2 NVDEC measured 130 f/s raw at ~99% engine utilization vs 1,453 f/s CPU (virtualization throttling).
- `decode='nvdec'`: PyNvVideoCodec hardware decode straight to device NV12, zero H2D — the right choice on native Linux / datacenter GPUs. Measure both; the flag is one word.

Yields GPU-resident `(B, 3, H, W)` float32 via `__cuda_array_interface__` (`torch.as_tensor(x, device='cuda')`), valid until the next batch (double-buffered).

RTX 3090 (WSL2, 6-core desktop CPU): decord 604 (high variance 274–619) > **TurboLoader cpu 371** > OpenCV 312 > PyAV 131 > TurboLoader nvdec 96. Honest reading: decord's fully-C++ decode-time resize leads on this weak-CPU box; our output is GPU-resident, normalized CHW float32 (decord hands back CPU numpy you still have to normalize and upload). Moving the frame loop into C++ is the roadmap item to close the gap.

### `iter_clips(clip_len, *, train_aug=False, scale=(0.08, 1), ratio=(3/4, 4/3), seed=42)` — the novel fused clip kernel

One launch builds a whole `(T, 3, H, W)` training clip: the **same** RandomResizedCrop window and horizontal flip applied to every frame (the video-augmentation contract — spatial aug must be consistent across time), fused with YUV→RGB + resize + normalize. Standard stacks do this as 4–5 passes. Torchvision-parity crop sampling (the shared `pick_crop`). Measured 356 f/s (22 clips/s of 16×224² augmented clips) on the 3090 box with cpu decode. `train_aug=False` clips equal the plain batch path at 1e-6.

## `VideoDatasetLoader` — labeled clip batches for training (NVIDIA)

```python
VideoDatasetLoader(root, clip_len=8, batch_size=8, image_size=112, *, frame_step=1, workers=4, train_aug=False,
                   scale=(0.08, 1.0), ratio=(0.75, 1.333), mean=..., std=..., shuffle=True, seed=42, steps_per_epoch=None)
```

- `root` is an ImageFolder-style directory (`root/class_x/*.mp4`, extensions mp4/mkv/avi/mov/webm/m4v) or a list of `(path, label)` pairs.
- `workers` PyAV decoder threads, each with its own container cache; clips are located by pts-derived seek (counting fallback for untagged streams); short tails repeat the last frame.
- Sampling is **frame-weighted uniform** over every valid `(video, start)` window, reproducible per `(seed, epoch)`. Augmentation decisions are drawn on one thread in task order and results re-sequenced, so batches are bit-reproducible under any worker scheduling.
- One fused `cuda_video_clip_yuv420` launch per clip; flat pinned staging (a 2-D column slice `.contiguous()` would silently unpin — we learned that one); stop-aware queues wind down on early exit.
- Yields `(clips, labels, meta)`: `clips` `(B, T, 3, H, W)` CUDA float32 **freshly allocated per batch** (no reuse contract), `labels` `(B,)` CUDA int64, `meta` = `paths`, `starts`, `crops`, `flips`.

**First end-to-end video training benchmark** (`benchmarks/benchmark_e2e_video_training.py`): torchvision r3d_18 on real footage (Big Buck Bunny vs Jellyfish segments), 8-frame clips, RandomResizedCrop(112) + flip per clip — **TurboLoader 4.19 s/epoch vs 4.85 s for the PyTorch DataLoader + PyAV recipe (1.16×)**, both learning the task; honest caveat: both are ~2× above the 2.11 s GPU floor — video training at this scale is decode-bound on both sides.

## Bugs real hardware found (fixed, with regression tests)

- **NVDEC surface-pool recycling**: retaining PyNvVideoCodec frame objects does not keep their device pointers valid past the next `Decode()` — a retained batch became N copies of the last surface. Frames now copy D2D into loader-owned staging immediately.
- **decord + CUDA teardown** segfaults later in-process CUDA users; the standards benchmark isolates each library in its own subprocess.
- **Metal `.mm` files compiled under MRC by default** — code assuming ARC leaked ~65 MB per registry close; per-file `-fobjc-arc` in `setup.py`, with a leak regression test on `metal_allocated_bytes()`.
- **PyAV re-encode of decoded frames** hits `avcodec_send_frame` EINVAL; build fresh frames from ndarrays.

Encoding tests use mpeg4 because the LGPL PyAV wheels ship no x264 encoder (they decode H.264 fine). Results: `benchmarks/VIDEO_RESULTS.md`, `benchmarks/METAL_RESIDENT_RESULTS.md`.
