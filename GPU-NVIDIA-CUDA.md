# NVIDIA CUDA loaders

Build-from-source (see [[Installation]]) or the cu13 wheels on GitHub Releases. Validated on an RTX 3090 (WSL2, CUDA 13.3) and two Jetson AGX Orins. Every kernel is checked against a numpy reference (resize/normalize to 3.2e-5, resident normalize to 4e-7, video conversion to mean < 0.004) and the async pipelines are bijectively verified (every batch matches a distinct reference batch exactly).

## On-the-fly: `CudaImageLoader` — beats DALI

```python
CudaImageLoader(paths, batch_size=64, image_size=160, *, num_workers=8, shuffle=False, mean=..., std=..., seed=42,
                drop_last=False, decode='gpu', gpu_output=False, prefetch=0, nvimgcodec_slots=3, return_indices=False)
```

- `decode='nvimgcodec'` — the **whole** read → decode → resize → normalize → batch runs in GIL-released C++ on NVIDIA nvImageCodec (the codec DALI moved to), with `nvimgcodec_slots=K` independent slots (own decoder + stream + buffers + output ring, K worker threads) so one batch's host Huffman decode overlaps another's GPU work. Each slot still synchronizes its stream before returning — concurrency comes from K slots, not from skipping the sync. Batches yield **as completed, out of order when K > 1** — pass `return_indices=True` and align labels through the returned indices (supervised training without it is impossible). Falls back to a Python `nvimgcodec.Decoder` path if the C++ pipeline isn't compiled in.
- `decode='gpu'` — nvJPEG batched hybrid decode + fused resize/normalize (~9.2k img/s).
- `decode='cpu'` — libjpeg-turbo decode + GPU transform.

**RTX 3090, Imagenette-160, batch 64, interleaved rounds** (the WSL host drifts ~40% run-to-run, so only within-run ratios hold): TurboLoader slots=3 median **28,527** vs DALI (best-tuned, `num_threads=8/12`) **25,479** — **+12%** in the cleanest run, ≥ DALI in every run (+6–28% by host load); PyTorch DataLoader (PIL) ~0.25×. The journey: 9.2k (nvJPEG) → 14.5k (Python nvImageCodec) → 22.4k (single-slot C++) → 28.5k (K-slot async). Parallelizing the per-image *setup* loop within a batch regressed (20.9k) and was reverted — the win is parallelism *across* batches.

**FFCV is faster than both — but not on-the-fly**: it needs an offline `.beton` (JPEG `.beton` ≈ 2.6×, raw `.beton` ≈ 5.9× TurboLoader on-the-fly). TurboLoader beats DALI here and beats FFCV with the pre-processed loaders below. An earlier version of the docs claimed "FFCV ~13.8k, TurboLoader ahead" — that measurement was doubly flawed and was retracted.

## Pre-processed, fits in VRAM: `CudaResidentLoader` — beats FFCV ~3.5×

```python
CudaResidentLoader(paths, image_size=160, batch_size=64, *, mean=..., std=..., drop_last=True, num_workers=8, shuffle=False, seed=42, return_indices=False, world_rank=0, world_size=1, dtype='float32', channels_last=False)
CudaResidentLoader.from_tbl(path, batch_size=64, *, mean=..., std=..., drop_last=True, shuffle=False, seed=42, return_indices=False, world_rank=0, world_size=1, dtype='float32', channels_last=False)
```

Decode + resize the dataset to uint8 **once**, upload it to the GPU (needs `N*H*W*3` bytes of VRAM — Imagenette-160 ≈ 727 MB), then normalize per epoch with a single-launch kernel (`cuda_normalize_resident`) and **zero per-epoch H2D**: **~280k img/s** vs FFCV-raw ~79k. Shuffled epochs run at **~257k** through a fused gather+normalize kernel (`cuda_normalize_resident_gather`, vs ~31k with a torch gather copy). `from_tbl` uploads a RAW `.tbl` through its mmap in ~64 MB chunks — no decode pass at all. Yields `(B, 3, H, W)` float32 `__cuda_array_interface__` batches, double-buffered (valid until the next batch); `return_indices=True` for labels.

## Pre-processed, larger than VRAM: `CudaStreamLoader` — beats FFCV ~1.6×

```python
CudaStreamLoader(paths, image_size=160, batch_size=64, *, mean=..., std=..., drop_last=True, num_workers=8, slots=3)
```

Pre-resized uint8 in **pinned host RAM**, streamed by `CudaStreamCore`: a persistent pool of K C++ worker threads runs the whole iteration GIL-free (async H2D on **non-blocking** streams + normalize kernel + double-buffered prefetch); Python calls `next_batch()` once per batch. **~140k img/s** vs FFCV-raw ~85k, near the PCIe H2D ceiling (~156k for 727 MB/epoch). The earlier Python-thread version was GIL-capped at ~55k. Bug found en route: streams created with `cudaStreamCreate` implicitly serialize with the default stream (consumer torch ops barriered every worker → 36k); `cudaStreamNonBlocking` fixed it.

Measurement note: interleaving these with FFCV is invalid — FFCV's worker processes starve a light Python consume loop; isolated runs (one loader feeding training) are the fair measure.

## `CudaPrefetcher` — overlapped H2D for any loader

```python
for x, meta in turboloader.CudaPrefetcher(loader, device='cuda'):   # x already on device
    ...
```

Apex/DALI-style double buffering: batch k+1's copy runs on a side stream while the model computes on batch k; `wait_stream` + `record_stream` on handoff; staging happens *after* the yield (staging first re-serializes the copy). Pairs with `pin_memory=True`. **Honest result**: neutral in our ResNet e2e at 160px and 224px — decode delivery, not the 1.6–3 ms/batch H2D, binds those epochs. Useful when transfers are large relative to the step; measure first.

## Video

`CudaVideoLoader` (cpu/nvdec backends, fused yuv420 kernel, `iter_clips` fused clip kernel) and `VideoDatasetLoader` (labeled clip batches) — see [[Video]].

## Lower-level API

```python
turboloader.cuda_available(); turboloader.cuda_device_name()
turboloader.cuda_resize_normalize(imgs, dst_h, dst_w, mean, std)
turboloader.cuda_decode_jpeg(jpeg_bytes)
turboloader.cuda_nvimgcodec_init(lib, ext, device_id, num_slots); turboloader.cuda_nvimgcodec_num_slots()
turboloader.cuda_nvimgcodec_decode_resize_normalize(jpegs, h, w, mean, std, slot)
turboloader.cuda_video_yuv420_batch(...); turboloader.cuda_video_clip_yuv420(...)
```

## Caveats

One RTX 3090 (GPU-hybrid JPEG decode, no hardware JPEG unit) at 160px; a GPU with a hardware JPEG decoder or different sizes could shift the DALI margin. `nvimgcodec_slots` trades ~K× buffer memory for throughput; 3 is a good default on 24 GB. NVDEC is throttled under WSL2 (see [[Video]]). The CUDA test suite runs on a self-hosted 3090 runner via `workflow_dispatch` (see [[Development-and-CI]]).
