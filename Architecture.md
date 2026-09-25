# Architecture

TurboLoader is a C++20 core exposed through pybind11, with a thin Python orchestration layer. This page describes what actually ships as of v2.37 (the cleanup sprint in v2.35 deleted ~25% of `src/` that no build reached — Azure/HDF5/TFRecord/Zarr/COCO-VOC/io_uring/audio-text decoders and the like — so older diagrams that show them are historical).

```
Python (thin orchestration)
  DataLoader · TblRawImageLoader · TokenDataLoader · ArrayDataLoader · MapDataLoader
  Metal*/Cuda* loaders · VideoDatasetLoader · CudaPrefetcher
        │ pybind11 (GIL released inside every C++ pass)
C++20 core
  ├─ readers: mmap TAR (src/tar), TBL v2 (src/readers/tbl_v2_reader.hpp), HTTP/S3/GCS TAR readers
  ├─ decode: libjpeg-turbo with automatic DCT scaled decode (src/decode)
  ├─ pipeline: DirectBatchLoader (src/pipeline/direct_batch_loader.hpp) — the fast path
  ├─ transforms: SIMD (NEON / AVX2 / AVX-512) resize, normalize, crops, flips, jitter, … (src/transforms)
  ├─ core: persistent ThreadPool + parallel_for (src/core/parallel_for.hpp)
  ├─ formats/writers: TBL v2 + LZ4 (src/formats, src/writers, src/compression)
  ├─ metal: resident registries, transforms, video (src/metal/*.mm, ARC-compiled)
  └─ cuda: transforms, resident/stream cores, nvImageCodec slots, video + clip kernels (src/cuda/*.cu)
```

## The default fast path: direct-batch loading

`DirectBatchLoader` is FFCV/`tf.data`-style: a persistent thread pool takes the indices of one batch and, in **one parallel pass**, each thread reads JPEG bytes from the memory-mapped TAR, decodes at the nearest libjpeg-turbo DCT scale ≥ target, resizes to the exact target, optionally applies the fused RandomResizedCrop + flip, and writes normalized CHW (or HWC) float32 **directly into the output batch buffer** — no per-sample queue, no per-sample heap copy, no serial collection. Memory safety: disjoint slot writes, const mmap reads, atomic cursor, per-thread decoders. Prefetch (`prefetch_batches`) runs the next batch while Python consumes the current one; with `pin_memory=True` the output buffers are a ring of pinned torch tensors.

One important consequence: the pool is process-wide and already saturated from a single Python "worker". `num_workers` does not multiply throughput on this path (unlike PyTorch's process-per-worker model).

The lock-free SPSC queue pipeline (`src/queue/concurrent_queue.hpp`, `src/pipeline/pipeline.hpp`) is the **per-sample dict path** and the remote-streaming path, not the default.

## SIMD transforms

`src/transforms/simd_utils.hpp` implements the kernels three times (NEON, AVX2, AVX-512 with runtime dispatch). The one that matters most is `deinterleave_hwc_to_chw_f32(src, dst_r, dst_g, dst_b, n, scale01, mean, inv_std)`: HWC uint8 → planar float32 with fused `/255`, mean and 1/std — used by the TAR fast path, by `normalize_u8_batch` / `normalize_u8_gather` (TBL-RAW serve), so those outputs are bit-identical by construction. Resize uses half-pixel centers; `antialias=True` adds the torchvision low-pass.

## Thread pool

`ThreadPool::global().parallel_for(n, body)` — a small persistent pool with a blocking `parallel_for`. It is deliberately **single-caller** (dispatch serialized by a mutex): running it concurrently from two threads was a real segfault once (the nvImageCodec setup experiment) and is now impossible by design. TSan-verified over 24M dispatches on ARM and x86. OpenMP is opt-in (`TURBOLOADER_ENABLE_OPENMP=1`) and off by default because a second OpenMP runtime crashes next to PyTorch on macOS.

## Python-side producers

Background producers (`_prefetched`, `TblRawImageLoader`, `VideoDatasetLoader`) follow one pattern: bind the C++ core only (never `self`, which would make an abandoned loader a GC root), stop-aware `put(timeout=0.25)` loops that check a stop event, error tuples surfaced on the consumer thread, and `atexit` shutdown. This came out of a chaos test that exhausted file descriptors after ~1k abandoned loaders.

## GPU paths

- **Metal** (`src/metal/*.mm`): resident image/byte registries (handle + double-buffered outputs + per-context mutex), fused gather+shuffle+normalize, crop/resize/normalize/train kernels, hybrid JPEG IDCT, and the video path (AVAssetReader → NV12 → fused `nv12_resize_normalize`). Compiled with `-fobjc-arc` per file. Unified memory makes every output a zero-copy numpy view.
- **CUDA** (`src/cuda/cuda_transforms.cu`): resize/normalize, resident normalize + fused gather, `CudaStreamCore` (K workers, non-blocking streams, double-buffered output pool), the nvImageCodec K-slot pipeline (dlopen'd at runtime — no link dependency), `yuv420_resize_normalize_kernel` and the novel `yuv420_clip_crop_normalize_kernel` (one launch per clip). Video kernels use a double-buffered pool guarded by a mutex.

## Formats

TAR (any layout, mmap, index built at open) and TBL v2 (mmap, 24-byte index entries, optional LZ4, `RAW_U8` pre-processed samples served through a contiguous view). See [[TBL-v2-Format]].

## Code map

```
src/pipeline/direct_batch_loader.hpp   fast path        src/core/parallel_for.hpp     pool
src/transforms/simd_utils.hpp          SIMD kernels     src/decode/                   libjpeg-turbo
src/tar/, src/readers/                 readers          src/formats/, src/writers/    TBL v2
src/metal/                             Metal (.mm)      src/cuda/                     CUDA (.cu)
src/python/turboloader_bindings.cpp    pybind11         turboloader/                  Python layer
turboloader/tbl.py  sequence.py  video_dataset.py  cuda_loader.py  cuda_video.py  metal_loader.py  torch_utils.py  _augment.py
```

`turboloader/_augment.py::pick_crop` is the single RandomResizedCrop sampler shared by the C++ fast path parity tests, the Metal and CUDA crop kernels, and the video clip kernel.
