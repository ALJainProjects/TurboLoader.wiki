# Apple Silicon (Metal) loaders

Everything here ships in the ordinary macOS arm64 wheel — Metal kernels are compiled at runtime (no full Xcode needed) and the video path uses system frameworks only. `turboloader.metal_available()` / `metal_device_name()` tell you if it's live; opt out at build time with `TURBOLOADER_ENABLE_METAL=0`.

Why Apple Silicon is special here: **unified memory**. "Upload" is a same-RAM memcpy (~4 µs/image, not a PCIe transfer), and every GPU-written batch is immediately CPU-visible as a **zero-copy numpy view** (`MTLResourceStorageModeShared`). `torch.from_numpy(batch)` is zero-copy; `.to('mps')` for MPS training.

## `MetalResidentLoader` — pre-processed epochs on unified memory

```python
MetalResidentLoader(source, image_size=160, batch_size=64, *, mean=..., std=..., drop_last=True, num_workers=8, shuffle=False, seed=42, return_indices=False, world_rank=0, world_size=1, dtype='float32', channels_last=False)
```

`source` may be image paths (decode + resize in parallel, once), a pre-built `(N, H, W, 3)` uint8 array, or a RAW `.tbl` path (the mmap view is copied straight into the shared `MTLBuffer` — no decode pass). Every epoch is one fused gather(+shuffle)+normalize kernel launch per batch. Yields `(B, 3, H, W)` float32 zero-copy views, double-buffered: **valid until the next batch** (`.copy()` to keep). `return_indices=True` for labels. Dataset must fit in memory as uint8 (Imagenette-160 ≈ 727 MB).

M4 Max, Imagenette-160, median of 5 epochs: **756,599 img/s produced** (kernel complete, batch CPU-visible) / **432,567 consumed** (CPU touches every batch) vs 3,664 for the numpy resident baseline — the epoch is pure memory bandwidth (~300 GB/s of the M4 Max's ~546). Correctness vs numpy reference: atol 1e-5, with unaligned-tail and double-buffer-lifetime tests.

## `MetalResidentArrays` — GPU row gathers for any dtype

```python
ra = MetalResidentArrays(embedding_table, max_batch=4096)
rows = ra.gather(idx)          # (len(idx), *row_shape) zero-copy view, valid until the next gather
```

(500k × 256) float32 table, 4,096-row gathers: **28–30M rows/s vs 5.8–5.9M** numpy fancy-indexing (~5×). The win case for embedding shuffles, tabular epochs, negative sampling.

## `MetalImageLoader` (alias `GpuImageLoader`) — on-the-fly with GPU transforms

```python
MetalImageLoader(paths, batch_size=64, image_size=160, *, num_workers=8, shuffle=False, train_aug=False, scale=(0.08, 1), ratio=(3/4, 4/3), hflip_prob=0.5, mean=..., std=..., seed=42, drop_last=False)
```

Parallel CPU JPEG decode (Metal has no JPEG decoder) + Metal resize/crop/flip/normalize. The GPU transform is ~free (≈3 µs vs ≈67 µs CPU decode), so the pipeline becomes decode-bound — the DALI architecture. `metal_decode_jpeg` is a hybrid decoder (CPU Huffman → GPU IDCT → CPU upsample/color) whose GPU IDCT is bit-exact vs libjpeg.

## `MetalVideoLoader` — hardware video decode

VideoToolbox H.264/HEVC → fused NV12→RGB+resize+normalize kernel: 2,556 f/s on 1080p → 224px, 3.9× the best industry standard. Full details and caveats in [[Video]].

## Low-level Metal API

```python
turboloader.metal_resize_normalize(imgs, dst_h, dst_w, mean=..., std=...)               # list of HWC uint8 -> (N,3,H,W) f32
turboloader.metal_crop_resize_normalize(imgs, crops, flips, dst_h, dst_w)               # crops (N,4) x,y,w,h ; flips (N,)
turboloader.metal_train_transform(imgs, crops, flips, jitter, dst_h, dst_w)             # + (N,3) brightness/contrast/saturation, ONE pass
turboloader.metal_decode_jpeg(jpeg_bytes)
turboloader.metal_allocated_bytes()                                                     # MTLDevice.currentAllocatedSize — used by the leak regression test
turboloader.metal_resident_images_create/_view/_gather/_destroy, metal_resident_bytes_*  # what the resident classes wrap
turboloader.metal_video_open/_next_batch/_close ...                                     # what MetalVideoLoader wraps
```

Resident handle registries are hardened: per-context mutex close-guard (close vs a GIL-released gather was a use-after-free), double-buffered outputs, dims validated against the handle in the bindings.

## Honest null result

`MetalTokenGather` (token windows gathered on the GPU) measured 528–534M tok/s vs the CPU memmap `TokenDataLoader` at ~494–530M — a **tie** (0.87–1.08×). The CPU path is already memory-bandwidth-bound; the GPU adds a launch + int64 cast for nothing. Use `TokenDataLoader`. It stays in the tree as measured evidence, not a recommendation.

## End-to-end on MPS

ResNet-18 on Imagenette via MPS is a **tie** with the PyTorch DataLoader recipe at both 160px (8.06 vs 8.08 s, floor 7.61) and 224px (15.39 vs 15.45 s, floor 14.30) — the MPS step is the bottleneck, so both loaders hide behind it. What TurboLoader still buys on macOS: cold start (first epoch 7.9 s vs 14.9 s — no spawn-worker tax) and input-bound workloads. See [[End-to-End-Training-Results]].

Results files: `benchmarks/METAL_RESIDENT_RESULTS.md`, `experiments/metal/`.
