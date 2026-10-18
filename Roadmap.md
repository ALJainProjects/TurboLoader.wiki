# Roadmap — what's next, in priority order

This is the maintainers' current call, not a wish list. Items are ordered by expected training-time impact per unit of work, and each states why. The 2.38 sprint closed six of its eight items; 2.39 added the three below. What remains is hardware-gated.

## Done in v2.39

- **Crop-window decode on the TAR `train_aug` path.** `JPEGDecoder::begin_scaled` + `read_region` (`jpeg_crop_scanline` + `jpeg_skip_scanlines`): only the RandomResizedCrop window's rows and iMCU column span are decoded, rows below it are never entropy-decoded. Pixel-identical to cropping a full decode (tested for 4:2:0, 4:2:2 and 4:4:4). Interleaved before/after on the M4 Max, Imagenette 160 px: 32.0k to 37.4k img/s produced, 31.7k to 36.7k consumed (+15 to 17%).
- **float16 and channels_last output** on the pre-processed paths: `TblRawImageLoader(dtype=, channels_last=)`, `MetalResidentLoader(dtype=, channels_last=)`, `CudaResidentLoader(dtype=, channels_last=)` and `.from_tbl`. The TBL identity path serves float16 directly through a vectorized converter (NEON `vcvt`, F16C with runtime dispatch, scalar fallback; all round-to-nearest-even and bit-equal to numpy). The CUDA kernels compile only on the 3090 box, which is still offline: the fmt plumbing is tested GPU-free, the kernels themselves are pending CUDA CI.
- **JAX / XLA handoff** for TPUs and Trainium: `JaxDeviceLoader`, `DataLoader.to_jax()`, `xla_device_loader` (see [[JAX-TPU-and-Trainium]]). Tested on the CPU JAX backend; a TPU or Trn1 run is still owed, see below.

## Done in v2.38

1. **Serve-time RandomResizedCrop for TBL-RAW** — `crop_resize_normalize_u8_gather` + `TblRawImageLoader(train_aug=True)`: 87k img/s vs 32k for the TAR `train_aug` path (2.7×), same augmentation distribution. The e2e proof on the 3090 is pending item 3.
2. **Sharding parameters** (`world_rank`/`world_size`) on `TblRawImageLoader`, `TokenDataLoader`, `VideoDatasetLoader`, `CudaResidentLoader`, `MetalResidentLoader`.
5. **Intel-Mac wheels** — cross-compiled `macos-x86_64` leg (validated locally under Rosetta). Windows native remains out of scope: the core uses POSIX mmap/threads and would need a real port; WSL2 is the supported route.
6. **fp16 output** — `TblRawImageLoader(dtype='float16')`, portable converter (no `_Float16`/F16C dependency).
7. **Docs debt** — the stale repo docs are now generated from this wiki or rewritten from the live API; the `DataLoader` docstring matches its signature.
8. **Benchmarks web app** refreshed to the 2.37 results.

## Still open

### 3. Restore the CUDA build box (blocks cu13 wheels for 2.37 to 2.39, the CUDA CI runs, the float16 resident kernels, and the serve-time-aug e2e number)

The RTX 3090 machine has been offline since mid-August. Nothing since 2.36 changed CUDA kernels, so the 2.36.0 cu13 wheels remain valid meanwhile. When it returns: build cp310+cp312 cu13 wheels from the latest tag, re-dispatch `cuda-tests.yml`, run `benchmark_e2e_training.py --tbl` with a 192px file and `train_aug`, and add automatic cu13 wheel builds on tags from the self-hosted runner.

### 4. C++ frame loop for CUDA video (close the decord gap)

The CPU decode backend pays ~2 ms/frame of Python-side work; decord's fully-C++ loop leads on weak-CPU hosts (604 vs 371 f/s). Moving the libav frame loop into C++ needs an ABI strategy (libav struct layouts differ across FFmpeg majors, so a header-free dlopen binding can't touch `AVFrame` fields — either build against PyAV's bundled headers per-major or use `av_frame_get_buffer`-style accessor functions) and a CUDA box to validate against; shipping it untested would violate the project's own rules. NVDEC on native Linux is the other lever (WSL2 throttles it).

### 5. Run the JAX adapter on a TPU and a Trainium instance

Both need cloud access (a TPU VM or Colab TPU; a trn1 instance). The adapter is pure Python and tested on CPU JAX, so the first run is a smoke test plus a throughput number, not a port.

## Next candidates after those

- GPUDirect Storage (cuFile) for the streaming loader on datasets larger than VRAM (Linux, needs a GDS-capable box).
- Hardware JPEG decode through nvImageCodec on A100/H100 class GPUs (the 3090 has no JPEG engine); the K-slot pipeline is already shaped for it.
- Serve-time color jitter for TBL-RAW (photometric aug in the same fused pass).
- Antialiased crop-resize in the CPU crop kernel (torchvision `antialias=True` parity, as the TAR path already has).
- fp16 on the TAR fast path (needs the C++ direct-batch writer to emit half).

## Known limitations (stated so nobody has to discover them)

- Image decode is **JPEG-only** in the shipped pipeline (`png_decode`/`webp_decode` report False).
- `MetalTokenGather` is a measured tie with the CPU path — not recommended.
- `CudaPrefetcher` measured neutral in our e2e runs.
- End-to-end on Apple MPS is compute-bound: TurboLoader ties PyTorch there.
- `CudaImageLoader(decode='nvimgcodec')` yields batches out of order — `return_indices=True` is mandatory for supervised training.
- The global C++ thread pool is single-caller by design.

Ideas welcome via GitHub issues; anything that lands here comes with a benchmark on real data and a test that fails on the old code.
