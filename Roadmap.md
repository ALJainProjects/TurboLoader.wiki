# Roadmap — what's next, in priority order

This is the maintainers' current call, not a wish list. Items are ordered by expected training-time impact per unit of work, and each states why. The 2.38 sprint closed six of the eight items below; the two that remain are hardware-gated.

## Done in v2.38

1. **Serve-time RandomResizedCrop for TBL-RAW** — `crop_resize_normalize_u8_gather` + `TblRawImageLoader(train_aug=True)`: 87k img/s vs 32k for the TAR `train_aug` path (2.7×), same augmentation distribution. The e2e proof on the 3090 is pending item 3.
2. **Sharding parameters** (`world_rank`/`world_size`) on `TblRawImageLoader`, `TokenDataLoader`, `VideoDatasetLoader`, `CudaResidentLoader`, `MetalResidentLoader`.
5. **Intel-Mac wheels** — cross-compiled `macos-x86_64` leg (validated locally under Rosetta). Windows native remains out of scope: the core uses POSIX mmap/threads and would need a real port; WSL2 is the supported route.
6. **fp16 output** — `TblRawImageLoader(dtype='float16')`, portable converter (no `_Float16`/F16C dependency).
7. **Docs debt** — the stale repo docs are now generated from this wiki or rewritten from the live API; the `DataLoader` docstring matches its signature.
8. **Benchmarks web app** refreshed to the 2.37 results.

## Still open

### 3. Restore the CUDA build box (blocks cu13 wheels for 2.37/2.38, the CUDA CI runs, and the serve-time-aug e2e number)

The RTX 3090 machine has been offline since mid-August. Nothing since 2.36 changed CUDA kernels, so the 2.36.0 cu13 wheels remain valid meanwhile. When it returns: build cp310+cp312 cu13 wheels from the latest tag, re-dispatch `cuda-tests.yml`, run `benchmark_e2e_training.py --tbl` with a 192px file and `train_aug`, and add automatic cu13 wheel builds on tags from the self-hosted runner.

### 4. C++ frame loop for CUDA video (close the decord gap)

The CPU decode backend pays ~2 ms/frame of Python-side work; decord's fully-C++ loop leads on weak-CPU hosts (604 vs 371 f/s). Moving the libav frame loop into C++ needs an ABI strategy (libav struct layouts differ across FFmpeg majors, so a header-free dlopen binding can't touch `AVFrame` fields — either build against PyAV's bundled headers per-major or use `av_frame_get_buffer`-style accessor functions) and a CUDA box to validate against; shipping it untested would violate the project's own rules. NVDEC on native Linux is the other lever (WSL2 throttles it).

## Next candidates after those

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
