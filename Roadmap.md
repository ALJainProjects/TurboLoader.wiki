# Roadmap — what's next, in priority order

This is the maintainers' current call, not a wish list. Items are ordered by expected training-time impact per unit of work, and each states why.

## 1. Serve-time RandomResizedCrop for TBL-RAW (highest value)

TBL-RAW is the fastest end-to-end pipeline we've measured (3.64 s vs floor 3.39 s) but only for a resize(+hflip) recipe. Storing samples at a modestly larger size (e.g. 192 for 160-px training) and adding a fused **uint8 crop + resize + normalize** SIMD op with the shared `pick_crop` sampler would make it the default *training* path with full augmentation — the 8% gap to the floor would then apply to real recipes. Metal and CUDA already have crop kernels for their resident paths; the CPU op is the missing piece.

## 2. Sharding parameters on the non-TAR loaders

`world_rank`/`world_size` for `TblRawImageLoader`, `TokenDataLoader`, `VideoDatasetLoader`, and the resident loaders (rank-sliced index/permutation). Small, and it removes the last reason to keep a per-rank data copy.

## 3. Restore the CUDA build box; attach v2.37.0 cu13 wheels; re-dispatch the CUDA suite

Deferred at 2.37 because the RTX 3090 machine was offline. Nothing in 2.37 changed CUDA kernels; the 2.36.0 cu13 wheels remain valid meanwhile. Also on the list: automatic cu13 wheel builds from the self-hosted runner on tags.

## 4. C++ frame loop for CUDA video (close the decord gap)

The CPU decode backend pays ~2 ms/frame of Python-side work; decord's fully-C++ loop leads on weak-CPU hosts (604 vs 371 f/s). Moving the PyAV/libav frame loop into C++ (dlopen'd libav) targets parity while keeping our GPU-resident normalized output. NVDEC on native Linux is the other lever (WSL2 throttles it).

## 5. Platform coverage

Windows native wheels (currently WSL2 only) and Intel-macOS wheels (sdist only; CI runners for Intel Mac were dropped for queue times). Both are packaging work rather than engineering risk.

## 6. fp16 output option

Halves H2D and pinned-ring bytes for AMP users. Deliberately not done yet: our e2e measurements show decode, not H2D, binding the epochs, so the win would be for large-batch/high-res regimes only — measure first.

## 7. Docs debt

Several older repo docs (`docs/quickstart.md`, `getting-started.md`, `installation.md`, `index.md`, `distributed.md`, `TROUBLESHOOTING.md`, `docs/api/*`, `docs/guides/*`) predate v2.34–2.37 and contain stale claims (no video support, a `sample['label']` key, `prefetch_factor`, `compression=` kwargs, "macOS wheels being added", Python 3.13 max, libpng/libwebp requirements). This wiki was written from the live API and current results instead; those files should be pruned or regenerated from it, and the `DataLoader` docstring's `Args` section brought in line with the signature (`auto_smart_batching` default, remote-source claims).

## 8. Benchmarks web app refresh

`benchmarks/webapp/` still reflects the v2.33 numbers; regenerate from the 2.37 results (TBL-RAW, video, tokens-to-device).

## Known limitations (stated so nobody has to discover them)

- Image decode is **JPEG-only** in the shipped pipeline (`png_decode`/`webp_decode` report False).
- `MetalTokenGather` is a measured tie with the CPU path — not recommended.
- `CudaPrefetcher` measured neutral in our e2e runs.
- End-to-end on Apple MPS is compute-bound: TurboLoader ties PyTorch there.
- `CudaImageLoader(decode='nvimgcodec')` yields batches out of order — `return_indices=True` is mandatory for supervised training.
- The global C++ thread pool is single-caller by design.

Ideas welcome via GitHub issues; anything that lands here comes with a benchmark on real data and a test that fails on the old code.
