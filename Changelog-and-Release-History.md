# Changelog and release history

Full entries: [`CHANGELOG.md`](https://github.com/ALJainProjects/TurboLoader/blob/main/CHANGELOG.md) (Keep a Changelog format). Releases: https://github.com/ALJainProjects/TurboLoader/releases · PyPI: https://pypi.org/project/turboloader/

| Version | Date | Theme |
|---|---|---|
| **2.38.0** | 2026-09-25 | Roadmap sprint: **serve-time RandomResizedCrop for TBL-RAW** (fused `crop_resize_normalize_u8_gather`; 87k vs 32k img/s for the full-aug recipe, 2.7×), `dtype='float16'`, `world_rank`/`world_size` sharding on TBL/token/video/resident loaders, cross-compiled **Intel-Mac wheels**, stale docs regenerated from this wiki, web app refreshed. cu13 wheels and the CUDA-side e2e proof still deferred (build box offline). |
| **2.37.0** | 2026-09-25 | Cleanup + efficiency: `cache_decoded` built in one allocation (peak RSS 8.8 GB → 3.3 GB), parallel C++ cache gather (62k → 137k img/s), `CudaResidentLoader.from_tbl` dedup, dead code removed, flake8 gate on `examples/`+`benchmarks/`, actions off Node-20 majors (wheel workflow dry-run validated). Honest correction: the faster cache now ties TBL-RAW at the consumed level. cu13 wheels deferred (build box offline). |
| **2.36.0** | 2026-08-03 | **TBL-RAW pre-processed pipeline** (`RAW_U8`, `preprocess_to_tbl`, mmap serve via fused `normalize_u8_gather`, bit-identical to TAR; resident loaders ingest `.tbl`); **VideoDatasetLoader** + first e2e video training benchmark (1.16×); `TokenDataLoader` pinned/`device='cuda'` fast path (1.9× to device); `CudaPrefetcher` (neutral, documented); self-hosted RTX 3090 CUDA CI; ResNet e2e re-measured at 160/224 px on both machines; cu13 wheels for cp310 **and cp312**. |
| **2.35.0** | 2026-07-12 | Cleanliness sprint from a three-lens adversarial audit — 24 findings, all fixed: duplicate `__enter__/__exit__` that made `with DataLoader` a no-op, resident-registry use-after-free, `features()` truth (png/webp False, gpu flag), phantom libpng/libwebp removed, ~15.7k lines of unreachable code deleted (C++ CI halved), `CudaImageLoader(return_indices=True)`, one shared RandomResizedCrop sampler, `Resize` ↔ `image_size` conflict error, pinned-ring lifetime contract made public, README "which loader" table. |
| **2.34.1** | 2026-07-11 | macOS wheels fixed: `-Wl,-headerpad_max_install_names` (the video path's framework load commands broke delocate repair in 2.34.0). |
| **2.34.0** | 2026-07-11 | Metal resident loaders (433–757k img/s), `MetalResidentArrays`, `MetalVideoLoader` (VideoToolbox, 2,556 f/s = 3.9× best standard), `CudaVideoLoader` (cpu/nvdec) + the fused clip-assembly kernel, industry-standards video comparison, producer-thread/fd leak fix with `close()`/atexit, CI queue-starvation fix. |
| **2.33.0** | 2026-07-09 | Fused `train_aug` (RandomResizedCrop + flip in C++), exact mid-epoch `state_dict` resume, pinned recycled buffer ring, decode-ahead `prefetch_batches`, first e2e ResNet-18 benchmark (1.17× vs PyTorch that day). |
| **2.32.0** | 2026-07-09 | Correctness sprint: six audit bugs (silent transform drop, ARM NEON overflow, `set_epoch` loss, silent black images, Metal JPEG crash, CUDA hygiene), each with fail-on-old-code regression tests. |
| **2.31.0** | 2026-07-01 | CUDA loaders: `CudaImageLoader` (nvImageCodec, beats DALI +12%), `CudaResidentLoader` (beats FFCV ~3.5×), `CudaStreamLoader`/`CudaStreamCore` (beats FFCV streaming ~1.6×). Published correction of an earlier wrong FFCV claim. |
| 2.28.0 | — | Apple Metal transforms + hybrid GPU JPEG decode (`GpuImageLoader`). |
| 2.26.2 | — | Direct-batch fast path, multi-modality (`TokenDataLoader`, `ArrayDataLoader`), decoded cache, DDP-safe sharding, portable macOS arm64 wheels. |
| 2.7 – 2.0 | — | Decoded cache, `FastDataLoader`, tiered caching, smart batching, integrated transform pipeline. |
| 1.9 – 1.0 | — | Pipe operator, modern augmentations (MixUp/CutMix/Mosaic/RandAugment/GridMask), TBL v2 with LZ4 (1.5), smart batching + distributed (1.2), AVX-512 + prefetching (1.1), 1.0 stable. |

## Corrections we have published

We keep these visible on purpose:
- v2.29 claimed "beats FFCV ~13.8k" — a doubly-flawed measurement (loader recreated per epoch; raw `.beton` not decoding). Retracted in v2.30; FFCV is 35–80k on-the-fly-impossible pre-processed data, and we beat it only with our own pre-processed loaders.
- Early "cached epoch" figures in the tens of millions img/s were a no-op loop over aliased arrays; replaced with real-consumption medians.
- The 2.36 TBL-RAW write-up compared against an unfairly slow `cache_decoded`; 2.37 fixed the cache and revised the claim.
- `CudaPrefetcher` shipped with a projected "recovers ~3 ms/batch" docstring; measurement showed neutral; the docstring says so now.
- Older FAQ text saying video is unsupported is wrong since 2.34 (see [[Roadmap]] docs-debt item).
