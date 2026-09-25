# Benchmarks — methodology and full results

Scripts live in `benchmarks/` and `experiments/`; every number here is reproducible. **Run them on your own hardware** — throughput depends on CPU/GPU, image size, source resolution, and pipeline. Corrections we have published are kept here on purpose.

## Methodology rules we hold ourselves to

- **Real data**: Imagenette (9,469 real ImageNet JPEGs), a real 1080p H.264 clip, real text (Tiny Shakespeare), real films for video training.
- **Real consumption**: the consumer must touch the data (a `np.sum`, a model step). The loader-only TBL-RAW benchmark reports *two* consumption levels (produce / `np.sum`) precisely so under-consumption artifacts are ruled out by construction. An early "cached epoch in the tens of millions img/s" was a no-op loop over aliased arrays — retracted.
- **Warmup excluded, medians** over interleaved rounds (CPU comparisons) or isolated runs (GPU-resident loaders — interleaving with FFCV's worker processes starves a light consume loop; isolated is fair there).
- **Per-stage subprocesses** for loader comparisons: in-process stage order measurably contaminates results (thread-pool/allocator state swung the TBL sync serve by 6×). Same lesson for video libraries (decord's teardown segfaults later CUDA users).
- **Strong baselines**: PyAV swscale not PIL loops; DALI best-tuned; nanoGPT's exact `get_batch` incl. `.pin_memory().to(non_blocking=True)`; PyTorch DataLoader with persistent pinned workers and `torch.set_num_threads(1)` applied to both sides.
- The pure-GPU **floor** (same steps on a resident batch) is always reported for e2e runs — gap-to-floor is the stable metric across hardware states.

## Image — CPU on-the-fly (Apple M4 Max, Imagenette-160, batch 64, 5 interleaved rounds)

| Loader | img/s | vs tf.data |
|---|---:|---:|
| **TurboLoader `DataLoader`** (`output_format='pytorch'`) | **~55,000** | **2.0×** |
| TensorFlow `tf.data` (AUTOTUNE) | ~27,300 | 1.00× |
| PyTorch `DataLoader` (PIL, 8 persistent workers) | ~20,500 | 0.75× |

Verified correct against torchvision (mean abs diff ≈ 0.04, bilinear antialiasing only). Large-source note: on 768×768 sources resized to 160 the default path runs ~15,000 img/s — faster than an expertly-tuned `tf.data` with manual `decode_jpeg(ratio=...)` (~14,400) because the DCT scale factor is picked automatically. The subprocess-isolated TBL benchmark below uses Imagenette-**320** sources and measures on-the-fly at ~33k for exactly that reason: decode cost tracks source resolution.

Transforms per-image vs torchvision: Resize 2.7×, ImageNetNormalize 3.3×, HFlip ~1.0×. CenterCrop: torchvision returns a lazy strided view (moves zero bytes); against TurboLoader's real contiguous crop that looks like 0.45×, but once torchvision materializes (`.contiguous()`, required before batching) it drops to ~23k img/s and TurboLoader's is ~6.8× faster.

## Image — pre-processed (TBL-RAW vs RAM cache, M4 Max, 160px, per-stage subprocesses)

| Pipeline | produce img/s | np.sum-consumed | peak RSS |
|---|---:|---:|---:|
| on-the-fly TAR (decode every epoch) | 33,493 | 33,157 | 516 MB |
| **TBL-RAW, `prefetch_batches` default** | 127k† | **98,780** | 1,006 MB (file-backed, evictable) |
| **TBL-RAW, `prefetch_batches=0` (raw serve)** | **585,992** | 91,160 | 931 MB (file-backed, evictable) |
| `cache_decoded=True` — v2.37 (one allocation, parallel gather) | 137,494 | 101,358 | 3,343 MB (anonymous) + decode-all startup |
| `cache_decoded=True` — as shipped in v2.36 | 62,493 | 59,744 | 8,796 MB |

† prefetch's produce figure is scheduling noise with a no-op consumer; its stable number is the consumed one, which prefetch improves.

**Full-augmentation recipe** (RandomResizedCrop + hflip, same distribution on both sides): on-the-fly TAR `train_aug=True` 32,473 produce / 32,089 consumed vs **TBL-RAW serve-time aug 86,913 / 78,200** (192px file → 160px batches, 1,274 MB evictable RSS) — **2.7× / 2.4×**, no decode.

Correction to the 2.36 write-up: the float32 cache was unfairly slow there (three copies at peak, single-threaded gather). Fixed in 2.37, it ties TBL-RAW at the consumed level; TBL-RAW's real remaining advantages are 3.3× lower RSS in evictable pages, no decode-all startup, and the 586k raw-serve ceiling. LZ4 on decoded photos: 1.06×. `.tbl` 727 MB vs TAR 263 MB.

On the RTX 3090 box (WSL2, modest bandwidth): TBL-RAW sync 48.6k / 26.1k vs on-the-fly 21.9k / 21.6k vs cache 31.9k / 27.6k (8.8 GB RSS). The GIL-holding `np.sum` consumer favors the cache there; the real training loop favors TBL-RAW (see e2e).

## Image — NVIDIA GPU (RTX 3090, Imagenette-160)

On-the-fly (interleaved; host drifts ~40%, ratios only): **TurboLoader `decode='nvimgcodec'` slots=3 — fastest**; DALI ~0.9×; nvJPEG path ~0.4×; PyTorch PIL ~0.25×. Cleanest run: 28,527 vs DALI 25,479 (+12%).

Pre-processed (isolated): **`CudaResidentLoader` ~280k** (shuffled ~257k) vs FFCV-raw ~79k (3.5×), FFCV-JPEG ~35k; **`CudaStreamLoader` ~140k** vs FFCV-raw streaming ~85k (1.5–1.7×), near the PCIe ceiling. FFCV on-the-fly is impossible (needs `.beton`; conversion ~1.6 s, so amortization does not save on-the-fly loaders past ~3 epochs — per-epoch throughput is the only way to beat it).

## Image — Apple Silicon resident (M4 Max)

`MetalResidentLoader` **756,599 produced / 432,567 consumed** img/s vs numpy resident 3,664; `MetalResidentArrays.gather` 28–30M rows/s vs 5.8–5.9M numpy (~5×); `MetalTokenGather` ties the CPU path (null result).

## LLM tokens

M4 Max, 55M-token memmap corpus, seq 1024 (loader-only): **TokenDataLoader ~467k seq/s vs nanoGPT `get_batch` ~251k**. RTX 3090, delivered **to device** at 32×1024: **168.7M tok/s (numpy path + `.to()`) / 168.1M (`device='cuda'`) vs 88.1M** for the exact `get_batch` idiom — 1.9×. e2e small GPT: 85.4 / 83.7 / 83.6 steps/s — parity.

## Video

M4 Max, 1080p H.264 → 224px: **MetalVideoLoader 2,556 f/s** vs OpenCV 657, PyAV 535, torchcodec 173 (3.9×; 97–99% of the media engine's ceiling). RTX 3090 (WSL2): decord 604 (274–619) > TurboLoader cpu 371 > OpenCV 312 > PyAV 131 > TurboLoader nvdec 96 (NVDEC virtualization-throttled). Fused clip kernel: 356 f/s of augmented 16-frame clips. E2E video training: 1.16× vs PyTorch+PyAV.

## End-to-end training

See [[End-to-End-Training-Results]] — ResNet-18 (3090 at 160/224 px, M4 MPS), r3d_18 video, GPT, TBL-RAW 3.64 s epochs vs floor 3.39 s.

## Reproduce

`benchmarks/benchmark_tbl_raw.py --imagenette-dir …` · `benchmark_e2e_training.py --imagenette-dir … --floor --tbl` · `benchmark_e2e_video_training.py` · `benchmark_token_loader.py` · `benchmark_metal_resident.py` · `benchmark_metal_video.py` · `benchmark_video_standards.py` · `05_turboloader.py` / `03_pytorch_optimized.py` / `08_tensorflow.py` / `06_ffcv.py` / `07_dali.py` · `docs/benchmark_setup.md` for framework setup. A static results explorer lives in `benchmarks/webapp/`.
