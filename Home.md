# TurboLoader Wiki

**TurboLoader** is a C++20 / pybind11 data-loading library for ML training: images, video, LLM tokens, and arrays, with SIMD (NEON / AVX2 / AVX-512) CPU pipelines and GPU pipelines on both NVIDIA (CUDA) and Apple Silicon (Metal). Current release: **v2.38.0** — `pip install turboloader`.

Every number on this wiki was measured on real data (Imagenette, real 1080p video, real text) with the methodology in [[Benchmarks]], corrections included. If a number and the code disagree, the code wins — please open an issue.

## Start here

| I want to… | Go to |
|---|---|
| Install it (wheels, CUDA build, Apple Silicon) | [[Installation]] |
| Train something in five minutes | [[Quickstart]] |
| Pick the right loader for my data and hardware | [[Which-Loader-Do-I-Use]] |
| Read the full `DataLoader` parameter reference | [[Image-DataLoader-API]] |
| Decode once and serve every epoch from an mmap | [[TBL-RAW-Preprocessed-Pipeline]] |
| Load video / LLM tokens / arbitrary arrays | [[Video]] · [[Tokens-and-Arrays]] |
| Use the GPU pipelines | [[GPU-NVIDIA-CUDA]] · [[GPU-Apple-Metal]] |
| Understand buffer reuse and zero-copy rules | [[Memory-and-Lifetime-Contracts]] |
| Get reproducible epochs, resume, and DDP sharding | [[Determinism-Resume-and-Distributed]] |
| See what's been measured, and how | [[Benchmarks]] · [[End-to-End-Training-Results]] |
| Understand the internals | [[Architecture]] · [[TBL-v2-Format]] · [[Transforms]] |
| Fix a problem | [[Troubleshooting-and-FAQ]] |
| Build, test, release, or contribute | [[Development-and-CI]] · [[Roadmap]] · [[Changelog-and-Release-History]] |

## The pipeline in one picture

```
TAR of JPEGs ──► parallel C++ decode (libjpeg-turbo, DCT-scaled) ──► fused SIMD resize+aug+normalize
                                                                      ──► (N,3,H,W) float32 ──► your step
       │
       └──► preprocess_to_tbl (once) ──► .tbl (RAW uint8, mmap) ──► fused SIMD gather+normalize ──► batch
```

## Headline numbers (details and caveats in [[Benchmarks]])

| Regime | TurboLoader | Best alternative | Hardware |
|---|---:|---|---|
| On-the-fly CPU (decode every epoch) | ~55k img/s | `tf.data` ~27k · PyTorch ~20k | M4 Max |
| On-the-fly GPU | 28.5k img/s | NVIDIA DALI 25.5k (+12%) | RTX 3090 |
| Pre-processed, fits in VRAM | ~280k img/s | FFCV ~80k (3.5×) | RTX 3090 |
| Pre-processed, streaming > VRAM | ~140k img/s | FFCV ~85k (1.6×) | RTX 3090 |
| Pre-processed, unified memory | 433–757k img/s | numpy resident ~3.7k | M4 Max |
| Pre-processed, CPU mmap (TBL-RAW) | 586k img/s raw serve | float32 RAM cache 137k at 3.3× the RSS | M4 Max |
| Full-aug recipe (RandomResizedCrop + flip) | 87k img/s TBL-RAW serve-time aug | on-the-fly TAR `train_aug` 32k (2.7×) | M4 Max |
| Video → training batches | 2,556 f/s (3.9×) | OpenCV 657 · PyAV 535 · torchcodec 173 | M4 Max |
| End-to-end ResNet-18 training | TBL-RAW 3.64 s/epoch (fastest measured) | PyTorch recipe 3.92 s; pure-GPU floor 3.39 s | RTX 3090 |
| End-to-end video training (r3d_18) | 1.16× | PyTorch DataLoader + PyAV | RTX 3090 |
| LLM tokens → device | 168M tok/s (1.9×) | nanoGPT `get_batch` 88M | RTX 3090 |

## Honest notes you should know before quoting anything

- FFCV is faster *on-the-fly is impossible for it* — it needs an offline `.beton` conversion; TurboLoader beats DALI on-the-fly and beats FFCV on pre-processed data.
- decord beats our CUDA video CPU-decode backend on weak-CPU hosts; NVDEC under WSL2 is virtualization-throttled (documented, `decode=` is one flag).
- `MetalTokenGather` ties the CPU token path — we recommend the CPU path.
- End-to-end ResNet-18 on Apple MPS is a tie with PyTorch, because that GPU is the bottleneck.
- `CudaPrefetcher` measured neutral in our e2e runs (decode, not H2D, binds them).
- Numbers are hardware-dependent; run `benchmarks/` yourself.

## Links

- Repository: https://github.com/ALJainProjects/TurboLoader
- PyPI: https://pypi.org/project/turboloader/
- Releases (incl. CUDA-13 wheels): https://github.com/ALJainProjects/TurboLoader/releases
- License: MIT
