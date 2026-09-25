# End-to-end training results

Loader throughput only matters if it shortens epochs. These benchmarks train **real models on real data** with identical steps and recipes, comparing only the input pipeline, and always report the **pure-GPU floor** (same steps on a resident batch) — the gap to the floor is the metric that survives hardware-state drift. Loss is printed so you can see training is real. Source: `benchmarks/E2E_TRAINING_RESULTS.md`.

## ResNet-18 on Imagenette — RTX 3090 (WSL2)

`benchmarks/benchmark_e2e_training.py`: RandomResizedCrop + hflip + ImageNet normalize, bs 128, `torch.set_num_threads(1)` both sides (torch's intraop pool otherwise inflates epochs ~40% for *either* loader), warmup epoch excluded, median of 5.

**160px:**

| Input pipeline | median epoch | e2e img/s |
|---|---:|---:|
| pure-CUDA floor | 3.39 s | — |
| **TBL-RAW** (`DataLoader('….tbl')`, hflip-only recipe) | **3.64 s** | ~2,570 |
| TurboLoader TAR (`train_aug=True, pin_memory=True, prefetch_batches=4`) | 3.76 s | ~2,490 |
| TurboLoader TAR + `CudaPrefetcher` | 3.76 s | — |
| PyTorch `DataLoader` (ImageFolder + PIL, 8 workers, pinned, persistent) | 3.92 s | ~2,385 |

**224px (Imagenette-320 source):** floor 6.19 s · TurboLoader 6.78 s · PyTorch 7.35 s (1.08×).

Readings, honestly: TurboLoader TAR runs 1.05–1.08× the PyTorch recipe and ~9–10% above the floor at both sizes (an earlier run measured 4.37 vs 5.11 s / floor 3.81 — 1.17× — on a slower host state; gap-to-floor is the stable comparison). **TBL-RAW is the fastest input pipeline this benchmark has measured, 7.4% above the floor** — with the recipe caveat that random crop can't apply to pre-resized samples (same caveat as the resident-loader row below). Engineering-honesty log: the first TBL-RAW e2e run was *slower* than TAR (4.51 s) because serving ran synchronously on the training thread; a background prefetch thread (SIMD ops release the GIL) turned 0.87× into the fastest pipeline and is now the default. `CudaPrefetcher` was **neutral** at both sizes — decode delivery, not the 1.6–3 ms/batch H2D, binds these epochs.

## GPU-resident variant (CUDA build)

Same fine-tune fed from `CudaResidentLoader` (normalize-only recipe): **3.42 s/epoch** + a one-time 9.4 s decode+upload (727 MB); loss 1.72 → 0.77 over 5 epochs. Amortizes vs PyTorch in ~11 epochs. `from_tbl` removes the one-time decode.

## Apple Silicon (M4 Max, MPS) — the honest null result

| | 160px | 224px |
|---|---:|---:|
| pure-MPS floor | 7.61 s | 14.30 s |
| **TurboLoader** | **8.06 s** | **15.39 s** |
| PyTorch DataLoader (8 spawn workers) | 8.08 s | 15.45 s |

A tie — the correct outcome: the MPS step is ~2× slower than a 3090, so the epoch needs only ~1,200 img/s of input and both loaders hide completely. What remains on macOS: cold start (first epoch 7.9 s vs 14.9 s; 14.8 vs 22.3 s at 224px — no spawn-worker tax) and input-bound workloads.

## Video — r3d_18, first e2e video benchmark (RTX 3090)

`benchmarks/benchmark_e2e_video_training.py`: real footage (Big Buck Bunny vs Jellyfish, 20 one-second segment files), 8-frame clips, RandomResizedCrop(112) with one window + flip per clip, 40 steps × 4 epochs, bs 8, 4 decode workers both sides.

| Input pipeline | median epoch | clips/s |
|---|---:|---:|
| pure-CUDA floor | 2.11 s | — |
| **TurboLoader `VideoDatasetLoader`** | **4.19 s** | ~76 |
| PyTorch `DataLoader` + PyAV (per-sample open/decode + torchvision per-frame ops) | 4.85 s | ~66 |

**1.16×**, both learning the task (loss → ~0). Both sit ~2× above the floor — video training at this scale is decode-bound and the decode is the same libav on both sides; TurboLoader's edge is thread workers, container reuse, plane-direct staging, and one fused launch per clip. Closing the gap needs faster decode (NVDEC on native Linux, or more cores).

## LLM — small GPT on Tiny Shakespeare (RTX 3090)

300 steps: TurboLoader numpy path 85.4 steps/s, `device='cuda'` 83.7, nanoGPT `get_batch` 83.6 — within ~2%. At any realistic model size the token pipeline hides behind compute; loader-only it's 1.9× to device (see [[Tokens-and-Arrays]]).

## Found during these benchmarks

- A `.DS_Store` stray shifted ImageFolder class indices to 1..10 → CUDA device assert; the harness filters non-directories and asserts 10 classes.
- Class indices computed with `enumerate(os.listdir(...))` over a directory containing source files gave labels 2/3 for a 2-class task → `nll_loss` assert; fixed by enumerating directories only.
- `test-videos.co.uk` 403s urllib's default User-Agent; the downloader sends a browser UA with blender.org mirrors as fallback.
