# Which loader do I use?

```
What are you loading?
├─ Images (TAR of JPEGs)
│   ├─ Many epochs on the same dataset?
│   │   ├─ fits in GPU / unified memory ──► CudaResidentLoader (NVIDIA) / MetalResidentLoader (Apple)   [both ingest .tbl]
│   │   └─ doesn't fit ──────────────────► preprocess_to_tbl(image_size=192) once ──► DataLoader('data.tbl', image_size=160, train_aug=True)
│   │                                       (mmap, serve-time RandomResizedCrop + flip, fp16, sharding; any hardware)
│   └─ One pass, or photometric aug every epoch?
│       ├─ CPU decode (default) ─────────► DataLoader(output_format='pytorch', image_size=N, train_aug=True)
│       └─ NVIDIA GPU decode ────────────► CudaImageLoader(decode='nvimgcodec', return_indices=True)
├─ Video files
│   ├─ Labeled dataset for training (NVIDIA) ──► VideoDatasetLoader(root_dir)
│   └─ Stream one file ──► MetalVideoLoader (Apple) / CudaVideoLoader (NVIDIA)
├─ LLM tokens ──► TokenDataLoader (device='cuda' for GPU batches)
├─ Arrays / tabular ──► ArrayDataLoader; MetalResidentArrays for GPU row gathers
└─ Anything with __getitem__ ──► MapDataLoader
```

## Decision table

| You have | Use | Notes |
|---|---|---|
| A TAR of JPEGs, training on any hardware | **`DataLoader(..., output_format='pytorch', image_size=N)`** | The default fast path — auto-fused C++ decode + resize + normalize (+ `train_aug`). Start here. |
| The same, need per-sample dicts (inspection, irregular data) | `DataLoader(...)` (default `output_format='dict'`) | Several times slower; not for training loops. |
| Labels | derive from `meta['indices']` / `sample['filename']` | Samples carry **no** `label` key; align an external label array by index. |
| Many epochs, any hardware (full aug or fixed recipe) | `preprocess_to_tbl(..., image_size=192)` once → `DataLoader('data.tbl', image_size=160, train_aug=True)` | mmap serve, zero decode, ~zero owned RAM; serve-time RandomResizedCrop + flip through a fused SIMD kernel (2.7× the TAR `train_aug` path); identity path bit-identical to the TAR pipeline; `dtype='float16'`, `world_rank/world_size`. Photometric aug must be baked or use TAR. |
| A dataset that fits in GPU/unified memory, many epochs | `CudaResidentLoader` (NVIDIA) / `MetalResidentLoader` (Apple) | Decode once, ~280k / 433–757k img/s per epoch. `return_indices=True` for labels. Both ingest `.tbl`. |
| A pre-processed dataset larger than VRAM (NVIDIA) | `CudaStreamLoader` | Fully-C++ streaming, ~140k img/s. |
| On-the-fly GPU decode (NVIDIA) | `CudaImageLoader(decode='nvimgcodec', return_indices=True)` | Beats DALI; batches complete **out of order** — align labels via the returned indices. |
| On-the-fly GPU transforms (Apple) | `MetalImageLoader` (alias of `GpuImageLoader`) | CPU decode + Metal transforms. |
| Video files (stream one) | `MetalVideoLoader` (Apple) / `CudaVideoLoader` (NVIDIA) | Hardware decode → training batches; `iter_clips()` for augmented clips. |
| Labeled video dataset, training (NVIDIA) | `VideoDatasetLoader(root_dir)` | `root/class_x/*.mp4` → `(clips, labels, meta)` CUDA batches; threaded decode + one fused kernel per clip. |
| LLM token streams (memmap) | `TokenDataLoader` | CPU memmap is already optimal (measured); `device='cuda'` yields ready GPU batches (pinned ring, overlapped H2D). |
| Arrays / embeddings / tabular | `ArrayDataLoader`; `MetalResidentArrays` for GPU row gathers | |
| WebDataset-style TARs (`000000.jpg` + `000000.json`) | `WebDatasetLoader` | Groups files by base name. |
| Anything with `__len__`/`__getitem__` | `MapDataLoader` | Python-bound (≈ PyTorch DataLoader speed) — flexibility, not the fast path. |

## Two lifetime rules that apply everywhere

1. Loaders yielding **zero-copy views** (`pin_memory=True` rings, Metal/CUDA resident + video loaders, `TblRawImageLoader(pin_memory=True)`) reuse their buffers — consume or copy a batch before advancing past the documented window.
2. GPU loaders yield `__cuda_array_interface__` objects — adopt with `torch.as_tensor(x, device='cuda')` (zero-copy).

Details: [[Memory-and-Lifetime-Contracts]].

## Legacy entry points (still exported, know the defaults)

- `Loader(...)` — legacy factory that defaults to the **slow per-sample dict path** (`fast=False`), unlike `create_loader()` which defaults to `'fast'`. Prefer `DataLoader`.
- `FastDataLoader` — the older direct-batch class; `DataLoader(output_format='pytorch')` supersedes it.
- `PyTorchCompatibleLoader` — returns `(images, labels)` tuples with pluggable `LabelExtractor`s (folder / filename pattern / JSON sidecar / callable). Convenient; not the fastest path.
