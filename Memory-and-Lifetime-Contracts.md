# Memory and lifetime contracts

TurboLoader gets much of its speed from **not copying**: pinned rings, GPU double buffers, unified-memory views, memory maps. Every one of those comes with a rule about how long a yielded batch stays valid. This page collects all of them. Holding a raw reference past its window doesn't crash — it silently shows you *another batch's pixels* (the same rule as DALI pipeline outputs).

## Summary table

| Loader / mode | What you get | Valid until | Keep it by |
|---|---|---|---|
| `DataLoader` fast path, default | fresh numpy array per batch | forever | — |
| `DataLoader(pin_memory=True)` | pinned `torch.Tensor` from a ring of `prefetch_batches + 2` buffers | you take the **next** batch (the ring is yours + `prefetch_batches` queued + one being filled, so the held batch is never clobbered but the previous one may be) | `.to(device)` / `.copy_()` / `.clone()` before `next()` |
| `DataLoader(cache_decoded=True)` | fresh array gathered from the cache | forever | — |
| `TblRawImageLoader` / `DataLoader('x.tbl')`, default | fresh numpy array | forever | — |
| `TblRawImageLoader(pin_memory=True, ring=R)` (float32 or float16) | pinned tensor from a ring of R | you take the next batch when prefetching (depth is clamped to R−2 so held + queued + in-flight = R); with `prefetch_batches=0` a slot is reused R batches later | transfer / clone before `next()` |
| `TokenDataLoader(pin_memory=True, ring=R)` | pinned int64 pair from a ring of R | overwritten R batches later | transfer / clone |
| `TokenDataLoader(device='cuda')` | fresh CUDA tensors | forever (CUDA events guard the pinned slots internally) | — |
| `MetalResidentLoader`, `MetalResidentArrays.gather` | zero-copy numpy view of a double-buffered shared `MTLBuffer` | the **next** batch / gather | `.copy()` |
| `MetalVideoLoader` | zero-copy view, double-buffered | the next batch | `.copy()` |
| `CudaResidentLoader`, `CudaImageLoader`, `CudaStreamLoader`, `CudaVideoLoader` (+ `iter_clips`) | `__cuda_array_interface__` object over a double-buffered device pool | the next batch / clip | `torch.as_tensor(x, device='cuda').clone()` |
| `VideoDatasetLoader` | freshly allocated CUDA tensors | forever | — |
| `CudaPrefetcher` | device tensor; stages **one** batch ahead (within the pinned ring's window), `record_stream`'d on the consumer stream | safe on the current stream | — |
| `ArrayDataLoader`, `MapDataLoader` | contiguous copies | forever | — |

## Why rings instead of allocations

Pinned (page-locked) memory is expensive to allocate and is what makes `.to(device, non_blocking=True)` genuinely asynchronous — pageable memory silently degrades to a synchronous copy. The image fast path therefore recycles a fixed ring of pinned buffers sized to the prefetch depth; the token and TBL loaders do the same in Python. Where the loader can prove a slot is free (the `device='cuda'` token path, `VideoDatasetLoader`'s per-batch allocation from the caching allocator) it removes the rule for you.

To derive a window, count the buffers. With a producer thread, the batch you hold (1) + the queued batches (depth) + the one being filled (1) all live in the ring at once, so a slot is refilled `ring − 2 − depth` batches after its batch was yielded. At the default depths that is zero: the batch you hold is always safe, the previous one is already being rewritten. (Earlier docs stated `prefetch_batches + 1` further batches for the image ring; that counted in producer terms and was wrong for the consumer.)

## Adopting GPU batches

```python
x = torch.as_tensor(batch, device="cuda")     # zero-copy adoption of __cuda_array_interface__
```

Adopted tensors alias the loader's pool; the double-buffer means the previous batch's memory is rewritten when you draw the next one. If your step keeps a batch alive across iterations (e.g. gradient accumulation with retained inputs), `.clone()` it.

## Process-level memory

- The image fast path holds a decode/transform buffer per pool thread plus the output ring; the TAR is memory-mapped (page cache, not RSS growth).
- `cache_decoded=True` owns the full float32 dataset as anonymous RAM (4× the uint8 bytes; built in **one allocation** since v2.37 — the earlier build peaked at ~3× that).
- TBL-RAW keeps uint8 in **file-backed** page cache — shared, clean, evictable — so it shows up in RSS while resident but is never yours to keep.
- Resident GPU loaders need `N*H*W*3` bytes of VRAM / unified memory (Imagenette-160 ≈ 727 MB).

## Cleanup and leaks

- All loaders expose `close()` (idempotent), work as context managers, and clean up in `__del__`. Producer threads bind only the C++ core (never the Python loader object), so an abandoned loader is not a GC root; a stop-aware put means a producer never blocks forever on a full queue. Remaining producers are shut down at interpreter exit (`atexit`) — this is what prevents the `terminate called without an active exception` abort when a daemon thread unwinds through pybind frames.
- Metal registries are ARC-compiled (`-fobjc-arc` per `.mm` file); a regression test asserts `metal_allocated_bytes()` returns to baseline after open/close cycles.
- Metal resident/video contexts hold a per-context mutex so `close()` cannot free buffers under a GIL-released gather (a fixed use-after-free).
- The global C++ `ThreadPool` is **single-caller** (its dispatch is serialized); TSan verified 24M dispatches clean on ARM and x86.
