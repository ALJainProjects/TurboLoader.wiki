# Tokens, arrays, map-style datasets, WebDataset

The image path (TAR → decode → SIMD transform → batch) doesn't fit token or tabular data, so these loaders provide the same ergonomics — re-iterable, `shuffle`, `set_epoch`, batched arrays, `state_dict` where it makes sense — for other modalities. All are reachable from `DataLoader(..., modality=...)` too.

## `TokenDataLoader` — LLM pretraining batches

```python
TokenDataLoader(source, seq_len, batch_size=32, *, dtype='uint16', shuffle=True, seed=42,
                steps_per_epoch=None, return_targets=True, pin_memory=False, device=None, ring=4)
```

Reads a flat token array (path → `np.memmap`, so multi-GB corpora stream without loading into RAM; or an in-memory array) and yields `(x, y)` int64 batches of shape `(batch_size, seq_len)` with `y = x` shifted by one (`return_targets=False` yields just `x`). `steps_per_epoch` defaults to covering the corpus once; `shuffle=True` samples random windows per `(seed, epoch)`, `shuffle=False` walks contiguous non-overlapping windows. Note the intentional default divergence: `TokenDataLoader(...)` defaults `shuffle=True`, `DataLoader(..., modality='tokens')` inherits `DataLoader`'s `shuffle=False` — pass it explicitly.

### CUDA fast path

- `pin_memory=True` — yields pinned torch int64 tensors from a reused ring of `ring` buffer pairs (zero steady-state allocations). LIFETIME: a yielded tensor's buffer is overwritten `ring` batches later.
- `device='cuda'` — implies pinning; **one `seq_len+1` gather feeds both x and y** (half the memory traffic of the two-gather idiom), H2D runs on a side CUDA stream overlapped with your step, and buffer reuse is guarded by per-slot CUDA events — batches arrive as CUDA tensors with **no lifetime rules for you**.

Measured to device at GPT-2 shape (batch 32 × 1024, RTX 3090): **168M tok/s vs 88M for the exact nanoGPT `get_batch` idiom** (including its `.pin_memory().to(non_blocking=True)`) — **1.9×**; `device='cuda'` at parity. In a full GPT training loop all pipelines land within ~2% (the model hides the pipeline); the win is for eval sweeps and CPU-bound steps. `benchmarks/benchmark_token_loader.py`, `examples/train_gpt_tokenloader.py`.

Resume: `state_dict()` = `{'epoch', 'batches_served'}`; start positions are deterministic per `(seed, epoch)` so resumption is exact.

Apple Silicon note: `MetalTokenGather` (GPU window gather) measured a **tie** with this CPU path (0.87–1.08×) — keep using `TokenDataLoader`.

## `ArrayDataLoader` — aligned `(N, ...)` arrays

```python
ArrayDataLoader(*arrays, batch_size=32, shuffle=False, seed=42, drop_last=False)
```

Batches one or more aligned arrays/memmaps (embeddings, tabular rows, pre-tokenized sequences, labels). Returns a single array if given one, else a tuple — like `TensorDataset` + `DataLoader`. Batches are contiguous copies. Mismatched lengths raise. On Apple Silicon, `MetalResidentArrays(array).gather(idx)` does random row gathers on the GPU at ~5× numpy fancy-indexing (see [[GPU-Apple-Metal]]).

## `MapDataLoader` — wrap any Python dataset

```python
MapDataLoader(dataset, batch_size=32, *, shuffle=False, num_workers=4, collate_fn=None, seed=42, drop_last=False, prefetch_batches=2)
```

Accepts anything with `__len__` and `__getitem__(i)` — exactly the `torch.utils.data.Dataset` protocol. Items are fetched on a bounded thread pool with read-ahead and collated (tuples/dicts/arrays, or `collate_fn`). **Honest trade-off:** per-sample work runs in Python, so this path is roughly PyTorch-DataLoader speed and GIL-bound for pure-Python work (threads help when `__getitem__` releases the GIL: numpy/PIL/file/network I/O). It's about flexibility, not the C++ fast path.

## `WebDatasetLoader` — grouped TAR members

```python
WebDatasetLoader(data_path, batch_size=32, num_workers=4, shuffle=False, transform=None)
```

Groups TAR members by base name (`000000.jpg` + `000000.json` → one sample).

## Unified entry point

```python
turboloader.DataLoader('train.bin', modality='tokens', seq_len=1024, batch_size=8)
turboloader.DataLoader(arrays=[feats, labels], data_path=None, modality='array', batch_size=256)
turboloader.DataLoader(dataset=MyDataset(), batch_size=64)     # modality='map'
```
