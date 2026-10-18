# JAX, TPUs and Trainium

TPUs (Google) and Trainium/Inferentia (AWS) are programmed through XLA, via JAX or PyTorch/XLA. There is no custom-kernel path a data loader could use on them, and the elementwise normalize that TurboLoader's CUDA and Metal kernels fuse is something XLA fuses into the model for free. What those platforms need from a loader is two things: a fast host-side producer, which is what every TurboLoader loader already is, and a handoff to the device that never blocks the training step. This page covers the handoff.

## JAX: `JaxDeviceLoader`

```python
import jax
import turboloader as tl

loader = tl.DataLoader("imagenette.tar", batch_size=256, image_size=160,
                       transform=tl.ImageNetNormalize(), output_format="numpy_chw",
                       train_aug=True, shuffle=True)

for epoch in range(10):
    loader.set_epoch(epoch)
    for x, meta in loader.to_jax(prefetch=2):          # x is a jax.Array on jax.devices()[0]
        state = train_step(state, x, labels[meta["indices"]])
```

`DataLoader.to_jax(**kw)` returns `turboloader.JaxDeviceLoader(loader, **kw)`, which wraps any loader that yields numpy batches (image, TBL-RAW, token and array loaders all qualify):

- Each batch is moved with `jax.device_put`, which returns immediately while the transfer runs; a background thread keeps `prefetch` device batches in flight, so the step never waits on a copy. The producer binds the inner iterator, not the loader object, and uses a stop-aware queue, the same shape as the image loaders' prefetch.
- `sharding=` takes a `jax.sharding.Sharding` and places every batch with it. On a multi-process program (a TPU pod slice) the batch is treated as this process's shard and assembled into the global array with `jax.make_array_from_process_local_data`; give each process a disjoint slice of the epoch with the loaders' `world_rank`/`world_size`.
- `device=` places on one device (default `jax.devices()[0]`); mutually exclusive with `sharding`.
- `dtype=` casts on the host before the transfer (`'bfloat16'` is the usual TPU choice and halves the bytes moved).
- `with_meta=False` yields the array alone.

Lifetime: use loaders that yield fresh arrays (the default). `pin_memory` rings hand out buffers that are recycled after the next batch, and an asynchronous `device_put` may still be reading one, so torch tensors are copied before the transfer, which costs the ring its advantage; on TPU there is no page-locked memory to gain from anyway.

Tested on the CPU JAX backend (CI, `tests/test_jax_adapter.py`): arrays arrive in order with their metadata, host casts apply, shardings are honoured, producer errors surface on the consumer thread. The contract is the same on TPU; a TPU run has not been done yet, see below.

## PyTorch/XLA: `xla_device_loader`

```python
import turboloader as tl
from turboloader import xla_device_loader

loader = tl.DataLoader("imagenette.tar", batch_size=256, image_size=160,
                       transform=tl.ImageNetNormalize(), output_format="pytorch")
for x, meta in xla_device_loader(loader):                 # MpDeviceLoader on xm.xla_device()
    ...
```

`xla_device_loader(loader, device=None, **kw)` wraps the loader in `torch_xla.distributed.parallel_loader.MpDeviceLoader`, which moves each batch to the XLA device in a background thread. It covers TPUs through `torch_xla` and Trainium through `torch-neuronx`, which exposes the same `torch_xla` API. Keyword arguments pass through (`batches_per_execution`, for example). The import is lazy, so the helper exists on every install and only needs `torch_xla` when called.

## Sharding across hosts

Every TurboLoader loader accepts `world_rank` and `world_size` and reads a disjoint, equal-size slice of the same `(seed, epoch)` order (see [[Determinism-Resume-and-Distributed]]). On a pod, pass `jax.process_index()` and `jax.process_count()`, and give `JaxDeviceLoader` a sharding over the global mesh; each host then supplies its own shard of every global batch.

## Reading data on TPU VMs

TPU VMs read from Google Cloud Storage. Memory mapping does not work over GCS, so TBL-RAW files need either `gcsfuse` (mount, then open the path as usual) or a local copy on the VM's disk. TAR archives can be streamed with the built-in GCS reader (`gs://` paths), which decodes on the fly.

## Status and what remains

Shipped and tested on CPU JAX: the adapter, sharded placement, `to_jax`, the PyTorch/XLA wrapper. Not yet run: a real TPU (Colab or a TPU VM) and a Trainium instance. Both need cloud access that was not available when this was written; the adapter is pure Python and the first run on either is a smoke test rather than a port. Writing Pallas (TPU) or NKI (Trainium) kernels is deliberately not planned: they would re-implement the normalize that XLA already fuses.
