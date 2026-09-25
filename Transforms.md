# Transforms

24 transforms: **19 per-image SIMD transforms** (AVX2 / AVX-512 / NEON) plus **5 batch augmentations**. The authoritative list is `turboloader.list_transforms()`; per-transform parameters are in `docs/api/transforms.md` in the repo.

## Two ways transforms run

1. **Fused into the fast path.** With `output_format='pytorch'` (or the other array formats), `Resize` and `Normalize` / `ImageNetNormalize` in `transform=` are fused into the single parallel C++ pass together with decode (DCT-scaled), and `train_aug=True` adds RandomResizedCrop + hflip inside the same pass. This is where the throughput numbers come from.
2. **Per-sample `.apply()`.** Every transform has `.apply(image)` on an `(H, W, 3)` uint8 numpy array (float32 after normalize). Compose with `Compose([...])` or the pipe operator `a | b | c`. This is the flexible path (dict output or your own loop), and it's what the batch augmentations use.

```python
import turboloader as tl
pipe = tl.Resize(256, 256) | tl.RandomCrop(224, 224) | tl.RandomHorizontalFlip(0.5) | tl.ImageNetNormalize()
out = pipe.apply(image)
```

## Per-image transforms

| Transform | Signature | Notes |
|---|---|---|
| `Resize` | `Resize(width, height, interpolation=InterpolationMode.BILINEAR)` | BILINEAR / BICUBIC / LANCZOS; half-pixel centers (`align_corners=False`) matching PIL/OpenCV/PyTorch/TF; `antialias` on the DataLoader for torchvision-parity downscale. Exposes `.width`/`.height`. |
| `CenterCrop` | `CenterCrop(width, height)` | Returns a real contiguous crop (torchvision returns a lazy view — see [[Benchmarks]] for why the comparison is subtle). |
| `RandomCrop` | `RandomCrop(width, height)` | |
| `RandomHorizontalFlip` | `RandomHorizontalFlip(p)` | |
| `RandomVerticalFlip` | `RandomVerticalFlip(p)` | |
| `RandomRotation` | `RandomRotation(degrees)` | |
| `RandomAffine` | `RandomAffine(degrees, translate, scale, shear, ...)` | |
| `RandomPerspective` | `RandomPerspective(distortion_scale, probability)` | |
| `Pad` | `Pad(padding, mode=CONSTANT/EDGE/REFLECT, ...)` | |
| `ColorJitter` | `ColorJitter(brightness, contrast, saturation, hue)` | |
| `Normalize` | `Normalize(mean, std)` | mean/std in `[0,1]` units |
| `ImageNetNormalize` | `ImageNetNormalize()` | `(0.485, 0.456, 0.406) / (0.229, 0.224, 0.225)`; 3.3× torchvision per-image |
| `Grayscale` | `Grayscale()` | |
| `RandomErasing` | `RandomErasing(p, scale, ratio, value)` | Cutout |
| `GaussianBlur` | `GaussianBlur(kernel_size, sigma_min, sigma_max)` | separable |
| `RandomPosterize` | `RandomPosterize(bits_min, bits_max)` | |
| `RandomSolarize` | `RandomSolarize(threshold_min, threshold_max)` | |
| `AutoAugment` | `AutoAugment(policy=AutoAugmentPolicy.IMAGENET)` | IMAGENET / CIFAR10 / SVHN |
| `ToTensor` | `ToTensor(format=TensorFormat.PYTORCH_CHW)` | or `TENSORFLOW_HWC` |

## Batch augmentations

`MixUp`, `CutMix`, `Mosaic`, `RandAugment`, `GridMask` — operate on assembled batches.

## Fused training augmentation (`train_aug=True`)

RandomResizedCrop with the torchvision distribution (scale `(0.08, 1)`, ratio `(3/4, 4/3)`, 10 attempts, then the **aspect-clamped central-crop fallback** — not a center square) plus horizontal flip (`hflip_prob`), applied per image inside the C++ pass with `(seed, epoch)` determinism. The same sampler (`turboloader._augment.pick_crop`) drives the Metal and CUDA crop kernels and the CUDA video clip kernel, so every backend agrees.

## GPU transforms

Metal: `metal_resize_normalize`, `metal_crop_resize_normalize`, `metal_train_transform` (crop + flip + brightness/contrast/saturation + normalize in **one** GPU pass), `metal_decode_jpeg`. CUDA: `cuda_resize_normalize`, `cuda_decode_jpeg`, the resident normalize/gather kernels, and the video kernels. See [[GPU-Apple-Metal]] and [[GPU-NVIDIA-CUDA]].

## Correctness

Resize matches torchvision plain bilinear to ~0.4/255 (the only remaining difference is torchvision's antialias filter, which `antialias=True` reproduces). Normalize output on the TBL-RAW path is bit-identical to the TAR fast path. Metal and CUDA resize/normalize kernels match the numpy reference to ~7e-5 / 3.2e-5.
