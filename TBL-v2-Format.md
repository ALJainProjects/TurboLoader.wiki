# TBL v2 binary format

TurboLoader's container format (`.tbl`). Since v2.36 its main job is carrying **RAW_U8** pre-processed training samples for the [[TBL-RAW-Preprocessed-Pipeline]]; it can also hold encoded samples (JPEG, PNG, WebP, BMP, TIFF, MP4, AVI) for the low-level reader/writer API.

## Layout

```
[Header — 64 bytes]
  magic "TBL\x02" · version u32 (2) · num_samples u64 · header_size u32 ·
  metadata_offset u64 · metadata_size u64 · flags u32 · crc32 u32 · reserved 16 B

[Index table — 24 bytes per sample]
  offset u64 (absolute) · size u32 (stored, compressed if applicable) · uncompressed_size u32 ·
  width u16 · height u16 · format u8 · flags u8 (compressed, has_metadata) · crc16 u16 · reserved 2 B

[Data section]  sample payloads concatenated sequentially (raw or LZ4)

[Metadata section — optional, at end]  per entry: sample_index u64 · size u32 · type u16 (JSON=1, Protobuf, MsgPack, Custom) · reserved u16 · bytes
```

Global flags: `COMPRESSED` (all samples LZ4), `HAS_METADATA`, `HAS_CHECKSUMS`.

`SampleFormat`: `UNKNOWN=0, JPEG=1, PNG=2, WEBP=3, BMP=4, TIFF=5, VIDEO_MP4=6, VIDEO_AVI=7, RAW_U8=8`. A `RAW_U8` payload is decoded RGB uint8 in HWC order and must be exactly `width * height * 3` bytes.

Properties: memory-mapped reads, O(1) random access via the index, CRC16 per sample / CRC32 header, cached dimensions (filter without decoding), streaming writer with constant memory. **Uncompressed uniform RAW_U8 payloads are contiguous**, which is what makes the zero-copy `(N, H, W, 3)` view possible.

## Low-level API

```python
import turboloader as tl

w = tl.TblWriterV2("out.tbl", enable_compression=False)      # LZ4 on/off for the whole file
idx = w.add_sample(data_bytes, tl.SampleFormat.JPEG, width=256, height=256)   # returns sample index
w.add_metadata(idx, '{"label": "cat"}', tl.MetadataType.JSON)
w.finalize()

r = tl.TblReaderV2("out.tbl", verify_checksums=True)
r.num_samples(); r.is_compressed(); r.has_metadata()
data = r.read_sample(0)                    # bytes, LZ4-decompressed if needed, checksum-verified
meta, mtype = r.read_metadata(0)
info = r.get_sample_info(0)                # {'offset','size','uncompressed_size','width','height','format','is_compressed','has_metadata'}
r.filter_by_dimensions(min_width=..., min_height=..., max_width=..., max_height=...)
r.filter_by_format(tl.SampleFormat.JPEG)
```

Compression is a property of the file, not the sample. LZ4 typically saves 40–60% on encoded-but-compressible data; on decoded photos it measured **1.06×** (high entropy), which is why `preprocess_to_tbl` defaults to `compression=False` and the mmap fast path refuses compressed RAW files with a clear error.

## What reads `.tbl` for training

| Consumer | Requirement |
|---|---|
| `DataLoader('x.tbl')` / `TblRawImageLoader` | all samples `RAW_U8`, uniform dims, uncompressed |
| `MetalResidentLoader('x.tbl')`, `CudaResidentLoader.from_tbl('x.tbl')` | same, and square (H == W) for the residents |
| `TblReaderV2` | any file |

A `.tbl` of JPEG samples is **not** consumed by the training loaders (the error message says so and points at `preprocess_to_tbl`). A C++ converter for encoded samples exists at `tools/tar_to_tbl_v2.cpp`; for training data, use `preprocess_to_tbl`.
