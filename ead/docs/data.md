# Data preparation

[Back to the project README](../../README.md)

## Training data

Obtain [Vision-OPD-6K](https://huggingface.co/datasets/yuanqianhao/Vision-OPD-6K)
under its terms. The upstream downloader is available from the repository root:

```bash
python scripts/prepare_data.py --data-dir /data/source
```

**This is only the upstream download/preprocessing step.** Its parquet does not
by itself supply all metadata needed to construct EAD negatives. Before using the
EAD generator, create an enriched source parquet with verified original-image,
bbox and crop correspondence. This release does not include an automatic adapter
that recovers those missing fields.

### Required source schema

| Field | Required value |
| --- | --- |
| `sample_id` | Unique, stable sample ID |
| `original_image` | Path to the clean full image, without the red-box overlay |
| `bbox` | Integer, half-open `[x1, y1, x2, y2]` in original-image pixel coordinates |
| `images` | Exactly one `{"path": "red-box image path"}` entry in a list |
| `bbox_images` | Exactly one `{"path": "official crop path"}` entry in a list |
| `prompt` | Preserve the upstream chat prompt |
| `reward_model`, `extra_info` | Preserve these upstream fields when present |

Optional `view_sample_id` must agree with `sample_id`. Relative image paths are
resolved against `--data-root`. Original and red-box images must have identical
dimensions, and the bbox must lie inside them. Do not substitute the red-box view
for `original_image` or guess crop correspondence from file ordering.

The generator validates IDs, paths and geometry; it cannot establish that an
externally supplied crop is semantically the correct crop for the question.
Synthetic masking tests are provided; regeneration of the real dataset from
this enriched schema has not been validated in the release.

### Generate the masked view

```bash
python -m ead.scripts.prepare_data \
  --data-root /data/source \
  --source-parquet /data/source/source_with_views.parquet \
  --output /data/ead \
  --model-path /models/Qwen3.5-4B
```

The output must be a new directory. The command produces:

- `negative/*.png`: lossless masked images.
- `train.parquet`: resolved source records with `negative_bbox_images` added.
- `manifest.json`: source and negative-image hashes, bbox geometry, fill information
  and processor-grid checks.

The clean original supplies the local-mean donor pixels. The mask fills the bbox
interior in the **red-box Student view**. The donor is the surrounding ring with
margin `max(8, round(0.2 * min(bbox width, bbox height)))`. If the ring is empty,
the donor falls back to the clean full image. Differing red-dominant overlay pixels
inside the bbox are restored to preserve the red frame; natural red objects are
not selected merely for being red.

Outside-bbox pixels and full-image dimensions are preserved exactly.
`--model-path` additionally compares the real processor's full/masked
`image_grid_thw`. Use the corresponding 9B model path to validate that processor.
Construction is implemented in [views.py](../views.py).

If you already have a correctly paired parquet containing `images`, `bbox_images`,
`negative_bbox_images` and `prompt`, the training entrypoint can use it directly.

## Evaluation data

Run the upstream preparation script from the repository root, in an environment
with its dataset dependencies installed. Use absolute output paths:

```bash
for benchmark in vstar zoombench hrbench-4k hrbench-8k \
  mme-realworld mme-realworld-cn mmvp cv-bench mmstar pope; do
  python eval/prepare_data.py \
    --benchmark "$benchmark" \
    --data_dir /data/benchmarks
done
```

Some benchmark downloads may require separate access or license acceptance.
Datasets and images are not redistributed with this project.

Note that upstream preparation calls the English MME task `mme-realworld`, while
the EAD evaluation CLI calls it `mme-realworld-en`.

| EAD benchmark name | Prepared JSON file |
| --- | --- |
| `vstar` | `vstar.json` |
| `zoombench` | `zoombench.json` |
| `hrbench-4k` | `hr_bench_4k.json` |
| `hrbench-8k` | `hr_bench_8k.json` |
| `mme-realworld-en` | `MME_RealWorld.json` |
| `mme-realworld-cn` | `MME_RealWorld_CN.json` |
| `mmvp` | `mmvp.json` |
| `cv-bench` | `cv_bench.json` |
| `mmstar` | `mmstar.json` |
| `pope` | `POPE.json` |

Each JSON file is a nonempty array. Rows require `query`, `response` (ground truth)
and `images` (one full-image path), plus benchmark-specific metadata such as
CV-Bench's `type`. Preserve the original options, task type and ground truth.
Relative image paths resolve against the evaluation data root.

The loader checks unique sample identity, image existence and valid task/GT
schema before inference. Contradictory labels or invalid ground truth are errors,
not silently repaired or dropped samples. See
[benchmarks.py](../evaluation/benchmarks.py) and the
[evaluation guide](evaluation.md).
