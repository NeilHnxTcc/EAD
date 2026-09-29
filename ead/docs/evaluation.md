# Evaluation guide

[Back to the project README](../../README.md)

Evaluation uses the exported **Student**, full benchmark images and free opening.
Neither Force-The nor the crop/masked training branches are used at inference.

## Fixed inference configuration

[configs/eval.yaml](../configs/eval.yaml) is the source of truth:

| Setting | Value |
| --- | --- |
| vLLM | `0.28.0` |
| Tensor parallelism / dtype | 8 / BF16 |
| GPU memory utilization | `0.85` |
| Context length | `131072` |
| Maximum batched tokens / sequences | `32768` / `64` |
| Chunked prefill / prefix caching | enabled / disabled |
| Eager mode | `False` |
| GDN prefill backend | Triton |
| Request temperature / seed | `0` / `42` |
| Thinking | disabled |
| Maximum output tokens | `8192` |
| Request workers | `256` |

Keep these settings fixed for matched comparisons; changing them can change scores.

The entrypoint starts and stops its own local server. It does not stop user-owned
servers or unrelated GPU jobs. Allocate the GPUs explicitly before running.

## Inference and scoring

The paper's evaluation protocol is described in Appendix A.3 of
[arXiv:2609.34672](https://arxiv.org/abs/2609.34672). It uses calibrated
multiple-choice answer extraction, followed by a text-only Qwen3.5-122B-A10B
Judge for unresolved responses, with temperature zero, thinking disabled and
Yes/No output. For a matched comparison, configure the corresponding service
and served model ID; an arbitrary alternative Judge is not equivalent.

The complete command is in the [project README](../../README.md#evaluation).
To run the two stages separately:

```bash
# In the evaluation environment, with an exported Student and prepared benchmarks.
python -m ead.scripts.evaluate \
  --model /models/ead-4b-step65 \
  --data-root /data/benchmarks \
  --benchmarks all \
  --output /eval/ead-4b \
  --stage infer

# Set JUDGE_BASE_URL, JUDGE_MODEL and JUDGE_API_KEY securely first.
python -m ead.scripts.evaluate \
  --model /models/ead-4b-step65 \
  --data-root /data/benchmarks \
  --benchmarks all \
  --output /eval/ead-4b \
  --protocol hybrid-v1 \
  --stage score \
  --resume
```

Scoring saved responses does not launch vLLM. A new run requires a new output
directory. For continuation, add `--resume` and preserve the original model,
benchmark selection, subset size and configuration.

### Scoring protocols

- **`hybrid-v1` (default):** uses the paper's rule-based extraction, mathruler
  and text-only Judge fallback. It requires `JUDGE_BASE_URL`, `JUDGE_MODEL` and
  `JUDGE_API_KEY`. Use the same Judge identity for matched comparisons; changing
  its model or service is not guaranteed to reproduce the reported scores.
- **`typed-v2.2-diagnostic`:** uses the deterministic typed parser shared with
  training diagnostics. It needs no Judge service, but its scores are **not**
  equivalent to hybrid scores and must be reported separately.

Do not present diagnostic and hybrid scores as the same evaluation protocol.

### Output and completeness

Each benchmark produces `*.answers.jsonl`, `*.scores.jsonl` and an inference
`*.integrity.json`. The evaluation also saves inference/scoring manifests and
`summary.json`. Manifests bind model weights, benchmark JSON/images, configuration,
code and scoring identity. Secrets are not included.

Unique sample IDs, answer coverage and valid Judge results are required. API
failures and malformed Judge outputs make a benchmark incomplete; they are not
silently counted as wrong answers. Long or repetitive outputs are warnings, not
discarded samples. Cached rows must retain the original GT, question and schema.

CV-Bench is the mean of its 2D and 3D scores. Fine-6 comprises VSTAR, ZoomBench,
HRBench-4K, HRBench-8K and MME-RealWorld EN/CN; Holdout-4 comprises MMVP, CV-Bench,
MMStar and POPE. Fine-6, Holdout-4 and All-10 are unweighted means of benchmark
scores and are emitted only when all members are complete.

## Small engineering checks

Append `--limit 2 --protocol typed-v2.2-diagnostic` to use two samples per selected
benchmark without an external Judge. Use a separate output directory. CV-Bench
subsets alternate 2D/3D rows and require a limit of at least two.

Such results are labelled `engineering-subset`. They verify the inference/scoring
path, not full-benchmark accuracy. `--dry-run` only prints settings and does not
validate model/data files or GPU execution.
