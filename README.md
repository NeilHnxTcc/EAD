# Evidence-Aligned Multimodal On-Policy Self-Distillation for Fine-Grained Visual Understanding

[Paper](https://arxiv.org/abs/2609.34672) · [Results](#results) · [Setup](#setup) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

Code for **Evidence-Aligned multimodal on-policy self-Distillation (EAD)**,
with training and evaluation support for Qwen3.5-4B and Qwen3.5-9B.

> **Keep the privileged teacher as the target; use the current student's
> response to visual evidence to decide which teacher corrections to retain.**

## Overview

A crop-conditioned teacher can reveal fine details that a full-image student
misses. However, its corrections also reflect two other changes:

- **Model-state gap:** the EMA teacher and the evolving student have different
  parameters.
- **Crop-induced context changes:** cropping emphasizes the evidence while removing
  surrounding context and changing the visual input layout.

EAD separates the **distillation target** from the **evidence reference**.
It retains the crop-conditioned EMA teacher as the target, but measures evidence
sensitivity using the current student on an original image and its evidence-masked
counterpart. This comparison keeps model state and surrounding context fixed.

<p align="center">
  <a href="ead/assets/pipeline.pdf">
    <img src="ead/assets/pipeline.png" alt="EAD: the EMA crop teacher supplies the correction, while the current student's original-minus-masked prediction supplies a separate evidence reference for alignment weighting." width="100%">
  </a>
</p>

### Evidence-aligned supervision

At the same student-generated prefix, let `p_t` be the original-image Student
distribution, `q_t` the crop-conditioned EMA Teacher distribution, and `n_t`
the masked-image distribution from the **same current Student**.

EAD compares the teacher correction `q_t - p_t` with the evidence-restoration
direction `p_t - n_t`. Following the local second-order geometry of JS divergence,
both use the same normalization:

```math
u_t^{\mathrm{corr}}=\frac{q_t-p_t}{\sqrt{\max(p_t,\epsilon)}},
\qquad
u_t^{\mathrm{evid}}=\frac{p_t-n_t}{\sqrt{\max(p_t,\epsilon)}}.
```

Their clipped cosine determines the supervision weight:

```math
w_t=\max\left(\cos(u_t^{\mathrm{corr}},u_t^{\mathrm{evid}}),0\right).
```

Aligned corrections receive larger weights; opposing corrections receive zero.
The crop Teacher remains the target of the sequence-averaged JS objective:

```math
\mathcal{L}_{\mathrm{EAD}}
=\frac{1}{B}\sum_{i=1}^{B}\frac{1}{T_i}
\sum_{t\in\mathcal{E}_i}
\mathrm{sg}(w_{it}) \cdot
\mathrm{JS}\left(\mathrm{sg}(q_{it}),p_{it}\right).
```

Here `sg` denotes stop-gradient, `B` is the number of responses, and `E_i`
contains the `T_i` eligible response positions.
The Teacher and masked-image branches are used only during training.
**Inference uses only the trained Student on the original image**, without
additional cropping, masking or tool use. See
[implementation details](ead/docs/VERL_CHANGES.md) for vocabulary
compression, numerical handling and the training loss integration.

## Results

Fine-grained visual understanding results (%) from **Table 1 of the
[paper](https://arxiv.org/pdf/2609.34672)**, evaluated with a single forward pass.
At each model scale, post-training methods use the same backbone and training
data for one epoch, with evaluation on the final checkpoint.
**Avg.** is the unweighted mean over the six benchmarks; **MME-EN** and
**MME-CN** denote MME-RealWorld EN and CN. Best results within each model scale
are shown in **bold**.

### Qwen3.5-4B results

| Method | V*Bench | ZoomBench | HRBench-4K | HRBench-8K | MME-EN | MME-CN | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 82.20 | 48.76 | 86.12 | 79.62 | 58.81 | 60.44 | 69.33 |
| GRPO | 86.91 | 58.93 | 84.50 | 79.38 | 72.49 | 70.78 | 75.50 |
| Vision-OPD | 87.43 | 59.76 | 80.62 | 80.25 | 70.77 | 69.38 | 74.70 |
| OPD-V | 87.43 | 58.93 | 83.75 | 80.12 | 70.12 | 68.80 | 74.86 |
| VAD | 91.10 | 60.71 | 85.50 | 81.25 | **72.75** | 70.07 | 76.90 |
| **EAD (Ours)** | **91.62** | **60.83** | **86.38** | **82.88** | 72.39 | **71.10** | **77.53** |

### Qwen3.5-9B results

| Method | V*Bench | ZoomBench | HRBench-4K | HRBench-8K | MME-EN | MME-CN | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 89.01 | 53.49 | 85.38 | 81.88 | 71.83 | 67.47 | 74.84 |
| GRPO | 89.53 | 57.51 | 84.75 | 81.62 | 66.47 | 65.59 | 74.25 |
| Vision-OPD | 89.53 | **66.04** | 85.62 | 82.38 | 71.11 | 69.61 | 77.38 |
| OPD-V | 90.05 | 62.25 | 82.75 | 82.62 | 71.65 | 70.63 | 76.66 |
| VAD | 91.10 | 61.42 | 87.62 | 84.12 | 72.32 | 70.07 | 77.78 |
| **EAD (Ours)** | **93.19** | 62.01 | **88.62** | **84.62** | **72.46** | **71.07** | **78.66** |

EAD improves the six-benchmark average over Vision-OPD by **2.83 points at 4B**
and **1.28 points at 9B**.

### Concentrated supervision

The paper's supervision analysis (Figure 4 and Table 7) reports:

| Statistic | EAD 4B | EAD 9B |
| --- | ---: | ---: |
| Cumulative retained distillation-loss mass | 5.87% | 6.15% |
| Retained loss carried by the top 10% highest-loss tokens | 95.98% | 96.81% |

The approximately **6%** figure is weighted loss mass relative to the unweighted
loss on the **same EAD trajectories**. It is not a token-retention percentage or
a claim of 94% lower training compute. EAD uses continuous alignment weights,
not a fixed Top-K or ESS gate.

## Setup

Run all commands from the repository root. The supported recipe targets
**Linux/CUDA on one eight-GPU node**. Use separate environments for training and
evaluation; do not upgrade the training environment to the evaluation version.

### Training environment

```bash
conda create -n ead-train python=3.12 -y
conda activate ead-train
python -m pip install --no-deps -r ead/env/train.txt
python -m pip install -e . --no-deps
python -m pip install flash-attn --no-build-isolation
python -m pip install causal-conv1d==1.6.1 --no-build-isolation
```

The training entrypoint requires **PyTorch 2.10.0, vLLM 0.18.0 and
Transformers 5.5.0**. The pinned upstream environment is referenced by
[ead/env/train.txt](ead/env/train.txt).

### Evaluation environment

```bash
conda create -n ead-eval python=3.12 -y
conda activate ead-eval
python -m pip install -r ead/env/eval.txt
python -m pip install -e . --no-deps
```

Evaluation requires **vLLM 0.28.0**. Choose CUDA wheels compatible with the target
driver. The requirements are not a complete CUDA build lockfile; validate a fresh
installation and optional kernels on the target machine. A working fallback does
not establish compatibility of a disabled acceleration kernel.

## Downloads & Data Preparation

Download the base model into a local Hugging Face model directory:

| Base model | Example local directory | Configuration |
| --- | --- | --- |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `/models/Qwen3.5-4B` | [4b.yaml](ead/configs/4b.yaml) |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | `/models/Qwen3.5-9B` | [9b.yaml](ead/configs/9b.yaml) |

Training uses [Vision-OPD-6K](https://huggingface.co/datasets/yuanqianhao/Vision-OPD-6K).
Prepare the red-box image, official crop, **clean original image and bbox metadata**
for each sample, then generate the local-mean masked view:

```bash
conda activate ead-train
python -m ead.scripts.prepare_data \
  --data-root /data/source \
  --source-parquet /data/source/source_with_views.parquet \
  --output /data/ead \
  --model-path /models/Qwen3.5-4B
```

This produces `/data/ead/train.parquet`, lossless masked PNGs and a validation
manifest. The output directory must not already exist. Use the corresponding
9B model path when validating the 9B processor.

**Data prerequisite:** the upstream downloader alone does not produce all the
metadata required above. In particular, `sample_id`, `original_image` and `bbox`
must be supplied and aligned with the official crop. See the
[data preparation guide](ead/docs/data.md) for the exact schema and masking rules.
No model weights or datasets are bundled.

## Training

Both sizes use the same [training recipe](ead/configs/base.yaml), following
Section 5.1 and Appendix A.1 of the paper. To reduce premature collapse into
option-letter-only responses, training fixes the first token to `The`, excludes
it from the loss, and samples subsequent tokens normally. This is a rollout
implementation detail, not a separate method or loss. Evaluation does not force
this opening.

Replace the example paths with your local model, prepared data and a **new** run
directory.

### Qwen3.5-4B

```bash
conda activate ead-train
python -m ead.scripts.train \
  --model-size 4b \
  --model-path /models/Qwen3.5-4B \
  --data /data/ead/train.parquet \
  --output /runs/ead-4b
```

### Qwen3.5-9B

```bash
conda activate ead-train
python -m ead.scripts.train \
  --model-size 9b \
  --model-path /models/Qwen3.5-9B \
  --data /data/ead/train.parquet \
  --output /runs/ead-9b
```

| Setting | Value |
| --- | --- |
| Training schedule | 1 epoch, up to 65 steps |
| Prompt batch / rollouts per prompt | 96 / 8 |
| Response budget | 1024 tokens, including the forced `The` |
| Learning rate / warmup | `2e-6` / 10 steps |
| EMA update rate | `0.05` |
| Loss aggregation | `seq-mean-token-mean` |
| Checkpoints | Steps 25, 50 and final |

Append `--dry-run` to print the resolved configuration without launching training.
This checks configuration composition, not model files, data or GPU readiness.
Run manifests record configuration, versions and the training-parquet hash.
The fixed recipe uses `data.seed=null`, actor data-loader seed `42` and rollout
engine seed `0`. Preserve these settings for reproduction; matching seeds alone
does not guarantee bitwise-identical runs across machines.

### Resume and export

Checkpoints include **Student, EMA Teacher, optimizer, scheduler, RNG and
dataloader state**. Resume requires the original run directory, configuration
and training-parquet hash:

```bash
python -m ead.scripts.train \
  --model-size 4b \
  --model-path /models/Qwen3.5-4B \
  --data /data/ead/train.parquet \
  --output /runs/ead-4b \
  --resume /runs/ead-4b/global_step_25
```

Export the Student checkpoint for inference:

```bash
python -m ead.scripts.export \
  --checkpoint /runs/ead-4b/global_step_65 \
  --output /models/ead-4b-step65
```

For 9B, use the corresponding model and run paths. Export does not delete the
resumable checkpoint. Missing EMA state is an error, not a silent Teacher reset.
Only load trusted checkpoints and keep training images unchanged.
The parquet hash does not detect in-place edits to referenced images. Archive
completeness checks do not prove identical uninterrupted and resumed trajectories.

## Evaluation

Use the **evaluation environment** and an exported Student. Inference uses the
full benchmark image and question, with no forced opening, crop or masked branch.

The ten benchmarks are:

- **Fine-grained:** VSTAR, ZoomBench, HRBench-4K, HRBench-8K,
  MME-RealWorld-EN and MME-RealWorld-CN.
- **Holdout:** MMVP, CV-Bench, MMStar and POPE.

Prepare their JSON files and images using the
[benchmark preparation instructions](ead/docs/data.md#evaluation-data).
The paper uses calibrated rule-based answer extraction and **Qwen3.5-122B-A10B**
as the text-only fallback Judge for unresolved responses (Appendix A.3).
Configure an authorized service for that model; `JUDGE_MODEL` must match its
served model ID:

```bash
conda activate ead-eval
export JUDGE_BASE_URL="https://your-judge-service.example/v1"
export JUDGE_MODEL="Qwen3.5-122B-A10B"
# Set JUDGE_API_KEY securely in your environment before running.

python -m ead.scripts.evaluate \
  --model /models/ead-4b-step65 \
  --data-root /data/benchmarks \
  --benchmarks all \
  --protocol hybrid-v1 \
  --output /eval/ead-4b
```

For 9B, replace the model path and use a new output directory. To evaluate a subset
of benchmarks, use names such as `--benchmarks vstar,zoombench`.

The entrypoint manages its own vLLM 0.28 server using the fixed
[evaluation configuration](ead/configs/eval.yaml). The
[evaluation guide](ead/docs/evaluation.md) lists all server and request settings.

Outputs include raw replies, per-sample scores, integrity reports and
`summary.json`. Fine-6, Holdout-4 and All-10 are benchmark macro averages, reported
only when all required members are complete. A different Judge model or service
can change scores. See the [evaluation guide](ead/docs/evaluation.md) for
infer-only runs, resume, scoring protocols and completeness checks.

## Development checks

Run CPU tests in a compatible test environment:

```bash
python -m pip install -r ead/env/test.txt
python -m pytest -q ead/tests
```

On an allocated eight-GPU node in the training environment, use a **new** output
directory for a short save → restart/resume → Student export check:

```bash
python -m ead.scripts.verify \
  --model-size 4b \
  --model-path /models/Qwen3.5-4B \
  --data /data/ead/train.parquet \
  --output /runs/ead-4b-smoke
```

For 9B, change the model size/path and output directory. This saves step 1 and
resumes step 2 with a smaller batch while retaining the 65-step scheduler horizon.
Inspect per-rank EMA/scheduler restoration, data progress and finite updates.
Optional `--eval-python` and `--eval-data-root` run small diagnostic subsets in
the evaluation environment; see [subset checks](ead/docs/evaluation.md#small-engineering-checks).

CPU tests, including local mock HTTP tests, do not establish GPU or real Judge
compatibility. Short 4B/9B GPU training/resume/export and small inference checks
have been exercised, but this release has not been validated through a fresh
environment install, full-batch 65-step run or full benchmark scoring with the
external Judge. These checks are not a reproduction of the paper's results.

## Documentation

- [Data preparation and view construction](ead/docs/data.md)
- [Evaluation and scoring protocols](ead/docs/evaluation.md)
- [Implementation details and framework integration (中文)](ead/docs/VERL_CHANGES.md)

## Citation

If you use EAD in your research, please cite:

```bibtex
@article{hu2026evidencealigned,
  title={Evidence-Aligned Multimodal On-Policy Self-Distillation for Fine-Grained Visual Understanding},
  author={Hu, Nanxing and Yan, Qiwei and Zhang, Jinchao and Kang, Guoliang},
  journal={arXiv preprint arXiv:2609.34672},
  year={2026},
  url={https://arxiv.org/abs/2609.34672}
}
```

## Acknowledgement & License

This implementation builds on [Vision-OPD](https://github.com/VisionOPD/Vision-OPD)
and [verl](https://github.com/volcengine/verl), using the Qwen3.5 model family.
We thank their authors for sharing their work.

The pinned upstream revision is recorded in [provenance.json](ead/docs/provenance.json).

Code is provided under the [Apache-2.0 license](LICENSE). Models, training data
and benchmarks remain subject to their respective licenses.
