# Evidence-Aligned Multimodal On-Policy Self-Distillation for Fine-Grained Visual Understanding

[Paper](https://arxiv.org/abs/2609.34672) · [Results](#results) · [Setup](#setup) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

Code for **Evidence-Aligned multimodal on-policy self-Distillation (EAD)**,
with training and evaluation support for Qwen3.5-4B and Qwen3.5-9B.

<p align="center">
  <a href="ead/assets/pipeline.pdf">
    <img src="ead/assets/pipeline.png" alt="EAD: the EMA crop teacher supplies the correction, while the current student's original-minus-masked prediction supplies a separate evidence reference for alignment weighting." width="100%">
  </a>
</p>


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

Both sizes use the same [training recipe](ead/configs/base.yaml).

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

## Evaluation

Use the **evaluation environment** and an exported Student. Inference uses the
full benchmark image and question, with no forced opening, crop or masked branch.

The ten benchmarks are:

- **Fine-grained:** VSTAR, ZoomBench, HRBench-4K, HRBench-8K,
  MME-RealWorld-EN and MME-RealWorld-CN.
- **Holdout:** MMVP, CV-Bench, MMStar and POPE.

Prepare their JSON files and images using the
[benchmark preparation instructions](ead/docs/data.md#evaluation-data).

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

## Acknowledgement

This implementation builds on [Vision-OPD](https://github.com/VisionOPD/Vision-OPD)
and [verl](https://github.com/volcengine/verl), using the Qwen3.5 model family.
We thank their authors for sharing their work.

