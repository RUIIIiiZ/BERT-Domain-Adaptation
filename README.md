# BERT-Domain-Adaptation

Cross-Domain Sentiment Analysis and Domain Adaptation Based on BERT.

[中文说明文档](README_zh.md) | [数据集清洗与分割说明](dataset/README.md) | [BERT 模型原理与初始参数报告](docs/bert_report.md) | [三阶段实验结果与分析报告](docs/experiment_results.md) | [实验复现详细步骤](docs/reproduction_guide.md)

## Overview

This project investigates the cross-domain generalization capability of BERT for sentiment classification and evaluates domain-adaptive pretraining (DAPT) using unlabeled target-domain reviews.

## Dataset

The experiments use the Amazon Multi-Domain Sentiment Dataset.

| Dataset | Samples | Purpose |
|---|---:|---|
| Books Train | 1,526 | Supervised fine-tuning and validation |
| Books Test | 400 | In-domain evaluation |
| DVD Unlabeled | 1,400 | Domain-adaptive pretraining |
| DVD Test | 600 | Cross-domain evaluation |
| Electronics Test | 600 | External-domain evaluation |
| **Total** | **4,526** | |

The labeled datasets are class-balanced. Duplicate and overlapping reviews are removed using normalized text and available review IDs. The original Books training target was 1,600 samples; after deduplication, 1,526 balanced training samples remain while the 400-sample test set is preserved. DVD adaptation uses only review text, not ratings or sentiment labels.

## Installation

Clone the repository and create a Python 3.11 environment:

```bash
git clone https://github.com/RUIIIiiZ/BERT-Domain-Adaptation.git
cd BERT-Domain-Adaptation
conda create -n bert-domain python=3.11 -y
conda activate bert-domain
```

Install PyTorch separately for your hardware. The preparation scripts were verified locally with PyTorch 2.16.0+cpu:

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For CUDA or Intel XPU environments, select an appropriate PyTorch build from the [official installation guide](https://pytorch.org/get-started/locally/) instead of the CPU installation command. The remaining requirements are pinned to the versions used for local preparation; fresh installations on other platforms have not yet been tested.

## Data Preparation

Download the [original Amazon review dataset](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/domain_sentiment_data.tar.gz) and extract it into `data/raw/`. The extracted review files must be located under `data/raw/sorted_data_acl/`.

On Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe -L --fail --retry 5 "https://www.cs.jhu.edu/~mdredze/datasets/sentiment/domain_sentiment_data.tar.gz" -o data/raw/domain_sentiment_data.tar.gz
tar -tzf data/raw/domain_sentiment_data.tar.gz
if ($LASTEXITCODE -ne 0) { throw "Dataset archive is incomplete or corrupt." }
tar -xzf data/raw/domain_sentiment_data.tar.gz -C data/raw
if ($LASTEXITCODE -ne 0) { throw "Dataset extraction failed." }
```

Then run from the repository root:

```bash
python scripts/prepare_data.py
python scripts/analyze_data.py
```

The five processed CSV files are generated in `dataset/`. Raw reviews, processed reviews, and pretrained model weights are excluded from version control; they can be generated or downloaded locally using these instructions.

## Pretrained Model

Download BERT-base-uncased:

```bash
hf download google-bert/bert-base-uncased config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt --local-dir models/bert-base-uncased
```

Verify the pretrained model and analyze token lengths:

```bash
python scripts/check_bert.py
python scripts/analyze_tokens.py
```

The classification and masked language modeling forward-pass checks validate model loading and tensor shapes, not trained sentiment classification performance.

## Experimental Configuration

The planned settings are stored in [configs/experiment.json](configs/experiment.json).

- Backbone: BERT-base-uncased
- Source domain: Books
- Target domain: DVD
- External domain: Electronics
- Maximum sequence length: 256
- Effective batch size: 16 (batch size 4, gradient accumulation 4)
- Random seed: 42
- Planned validation split: 152 from the 1,526 Books training samples

These are initial settings for the upcoming experiments, not tuned or validated training results.

## Preparation Results

- [Dataset statistics](outputs/reports/dataset_statistics.csv)
- [Review length statistics](outputs/reports/text_length_statistics.csv)
- [BERT token length statistics](outputs/reports/token_length_statistics.csv)
- [All preparation figures](outputs/figures/)

![Dataset distribution](outputs/figures/dataset_distribution.png)

![Token truncation comparison](outputs/figures/token_truncation_comparison.png)

## Running Experiments

After preparing the dataset and downloading `bert-base-uncased`, run the full three-stage pipeline from the repository root (all scripts read [configs/experiment.json](configs/experiment.json) by default):

```bash
# Stage 1: Source-domain (Books) baseline BERT fine-tuning
python scripts/train_baseline.py

# Stage 2: Cross-domain evaluation of the baseline model
python scripts/evaluate_model.py

# Stage 3 (1/3): Domain-adaptive MLM pretraining on unlabeled DVD reviews
python scripts/train_dapt.py

# Stage 3 (2/3): Supervised fine-tuning of the DAPT backbone on Books (identical hyperparameters)
python scripts/train_baseline.py --model-path models/bert_dapt_dvd --output-model-dir models/bert_dapt_books_model --run-name dapt

# Stage 3 (3/3): Cross-domain evaluation of DAPT and final comparison
python scripts/evaluate_model.py --model-path models/bert_dapt_books_model --run-name dapt
python scripts/compare_results.py
```

## Experimental Results

Detailed training logs, confusion matrices, and discussion are documented in [docs/experiment_results.md](docs/experiment_results.md) (verified on `RTX 4060 Laptop GPU`, `PyTorch 2.8.0+cu126`, `seed=42`):

| Test Set | Setting | Baseline Acc | DAPT Acc | Acc Delta | Baseline Macro-F1 | DAPT Macro-F1 | F1 Delta |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| **Books Test** | In-Domain (N=400) | 91.50% | **92.75%** | +1.25 pp | 91.50% | **92.75%** | +1.25 pp |
| **DVD Test** | Target Cross-Domain (N=600) | **88.00%** | 85.67% | -2.33 pp | **88.00%** | 85.64% | -2.35 pp |
| **Electronics Test** | External Cross-Domain (N=600) | **85.33%** | 84.00% | -1.33 pp | **85.29%** | 83.80% | -1.48 pp |

- [Baseline vs. DAPT comparison table](outputs/reports/baseline_vs_dapt_comparison.csv)
- [Baseline classification reports](outputs/reports/baseline_test_classification_reports.txt) | [DAPT classification reports](outputs/reports/dapt_test_classification_reports.txt)

![Baseline vs DAPT comparison](outputs/figures/baseline_vs_dapt_comparison.png)

## Project Status

- [x] Dataset acquisition
- [x] Data preprocessing and deduplication
- [x] Data splitting
- [x] Duplicate and overlap checks
- [x] Pretrained BERT acquisition
- [x] Classification model verification
- [x] Masked language model verification
- [x] Token length analysis
- [x] BERT model principle and initial parameter report ([docs/bert_report.md](docs/bert_report.md))
- [x] Baseline BERT fine-tuning ([scripts/train_baseline.py](scripts/train_baseline.py))
- [x] Domain-adaptive pretraining ([scripts/train_dapt.py](scripts/train_dapt.py))
- [x] Cross-domain performance evaluation and comparison ([docs/experiment_results.md](docs/experiment_results.md))
