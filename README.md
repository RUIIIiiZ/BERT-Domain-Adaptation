# BERT-Domain-Adaptation

Cross-Domain Sentiment Analysis and Domain Adaptation Based on BERT.

[中文说明文档](README_zh.md) | [数据集清洗与分割说明](dataset/README.md) | [BERT 模型原理与初始参数报告](docs/bert_report.md)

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
- [ ] Baseline BERT fine-tuning
- [ ] Domain-adaptive pretraining
- [ ] Cross-domain performance evaluation
