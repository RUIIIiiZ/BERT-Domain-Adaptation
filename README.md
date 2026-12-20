\# BERT-Domain-Adaptation



Cross-Domain Sentiment Analysis and Domain Adaptation Based on BERT.



\## Overview



This project investigates the cross-domain generalization capability of BERT for sentiment classification and evaluates domain-adaptive pretraining (DAPT) using unlabeled target-domain reviews.



\## Dataset



The experiments use the Amazon Multi-Domain Sentiment Dataset.



| Dataset | Samples | Purpose |

|---|---:|---|

| Books Train | 1526 | Supervised fine-tuning |

| Books Test | 400 | In-domain evaluation |

| DVD Unlabeled | 1400 | Domain-adaptive pretraining |

| DVD Test | 600 | Cross-domain evaluation |

| Electronics Test | 600 | External-domain evaluation |



All labeled datasets are class-balanced. Duplicate reviews and overlapping samples across experimental datasets have been removed.



\## Installation



```bash

conda create -n bert-domain python=3.11 -y

conda activate bert-domain

pip install -r requirements.txt

```



\## Data Preparation



Download the original dataset from:



https://www.cs.jhu.edu/\~mdredze/datasets/sentiment/domain\_sentiment\_data.tar.gz



Extract the archive into `data/raw/`, then run:



```bash

python scripts/prepare\_data.py

python scripts/analyze\_data.py

```



\## Pretrained Model



Download BERT-base-uncased:



```bash

hf download google-bert/bert-base-uncased config.json model.safetensors tokenizer.json tokenizer\_config.json vocab.txt --local-dir models/bert-base-uncased

```



Verify the pretrained model and analyze token lengths:



```bash

python scripts/check\_bert.py

python scripts/analyze\_tokens.py

```



\## Experimental Configuration



\- Backbone: BERT-base-uncased

\- Source domain: Books

\- Target domain: DVD

\- External domain: Electronics

\- Maximum sequence length: 256

\- Effective batch size: 16

\- Random seed: 42



\## Project Status



\- \[x] Dataset acquisition

\- \[x] Data preprocessing and deduplication

\- \[x] Dataset splitting

\- \[x] Data leakage verification

\- \[x] Pretrained BERT acquisition

\- \[x] Classification model verification

\- \[x] Masked language model verification

\- \[x] Token length analysis

\- \[ ] Baseline BERT fine-tuning

\- \[ ] Domain-adaptive pretraining

\- \[ ] Cross-domain performance evaluation

