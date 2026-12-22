# BERT-Domain-Adaptation

基于 BERT 的跨领域文本情感分析与领域适应研究。

[English](README.md) | [数据集清洗与分割说明](dataset/README.md) | [BERT 模型原理与初始参数报告](docs/bert_report.md) | [三阶段实验结果与分析报告](docs/experiment_results.md) | [实验复现详细步骤](docs/reproduction_guide.md)

## 项目概述

本项目探究 BERT 在文本情感分类任务中的跨领域泛化能力，并评估利用目标领域无标签评论进行领域自适应继续预训练（Domain-Adaptive Pretraining, DAPT）的效果。

## 数据集

实验使用 Amazon 多领域情感评论数据集（Amazon Multi-Domain Sentiment Dataset）。

| 数据集 | 样本数量 | 用途 |
|---|---:|---|
| Books Train | 1,526 | 有监督微调与验证 |
| Books Test | 400 | 同领域评估 |
| DVD Unlabeled | 1,400 | 领域自适应继续预训练 |
| DVD Test | 600 | 跨领域评估 |
| Electronics Test | 600 | 外部领域评估 |
| **总计** | **4,526** | |

所有有标签数据集均保持类别均衡。预处理阶段基于规范化文本与可用评论 ID 去除了重复评论及跨数据集重叠评论。Books 训练集原计划目标为 1,600 条样本；在优先保留 400 条均衡测试集并完成去重后，剩余 1,526 条类别均衡的训练样本。DVD 领域适应仅使用评论文本，不使用评分或情感标签。（详细分割规则与统计说明见 [dataset/README.md](dataset/README.md)。）

## 环境安装

克隆仓库并创建 Python 3.11 环境：

```bash
git clone https://github.com/RUIIIiiZ/BERT-Domain-Adaptation.git
cd BERT-Domain-Adaptation
conda create -n bert-domain python=3.11 -y
conda activate bert-domain
```

请根据你的硬件环境单独安装对应的 PyTorch。数据准备与验证脚本已在本地使用 `PyTorch 2.16.0+cpu` 验证通过：

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

对于 CUDA 或 Intel XPU 环境，请参考 [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/) 选择合适的构建版本，替换上述 CPU 安装命令。`requirements.txt` 中的其余依赖已锁定为本地准备阶段使用的版本，尚未在其他平台全新环境中逐一测试。

## 数据准备

仓库 [`dataset/`](dataset/) 目录已包含分割好的 5 个 CSV 文件。如需从原始数据重新生成，请下载 [Amazon 原始评论数据集](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/domain_sentiment_data.tar.gz) 并解压至 `data/raw/`，解压后的评论文件须位于 `data/raw/sorted_data_acl/` 下。

在 Windows PowerShell 中执行：

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe -L --fail --retry 5 "https://www.cs.jhu.edu/~mdredze/datasets/sentiment/domain_sentiment_data.tar.gz" -o data/raw/domain_sentiment_data.tar.gz
tar -tzf data/raw/domain_sentiment_data.tar.gz
if ($LASTEXITCODE -ne 0) { throw "Dataset archive is incomplete or corrupt." }
tar -xzf data/raw/domain_sentiment_data.tar.gz -C data/raw
if ($LASTEXITCODE -ne 0) { throw "Dataset extraction failed." }
```

随后在仓库根目录运行：

```bash
python scripts/prepare_data.py
python scripts/analyze_data.py
```

运行后将在 `dataset/` 目录下生成 5 个处理完毕的 CSV 文件。原始评论数据与预训练模型权重不纳入版本控制，可按上述说明在本地下载或生成。

## 预训练模型

下载 `BERT-base-uncased`：

```bash
hf download google-bert/bert-base-uncased config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt --local-dir models/bert-base-uncased
```

验证预训练模型并分析 Token 长度分布：

```bash
python scripts/check_bert.py
python scripts/analyze_tokens.py
```

注：分类模型与掩码语言模型（MLM）的前向传播检查仅用于验证模型加载与张量形状正确性，不代表训练后的情感分类性能。有关 BERT 模型原理与结构分析详见 [docs/bert_report.md](docs/bert_report.md)。

## 实验配置

计划的实验配置保存在 [configs/experiment.json](configs/experiment.json) 中（各项初始参数的详细设定依据见 [docs/bert_report.md](docs/bert_report.md)）：

- 骨干模型：BERT-base-uncased
- 源领域：Books
- 目标领域：DVD
- 外部领域：Electronics
- 最大序列长度：256
- 等效批大小：16（单步批大小 4，梯度累积步数 4）
- 随机种子：42
- 计划验证集划分：从 1,526 条 Books 训练样本中划出 152 条

以上为即将开展实验的初始参数设定，尚未经过训练调优或实验结果验证。

## 前期准备结果

- [数据集样本统计表](outputs/reports/dataset_statistics.csv)
- [评论词数长度统计表](outputs/reports/text_length_statistics.csv)
- [BERT Token 长度统计表](outputs/reports/token_length_statistics.csv)
- [全部准备阶段图表目录](outputs/figures/)

![数据集样本分布](outputs/figures/dataset_distribution.png)

![不同序列长度下的 Token 截断比例对比](outputs/figures/token_truncation_comparison.png)

## 运行实验

完成上述数据与预训练模型准备后，在仓库根目录依次执行三阶段主实验（默认读取 [configs/experiment.json](configs/experiment.json)）：

```bash
# 阶段一：源领域（Books）基线 BERT 微调
python scripts/train_baseline.py

# 阶段二：基线模型三领域跨领域统一测试评估
python scripts/evaluate_model.py

# 阶段三（1/3）：DVD 无标签语料 MLM 领域自适应继续预训练（DAPT）
python scripts/train_dapt.py

# 阶段三（2/3）：DAPT 骨干在 Books 上以完全相同超参数微调
python scripts/train_baseline.py --model-path models/bert_dapt_dvd --output-model-dir models/bert_dapt_books_model --run-name dapt

# 阶段三（3/3）：DAPT 模型三领域评估及 Baseline vs. DAPT 对比汇总
python scripts/evaluate_model.py --model-path models/bert_dapt_books_model --run-name dapt
python scripts/compare_results.py
```

## 实验结果汇总

完整训练过程、混淆矩阵、统计报告与深度分析详见 [docs/experiment_results.md](docs/experiment_results.md)（运行环境：`RTX 4060 Laptop GPU`、`PyTorch 2.8.0+cu126`、`seed=42`）：

| 测试集 | 评估类型 | Baseline Acc | DAPT Acc | Acc 变化 | Baseline Macro-F1 | DAPT Macro-F1 | F1 变化 |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| **Books Test** | 同领域 (N=400) | 91.50% | **92.75%** | +1.25 pp | 91.50% | **92.75%** | +1.25 pp |
| **DVD Test** | 目标跨领域 (N=600) | **88.00%** | 85.67% | -2.33 pp | **88.00%** | 85.64% | -2.35 pp |
| **Electronics Test** | 外部跨领域 (N=600) | **85.33%** | 84.00% | -1.33 pp | **85.29%** | 83.80% | -1.48 pp |

- [Baseline vs. DAPT 对比汇总表](outputs/reports/baseline_vs_dapt_comparison.csv)
- [Baseline 分类报告](outputs/reports/baseline_test_classification_reports.txt) | [DAPT 分类报告](outputs/reports/dapt_test_classification_reports.txt)

![Baseline vs DAPT 三领域性能对比](outputs/figures/baseline_vs_dapt_comparison.png)

## 项目进度

- [x] 原始数据集获取
- [x] 数据预处理与去重
- [x] 数据集划分
- [x] 重复与跨集重叠检查
- [x] 预训练 BERT 模型获取
- [x] 分类模型加载与前向验证
- [x] 掩码语言模型（MLM）加载与前向验证
- [x] Token 长度与截断比例分析
- [x] BERT 模型原理与初始实验参数报告（[docs/bert_report.md](docs/bert_report.md)）
- [x] 基线 BERT 微调实验（[scripts/train_baseline.py](scripts/train_baseline.py)）
- [x] 领域自适应继续预训练（DAPT）实验（[scripts/train_dapt.py](scripts/train_dapt.py)）
- [x] 跨领域分类性能评估与对比分析（[docs/experiment_results.md](docs/experiment_results.md)）
