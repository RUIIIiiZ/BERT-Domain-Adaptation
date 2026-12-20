# BERT-Domain-Adaptation（中文说明文档）

**基于 BERT 的跨领域文本情感分析与领域适应研究**  
*Cross-Domain Sentiment Analysis and Domain Adaptation Based on BERT*

> English Documentation: [`README.md`](README.md)  
> 数据集清洗与分割专项说明：[`dataset/README.md`](dataset/README.md)  
> BERT 模型原理与初始参数说明报告：[`docs/bert_report.md`](docs/bert_report.md)

---

## 一、项目概述

本项目基于预训练双向编码表示模型 **BERT（`google-bert/bert-base-uncased`）**，在 **Amazon 多领域商品评论数据集**（Books、DVD、Electronics）上探究模型的跨领域情感二分类迁移能力，并验证利用目标领域无标签评论进行**领域自适应继续预训练（Domain-Adaptive Pretraining, DAPT）**能否有效缓解领域偏移、提升跨领域情感分类性能。

核心研究问题：
1. **问题一（同领域分类）**：BERT 能否有效完成特定领域的文本情感二分类？（Books 微调 → Books 测试）
2. **问题二（跨领域直接迁移）**：在源领域（Books）训练、目标领域（DVD / Electronics）测试时，模型性能会发生怎样的变化？
3. **问题三（无监督领域适应）**：利用目标领域无标签数据（`dvd_unlabeled.csv`）通过掩码语言模型（MLM）进行继续预训练后，能否提高模型在目标领域（DVD）上的情感分类效果？

---

## 二、仓库目录结构

```text
BERT-Domain-Adaptation/
├── configs/
│   └── experiment.json          # 实验初始超参数与数据路径配置
├── dataset/                     # 清洗、去重并分割完毕的 5 个标准 CSV 数据集
│   ├── README.md                # 数据集分割流程与字段格式专项说明
│   ├── books_train.csv          # Books 训练集（1,526 条，正负各 763 条）
│   ├── books_test.csv           # Books 同领域测试集（400 条，正负各 200 条）
│   ├── dvd_unlabeled.csv        # DVD 无标签领域适应集（1,400 条，仅含评论文本）
│   ├── dvd_test.csv             # DVD 跨领域测试集（600 条，正负各 300 条）
│   └── electronics_test.csv     # Electronics 跨领域测试集（600 条，正负各 300 条）
├── docs/
│   └── bert_report.md           # 《BERT 模型原理与初始参数说明报告》
├── models/                      # 本地下载的预训练模型目录（已被 .gitignore 忽略）
│   └── bert-base-uncased/       # config.json, model.safetensors, vocab.txt 等
├── outputs/
│   ├── figures/                 # 数据集分布、文本长度与 Token 截断率可视化图表
│   └── reports/                 # 样本数量统计、词数长度统计、BERT Token 长度统计 CSV
├── scripts/
│   ├── prepare_data.py          # 原始 Amazon 评论清洗、去重、防泄漏分割脚本
│   ├── analyze_data.py          # 文本长度统计与分布绘图脚本
│   ├── check_bert.py            # BERT 分类模型与 MLM 模型加载及前向传播验证脚本
│   └── analyze_tokens.py        # BERT WordPiece Token 长度分布与截断比例分析脚本
├── requirements.txt             # Python 依赖包列表
├── README.md                    # 英文主说明文档
└── README_zh.md                 # 中文总说明文档（本文档）
```

---

## 三、数据集概览

预处理后的 5 个 CSV 数据集已直接包含在 [`dataset/`](dataset/) 目录中，开箱即用：

| 数据集 | 文件路径 | 样本数 | 标签均衡性 | 实验用途 |
| :--- | :--- | ---: | :--- | :--- |
| Books 训练集 | `dataset/books_train.csv` | 1,526 | 正 763 / 负 763 | BERT 有监督情感微调与验证集切分 |
| Books 测试集 | `dataset/books_test.csv` | 400 | 正 200 / 负 200 | 源领域同领域评估 |
| DVD 无标签适应集 | `dataset/dvd_unlabeled.csv` | 1,400 | 无标签（仅 `text`） | 目标领域 MLM 继续预训练（DAPT） |
| DVD 测试集 | `dataset/dvd_test.csv` | 600 | 正 300 / 负 300 | 目标领域跨领域评估 |
| Electronics 测试集 | `dataset/electronics_test.csv` | 600 | 正 300 / 负 300 | 外部跨领域评估 |
| **总计** | | **4,526** | | |

> 详细的原始数据下载方式、清洗去重规则、防数据泄漏校验逻辑及统计分析见 [`dataset/README.md`](dataset/README.md)。

---

## 四、环境配置指南

建议创建独立的 Python 3.11+ 环境（Conda 或 `venv` 均可）：

```bash
git clone https://github.com/RUIIIiiZ/BERT-Domain-Adaptation.git
cd BERT-Domain-Adaptation
conda create -n bert-domain python=3.11 -y
conda activate bert-domain
```

请先根据你的本地硬件（NVIDIA CUDA 显卡 / Intel XPU / 纯 CPU）从 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装对应版本的 `torch`，例如：

```bash
# 示例 A：NVIDIA GPU（CUDA 12.x）
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124

# 示例 B：仅使用 CPU
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

然后安装项目其余依赖：

```bash
python -m pip install -r requirements.txt
```

---

## 五、预训练模型下载与本地验证

本项目使用 HuggingFace 官方 [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased) 预训练模型。模型权重文件约 440 MB，不纳入 Git 仓库，请在本地执行以下命令下载至 `models/bert-base-uncased/`：

```bash
hf download google-bert/bert-base-uncased config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt --local-dir models/bert-base-uncased
```

> 若环境中使用的是旧版 `huggingface_hub` CLI，也可使用等价命令：  
> `huggingface-cli download google-bert/bert-base-uncased config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt --local-dir models/bert-base-uncased`

下载完成后，运行验证脚本与 Token 长度分析脚本：

```bash
python scripts/check_bert.py
python scripts/analyze_tokens.py
```

`check_bert.py` 会离线校验本地分词器、二分类模型（`AutoModelForSequenceClassification`）与掩码语言模型（`AutoModelForMaskedLM`）的参数加载与前向传播张量形状，确认实验环境就绪。

---

## 六、初始实验配置摘要

实验初始参数保存在 [`configs/experiment.json`](configs/experiment.json) 中，完整原理分析与参数设定依据请参阅 [`docs/bert_report.md`](docs/bert_report.md)：

- **基础骨干模型**：`google-bert/bert-base-uncased`（12 层，768 隐藏维，12 注意力头，约 1.09 亿参数）
- **序列分词配置**：`max_length = 256`，开启截断（`truncation = true`）与批次动态填充（`padding = "dynamic"`）
- **验证集划分**：从 1,526 条 `books_train.csv` 中分层划出 **152 条**作为验证集（固定随机种子 `seed = 42`）
- **源领域情感微调（Fine-tuning）**：`batch_size = 4`，`gradient_accumulation_steps = 4`（等效批大小 **16**），`epochs = 3`，`learning_rate = 2e-5`，`AdamW`（`weight_decay = 0.01`，`warmup_ratio = 0.1`，线性衰减）
- **目标领域继续预训练（DAPT - MLM）**：`mlm_probability = 0.15`，`batch_size = 4`，`gradient_accumulation_steps = 4`（等效批大小 **16**），`epochs = 3`，`learning_rate = 5e-5`
- **评估指标与保存要求**：评估 `Accuracy`、`Precision`、`Recall`、`Macro-F1`；实验阶段同步保存训练损失曲线、验证集准确率记录、最终模型参数目录（如 `bert_books_model/`）及分类报告。

---

## 七、准备与实验进度

- [x] 原始数据集获取、清洗、去重与防泄漏分割（`dataset/*.csv`）
- [x] 数据集样本分布与文本长度统计可视化（`outputs/`）
- [x] BERT 模型原理研究与初始实验参数论证（`docs/bert_report.md`、`configs/experiment.json`）
- [x] `bert-base-uncased` 预训练模型下载、分类头/MLM 头前向验证与 Token 截断率分析
- [ ] 基线 BERT 模型源领域微调（Books Fine-tuning）
- [ ] 目标领域无标签继续预训练（DVD DAPT）与微调对比
- [ ] 多领域（Books / DVD / Electronics）跨领域分类性能评估与报告汇总
