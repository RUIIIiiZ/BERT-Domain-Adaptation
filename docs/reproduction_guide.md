# 实验复现详细操作步骤（组员对照手册）

> 适用仓库：`BERT-Domain-Adaptation`  
> 目标：让团队成员在同一套代码与 [`configs/experiment.json`](../configs/experiment.json) 配置下，从零完整跑通**阶段一（基线微调）→ 阶段二（基线跨领域测试）→ 阶段三（DAPT 继续预训练 + 微调 + 对比评估）**全流程。  
> 预计总耗时：配备独立 NVIDIA GPU（如 RTX 4060）约 **6～8 分钟**；纯 CPU 环境也可运行，但训练阶段耗时会明显增加。

---

## 步骤 1：进入项目目录

在 PowerShell（或终端）中进入本机仓库根目录。如果是首次在本地运行，先将仓库克隆到本地：

```powershell
git clone https://github.com/RUIIIiiZ/BERT-Domain-Adaptation.git
cd BERT-Domain-Adaptation
```

> 若本地早已克隆过旧版本仓库，进入目录后执行一次 `git pull` 同步即可；若刚克隆完毕则直接继续下一步。

确认以下关键文件齐全（仓库已自带预处理好的 5 份 CSV 数据集，**无需重新下载原始 Amazon 压缩包**）：
- `configs/experiment.json`
- `dataset/books_train.csv`、`books_test.csv`、`dvd_unlabeled.csv`、`dvd_test.csv`、`electronics_test.csv`
- `scripts/check_bert.py`、`train_baseline.py`、`evaluate_model.py`、`train_dapt.py`、`compare_results.py`

---

## 步骤 2：配置 Conda Python 环境

建议使用独立的 Conda 环境（Python 3.11 或 3.12 均可）：

```powershell
conda create -n bert-domain python=3.12 -y
conda activate bert-domain
```

### 2.1 安装 PyTorch（按本机硬件二选一）
- **有 NVIDIA 显卡（强烈推荐）**：前往 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择对应 CUDA 版本，例如 CUDA 12.6：
  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cu126
  ```
- **无独立显卡（纯 CPU）**：
  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```

### 2.2 安装项目依赖

```powershell
pip install -r requirements.txt
```

> 若出现 `numpy` / `pandas` 与特定 PyTorch 版本轻微冲突，可放宽为 `pip install transformers huggingface_hub safetensors datasets accelerate pandas scikit-learn matplotlib numpy`。

---

## 步骤 3：下载预训练模型 `bert-base-uncased`

由于模型权重（约 **421 MiB**）未上传至 GitHub，需要在本地下载到 `models/bert-base-uncased/` 目录（只需核心 5 个文件，**千万不要下载整个仓库中 2GB+ 的冗余框架权重**）。

> **重要避坑提示**：**代理**与**国内镜像 `hf-mirror.com`** 请二选一，**不要同时叠加**（否则镜像站检测到海外代理 IP 会返回 308 重定向导致 `FileMetadataError`）。

- **情况 A：你已开启代理（推荐，直连官方 Hugging Face）**
  ```powershell
  Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
  hf download google-bert/bert-base-uncased `
    config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt `
    --local-dir .\models\bert-base-uncased
  ```

- **情况 B：你没有开代理（国内直连镜像站）**
  ```powershell
  $env:HF_ENDPOINT = "https://hf-mirror.com"
  hf download google-bert/bert-base-uncased `
    config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt `
    --local-dir .\models\bert-base-uncased
  ```

下载完成后，确认 `models/bert-base-uncased/` 下正好有以下 5 个文件：
```text
models/bert-base-uncased/
├── config.json
├── model.safetensors       # ~420 MiB
├── tokenizer.json
├── tokenizer_config.json
└── vocab.txt
```

---

## 步骤 4：运行环境与模型前置验收

在仓库根目录执行：

```powershell
python scripts/check_bert.py
```

**验收标准**（看到以下输出即可正式开跑）：
- 显示你的 PyTorch 版本及硬件状态（有独显时应显示 `CUDA 可用: True`）；
- `分类模型前向传播测试：输出张量形状: torch.Size([2, 2])` → `分类模型验证通过`；
- `MLM 输出形状: torch.Size([1, 7, 30522])` → `MLM 模型验证通过`；
- 末尾打印 `全部模型验证完成！`。

---

## 步骤 5：运行阶段一（源领域 Books 基线 BERT 微调）

在仓库根目录执行：

```powershell
python scripts/train_baseline.py
```

- **这一步做什么**：读取 `configs/experiment.json`，固定 `seed=42`，从 `books_train.csv`（1,526 条）分层切出 **1,374 条训练集 + 152 条验证集**，以 `max_length=256`、`batch_size=4 × grad_accum=4`（等效 16）、`lr=2e-5` 微调 3 轮，自动保存验证集 Macro-F1 最高的权重。
- **参考耗时**：RTX 4060 约 **2 分钟**。
- **预期产物与参考指标**：
  - 模型目录：`models/bert_books_model/`（含标准 5 文件）
  - 曲线图：`outputs/figures/baseline_training_curve.png`
  - 日志报告：`outputs/reports/baseline_val_metrics.csv`、`baseline_val_classification_report.txt`、`baseline_training_summary.json`
  - 参考指标：Train Loss 从约 `0.53` 降至 `0.12`，验证集最佳准确率约 **85%～87%**。

---

## 步骤 6：运行阶段二（基线模型三领域跨领域评估）

```powershell
python scripts/evaluate_model.py
```

- **这一步做什么**：加载刚训好的 `models/bert_books_model/`，依次在 `Books Test`（400 条）、`DVD Test`（600 条）、`Electronics Test`（600 条）上推理并输出 Accuracy、Macro-F1、Test Loss、分类报告与混淆矩阵。
- **参考耗时**：RTX 4060 约 **15 秒**。
- **预期产物与参考指标**：
  - 图表：`outputs/figures/baseline_cross_domain_performance.png`、`baseline_confusion_matrices.png`
  - 报告：`outputs/reports/baseline_test_metrics.csv`、`baseline_test_classification_reports.txt`、`baseline_test_summary.json`
  - 参考指标（回答问题一、问题二）：
    - `Books Test`（同领域）：约 **91.5%**
    - `DVD Test`（近邻跨领域）：约 **88.0%**（下降约 3～4 pp）
    - `Electronics Test`（远距离跨领域）：约 **85.3%**（下降约 6 pp，且可见明显 FN 正面漏检增多）

---

## 步骤 7：运行阶段三（DAPT 领域继续预训练 + 微调 + 对比评估）

阶段三共 4 条命令，按顺序执行即可：

### 7.1 在 DVD 无标签语料上执行 3 轮 MLM 继续预训练

```powershell
python scripts/train_dapt.py
```

- **这一步做什么**：在 `dvd_unlabeled.csv`（1,400 条无标签评论）上执行 3 轮动态 15% 掩码 MLM 继续预训练（`lr=5e-5`），并保存至 `models/bert_dapt_dvd/`（脚本会自动保留原预训练 `bert.pooler.dense` 池化层权重，确保与基线公平对比）。
- **参考耗时**：RTX 4060 约 **2 分钟**。
- **参考指标**：MLM Loss 从约 `2.38` 平稳下降至 `2.20` 左右，伪困惑度从约 `10.8` 降至 `9.0`。

### 7.2 使用完全相同的微调参数在 Books 上微调 DAPT 骨干

```powershell
python scripts/train_baseline.py `
  --model-path models/bert_dapt_dvd `
  --output-model-dir models/bert_dapt_books_model `
  --run-name dapt
```

- **这一步做什么**：复用同一份 `train_baseline.py` 代码与完全相同的数据划分和超参数，微调 DAPT 后的 BERT 骨干，保存最佳模型至 `models/bert_dapt_books_model/`。
- **参考耗时**：RTX 4060 约 **2 分钟**。

### 7.3 评估 DAPT 模型并生成 Baseline vs. DAPT 最终对比图表

```powershell
python scripts/evaluate_model.py `
  --model-path models/bert_dapt_books_model `
  --run-name dapt

python scripts/compare_results.py
```

- **预期核心产物**：
  - 最终对比图：`outputs/figures/baseline_vs_dapt_comparison.png`
  - 最终对比表：`outputs/reports/baseline_vs_dapt_comparison.csv`
  - DAPT 混淆矩阵与曲线：`outputs/figures/dapt_mlm_loss_curve.png`、`dapt_training_curve.png`、`dapt_confusion_matrices.png`

---

## 步骤 8：结果核对与常见问题排查

### 8.1 为什么我跑出来的分数和报告里差了 0.5%～1.5%？
完全正常。即使固定了 `seed=42`，不同的 GPU 型号、CUDA/cuDNN 版本或 CPU vs GPU 后端在并行浮点累加顺序上存在细微差异；加上测试集为 400～600 条，翻转 3～5 条样本就会带来约 0.5%～1.0% 的波动。只要以下核心趋势一致，就说明复现完全成功：
1. Baseline 在三个领域上呈现明显的领域距离衰减梯度：`Books > DVD > Electronics`；
2. DAPT 的 MLM Loss 与困惑度在 3 个 Epoch 内稳定下降；
3. DAPT 后三领域 Test Loss 整体下降，小规模 1,400 条语料下跨领域硬分类准确率对阈值偏移敏感。

### 8.2 常见报错速查

| 现象 / 报错 | 原因与解决办法 |
| :--- | :--- |
| 下载模型报 `FileMetadataError` | 代理与 `HF_ENDPOINT=https://hf-mirror.com` 冲突，请参照步骤 3 二选一 |
| 显存不足（`CUDA out of memory`） | 将 `configs/experiment.json` 中的 `batch_size` 改为 `2`、`gradient_accumulation_steps` 改为 `8`（等效批大小仍为 16，不影响训练超参） |
| 报错找不到 `models/bert-base-uncased` | 确认命令是在仓库根目录 `BERT-Domain-Adaptation/` 下运行的，且步骤 3 的 5 个文件位置正确 |
| `transformers` 尝试联网下载 `kernels` | 仓库脚本已内置 `use_kernels=False` 纯离线运行保护，拉取最新 `scripts/` 即可避免 |
| `git push` 被拒（大文件超 100 MB） | 切勿强制 `git add -f models/`；模型权重已在 `.gitignore` 中排除，只提交代码、文档与 `outputs/` 下的图表和报告 |

### 8.3 如果你想做额外消融/调优实验（避免覆盖主实验结果）
修改参数进行对比实验时，请通过 `--run-name` 和 `--output-model-dir` 指定新名称，例如测试新的配置时：

```powershell
python scripts/train_baseline.py `
  --model-path models/bert_dapt_dvd_lr2e5 `
  --output-model-dir models/bert_dapt_lr2e5_books `
  --run-name dapt_lr2e5

python scripts/evaluate_model.py `
  --model-path models/bert_dapt_lr2e5_books `
  --run-name dapt_lr2e5
```

这样新结果会保存为 `dapt_lr2e5_*`，不会覆盖原来的 `baseline_*` 与 `dapt_*` 主实验结果。
