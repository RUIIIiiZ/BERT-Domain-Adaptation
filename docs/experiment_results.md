# 基于 BERT 的跨领域文本情感分析与领域适应研究：三阶段实验结果与分析报告

> 对应任务模块：**基线 BERT 微调、跨领域直接迁移测试、领域自适应继续预训练（DAPT）与对比分析**  
> 实验配置文件：[`configs/experiment.json`](../configs/experiment.json)  
> 关联实验脚本：[`scripts/train_baseline.py`](../scripts/train_baseline.py)、[`scripts/evaluate_model.py`](../scripts/evaluate_model.py)、[`scripts/train_dapt.py`](../scripts/train_dapt.py)、[`scripts/compare_results.py`](../scripts/compare_results.py)

---

## 一、实验环境与运行配置

本轮三阶段主实验严格按照 [`configs/experiment.json`](../configs/experiment.json) 中的初始参数执行，并采用控制变量法保证 Baseline 与 DAPT 两条实验路径在数据切分、微调超参数和评估流程上完全一致：

| 配置项 | 实际运行设定 |
| :--- | :--- |
| 硬件与框架 | `NVIDIA GeForce RTX 4060 Laptop GPU` / `PyTorch 2.8.0+cu126` / `Transformers 5.27.1` |
| 基础预训练模型 | `google-bert/bert-base-uncased`（本地离线加载，禁用远程 `use_kernels`） |
| 随机种子 `seed` | `42`（固定 Python / NumPy / PyTorch / CUDA 随机状态） |
| 分词配置 | `max_length = 256`，`truncation = true`，`padding = "dynamic"` |
| Books 训练/验证划分 | 从 `books_train.csv`（1,526 条）分层抽样：训练集 **1,374 条**（687 正 / 687 负），验证集 **152 条**（76 正 / 76 负） |
| 阶段一微调参数（Baseline & DAPT 共用） | `epochs = 3`，`batch_size = 4`，`grad_accum = 4`（等效 16），`lr = 2e-5`，`AdamW`，`weight_decay = 0.01`，`warmup_ratio = 0.1`，`linear` 衰减，梯度裁剪 `1.0` |
| 阶段三 DAPT MLM 参数 | `dvd_unlabeled.csv`（1,400 条无标签评论），`epochs = 3`，`batch_size = 4`，`grad_accum = 4`（等效 16），`lr = 5e-5`，动态掩码 `mlm_probability = 0.15` |
| 公平对比控制细节 | 保存 `BertForMaskedLM` 权重时自动保留原预训练池化层 `bert.pooler.dense.{weight,bias}`，确保 DAPT 与 Baseline 在下游分类微调时均仅随机初始化顶层二分类头 `classifier` |

---

## 二、阶段一：源领域（Books）基线 BERT 微调

使用 [`scripts/train_baseline.py`](../scripts/train_baseline.py) 在 Books 训练集（1,374 条）上进行 3 轮有监督微调（总计 258 个优化步，耗时 **129.8 秒**），以验证集 **Macro-F1** 为准选取最优权重保存至 `models/bert_books_model/`：

| Epoch | 耗时 | Train Loss | Val Loss | Val Accuracy | Val Precision | Val Recall | Val Macro-F1 | 标记 |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 43.6s | 0.5281 | 0.3614 | 84.21% | 84.21% | 84.21% | 84.21% | Best |
| 2 | 42.0s | 0.2394 | 0.3965 | 83.55% | 84.53% | 83.55% | 83.39% | — |
| **3** | **42.5s** | **0.1253** | **0.3796** | **86.18%** | **86.19%** | **86.18%** | **86.18%** | **Best（最终保存）** |

![Baseline BERT 训练损失与验证指标曲线](../outputs/figures/baseline_training_curve.png)

**阶段一观察小结：**
- 训练损失由 `0.5281` 平稳下降至 `0.1253`，模型正常收敛；
- 至 Epoch 3 时 Train Loss（`0.1253`）已明显低于 Val Loss（`0.3796`），同时验证集准确率与 Macro-F1 达到峰值 **86.18%**（正负类 F1 分别为 `0.8609` 与 `0.8627`，预测均衡），印证了初始参数中“千级小样本微调 3 轮为宜、避免继续增加轮数引发过拟合”的设定。
- 详细记录见 [`baseline_val_metrics.csv`](../outputs/reports/baseline_val_metrics.csv)、[`baseline_val_classification_report.txt`](../outputs/reports/baseline_val_classification_report.txt) 与 [`baseline_training_summary.json`](../outputs/reports/baseline_training_summary.json)。

---

## 三、阶段二：基线模型跨领域统一评估（回答问题一、问题二）

使用 [`scripts/evaluate_model.py`](../scripts/evaluate_model.py) 加载 `models/bert_books_model/`，在 3 个独立测试集上统一评测（推理总耗时 **13.8 秒**）：

| 测试集 | 评估类型 | 样本数 | Test Loss | Accuracy | Macro Precision | Macro Recall | Macro-F1 | 较 Books 变化（Acc / F1） | 混淆矩阵 `[TN, FP, FN, TP]` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **Books Test** | 同领域 | 400 | 0.2740 | **91.50%** | 91.54% | 91.50% | **91.50%** | 基准（0.00 pp） | `[180, 20, 14, 186]` |
| **DVD Test** | 目标跨领域 | 600 | 0.3745 | **88.00%** | 88.03% | 88.00% | **88.00%** | **-3.50 pp / -3.50 pp** | `[268, 32, 40, 260]` |
| **Electronics Test** | 外部跨领域 | 600 | 0.4448 | **85.33%** | 85.79% | 85.33% | **85.29%** | **-6.17 pp / -6.21 pp** | `[273, 27, 61, 239]` |

![Baseline BERT 跨领域性能对比](../outputs/figures/baseline_cross_domain_performance.png)

![Baseline BERT 三领域混淆矩阵](../outputs/figures/baseline_confusion_matrices.png)

**阶段二核心发现：**
1. **回答问题一（BERT 同领域分类能力）**：在仅使用 1,374 条 Books 样本微调的条件下，`Books Test` 准确率与 Macro-F1 均达到 **91.50%**（负面 F1 `0.9137`、正面 F1 `0.9163`），证明 BERT 预训练双向上下文表征能够高效完成情感分类任务。
2. **回答问题二（跨领域偏移与性能衰减规律）**：
   - 模型在源领域之外出现了清晰的**领域距离衰减梯度**：`Books (91.50%) > DVD (88.00%, -3.50 pp) > Electronics (85.33%, -6.17 pp)`，同时测试交叉熵损失由 `0.2740` 逐步攀升至 `0.3745` 与 `0.4448`。
   - **错误极性偏移特征**：DVD 与 Books 同属文化内容消费领域，迁移损失相对温和；而迁移至硬件参数表述较多的 Electronics 领域时，负面召回率仍保持 `91.00%`，但正面召回率骤降至 **`79.67%`**（`FN = 61` 远高于 `FP = 27`），表明源领域学到的情感边界在远领域容易把偏客观、少感性修饰的正面评论误判为负面。
- 详细分类报告见 [`baseline_test_classification_reports.txt`](../outputs/reports/baseline_test_classification_reports.txt) 与 [`baseline_test_metrics.csv`](../outputs/reports/baseline_test_metrics.csv)。

---

## 四、阶段三：DAPT 领域自适应继续预训练与对比评估（回答问题三）

### 4.1 DVD 无标签语料 MLM 继续预训练

使用 [`scripts/train_dapt.py`](../scripts/train_dapt.py) 在 1,400 条无标签 `dvd_unlabeled.csv` 上执行 3 轮动态掩码 MLM 继续预训练（总计 264 个优化步，耗时 **129.4 秒**），模型保存至 `models/bert_dapt_dvd/`：

| Epoch | 耗时 | MLM Loss | 伪困惑度（Perplexity） | 掩码词元数 |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 43.2s | 2.3807 | 10.81 | 31,079 |
| 2 | 42.8s | 2.2710 | 9.69 | 31,028 |
| **3** | **43.4s** | **2.1995** | **9.02** | **30,722** |

![DAPT MLM 训练损失与困惑度曲线](../outputs/figures/dapt_mlm_loss_curve.png)

### 4.2 DAPT 骨干在 Books 上的同参微调

复用 [`scripts/train_baseline.py`](../scripts/train_baseline.py)（`--model-path models/bert_dapt_dvd --output-model-dir models/bert_dapt_books_model --run-name dapt`）进行完全相同超参数的 3 轮微调（耗时 **106.9 秒**）：

| Epoch | 耗时 | Train Loss | Val Loss | Val Accuracy | Val Macro-F1 | 标记 |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 35.4s | 0.5167 | 0.3381 | 86.18% | 86.14% | Best |
| **2** | **35.2s** | **0.2258** | **0.3348** | **86.18%** | **86.17%** | **Best（最终保存）** |
| 3 | 35.5s | 0.1137 | 0.4336 | 86.18% | 86.11% | — |

![DAPT 微调训练损失与验证指标曲线](../outputs/figures/dapt_training_curve.png)

### 4.3 Baseline vs. DAPT 三领域最终对比

通过 [`scripts/evaluate_model.py`](../scripts/evaluate_model.py)（推理耗时 **13.3 秒**）与 [`scripts/compare_results.py`](../scripts/compare_results.py) 生成最终对比结果（见 [`baseline_vs_dapt_comparison.csv`](../outputs/reports/baseline_vs_dapt_comparison.csv)）：

| 测试集 | 评估类型 | Baseline Acc | DAPT Acc | Acc 变化 | Baseline Macro-F1 | DAPT Macro-F1 | F1 变化 | Test Loss 变化 | 混淆矩阵对比（Base → DAPT `[TN,FP,FN,TP]`） |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| **Books Test** | 同领域 (N=400) | 91.50% | **92.75%** | **+1.25 pp** | 91.50% | **92.75%** | **+1.25 pp** | `0.2740 → 0.2330` ↓ | `[180,20,14,186]` → `[185,15,14,186]` |
| **DVD Test** | 目标跨领域 (N=600) | **88.00%** | 85.67% | **-2.33 pp** | **88.00%** | 85.64% | **-2.35 pp** | `0.3745 → 0.3535` ↓ | `[268,32,40,260]` → `[269,31,55,245]` |
| **Electronics Test** | 外部跨领域 (N=600) | **85.33%** | 84.00% | **-1.33 pp** | **85.29%** | 83.80% | **-1.48 pp** | `0.4448 → 0.4138` ↓ | `[273,27,61,239]` → `[285,15,81,219]` |

![Baseline vs DAPT 三领域对比图](../outputs/figures/baseline_vs_dapt_comparison.png)

![DAPT BERT 三领域混淆矩阵](../outputs/figures/dapt_confusion_matrices.png)

---

## 五、问题三深度分析与后续改进方向

在初始小规模实验配置（1,400 条无标签 DVD 评论、`lr = 5e-5`、3 轮 MLM）下，实验给出了一个非常具有启发性的结论：**继续预训练并未直接提升 DVD 测试集的分类准确率（反而较基线下降 2.33 pp），但却使三个测试集的交叉熵损失全线下降，并将 Books 同领域准确率提升了 +1.25 pp（至 92.75%）**。结合过程数据可归因于以下三点：

1. **小规模无标签语料的 DAPT 边界效应**：经典 DAPT（Gururangan et al., 2020）通常在数十万至百万级目标领域文档上继续预训练；本实验仅使用 1,400 条无标签评论（每轮约 3.1 万掩码词元），以偏高的 `lr = 5e-5` 训练 3 轮后，模型吸收了电商长评论的通用表达风格（使 Books 同领域与全线概率校准受益），但过小的无标签规模不足以重构稳健的目标领域情感表征。
2. **负向决策阈值偏移的跨领域放大**：DAPT 模型在 Books 验证集（Epoch 2）上已表现出轻微的负向偏向（负面召回 `89.47%` vs 正面召回 `82.89%`，而 Baseline Epoch 3 为 `86.84%` vs `85.53%`）。当该偏向迁移至跨领域测试集时，`DVD Test` 的 FN 由 40 增至 55（正面召回降至 `81.67%`），`Electronics Test` 的 FN 由 61 增至 81（正面召回降至 `73.00%`），在 `0.5` 默认阈值下直接拉低了硬分类准确率，尽管整体 Test Loss 反而低于基线。
3. **验证集规模较小导致的 Checkpoint 临界敏感性**：DAPT 三个 Epoch 在 152 条验证集上的准确率完全相同（均为 `86.18%`），仅因 Macro-F1 极微小差距（`0.03%`）选择了 Epoch 2。

**后续可进一步开展的消融与调优方向：**
- **降低小语料 MLM 强度**：测试更保守的 MLM 学习率（如 `2e-5`）或减少至 1～2 轮继续预训练，抑制小语料上的表征漂移；
- **扩大无标签语料或源+目标混合 DAPT**：将 Amazon DVD 原始全量无标签评论纳入继续预训练，或联合 Books + DVD 评论做领域自适应；
- **阈值校准与排序指标验证**：补充 ROC-AUC 评估并检验跨领域概率阈值校准对挽回 FN（正面漏检）的效果；
- **多种子稳定性复现**：在 `seed = 42, 43, 44` 下重复实验并报告均值与标准差。
