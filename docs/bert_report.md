# 基于 BERT 的跨领域文本情感分析与领域适应研究：模型原理与初始参数说明报告

> 对应任务模块：**【BERT】模型原理研究、预训练模型准备与初始实验参数草拟**  
> 关联配置文件：[`configs/experiment.json`](../configs/experiment.json)  
> 关联验证脚本：[`scripts/check_bert.py`](../scripts/check_bert.py)、[`scripts/analyze_tokens.py`](../scripts/analyze_tokens.py)

---

## 一、研究背景与核心问题映射

本项目围绕 **Amazon 多领域商品评论数据集**（源领域 **Books**、目标领域 **DVD**、外部跨领域 **Electronics**），基于预训练语言模型 **BERT**（Bidirectional Encoder Representations from Transformers）探究文本情感二分类中的跨域迁移能力与无监督领域适应效果。模型原理与实验参数设计紧密围绕以下三个核心研究问题展开：

| 研究问题 | 实验任务形态 | BERT 对应机制 |
| :--- | :--- | :--- |
| **问题一**：BERT 能否有效完成不同领域的文本情感分类？ | 源领域有监督微调与同领域测试（`Books Train` → `Books Test`） | 预训练深层双向上下文表征 + `[CLS]` 序列分类头端到端微调 |
| **问题二**：源领域训练、目标领域测试时，模型性能如何变化？ | 跨领域零样本直接迁移测试（`Books` 微调模型 → `DVD Test` / `Electronics Test`） | 检验词汇分布与情感表达差异引发的**领域偏移（Domain Shift）**对特征泛化的影响 |
| **问题三**：利用目标领域无标签数据继续预训练，能否改善跨领域分类效果？ | **领域自适应预训练（DAPT）**：先在 `DVD Unlabeled` 上继续预训练，再在 `Books Train` 上微调，最后测试 `DVD Test` | 利用 **掩码语言模型（MLM）** 自监督任务学习目标领域特有词汇共现与语境分布，弥合领域鸿沟 |

---

## 二、BERT 模型核心原理

### 2.1 整体架构：多层双向 Transformer 编码器

BERT 是由 Devlin 等人（2019）提出的深度双向预训练语言表示模型，其骨干网络由多层 **Transformer Encoder** 模块堆叠而成。

与早期模型相比，BERT 的核心突破在于**真正的深层双向语境建模**：
- **单向自回归语言模型（如 GPT）**：采用掩码自注意力，每个位置仅能关注左侧历史上下文（从左到右），无法同时结合下文信息理解多义词或转折句（例如评论 *"At first I thought this book would be great, **but** it turned out to be a total waste of time"*）。
- **浅层双向拼接模型（如 ELMo）**：分别独立训练从左到右和从右到左两个 LSTM，仅在顶层对隐状态做拼接，左右上下文未在深层网络内部交互。
- **深层双向编码器（BERT）**：每一层 Transformer Encoder 均允许序列中任意位置同时聚合全句左右两侧所有词的上下文信息，非常适合句级与篇章级的情感极性判别。

每一层 Transformer Encoder 由两个核心子层构成，并均配有**残差连接（Residual Connection）**与**层归一化（Layer Normalization）**：

1. **多头自注意力机制（Multi-Head Self-Attention）**  
   输入序列隐状态矩阵经线性投影生成查询矩阵 $Q$、键矩阵 $K$ 和值矩阵 $V$，通过缩放点积注意力计算词与词之间的全局语义关联权重：

   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

   其中 $d_k = d_{\text{model}} / H$ 为单个注意力头的维度（在 `bert-base` 中 $d_{\text{model}}=768, H=12, d_k=64$），除以 $\sqrt{d_k}$ 用于防止内积过大导致 Softmax 梯度消失。将 $H$ 个注意力头在不同子空间捕获的语法、修饰及情感依赖关系拼接后线性映射：

   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_H)W^O$$

2. **位置前馈神经网络（Position-wise Feed-Forward Network, FFN）**  
   对每个位置的表示独立施加两层线性变换与 **GELU**（Gaussian Error Linear Unit）非线性激活：

   $$\text{FFN}(x) = \text{GELU}(xW_1 + b_1)W_2 + b_2$$

### 2.2 输入表征与 WordPiece 分词机制

BERT 采用 **WordPiece 子词分词算法**，将高频词保留为完整词元（Token），将低频词或复杂派生词切分为子词片段（如 `disappointing` 保持完整或罕见拼写被切分为词根 + `##ing`）。这种设计既控制了词表规模（30,522），又彻底消除了传统词袋/词向量模型中的未登录词（OOV）问题。由于子词切分及标点符号独立成词，一段英文评论的 **BERT Token 数量通常比英文单词数多出约 25%~30%**。

输入序列在送入编码器前，首先添加特殊功能标记，并通过三种嵌入向量逐元素相加后经 LayerNorm 与 Dropout 得到最终输入表示：

$$E_{\text{input}} = E_{\text{token}} + E_{\text{segment}} + E_{\text{position}}$$

- **Token Embeddings（词元嵌入）**：将每个 WordPiece Token ID 映射为 768 维稠密向量。
- **Segment Embeddings（句子片段嵌入）**：区分句子 A 与句子 B（在本项目单段商品评论任务中，全部位置均属于同一片段 `Segment A`，即 `token_type_ids = 0`）。
- **Position Embeddings（可学习位置嵌入）**：为序列第 $0 \sim 511$ 个位置提供绝对位置编码，使自注意力机制感知词序（硬件架构上限为 **512** 个 Token）。
- **关键特殊标记**：
  - `[CLS]`（ID 101）：置于每条文本最前端，无特定词汇语义，经 12 层自注意力交互后无偏地汇聚整段评论的全局语义信息，用作下游情感分类的特征表示。
  - `[SEP]`（ID 102）：置于文本末尾，标记序列边界。
  - `[PAD]`（ID 0）：用于同一 Batch 内不同长度文本的对齐填充，配合 `attention_mask` 屏蔽填充位置使其不参与注意力计算。
  - `[MASK]`（ID 103）：用于掩码语言模型预训练阶段遮盖目标词元。

### 2.3 预训练任务与领域自适应预训练（DAPT）原理

BERT 原始预训练包含两个自监督任务：

1. **掩码语言模型（Masked Language Modeling, MLM）**  
   在无标签语料中随机采样 **15%** 的非特殊词元作为预测目标。为缓解预训练阶段存在 `[MASK]` 而下游微调阶段不存在 `[MASK]` 的分布不一致问题，被选中的 15% 词元按 **80% / 10% / 10%** 规则处理：
   - **80%** 的概率替换为 `[MASK]` 标记；
   - **10%** 的概率替换为词表中的随机词元；
   - **10%** 的概率保持原词元不变。  
   模型根据双向上下文隐状态 $h_i$ 经 MLM 预测头输出词表上的概率分布，最小化被掩码位置真实词元的交叉熵损失：

   $$\mathcal{L}_{\text{MLM}} = -\frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \log P(x_i \mid \tilde{\mathbf{x}})$$

2. **下一句预测（Next Sentence Prediction, NSP）**  
   判断两个句子在原文中是否连续。后续研究（如 RoBERTa 以及 Gururangan et al., 2020 *Don't Stop Pretraining*）已证明在领域继续预训练中省略 NSP、**仅使用纯 MLM 任务**效果更优且更稳定。

> **为什么 MLM 能解决本项目的跨领域适应问题（问题三）？**  
> 在跨领域情感分析中，不同领域的情感载体与评价词汇存在显著差异（即领域偏移）：**Books** 领域常见 *author, chapter, narrative, readable*，而 **DVD** 领域高频出现 *director, acting, cast, plot, cinematography, special effects*，**Electronics** 领域则集中于 *battery, cable, warranty, defective*。  
> 若仅在 Books 上微调，模型对 DVD 特有表达的情感指向不够敏感。通过先在 **1,400 条无任何评分标签的 `dvd_unlabeled.csv`** 上执行 **领域自适应预训练（Domain-Adaptive Pretraining, DAPT）**，MLM 任务迫使 BERT 利用上下文预测被遮盖的电影评论词汇，使深层编码器在不依赖人工标注的前提下主动适应 DVD 领域的词法与句法特征分布；随后再在有标签的 `books_train.csv` 上进行监督微调时，源领域学到的情感判别边界便能更平滑地泛化至 DVD 目标领域。

### 2.4 下游文本情感二分类微调机制

在情感分类微调阶段，移除预训练的 MLM 头部，在 BERT 编码器顶层取序列首个位置 `[CLS]` 的最终隐藏向量 $h_{\text{[CLS]}} \in \mathbb{R}^{768}$，经 Dropout（默认概率 `0.1`）正则化后接入线性分类层 $W_{\text{cls}} \in \mathbb{R}^{2 \times 768}$：

$$\mathbf{z} = W_{\text{cls}}\,\text{Dropout}(h_{\text{[CLS]}}) + \mathbf{b}_{\text{cls}}, \qquad \hat{\mathbf{y}} = \text{softmax}(\mathbf{z})$$

其中类别 `0` 代表负面评论（1~2 星），类别 `1` 代表正面评论（4~5 星）。训练时采用二分类交叉熵损失（Cross-Entropy Loss），以较小学习率对 **BERT 编码器全部层参数与顶部分类头** 进行联合微调。

---

## 三、预训练模型选型与本地验证结果

### 3.1 模型选型：`google-bert/bert-base-uncased`

按照任务书要求，本项目统一选用 HuggingFace 官方发布的 [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased) 作为基础预训练模型，选型依据如下：
1. **Uncased（不区分大小写）适配电商评论噪声**：Amazon 用户评论中普遍存在全大写情绪强调（如 `TERRIBLE`、`AWESOME`）、句首未大写或专有名词大小写混用。`uncased` 分词器在分词前统一转为小写并剥离重音符号，可有效合并同义词形态、降低小样本训练集（1,526 条）上的特征稀疏度。
2. **Base 规模契合本地硬件条件**：`bert-base` 约 1.09 亿参数（对比 `bert-large` 的 3.4 亿参数），在无大型 GPU 服务器、依靠单机或常规显卡搭配梯度累积的条件下，既能提供强劲的双向上下文表征能力，又能将单轮微调时间控制在分钟级。

### 3.2 模型结构参数规格

经 [`scripts/check_bert.py`](../scripts/check_bert.py) 本地加载实测，模型核心架构参数如下：

| 结构参数项 | 配置字段 | 参数值 | 说明 |
| :--- | :--- | :--- | :--- |
| 模型架构类型 | `model_type` | `bert` | 标准双向 Transformer 编码器 |
| 编码器层数 ($L$) | `num_hidden_layers` | `12` | 12 层 Transformer Block 堆叠 |
| 隐藏层维度 ($H$) | `hidden_size` | `768` | 词嵌入与各层隐状态向量维度 |
| 注意力头数 ($A$) | `num_attention_heads` | `12` | 每头子空间维度 $768 / 12 = 64$ |
| 前馈网络中间维度 | `intermediate_size` | `3072` | FFN 扩展倍数 $4 \times 768$ |
| 隐藏层激活函数 | `hidden_act` | `gelu` | 高斯误差线性单元 |
| Dropout 概率 | `hidden_dropout_prob` / `attention_probs_dropout_prob` | `0.1` | 隐状态与注意力权重正则化 |
| WordPiece 词表大小 | `vocab_size` | `30,522` | 英文小写子词词表 |
| 最大位置编码长度 | `max_position_embeddings` | `512` | 物理支持的最大序列 Token 长度 |
| 序列二分类总参数量 | `AutoModelForSequenceClassification(num_labels=2)` | `109,483,778` | 骨干参数 + `768×2` 分类头 |
| 掩码语言模型总参数量 | `AutoModelForMaskedLM` | `109,514,298` | 骨干参数 + MLM 词表投影头 |

### 3.3 预训练与实验保存模型目录结构

本地下载的预训练模型存放于 `models/bert-base-uncased/`，后续实验微调完成后保存的模型目录（如任务书示例 `bert_books_model/`）亦保持完全一致的标准 HuggingFace `safetensors` 目录结构：

```text
models/bert-base-uncased/   （实验产出对应保存为 bert_books_model/ 等）
├── config.json             # 模型超参数与网络结构定义
├── model.safetensors       # 安全高效的张量权重文件（约 440 MB）
├── tokenizer.json          # Rust 高速分词器完整配置与词表映射
├── tokenizer_config.json   # 分词器行为配置（do_lower_case=true, 特殊标记定义）
└── vocab.txt               # 30,522 行 WordPiece 纯文本词表
```

---

## 四、初始实验参数方案与设定依据

基于上述 BERT 模型原理、本项目数据集规模及本地硬件条件，初始实验参数统一定义于 [`configs/experiment.json`](../configs/experiment.json)。下面对各项初始参数的设定依据进行详细论证。

### 4.1 实验总体流程与验证集划分参数

| 参数项 | 初始设定值 | 设定依据 |
| :--- | :--- | :--- |
| 随机种子 `seed` | `42` | 固定 Python、NumPy、PyTorch 随机种子，保证训练集/验证集切分、权重初始化及 MLM 随机掩码完全可复现 |
| 源/目标/外部领域 | `books` / `dvd` / `electronics` | Books 提供有标签监督信号，DVD 同时提供无标签适应集与测试集，Electronics 用于检验对未适应第三领域的泛化影响 |
| 验证集大小 `validation_size` | `152` | 从 `books_train.csv`（共 1,526 条，正负各 763 条）中按约 **10%** 比例分层抽样 **152 条（正负各 76 条）** 作为开发验证集，剩余 **1,374 条（正负各 687 条）** 用于梯度更新，用于监控过拟合与挑选最优 Checkpoint |

本项目对比两条核心实验路径：
1. **Baseline（直接跨领域迁移）**：`bert-base-uncased` $\xrightarrow{\text{Books Train 微调}}$ 评估 `Books Test`（问题一）、`DVD Test` & `Electronics Test`（问题二）。
2. **DAPT（领域自适应预训练 + 微调）**：`bert-base-uncased` $\xrightarrow{\text{DVD Unlabeled MLM 继续预训练}}$ 领域适应权重 $\xrightarrow{\text{Books Train 微调}}$ 评估 `DVD Test`、`Books Test`、`Electronics Test`（问题三）。

### 4.2 分词与序列长度参数（基于实测 Token 分布论证）

通过 [`scripts/analyze_tokens.py`](../scripts/analyze_tokens.py) 使用 `bert-base-uncased` 分词器对全部 5 个数据集（共 4,526 条评论）进行实测统计（详见 [`outputs/reports/token_length_statistics.csv`](../outputs/reports/token_length_statistics.csv)），结果如下：

| 数据集 | 样本数 | 平均 Token 数 | 中位数 Token 数 | P90 Token 数 | `max_length=64` 截断率 | `max_length=128` 截断率 | **`max_length=256` 截断率** | `max_length=512` 截断率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Books Train` | 1,526 | 210.56 | 138.0 | 471.0 | 81.13% | 53.80% | **24.38%** | 8.78% |
| `Books Test` | 400 | 249.71 | 151.0 | 505.9 | 85.00% | 60.00% | **29.25%** | 10.00% |
| `DVD Unlabeled` | 1,400 | 232.56 | 136.0 | 524.2 | 77.36% | 52.14% | **28.21%** | 10.43% |
| `DVD Test` | 600 | 215.37 | 140.5 | 495.6 | 79.83% | 52.17% | **26.67%** | 9.17% |
| `Electronics Test` | 600 | 139.58 | 100.0 | 297.4 | 71.33% | 37.50% | **12.83%** | 2.83% |

![BERT Token 长度累计分布曲线](../outputs/figures/token_length_cdf.png)

![不同最大序列长度下的 Token 截断率对比](../outputs/figures/token_truncation_comparison.png)

据此拟定分词器初始参数：
- **`max_length = 256`，`truncation = true`**：
  - 若取 `128`，Books 与 DVD 数据集有超过 **52%~60%** 的评论被截断，大量关键情感转折丢失；
  - 取 **`256`** 高于所有子集的平均或中位长度（中位数均在 100~151 之间），能够完整保留 **70.75% ~ 87.17%** 的样本，而对超长评论保留前 256 个 Token 已能覆盖开篇总评与核心观点；
  - 若取上限 `512`，虽然截断率进一步降至约 9%~10%，但 Transformer 自注意力计算复杂度与激活显存占用随序列长度呈平方级增长（$O(L^2)$，`512` 的注意力矩阵开销是 `256` 的 **4 倍**），在无大型服务器的本地环境下会大幅拖慢训练速度甚至导致显存溢出（OOM）。因此 **`256` 是分类精度与计算效率的最佳平衡点**。
- **`padding = "dynamic"`（动态填充）**：不在数据预处理阶段将所有样本硬编码填充至 256，而是在 DataLoader 组建每个 mini-batch（4 条样本）时仅填充到该 batch 内的实际最大长度（配合 `DataCollatorWithPadding` / `DataCollatorForLanguageModeling`）。由于中位数仅约 138 Token，动态填充可减少约 35%~45% 的无效 `[PAD]` 计算。

### 4.3 阶段一：源领域有监督情感分类微调初始参数（`fine_tuning`）

| 超参数名称 | 初始设定值 | 设定依据说明 |
| :--- | :--- | :--- |
| `num_labels` | `2` | 二分类情感极性：`0` = Negative（负面），`1` = Positive（正面） |
| `batch_size` | `4` | 单步物理批大小设为 4，确保在普通笔记本显卡（如 4GB~8GB 显存）乃至 CPU 环境下均不会显存溢出 |
| `gradient_accumulation_steps` | `4` | 每累计 4 个 mini-batch 的梯度后再执行一次参数更新，**等效批大小（Effective Batch Size）$= 4 \times 4 = 16$**，兼顾低显存占用与梯度估计稳定性（符合 BERT 官方推荐的 16/32 批大小） |
| `epochs` | `3` | 有效训练样本为 1,374 条，每轮约 86 个优化更新步，3 轮共约 **258 步**。Devlin et al. (2019) 推荐微调轮数为 2~4 轮；在小规模训练集上超过 4 轮极易对源领域 Books 过拟合，反而损害跨领域泛化性能 |
| `learning_rate` | `2e-5` ($2 \times 10^{-5}$) | BERT 官方微调黄金学习率区间为 $\{2\text{e-}5, 3\text{e-}5, 5\text{e-}5\}$。选用偏保守的 **`2e-5`** 可避免在小样本上剧烈破坏预训练语义空间（抑制灾难性遗忘） |
| `optimizer` | `AdamW` | 解耦权重衰减的自适应矩估计优化器，Transformer 微调标准配置 |
| `weight_decay` | `0.01` | 对除 `bias` 与 `LayerNorm` 外的权重施加 L2 正则化，缓解 1.09 亿参数在千级样本上的过拟合 |
| `warmup_ratio` | `0.1` | 前 10% 训练步（约前 26 步）学习率从 0 线性预热至 `2e-5`，防止训练初期随机初始化的顶部分类头产生过大梯度冲击底层预训练权重 |
| `lr_scheduler` | `linear` | 预热结束后学习率随步数线性衰减至 0，保证训练后期参数平稳收敛 |

### 4.4 阶段二：目标领域无标签继续预训练初始参数（`domain_adaptation`）

针对 `dvd_unlabeled.csv`（1,400 条无标签评论）上的 MLM 领域自适应预训练，拟定以下初始参数：

| 超参数名称 | 初始设定值 | 设定依据说明 |
| :--- | :--- | :--- |
| `mlm_probability` | `0.15` | 遵循 BERT 原始论文标准设定，采用**动态掩码（Dynamic Masking）**在每个 Epoch 动态随机遮盖 15% 的 Token（80% `[MASK]`、10% 随机词、10% 不变），提高 1,400 条无标签语料的样本利用率 |
| `batch_size` | `4` | MLM 头部需要在 `30,522` 维词表上计算 Softmax，单步显存消耗略高于二分类，保持物理批大小为 4 最稳妥 |
| `gradient_accumulation_steps` | `4` | **等效批大小 $= 4 \times 4 = 16$**，每轮约 88 个更新步，3 轮共约 **264 步** |
| `epochs` | `3` | 适度的继续预训练轮数使模型充分接触 DVD 领域高频词汇共现；轮数过多会导致对 1,400 条小语料记忆化并遗忘通用英语表示 |
| `learning_rate` | `5e-5` ($5 \times 10^{-5}$) | 参考 Gururangan et al. (2020) DAPT 设定，MLM 预测头直接复用预训练权重（无随机初始化层冲击），采用略高于分类微调的 **`5e-5`** 有助于在有限步数内有效吸收目标领域分布特征 |
| `optimizer` / `weight_decay` | `AdamW` / `0.01` | 与微调阶段保持一致的正则化优化器配置 |
| `warmup_ratio` / `lr_scheduler` | `0.1` / `linear` | 10% 线性预热 + 线性衰减，确保预训练表示平滑迁移 |

> **后续微调衔接说明**：完成上述 3 轮 DVD MLM 继续预训练后，仅提取并保存更新后的 BERT 编码器骨干权重（丢弃 MLM 词表预测头），随后加载该骨干并接入二分类头，使用 **4.3 节完全相同的 `fine_tuning` 超参数** 在 `books_train.csv` 上进行有监督情感微调，以确保 Baseline 与 DAPT 两组实验的严格控制变量对比。

### 4.5 评估指标与实验输出保存规范

按照任务书对实验环节的要求，评估指标与实验产物统一规范如下：

1. **评估指标（`evaluation.metrics`）**：
   - **`Accuracy`（准确率）**：由于所有有标签测试集（`Books Test` 400 条、`DVD Test` 600 条、`Electronics Test` 600 条）均为 **1:1 严格类别均衡**，准确率可直观反映整体分类正确比例。
   - **`Precision`（精确率）、`Recall`（召回率）、`Macro-F1`（宏平均 F1）**：综合衡量模型在跨领域迁移后是否出现向单一极性偏移（如将目标领域评论系统性误判为正面或负面）的现象。
2. **实验阶段必须保存的四类产物**：
   - **训练损失曲线（Training Loss Curve）**：记录并绘制微调阶段（及 DAPT MLM 阶段）随 Step/Epoch 变化的 Loss 下降曲线；
   - **验证集准确率记录（Validation Accuracy）**：保存每个 Epoch 在 152 条 Books 验证集上的准确率与 Macro-F1，用于选取最佳模型权重；
   - **最终训练好的模型参数目录**：例如基线模型保存至 `bert_books_model/`（领域适应后微调模型保存至对应对比目录），内含完整的 `config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json`、`vocab.txt`；
   - **分类报告（Classification Report）**：使用 `scikit-learn` 生成并保存各测试集（`Books Test`、`DVD Test`、`Electronics Test`）在 Baseline 与 DAPT 下的完整分类评估报告与对比汇总表。

---

## 五、参考文献

1. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT 2019.
2. Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS 2017.
3. Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*. ACL 2020.
4. Blitzer, J., Dredze, M., & Pereira, F. (2007). *Biographies, Bollywood, Boom-boxes and Blenders: Domain Adaptation for Sentiment Classification*. ACL 2007.
