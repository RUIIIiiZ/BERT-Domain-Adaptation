# Amazon 多领域情感评论数据集分割与预处理说明

本目录存放预处理与分割完成后的 **Amazon Multi-Domain Sentiment Dataset（亚马逊多领域评论数据集）** CSV 文件，供 BERT 情感微调、无监督领域继续预训练（DAPT）与跨领域泛化测试直接加载使用。

- **分割与清洗脚本**：[`../scripts/prepare_data.py`](../scripts/prepare_data.py)
- **统计与可视化脚本**：[`../scripts/analyze_data.py`](../scripts/analyze_data.py)、[`../scripts/analyze_tokens.py`](../scripts/analyze_tokens.py)
- **统计报表输出**：[`../outputs/reports/`](../outputs/reports/)
- **可视化图表输出**：[`../outputs/figures/`](../outputs/figures/)

---

## 一、数据集文件清单与样本规模

| 文件名 | 所属领域 | 实验用途 | 总样本数 | 正面样本 (`label=1`) | 负面样本 (`label=0`) | 无标签样本 | CSV 字段格式 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `books_train.csv` | Books（源领域） | BERT 有监督情感微调与验证集划分 | **1,526** | 763 | 763 | — | `text,label` |
| `books_test.csv` | Books（源领域） | 同领域（In-domain）分类性能测试 | **400** | 200 | 200 | — | `text,label` |
| `dvd_unlabeled.csv` | DVD（目标领域） | 领域自适应继续预训练（MLM 任务） | **1,400** | — | — | 1,400 | `text` |
| `dvd_test.csv` | DVD（目标领域） | 跨领域（Cross-domain）分类性能测试 | **600** | 300 | 300 | — | `text,label` |
| `electronics_test.csv` | Electronics（外部领域） | 第三领域跨领域泛化性能测试 | **600** | 300 | 300 | — | `text,label` |
| **合计** | **3 个领域** | | **4,526** | **1,563** | **1,563** | **1,400** | |

> **关于 `books_train.csv` 样本数（1,526 条）的说明**：  
> 原始实验建议规模为 Books 训练集 1,600 条（正负各 800 条）、测试集 400 条（正负各 200 条）。由于原始 Amazon ACL 数据集中 Books 领域正负评论原始总量各为 1,000 条，在执行严格的**空文本剔除、重复文本/重复 ID 去重、标签冲突清理**并优先划出 **400 条严格均衡的 `books_test.csv`** 后，剩余无重叠的有效样本中较小类别为 **763 条**。为确保训练集正负样本 **1:1 严格类别均衡**且不发生任何训练/测试数据泄漏，最终构建为 `763 × 2 = 1,526` 条。

---

## 二、原始数据来源与目录要求

原始数据来自约翰霍普金斯大学（JHU）发布的 [Amazon Multi-Domain Sentiment Dataset (`domain_sentiment_data.tar.gz`)](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/domain_sentiment_data.tar.gz)。

若需从零重新运行分割代码生成本目录下的 CSV 文件，请将压缩包下载并解压至 `data/raw/`（该目录已被 `.gitignore` 忽略，不纳入版本控制），确保目录结构如下：

```text
data/raw/sorted_data_acl/
├── books/
│   ├── positive.review
│   └── negative.review
├── dvd/
│   ├── positive.review
│   ├── negative.review
│   └── unlabeled.review
└── electronics/
    ├── positive.review
    └── negative.review
```

随后在项目根目录执行：

```bash
python scripts/prepare_data.py
python scripts/analyze_data.py
```

---

## 三、数据清洗、去重与分割流程说明

[`scripts/prepare_data.py`](../scripts/prepare_data.py) 采用固定随机种子 `SEED = 42`，依次执行以下标准化流程：

1. **XML 字段解析与文本规范化**
   - 从 `<review>` 块中提取 `<review_text>`、`<unique_id>` 与 `<rating>`（无标签数据仅提取评论文本与 ID，不读取任何评分或情感标签）。
   - 还原 HTML 转义字符（`html.unescape`），执行 Unicode `NFKC` 规范化，清除不可见控制字符，并将连续换行、制表符与多余空格合并为单个空格。
   - **删除空文本**：剔除清洗后为空字符串的无效记录。
2. **无效标签与冲突标签清除**
   - 校验评分合法性（需在 `1.0 ~ 5.0` 范围内）：`positive.review` 仅保留 4~5 星（统一编码为 `label = 1`），`negative.review` 仅保留 1~2 星（统一编码为 `label = 0`）。
   - 若同一规范化文本指纹（SHA-256）或同一 `unique_id` 同时出现在正面与负面评论中（标签冲突），将该冲突样本全部剔除。
3. **领域内去重与跨数据集防泄漏去重**
   - 对规范化小写文本计算 SHA-256 指纹（`text_hash`），结合非空 `unique_id` 进行双重去重。
   - **严格防止数据泄漏**：在抽样构建 `books_test`、`books_train`、`dvd_test`、`electronics_test` 和 `dvd_unlabeled` 的全过程中，依次剔除与已划分数据集存在相同文本指纹或相同 `unique_id` 的记录。
   - 脚本最后对全部 5 个数据集两两组合（共 10 组配对）执行交叉重叠校验，确保**任意两个 CSV 之间重复文本数为 0、重复 ID 数为 0**。
4. **类别均衡抽样与随机打乱**
   - 所有有标签数据集均按正负类别等量无放回随机抽样（`label=1` 与 `label=0` 各占 50%），并在保存前统一固定随机种子打乱行顺序。

---

## 四、文本与 BERT Token 长度统计摘要

由 [`scripts/analyze_data.py`](../scripts/analyze_data.py) 与 [`scripts/analyze_tokens.py`](../scripts/analyze_tokens.py) 统计生成的各子集长度特征如下：

| 数据集 | 样本数 | 平均词数 | 中位词数 | 平均 BERT Token 数 | 中位 BERT Token 数 | `max_length=256` 截断比例 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `books_train.csv` | 1,526 | 166.05 | 109.0 | 210.56 | 138.0 | 24.38% |
| `books_test.csv` | 400 | 195.25 | 117.5 | 249.71 | 151.0 | 29.25% |
| `dvd_unlabeled.csv` | 1,400 | 180.18 | 107.0 | 232.56 | 136.0 | 28.21% |
| `dvd_test.csv` | 600 | 167.21 | 106.5 | 215.37 | 140.5 | 26.67% |
| `electronics_test.csv` | 600 | 109.62 | 78.5 | 139.58 | 100.0 | 12.83% |

完整统计表格与分布可视化图请参见 [`../outputs/reports/`](../outputs/reports/) 与 [`../outputs/figures/`](../outputs/figures/)：

![数据集样本分布](../outputs/figures/dataset_distribution.png)

![有标签数据集正负样本分布](../outputs/figures/label_distribution.png)

![各领域评论长度箱线图对比](../outputs/figures/domain_length_boxplot.png)
