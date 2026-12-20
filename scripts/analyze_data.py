from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================== 路径配置 ====================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset"
FIGURE_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

COLORS = {
    "Books": "#4472C4",
    "DVD": "#ED7D31",
    "Electronics": "#70AD47"
}

FILES = {
    "Books Train": ("books_train.csv", "Books"),
    "Books Test": ("books_test.csv", "Books"),
    "DVD Unlabeled": ("dvd_unlabeled.csv", "DVD"),
    "DVD Test": ("dvd_test.csv", "DVD"),
    "Electronics Test": ("electronics_test.csv", "Electronics")
}

datasets = {}
statistics = []

# ==================== 读取数据 ====================

for name, (filename, domain) in FILES.items():

    df = pd.read_csv(
        DATA_DIR / filename,
        keep_default_na=False
    )

    df["domain"] = domain
    df["dataset"] = name

    # 统计单词数量与字符数量
    df["word_count"] = df["text"].str.split().str.len()
    df["char_count"] = df["text"].str.len()

    datasets[name] = df

    lengths = df["word_count"]

    statistics.append({
        "dataset": name,
        "domain": domain,
        "samples": len(df),
        "mean_words": lengths.mean(),
        "std_words": lengths.std(),
        "min_words": lengths.min(),
        "median_words": lengths.median(),
        "max_words": lengths.max(),
        "p90_words": lengths.quantile(0.90),
        "p95_words": lengths.quantile(0.95),
        "p99_words": lengths.quantile(0.99),
        "mean_chars": df["char_count"].mean()
    })

all_data = pd.concat(
    datasets.values(),
    ignore_index=True
)

# ==================== 保存长度统计 ====================

stats_df = pd.DataFrame(statistics)

stats_df.to_csv(
    REPORT_DIR / "text_length_statistics.csv",
    index=False,
    encoding="utf-8-sig",
    float_format="%.2f"
)

print("=" * 70)
print("文本长度统计（单词数量）")
print("=" * 70)

print(stats_df.round(2).to_string(index=False))


def save_figure(filename):
    """统一保存图像。"""

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    print(f"已生成：{filename}")


# ==================== 图1：数据集数量 ====================

fig, ax = plt.subplots(figsize=(10, 5))

names = list(datasets.keys())

counts = [
    len(datasets[name])
    for name in names
]

colors = [
    COLORS[FILES[name][1]]
    for name in names
]

bars = ax.bar(
    names,
    counts,
    color=colors,
    width=0.6
)

ax.bar_label(bars, padding=4)

ax.set_title("Sample Distribution Across Datasets")
ax.set_ylabel("Number of Samples")
ax.set_ylim(0, max(counts) * 1.15)

ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.2)

save_figure("dataset_distribution.png")


# ==================== 图2：标签分布 ====================

labeled_names = [
    name for name, df in datasets.items()
    if "label" in df.columns
]

positive = [
    int((datasets[name]["label"] == 1).sum())
    for name in labeled_names
]

negative = [
    int((datasets[name]["label"] == 0).sum())
    for name in labeled_names
]

x = np.arange(len(labeled_names))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))

bars1 = ax.bar(
    x - width / 2,
    positive,
    width,
    label="Positive",
    color="#4472C4"
)

bars2 = ax.bar(
    x + width / 2,
    negative,
    width,
    label="Negative",
    color="#ED7D31"
)

ax.bar_label(bars1, padding=3)
ax.bar_label(bars2, padding=3)

ax.set_xticks(x)
ax.set_xticklabels(labeled_names)

ax.set_title("Sentiment Label Distribution")
ax.set_ylabel("Number of Samples")
ax.set_ylim(0, max(positive + negative) * 1.2)

ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure("label_distribution.png")


# ==================== 图3：领域样本分布 ====================

domain_counts = (
    all_data.groupby("domain")
    .size()
    .reindex(["Books", "DVD", "Electronics"])
)

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    domain_counts.index,
    domain_counts.values,
    color=[
        COLORS[domain]
        for domain in domain_counts.index
    ],
    width=0.55
)

ax.bar_label(bars, padding=4)

ax.set_title("Sample Distribution by Domain")
ax.set_ylabel("Number of Samples")
ax.set_ylim(0, domain_counts.max() * 1.15)

ax.grid(axis="y", alpha=0.2)

save_figure("domain_distribution.png")


# ==================== 图4：文本长度分布 ====================

fig, ax = plt.subplots(figsize=(10, 6))

# 使用99%分位数限制绘图范围
# 不删除原始数据，仅避免极端长文本影响显示
upper = int(
    all_data["word_count"].quantile(0.99)
)

bins = np.linspace(0, upper, 40)

for domain in ["Books", "DVD", "Electronics"]:

    lengths = all_data.loc[
        all_data["domain"] == domain,
        "word_count"
    ]

    ax.hist(
        lengths,
        bins=bins,
        density=True,
        alpha=0.45,
        label=domain,
        color=COLORS[domain]
    )

ax.set_title("Review Length Distribution by Domain")
ax.set_xlabel("Number of Words")
ax.set_ylabel("Density")

ax.legend()
ax.grid(alpha=0.2)

save_figure("text_length_distribution.png")


# ==================== 图5：文本长度箱线图 ====================

domains = ["Books", "DVD", "Electronics"]

length_groups = [
    all_data.loc[
        all_data["domain"] == domain,
        "word_count"
    ].values
    for domain in domains
]

fig, ax = plt.subplots(figsize=(8, 6))

boxplot = ax.boxplot(
    length_groups,
    patch_artist=True,
    showfliers=False
)

for patch, domain in zip(
    boxplot["boxes"],
    domains
):
    patch.set_facecolor(COLORS[domain])
    patch.set_alpha(0.65)

ax.set_xticks(
    range(1, len(domains) + 1),
    domains
)

ax.set_title("Review Length Comparison by Domain")
ax.set_ylabel("Number of Words")
ax.grid(axis="y", alpha=0.2)

save_figure("domain_length_boxplot.png")


# ==================== 图6：文本长度累计分布 ====================

fig, ax = plt.subplots(figsize=(10, 6))

for domain in domains:

    lengths = np.sort(
        all_data.loc[
            all_data["domain"] == domain,
            "word_count"
        ].values
    )

    cumulative = (
        np.arange(1, len(lengths) + 1)
        / len(lengths)
    )

    ax.plot(
        lengths,
        cumulative,
        label=domain,
        color=COLORS[domain],
        linewidth=2
    )

ax.set_xlim(0, upper)
ax.set_ylim(0, 1.02)

ax.set_title("Cumulative Distribution of Review Length")
ax.set_xlabel("Number of Words")
ax.set_ylabel("Cumulative Proportion")

ax.legend()
ax.grid(alpha=0.2)

save_figure("text_length_cdf.png")

print("\n全部数据统计与可视化完成！")