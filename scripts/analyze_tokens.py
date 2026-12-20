from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset"
MODEL_PATH = ROOT / "models" / "bert-base-uncased"
REPORT_DIR = ROOT / "outputs" / "reports"
FIGURE_DIR = ROOT / "outputs" / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

FILES = {
    "Books Train": "books_train.csv",
    "Books Test": "books_test.csv",
    "DVD Unlabeled": "dvd_unlabeled.csv",
    "DVD Test": "dvd_test.csv",
    "Electronics Test": "electronics_test.csv"
}

MAX_LENGTHS = [64, 128, 256, 512]

statistics = []
all_lengths = {}

print("=" * 70)
print("BERT Token 长度统计")
print("=" * 70)

for name, filename in FILES.items():

    df = pd.read_csv(
        DATA_DIR / filename,
        keep_default_na=False
    )

    texts = df["text"].tolist()
    lengths = []

    # 分批进行分词，避免占用过多内存
    for start in range(0, len(texts), 128):

        batch = texts[start:start + 128]

        encoded = tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_length=True,
            verbose=False
        )

        lengths.extend(encoded["length"])

    lengths = np.asarray(lengths)
    all_lengths[name] = lengths

    row = {
        "dataset": name,
        "samples": len(lengths),
        "mean_tokens": lengths.mean(),
        "std_tokens": lengths.std(),
        "min_tokens": lengths.min(),
        "median_tokens": np.median(lengths),
        "max_tokens": lengths.max(),
        "p90_tokens": np.percentile(lengths, 90),
        "p95_tokens": np.percentile(lengths, 95),
        "p99_tokens": np.percentile(lengths, 99)
    }

    print(f"\n{name}")
    print(f"样本数量：{len(lengths)}")
    print(f"平均 Token 数：{lengths.mean():.2f}")
    print(f"最大 Token 数：{lengths.max()}")

    for max_len in MAX_LENGTHS:

        rate = (lengths > max_len).mean() * 100

        row[f"truncation_{max_len}_pct"] = rate

        print(
            f"Max Length = {max_len:3d} | "
            f"截断比例 = {rate:.2f}%"
        )

    statistics.append(row)

# 保存统计结果
stats_df = pd.DataFrame(statistics)

stats_df.to_csv(
    REPORT_DIR / "token_length_statistics.csv",
    index=False,
    encoding="utf-8-sig",
    float_format="%.4f"
)

# ==================== Token 长度累计分布 ====================

plt.figure(figsize=(10, 6))

for name, lengths in all_lengths.items():

    sorted_lengths = np.sort(lengths)

    cumulative = (
        np.arange(1, len(lengths) + 1)
        / len(lengths)
    )

    plt.plot(
        sorted_lengths,
        cumulative,
        linewidth=2,
        label=name
    )

for max_len in [128, 256, 512]:

    plt.axvline(
        max_len,
        linestyle="--",
        color="gray",
        alpha=0.6
    )

plt.xlim(0, 600)
plt.ylim(0, 1.02)

plt.xlabel("Number of BERT Tokens")
plt.ylabel("Cumulative Proportion")
plt.title("BERT Token Length Distribution")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "token_length_cdf.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================== 截断比例对比 ====================

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(FILES))
width = 0.18

for i, max_len in enumerate(MAX_LENGTHS):

    rates = stats_df[
        f"truncation_{max_len}_pct"
    ].values

    ax.bar(
        x + (i - 1.5) * width,
        rates,
        width,
        label=f"Max Length = {max_len}"
    )

ax.set_xticks(x)
ax.set_xticklabels(list(FILES.keys()), rotation=10)

ax.set_ylabel("Truncation Rate (%)")
ax.set_title("Truncation Rate under Different Sequence Lengths")

ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "token_truncation_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n" + "=" * 70)
print(stats_df.round(2).to_string(index=False))
print("=" * 70)

print("\nToken 长度统计完成！")