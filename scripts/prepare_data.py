import re
import html
import hashlib
import unicodedata
from pathlib import Path

import pandas as pd

# ==================== 基础配置 ====================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "sorted_data_acl"
OUTPUT_DIR = ROOT / "dataset"
REPORT_DIR = ROOT / "outputs" / "reports"

SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==================== 文本清洗 ====================

def clean_text(text):
    """清洗文本，保留原始语义信息。"""

    if not isinstance(text, str):
        return ""

    # 还原 HTML 转义字符
    text = html.unescape(text)

    # Unicode 字符规范化
    text = unicodedata.normalize("NFKC", text)

    # 删除无效控制字符
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
        "",
        text
    )

    # 合并换行符、制表符及连续空格
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def text_hash(text):
    """生成文本指纹，用于检测重复评论。"""

    normalized = clean_text(text).casefold()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# ==================== 原始数据解析 ====================

def extract_field(block, field):
    """提取指定标签中的内容。"""

    pattern = rf"<{field}>(.*?)</{field}>"

    match = re.search(
        pattern,
        block,
        flags=re.DOTALL | re.IGNORECASE
    )

    return match.group(1).strip() if match else ""


def read_reviews(path, domain, label=None):
    """读取原始 review 文件。"""

    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = path.read_text(encoding="latin-1")

    blocks = re.findall(
        r"<review>(.*?)</review>",
        content,
        flags=re.DOTALL | re.IGNORECASE
    )

    records = []
    invalid_count = 0

    for block in blocks:

        text = clean_text(
            extract_field(block, "review_text")
        )

        unique_id = extract_field(block, "unique_id")

        # 删除空文本
        if not text:
            invalid_count += 1
            continue

        record = {
            "text": text,
            "unique_id": unique_id,
            "domain": domain,
            "text_hash": text_hash(text)
        }

        # 仅对有标签数据读取评分
        if label is not None:

            try:
                rating = float(
                    extract_field(block, "rating")
                )
            except ValueError:
                invalid_count += 1
                continue

            # 检查评分是否合法
            if not 1 <= rating <= 5:
                invalid_count += 1
                continue

            # 正面评论应为4或5星
            if label == 1 and rating < 4:
                invalid_count += 1
                continue

            # 负面评论应为1或2星
            if label == 0 and rating > 2:
                invalid_count += 1
                continue

            record["label"] = label

        records.append(record)

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError(f"未读取到有效评论：{path}")

    print(
        f"{domain:12s} | "
        f"{path.name:18s} | "
        f"原始数量：{len(blocks):6d} | "
        f"有效数量：{len(df):6d} | "
        f"无效数量：{invalid_count:4d}"
    )

    return df


# ==================== 去重处理 ====================

def deduplicate(df, name):
    """根据文本指纹和评论ID删除重复记录。"""

    before = len(df)

    df = df.drop_duplicates(
        subset=["text_hash"]
    ).copy()

    # 仅对非空ID进行去重
    has_id = df["unique_id"].ne("")

    with_id = df[has_id].drop_duplicates(
        subset=["unique_id"]
    )

    without_id = df[~has_id]

    df = pd.concat(
        [with_id, without_id],
        ignore_index=True
    )

    print(
        f"{name}：去重前 {before} 条，"
        f"去重后 {len(df)} 条，"
        f"删除 {before - len(df)} 条"
    )

    return df


def remove_overlap(df, reference):
    """删除与参考数据集重复的评论。"""

    hashes = set(reference["text_hash"])

    ids = set(
        reference.loc[
            reference["unique_id"].ne(""),
            "unique_id"
        ]
    )

    mask = (
        ~df["text_hash"].isin(hashes)
        & ~df["unique_id"].isin(ids)
    )

    return df[mask].copy()


# ==================== 有标签数据加载 ====================

def load_labeled(domain):

    positive = read_reviews(
        RAW_DIR / domain / "positive.review",
        domain,
        label=1
    )

    negative = read_reviews(
        RAW_DIR / domain / "negative.review",
        domain,
        label=0
    )

    df = pd.concat(
        [positive, negative],
        ignore_index=True
    )

    # 删除相同文本或ID对应不同标签的冲突数据
    conflict_hashes = (
        df.groupby("text_hash")["label"]
        .nunique()
    )

    conflict_hashes = set(
        conflict_hashes[conflict_hashes > 1].index
    )

    valid_ids = df[df["unique_id"].ne("")]

    conflict_ids = (
        valid_ids.groupby("unique_id")["label"]
        .nunique()
    )

    conflict_ids = set(
        conflict_ids[conflict_ids > 1].index
    )

    df = df[
        ~df["text_hash"].isin(conflict_hashes)
        & ~df["unique_id"].isin(conflict_ids)
    ].copy()

    return deduplicate(df, domain)


# ==================== 均衡抽样 ====================

def balanced_sample(df, per_class):

    samples = []

    for label in [0, 1]:

        subset = df[df["label"] == label]

        if len(subset) < per_class:
            raise ValueError(
                f"标签 {label} 的有效样本不足："
                f"需要 {per_class} 条，"
                f"实际只有 {len(subset)} 条"
            )

        samples.append(
            subset.sample(
                n=per_class,
                random_state=SEED
            )
        )

    result = pd.concat(
        samples,
        ignore_index=True
    )

    return result.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)


# ==================== 数据保存 ====================

def save_dataset(df, filename, labeled=True):

    columns = ["text", "label"] if labeled else ["text"]

    path = OUTPUT_DIR / filename

    df[columns].to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    print(f"已保存：{filename}，共 {len(df)} 条")


# ==================== 数据泄漏检查 ====================

def check_overlap(name1, df1, name2, df2):

    hash_overlap = (
        set(df1["text_hash"])
        & set(df2["text_hash"])
    )

    ids1 = set(
        df1.loc[df1["unique_id"].ne(""), "unique_id"]
    )

    ids2 = set(
        df2.loc[df2["unique_id"].ne(""), "unique_id"]
    )

    id_overlap = ids1 & ids2

    print(
        f"{name1} / {name2}："
        f"重复文本 {len(hash_overlap)} 条，"
        f"重复ID {len(id_overlap)} 条"
    )

    if hash_overlap or id_overlap:
        raise ValueError("检测到数据集之间存在重复评论")


# ==================== 主程序 ====================

def main():

    print("=" * 65)
    print("Amazon 多领域评论数据预处理")
    print("=" * 65)

    # 1. 加载三个领域的有标签数据
    books = load_labeled("books")
    dvd = load_labeled("dvd")
    electronics = load_labeled("electronics")

    print("\n清洗后的标签分布：")

    for name, df in [
        ("Books", books),
        ("DVD", dvd),
        ("Electronics", electronics)
    ]:
        print(
            name,
            df["label"].value_counts().to_dict()
        )

    # 2. 划分 Books 训练集和测试集
    print("\n划分 Books 数据集")

    books_test = balanced_sample(
        books,
        per_class=200
    )

    books_remaining = remove_overlap(
        books,
        books_test
    )

    # 原始 Books 每类只有1000条。
    # 清洗去重后可能不足800条训练样本。
    available = min(
        int((books_remaining["label"] == 0).sum()),
        int((books_remaining["label"] == 1).sum()),
        800
    )

    if available < 800:
        print(
            f"警告：Books 清洗后样本不足，"
            f"训练集调整为 {available * 2} 条，"
            f"测试集仍保持400条。"
        )

    if available <= 0:
        raise ValueError("Books 训练数据不足")

    books_train = balanced_sample(
        books_remaining,
        per_class=available
    )

    # 3. 构建 DVD 测试集
    print("\n划分 DVD 测试集")

    dvd = remove_overlap(dvd, books)

    dvd_test = balanced_sample(
        dvd,
        per_class=300
    )

    # 4. 构建 Electronics 测试集
    print("\n划分 Electronics 测试集")

    electronics = remove_overlap(
        electronics,
        books
    )

    electronics = remove_overlap(
        electronics,
        dvd_test
    )

    electronics_test = balanced_sample(
        electronics,
        per_class=300
    )

    # 5. 加载 DVD 无标签数据
    print("\n构建 DVD 无标签领域适应集")

    dvd_unlabeled = read_reviews(
        RAW_DIR / "dvd" / "unlabeled.review",
        "dvd",
        label=None
    )

    dvd_unlabeled = deduplicate(
        dvd_unlabeled,
        "DVD Unlabeled"
    )

    # 排除与其他实验数据重复的评论
    for reference in [
        books_train,
        books_test,
        dvd_test,
        electronics_test
    ]:
        dvd_unlabeled = remove_overlap(
            dvd_unlabeled,
            reference
        )

    if len(dvd_unlabeled) < 1400:
        raise ValueError("DVD 无标签有效样本不足")

    dvd_unlabeled = dvd_unlabeled.sample(
        n=1400,
        random_state=SEED
    ).reset_index(drop=True)

    # 6. 汇总数据集
    datasets = {
        "books_train.csv": books_train,
        "books_test.csv": books_test,
        "dvd_unlabeled.csv": dvd_unlabeled,
        "dvd_test.csv": dvd_test,
        "electronics_test.csv": electronics_test
    }

    # 7. 检查任意两个数据集之间是否重复
    print("\n执行数据泄漏检查")

    names = list(datasets.keys())

    for i in range(len(names)):
        for j in range(i + 1, len(names)):

            check_overlap(
                names[i],
                datasets[names[i]],
                names[j],
                datasets[names[j]]
            )

    # 8. 保存 CSV 文件
    print("\n保存数据集")

    for name, df in datasets.items():

        save_dataset(
            df,
            name,
            labeled=("label" in df.columns)
        )

    # 9. 生成统计报告
    statistics = []

    for name, df in datasets.items():

        labeled = "label" in df.columns

        statistics.append({
            "dataset": name,
            "total": len(df),
            "positive": (
                int((df["label"] == 1).sum())
                if labeled else None
            ),
            "negative": (
                int((df["label"] == 0).sum())
                if labeled else None
            ),
            "unlabeled": (
                0 if labeled else len(df)
            )
        })

    stats_df = pd.DataFrame(statistics)

    stats_df.to_csv(
        REPORT_DIR / "dataset_statistics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print("最终数据集统计")
    print("=" * 65)

    print(stats_df.to_string(index=False))

    print("\n数据预处理完成！")
    print("所有数据集均已通过重复评论检查。")


if __name__ == "__main__":
    main()