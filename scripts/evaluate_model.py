import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

DOMAIN_COLORS = {
    "Books": "#4472C4",
    "DVD": "#ED7D31",
    "Electronics": "#70AD47",
}


def resolve_device(device_cfg: str) -> torch.device:
    """根据配置自动选择运行设备。"""
    if device_cfg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        return torch.device("cpu")
    return torch.device(device_cfg)


class SentimentDataset(Dataset):
    """动态填充测试数据集。"""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int):
        encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.token_type_ids = encodings.get("token_type_ids")
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = self.token_type_ids[idx]
        return item


@torch.no_grad()
def evaluate_dataset(model, dataloader: DataLoader, device: torch.device) -> dict:
    """在指定测试集上执行前向推理并计算全部评估指标。"""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_labels = []
    all_probs_pos = []

    for batch in dataloader:
        labels = batch["labels"]
        batch_gpu = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch_gpu)

        batch_size = labels.size(0)
        total_loss += outputs.loss.item() * batch_size
        total_samples += batch_size

        probs = torch.softmax(outputs.logits, dim=-1)
        preds = torch.argmax(probs, dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())
        all_probs_pos.extend(probs[:, 1].cpu().tolist())

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    neg_f1 = f1_score(all_labels, all_preds, pos_label=0, zero_division=0)
    pos_f1 = f1_score(all_labels, all_preds, pos_label=1, zero_division=0)

    return {
        "samples": total_samples,
        "loss": total_loss / max(total_samples, 1),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision_macro": precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "recall_macro": recall_score(all_labels, all_preds, average="macro", zero_division=0),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "neg_f1": neg_f1,
        "pos_f1": pos_f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm,
        "y_true": all_labels,
        "y_pred": all_preds,
        "probs_pos": all_probs_pos,
    }


def plot_cross_domain_performance(
    metrics_df: pd.DataFrame,
    output_path: Path,
    title_prefix: str,
) -> None:
    """绘制三领域 Accuracy 与 Macro-F1 柱状对比图。"""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    labels = [
        f"{row['dataset']}\n({row['eval_type']})"
        for _, row in metrics_df.iterrows()
    ]
    x = np.arange(len(labels))
    width = 0.34

    acc_vals = metrics_df["accuracy"].values * 100
    f1_vals = metrics_df["f1_macro"].values * 100

    bars1 = ax.bar(
        x - width / 2,
        acc_vals,
        width,
        color="#4472C4",
        label="Accuracy (%)",
        edgecolor="white",
    )
    bars2 = ax.bar(
        x + width / 2,
        f1_vals,
        width,
        color="#ED7D31",
        label="Macro-F1 (%)",
        edgecolor="white",
    )

    for bar in bars1:
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}%",
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}%",
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=9.5,
        )

    # 标注源领域基准虚线，直观展示跨领域偏移幅度
    source_acc = acc_vals[0]
    ax.axhline(source_acc, color="#4472C4", linestyle="--", alpha=0.45, linewidth=1.2)

    ymin = max(0.0, float(min(acc_vals.min(), f1_vals.min())) - 12.0)
    ax.set_ylim(ymin, 102.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Score (%)")
    ax.set_title(f"{title_prefix} - In-Domain vs. Cross-Domain Performance")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_confusion_matrices(
    results_by_domain: list[tuple[str, str, dict]],
    output_path: Path,
    title_prefix: str,
) -> None:
    """绘制三个测试集的混淆矩阵子图。"""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    class_names = ["Neg (0)", "Pos (1)"]

    for ax, (dataset_name, domain, res) in zip(axes, results_by_domain):
        cm = res["confusion_matrix"]
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"{dataset_name}\nAcc: {res['accuracy'] * 100:.2f}% | F1: {res['f1_macro'] * 100:.2f}%",
            fontsize=10.5,
            pad=8,
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted Label")
        if ax is axes[0]:
            ax.set_ylabel("True Label")

        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = cm_norm[i, j] * 100
                text_color = "white" if cm_norm[i, j] > 0.55 else "#1a1a1a"
                ax.text(
                    j,
                    i,
                    f"{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10,
                    fontweight="bold",
                )

        # 恢复四周边框使热力图边界更清晰
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#cccccc")

    fig.suptitle(f"{title_prefix} - Confusion Matrices across Domains", fontsize=12.5, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="阶段二：BERT 跨领域情感分类统一测试评估")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "experiment.json",
        help="实验配置文件路径",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=ROOT / "models" / "bert_books_model",
        help="待评估的已微调模型目录",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="baseline",
        help="实验名称前缀（baseline / dapt）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="推理批大小",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = resolve_device(cfg.get("device", "auto"))
    max_length = int(cfg["tokenizer"]["max_length"])
    data_cfg = cfg["data"]

    report_dir = ROOT / "outputs" / "reports"
    figure_dir = ROOT / "outputs" / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"BERT 跨领域情感分类测试评估 ({args.run_name})")
    print("=" * 72)
    print(f"运行设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"评估模型: {args.model_path}")
    print(f"最大序列长度: {max_length} | 推理批大小: {args.batch_size}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_path,
            local_files_only=True,
            use_kernels=False,
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_path,
            local_files_only=True,
        )
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    model.to(device)
    model.eval()

    test_specs = [
        ("Books Test", "Books", "In-Domain", ROOT / data_cfg["books_test"]),
        ("DVD Test", "DVD", "Target Cross-Domain", ROOT / data_cfg["dvd_test"]),
        ("Electronics Test", "Electronics", "External Cross-Domain", ROOT / data_cfg["electronics_test"]),
    ]

    start_time = time.time()
    rows = []
    report_blocks = []
    results_for_plot = []
    summary_domains = {}

    source_acc = None
    source_f1 = None

    for dataset_name, domain, eval_type, csv_path in test_specs:
        df = pd.read_csv(csv_path, keep_default_na=False)
        ds = SentimentDataset(df["text"].tolist(), df["label"].tolist(), tokenizer, max_length)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

        res = evaluate_dataset(model, loader, device)
        results_for_plot.append((dataset_name, domain, res))

        if source_acc is None:
            source_acc = res["accuracy"]
            source_f1 = res["f1_macro"]

        acc_delta = res["accuracy"] - source_acc
        f1_delta = res["f1_macro"] - source_f1

        rows.append(
            {
                "run_name": args.run_name,
                "dataset": dataset_name,
                "domain": domain,
                "eval_type": eval_type,
                "samples": res["samples"],
                "loss": res["loss"],
                "accuracy": res["accuracy"],
                "precision_macro": res["precision_macro"],
                "recall_macro": res["recall_macro"],
                "f1_macro": res["f1_macro"],
                "neg_f1": res["neg_f1"],
                "pos_f1": res["pos_f1"],
                "acc_delta_vs_books": acc_delta,
                "f1_delta_vs_books": f1_delta,
                "tn": res["tn"],
                "fp": res["fp"],
                "fn": res["fn"],
                "tp": res["tp"],
            }
        )

        cls_text = classification_report(
            res["y_true"],
            res["y_pred"],
            target_names=["Negative (0)", "Positive (1)"],
            digits=4,
        )
        block = (
            f"{'=' * 70}\n"
            f"{dataset_name} ({eval_type}, N={res['samples']})\n"
            f"Loss: {res['loss']:.4f} | Accuracy: {res['accuracy'] * 100:.2f}% "
            f"(Δ vs Books: {acc_delta * 100:+.2f} pp) | "
            f"Macro-F1: {res['f1_macro'] * 100:.2f}% (Δ vs Books: {f1_delta * 100:+.2f} pp)\n"
            f"Confusion Matrix [TN={res['tn']}, FP={res['fp']}, FN={res['fn']}, TP={res['tp']}]\n"
            f"{'-' * 70}\n"
            f"{cls_text}"
        )
        report_blocks.append(block)
        print("\n" + block)

        summary_domains[domain.lower()] = {
            "dataset": dataset_name,
            "eval_type": eval_type,
            "samples": res["samples"],
            "loss": round(res["loss"], 6),
            "accuracy": round(res["accuracy"], 6),
            "precision_macro": round(res["precision_macro"], 6),
            "recall_macro": round(res["recall_macro"], 6),
            "f1_macro": round(res["f1_macro"], 6),
            "neg_f1": round(res["neg_f1"], 6),
            "pos_f1": round(res["pos_f1"], 6),
            "acc_delta_vs_books": round(acc_delta, 6),
            "f1_delta_vs_books": round(f1_delta, 6),
            "confusion_matrix": {"tn": res["tn"], "fp": res["fp"], "fn": res["fn"], "tp": res["tp"]},
        }

    total_time = time.time() - start_time

    metrics_df = pd.DataFrame(rows)
    metrics_csv = report_dir / f"{args.run_name}_test_metrics.csv"
    reports_txt = report_dir / f"{args.run_name}_test_classification_reports.txt"
    summary_json = report_dir / f"{args.run_name}_test_summary.json"
    perf_png = figure_dir / f"{args.run_name}_cross_domain_performance.png"
    cm_png = figure_dir / f"{args.run_name}_confusion_matrices.png"

    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
    reports_txt.write_text("\n".join(report_blocks), encoding="utf-8")

    summary = {
        "run_name": args.run_name,
        "model_path": str(args.model_path),
        "device": str(device),
        "max_length": max_length,
        "evaluation_seconds": round(total_time, 2),
        "domains": summary_domains,
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    title_prefix = "Baseline BERT (Trained on Books)" if args.run_name == "baseline" else f"{args.run_name.upper()} BERT"
    plot_cross_domain_performance(metrics_df, perf_png, title_prefix=title_prefix)
    plot_confusion_matrices(results_for_plot, cm_png, title_prefix=title_prefix)

    print("=" * 72)
    print(f"评估完成，总耗时: {total_time:.1f}s")
    print(f"指标汇总表: {metrics_csv}")
    print(f"分类报告: {reports_txt}")
    print(f"跨领域对比图: {perf_png}")
    print(f"混淆矩阵图: {cm_png}")


if __name__ == "__main__":
    main()
