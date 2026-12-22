import argparse
import json
import random
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def set_seed(seed: int) -> None:
    """固定随机种子，保证切分、初始化与训练过程可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    """动态填充情感分类数据集：仅预先分词截断，填充交由 DataCollator 处理。"""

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
def evaluate(model, dataloader: DataLoader, device: torch.device) -> dict:
    """在验证集上计算损失与分类评估指标。"""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_labels = []

    for batch in dataloader:
        labels = batch["labels"]
        batch_gpu = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch_gpu)

        batch_size = labels.size(0)
        total_loss += outputs.loss.item() * batch_size
        total_samples += batch_size

        preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())

    avg_loss = total_loss / max(total_samples, 1)
    metrics = {
        "val_loss": avg_loss,
        "val_accuracy": accuracy_score(all_labels, all_preds),
        "val_precision": precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "val_recall": recall_score(all_labels, all_preds, average="macro", zero_division=0),
        "val_f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "y_true": all_labels,
        "y_pred": all_preds,
    }
    return metrics


def save_training_curves(
    step_df: pd.DataFrame,
    epoch_df: pd.DataFrame,
    output_path: Path,
    title_prefix: str,
) -> None:
    """绘制训练损失曲线与验证集准确率/Macro-F1 曲线。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左图：Optimizer Step 训练损失曲线（附平滑曲线）
    ax1 = axes[0]
    ax1.plot(
        step_df["step"],
        step_df["train_loss"],
        color="#4472C4",
        alpha=0.35,
        linewidth=1.2,
        label="Step Loss",
    )
    window = min(15, max(3, len(step_df) // 15))
    smoothed = step_df["train_loss"].rolling(window=window, min_periods=1).mean()
    ax1.plot(
        step_df["step"],
        smoothed,
        color="#4472C4",
        linewidth=2.2,
        label=f"Moving Avg (w={window})",
    )
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Training Loss")
    ax1.set_title(f"{title_prefix} - Training Loss Curve")
    ax1.legend()
    ax1.grid(alpha=0.2)

    # 右图：Epoch 级别验证集准确率与 Macro-F1
    ax2 = axes[1]
    epochs = epoch_df["epoch"].values
    ax2.plot(
        epochs,
        epoch_df["val_accuracy"] * 100,
        marker="o",
        linewidth=2.2,
        color="#4472C4",
        label="Val Accuracy (%)",
    )
    ax2.plot(
        epochs,
        epoch_df["val_f1_macro"] * 100,
        marker="s",
        linewidth=2.2,
        linestyle="--",
        color="#ED7D31",
        label="Val Macro-F1 (%)",
    )
    for ep, acc in zip(epochs, epoch_df["val_accuracy"] * 100):
        ax2.annotate(
            f"{acc:.2f}%",
            (ep, acc),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
        )
    ax2.set_xticks(epochs)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ymin = max(0.0, float(min(epoch_df["val_accuracy"].min(), epoch_df["val_f1_macro"].min()) * 100) - 5.0)
    ax2.set_ylim(ymin, 101.0)
    ax2.set_title(f"{title_prefix} - Validation Metrics per Epoch")
    ax2.legend()
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def ensure_standard_model_files(output_dir: Path, source_model_dir: Path) -> list[str]:
    """确保保存目录包含标准 5 个 HuggingFace BERT 文件（含 vocab.txt）。"""
    vocab_target = output_dir / "vocab.txt"
    vocab_source = source_model_dir / "vocab.txt"
    if not vocab_target.exists() and vocab_source.exists():
        shutil.copy2(vocab_source, vocab_target)
    return sorted(p.name for p in output_dir.iterdir() if p.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="阶段一：BERT 源领域（Books）情感分类微调")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "experiment.json",
        help="实验配置文件路径",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="预训练模型目录（默认读取配置文件中的 model_path）",
    )
    parser.add_argument(
        "--output-model-dir",
        type=Path,
        default=ROOT / "models" / "bert_books_model",
        help="最佳微调模型保存目录",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="baseline",
        help="运行前缀，用于区分基线（baseline）与 DAPT 微调产物",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg["seed"])
    set_seed(seed)

    device = resolve_device(cfg.get("device", "auto"))
    model_path = args.model_path if args.model_path is not None else (ROOT / cfg["model_path"])
    output_model_dir = args.output_model_dir
    report_dir = ROOT / "outputs" / "reports"
    figure_dir = ROOT / "outputs" / "figures"

    output_model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    ft_cfg = cfg["fine_tuning"]
    tok_cfg = cfg["tokenizer"]
    data_cfg = cfg["data"]

    max_length = int(tok_cfg["max_length"])
    num_labels = int(ft_cfg["num_labels"])
    batch_size = int(ft_cfg["batch_size"])
    grad_accum_steps = int(ft_cfg["gradient_accumulation_steps"])
    epochs = int(ft_cfg["epochs"])
    learning_rate = float(ft_cfg["learning_rate"])
    weight_decay = float(ft_cfg["weight_decay"])
    warmup_ratio = float(ft_cfg["warmup_ratio"])
    validation_size = int(data_cfg["validation_size"])

    print("=" * 70)
    print(f"BERT 源领域微调实验 ({args.run_name})")
    print("=" * 70)
    print(f"运行设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"基础模型: {model_path}")
    print(f"输出目录: {output_model_dir}")
    print(
        f"核心超参数: epochs={epochs}, batch_size={batch_size}, "
        f"grad_accum={grad_accum_steps} (effective={batch_size * grad_accum_steps}), "
        f"lr={learning_rate}, max_length={max_length}, seed={seed}"
    )

    # 1. 读取 Books 训练集并进行分层切分
    train_csv = ROOT / data_cfg["books_train"]
    df = pd.read_csv(train_csv, keep_default_na=False)
    train_df, val_df = train_test_split(
        df,
        test_size=validation_size,
        stratify=df["label"],
        random_state=seed,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    print(
        f"\n数据划分完成: 训练集 {len(train_df)} 条 "
        f"(正样本 {(train_df['label'] == 1).sum()}, 负样本 {(train_df['label'] == 0).sum()}) | "
        f"验证集 {len(val_df)} 条 "
        f"(正样本 {(val_df['label'] == 1).sum()}, 负样本 {(val_df['label'] == 0).sum()})"
    )

    # 2. 加载分词器与动态填充 DataLoader
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_dataset = SentimentDataset(
        train_df["text"].tolist(), train_df["label"].tolist(), tokenizer, max_length
    )
    val_dataset = SentimentDataset(
        val_df["text"].tolist(), val_df["label"].tolist(), tokenizer, max_length
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collator,
    )

    # 3. 初始化模型、优化器与学习率调度器
    load_kwargs = {
        "num_labels": num_labels,
        "local_files_only": True,
    }
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            use_kernels=False,
            **load_kwargs,
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            **load_kwargs,
        )
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    model.to(device)

    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=learning_rate)

    steps_per_epoch = (len(train_loader) + grad_accum_steps - 1) // grad_accum_steps
    total_optimizer_steps = steps_per_epoch * epochs
    warmup_steps = int(total_optimizer_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )

    print(
        f"训练步数规划: 每轮 {len(train_loader)} micro-batches -> "
        f"{steps_per_epoch} optimizer steps | 总更新步数 {total_optimizer_steps} | 预热步数 {warmup_steps}\n"
    )

    # 4. 训练与每轮验证循环
    step_records = []
    epoch_records = []
    global_step = 0
    best_score = -1.0
    best_epoch = -1
    best_val_result = None
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        optimizer.zero_grad()

        running_epoch_loss = 0.0
        running_epoch_samples = 0
        accum_loss = 0.0
        accum_batches = 0

        for batch_idx, batch in enumerate(train_loader, start=1):
            batch_size_cur = batch["labels"].size(0)
            batch_gpu = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch_gpu)
            raw_loss = outputs.loss

            running_epoch_loss += raw_loss.item() * batch_size_cur
            running_epoch_samples += batch_size_cur
            accum_loss += raw_loss.item()
            accum_batches += 1

            # 按实际累积步数归一化（处理末尾不足 grad_accum_steps 的残余批）
            is_last_batch = batch_idx == len(train_loader)
            if is_last_batch and (len(train_loader) % grad_accum_steps != 0):
                denom = len(train_loader) % grad_accum_steps
            else:
                denom = grad_accum_steps

            (raw_loss / denom).backward()

            if (batch_idx % grad_accum_steps == 0) or is_last_batch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                step_loss = accum_loss / accum_batches
                current_lr = scheduler.get_last_lr()[0]
                step_records.append(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": step_loss,
                        "learning_rate": current_lr,
                    }
                )
                accum_loss = 0.0
                accum_batches = 0

        avg_train_loss = running_epoch_loss / max(running_epoch_samples, 1)
        val_res = evaluate(model, val_loader, device)
        epoch_sec = time.time() - epoch_start

        # 以验证集 Macro-F1 为主选优标准（样本严格 1:1 均衡时与 Accuracy 高度一致）
        is_best = val_res["val_f1_macro"] > best_score
        if is_best:
            best_score = val_res["val_f1_macro"]
            best_epoch = epoch
            best_val_result = val_res
            model.save_pretrained(output_model_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_model_dir)

        epoch_records.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": val_res["val_loss"],
                "val_accuracy": val_res["val_accuracy"],
                "val_precision": val_res["val_precision"],
                "val_recall": val_res["val_recall"],
                "val_f1_macro": val_res["val_f1_macro"],
                "epoch_seconds": epoch_sec,
                "is_best": is_best,
            }
        )

        best_mark = "  <-- Best" if is_best else ""
        print(
            f"Epoch {epoch}/{epochs} ({epoch_sec:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_res['val_loss']:.4f} | "
            f"Val Acc: {val_res['val_accuracy'] * 100:.2f}% | "
            f"Val Macro-F1: {val_res['val_f1_macro'] * 100:.2f}%{best_mark}"
        )

    total_time = time.time() - start_time
    saved_files = ensure_standard_model_files(output_model_dir, model_path)

    # 5. 保存损失记录、验证集指标、分类报告、训练曲线与汇总参数
    step_df = pd.DataFrame(step_records)
    epoch_df = pd.DataFrame(epoch_records)

    step_csv = report_dir / f"{args.run_name}_train_loss.csv"
    epoch_csv = report_dir / f"{args.run_name}_val_metrics.csv"
    val_report_txt = report_dir / f"{args.run_name}_val_classification_report.txt"
    summary_json = report_dir / f"{args.run_name}_training_summary.json"
    curve_png = figure_dir / f"{args.run_name}_training_curve.png"

    step_df.to_csv(step_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
    epoch_df.to_csv(epoch_csv, index=False, encoding="utf-8-sig", float_format="%.6f")

    cls_report = classification_report(
        best_val_result["y_true"],
        best_val_result["y_pred"],
        target_names=["Negative (0)", "Positive (1)"],
        digits=4,
    )
    val_report_txt.write_text(cls_report, encoding="utf-8")

    title_prefix = "Baseline BERT (Books)" if args.run_name == "baseline" else f"{args.run_name.upper()} BERT (Books)"
    save_training_curves(step_df, epoch_df, curve_png, title_prefix=title_prefix)

    summary = {
        "run_name": args.run_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seed": seed,
        "base_model_path": str(model_path),
        "saved_model_dir": str(output_model_dir),
        "saved_model_files": saved_files,
        "dataset_split": {
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "train_pos": int((train_df["label"] == 1).sum()),
            "train_neg": int((train_df["label"] == 0).sum()),
            "val_pos": int((val_df["label"] == 1).sum()),
            "val_neg": int((val_df["label"] == 0).sum()),
        },
        "hyperparameters": {
            "max_length": max_length,
            "padding": tok_cfg["padding"],
            "truncation": tok_cfg["truncation"],
            **ft_cfg,
            "effective_batch_size": batch_size * grad_accum_steps,
            "total_optimizer_steps": total_optimizer_steps,
            "warmup_steps": warmup_steps,
            "max_grad_norm": 1.0,
        },
        "best_epoch": best_epoch,
        "best_validation": {
            "val_loss": round(best_val_result["val_loss"], 6),
            "val_accuracy": round(best_val_result["val_accuracy"], 6),
            "val_precision": round(best_val_result["val_precision"], 6),
            "val_recall": round(best_val_result["val_recall"], 6),
            "val_f1_macro": round(best_val_result["val_f1_macro"], 6),
        },
        "total_training_seconds": round(total_time, 2),
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"最佳模型 (Epoch {best_epoch}) 验证集分类报告：")
    print("=" * 70)
    print(cls_report)
    print(f"总耗时: {total_time:.1f}s")
    print(f"模型已保存至: {output_model_dir} (文件: {', '.join(saved_files)})")
    print(f"训练曲线已保存至: {curve_png}")
    print(f"验证报告已保存至: {val_report_txt}")
    print(f"实验汇总已保存至: {summary_json}")


if __name__ == "__main__":
    main()
