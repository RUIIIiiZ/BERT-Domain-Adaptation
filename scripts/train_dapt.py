import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def set_seed(seed: int) -> None:
    """固定随机种子，确保动态掩码与继续预训练过程可复现。"""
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


class UnlabeledTextDataset(Dataset):
    """用于 MLM 领域继续预训练的无标签文本数据集（动态填充 + 动态掩码）。"""

    def __init__(self, texts: list[str], tokenizer, max_length: int):
        encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_special_tokens_mask=True,
        )
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.special_tokens_mask = encodings["special_tokens_mask"]
        self.token_type_ids = encodings.get("token_type_ids")

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict:
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "special_tokens_mask": self.special_tokens_mask[idx],
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = self.token_type_ids[idx]
        return item


def plot_mlm_curve(step_df: pd.DataFrame, epoch_df: pd.DataFrame, output_path: Path) -> None:
    """绘制 DAPT MLM 阶段训练损失与困惑度（Perplexity）变化曲线。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左图：Optimizer Step MLM 损失曲线
    ax1 = axes[0]
    ax1.plot(
        step_df["step"],
        step_df["mlm_loss"],
        color="#ED7D31",
        alpha=0.35,
        linewidth=1.2,
        label="Step MLM Loss",
    )
    window = min(15, max(3, len(step_df) // 15))
    smoothed = step_df["mlm_loss"].rolling(window=window, min_periods=1).mean()
    ax1.plot(
        step_df["step"],
        smoothed,
        color="#ED7D31",
        linewidth=2.2,
        label=f"Moving Avg (w={window})",
    )
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("MLM Cross-Entropy Loss")
    ax1.set_title("DAPT on DVD Unlabeled - MLM Training Loss")
    ax1.legend()
    ax1.grid(alpha=0.2)

    # 右图：Epoch 级平均损失与困惑度
    ax2 = axes[1]
    epochs = epoch_df["epoch"].values
    ppls = epoch_df["perplexity"].values
    ax2.plot(
        epochs,
        ppls,
        marker="o",
        linewidth=2.4,
        color="#4472C4",
        label="Pseudo-Perplexity (exp(Loss))",
    )
    for ep, ppl, loss in zip(epochs, ppls, epoch_df["mlm_loss"].values):
        ax2.annotate(
            f"PPL={ppl:.2f}\n(Loss={loss:.3f})",
            (ep, ppl),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )
    ax2.set_xticks(epochs)
    ax2.set_xlim(0.7, float(epochs.max()) + 0.3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Perplexity")
    ax2.set_ylim(max(0.0, float(ppls.min()) * 0.8), float(ppls.max()) * 1.18)
    ax2.set_title("DAPT on DVD Unlabeled - Epoch Perplexity")
    ax2.legend()
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def ensure_standard_model_files(output_dir: Path, source_model_dir: Path) -> list[str]:
    """确保保存目录包含完整标准文件（含 vocab.txt），并保留原预训练池化层权重以保证与基线微调公平对比。"""
    from safetensors.torch import load_file, save_file

    vocab_target = output_dir / "vocab.txt"
    vocab_source = source_model_dir / "vocab.txt"
    if not vocab_target.exists() and vocab_source.exists():
        shutil.copy2(vocab_source, vocab_target)

    # BertForMaskedLM 不包含 pooler 层，保存时会丢失 bert.pooler.dense.{weight,bias}；
    # 恢复原预训练池化层权重可确保下游序列分类微调时与 Baseline 严格控制变量。
    src_weights = source_model_dir / "model.safetensors"
    dst_weights = output_dir / "model.safetensors"
    if src_weights.exists() and dst_weights.exists():
        dst_tensors = load_file(str(dst_weights))
        src_tensors = load_file(str(src_weights))
        restored = []
        for key in ("bert.pooler.dense.weight", "bert.pooler.dense.bias"):
            if key not in dst_tensors and key in src_tensors:
                dst_tensors[key] = src_tensors[key]
                restored.append(key)
        if restored:
            save_file(dst_tensors, str(dst_weights))
            print(f"已保留原预训练池化层权重以便公平微调: {', '.join(restored)}")

    return sorted(p.name for p in output_dir.iterdir() if p.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="阶段三（前半）：DVD 无标签语料 MLM 领域自适应继续预训练")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "experiment.json",
        help="实验配置文件路径",
    )
    parser.add_argument(
        "--output-model-dir",
        type=Path,
        default=ROOT / "models" / "bert_dapt_dvd",
        help="领域继续预训练模型保存目录",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg["seed"])
    set_seed(seed)

    device = resolve_device(cfg.get("device", "auto"))
    base_model_path = ROOT / cfg["model_path"]
    output_model_dir = args.output_model_dir
    report_dir = ROOT / "outputs" / "reports"
    figure_dir = ROOT / "outputs" / "figures"

    output_model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    dapt_cfg = cfg["domain_adaptation"]
    tok_cfg = cfg["tokenizer"]
    data_cfg = cfg["data"]

    max_length = int(tok_cfg["max_length"])
    batch_size = int(dapt_cfg["batch_size"])
    grad_accum_steps = int(dapt_cfg["gradient_accumulation_steps"])
    epochs = int(dapt_cfg["epochs"])
    learning_rate = float(dapt_cfg["learning_rate"])
    mlm_probability = float(dapt_cfg["mlm_probability"])
    weight_decay = float(dapt_cfg["weight_decay"])
    warmup_ratio = float(dapt_cfg["warmup_ratio"])

    print("=" * 72)
    print("阶段三（1/2）：BERT 领域自适应继续预训练（DAPT - MLM on DVD Unlabeled）")
    print("=" * 72)
    print(f"运行设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"基础模型: {base_model_path}")
    print(f"输出目录: {output_model_dir}")
    print(
        f"核心超参数: epochs={epochs}, batch_size={batch_size}, "
        f"grad_accum={grad_accum_steps} (effective={batch_size * grad_accum_steps}), "
        f"lr={learning_rate}, mlm_prob={mlm_probability}, max_length={max_length}, seed={seed}"
    )

    # 1. 加载 DVD 无标签语料
    unlabeled_csv = ROOT / data_cfg["dvd_unlabeled"]
    df = pd.read_csv(unlabeled_csv, keep_default_na=False)
    texts = df["text"].tolist()
    print(f"\n无标签语料加载完成: {unlabeled_csv.name} 共 {len(texts)} 条评论")

    # 2. 分词器与动态掩码 Collator
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    dataset = UnlabeledTextDataset(texts, tokenizer, max_length=max_length)
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )

    # 3. 加载 MLM 模型（关闭远程 kernels，纯本地 CUDA 运行）
    try:
        model = AutoModelForMaskedLM.from_pretrained(
            base_model_path,
            local_files_only=True,
            use_kernels=False,
        )
    except TypeError:
        model = AutoModelForMaskedLM.from_pretrained(
            base_model_path,
            local_files_only=True,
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

    steps_per_epoch = (len(dataloader) + grad_accum_steps - 1) // grad_accum_steps
    total_optimizer_steps = steps_per_epoch * epochs
    warmup_steps = int(total_optimizer_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )

    print(
        f"训练步数规划: 每轮 {len(dataloader)} micro-batches -> "
        f"{steps_per_epoch} optimizer steps | 总更新步数 {total_optimizer_steps} | 预热步数 {warmup_steps}\n"
    )

    # 4. 执行 3 轮 MLM 继续预训练
    step_records = []
    epoch_records = []
    global_step = 0
    skipped_unmasked_batches = 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        optimizer.zero_grad()

        epoch_token_loss_sum = 0.0
        epoch_masked_tokens = 0
        accum_loss_sum = 0.0
        accum_valid_batches = 0

        for batch_idx, batch in enumerate(dataloader, start=1):
            is_last_batch = batch_idx == len(dataloader)
            masked_count = int((batch["labels"] != -100).sum().item())

            if masked_count > 0:
                batch_gpu = {
                    k: v.to(device)
                    for k, v in batch.items()
                    if k != "special_tokens_mask"
                }
                outputs = model(**batch_gpu)
                loss = outputs.loss

                epoch_token_loss_sum += loss.item() * masked_count
                epoch_masked_tokens += masked_count
                accum_loss_sum += loss.item()
                accum_valid_batches += 1

                if is_last_batch and (len(dataloader) % grad_accum_steps != 0):
                    denom = len(dataloader) % grad_accum_steps
                else:
                    denom = grad_accum_steps

                (loss / denom).backward()
            else:
                skipped_unmasked_batches += 1

            if ((batch_idx % grad_accum_steps == 0) or is_last_batch) and accum_valid_batches > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                step_loss = accum_loss_sum / accum_valid_batches
                current_lr = scheduler.get_last_lr()[0]
                step_records.append(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "mlm_loss": step_loss,
                        "learning_rate": current_lr,
                    }
                )
                accum_loss_sum = 0.0
                accum_valid_batches = 0

        avg_epoch_loss = epoch_token_loss_sum / max(epoch_masked_tokens, 1)
        perplexity = math.exp(min(avg_epoch_loss, 20.0))
        epoch_sec = time.time() - epoch_start

        epoch_records.append(
            {
                "epoch": epoch,
                "mlm_loss": avg_epoch_loss,
                "perplexity": perplexity,
                "masked_tokens": epoch_masked_tokens,
                "epoch_seconds": epoch_sec,
            }
        )
        print(
            f"Epoch {epoch}/{epochs} ({epoch_sec:.1f}s) | "
            f"MLM Loss: {avg_epoch_loss:.4f} | "
            f"Perplexity: {perplexity:.2f} | "
            f"Masked Tokens: {epoch_masked_tokens:,}"
        )

    total_time = time.time() - start_time

    # 5. 保存领域适应后的模型权重（微调阶段加载 AutoModelForSequenceClassification 时会自动复用 BERT 编码器权重并丢弃 MLM 头）
    model.save_pretrained(output_model_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_model_dir)
    saved_files = ensure_standard_model_files(output_model_dir, base_model_path)

    step_df = pd.DataFrame(step_records)
    epoch_df = pd.DataFrame(epoch_records)

    step_csv = report_dir / "dapt_mlm_loss.csv"
    epoch_csv = report_dir / "dapt_mlm_epoch_metrics.csv"
    summary_json = report_dir / "dapt_mlm_summary.json"
    curve_png = figure_dir / "dapt_mlm_loss_curve.png"

    step_df.to_csv(step_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
    epoch_df.to_csv(epoch_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
    plot_mlm_curve(step_df, epoch_df, curve_png)

    summary = {
        "stage": "DAPT_MLM",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seed": seed,
        "base_model_path": str(base_model_path),
        "saved_model_dir": str(output_model_dir),
        "saved_model_files": saved_files,
        "unlabeled_samples": len(texts),
        "skipped_unmasked_batches": skipped_unmasked_batches,
        "hyperparameters": {
            "max_length": max_length,
            "padding": tok_cfg["padding"],
            "truncation": tok_cfg["truncation"],
            **dapt_cfg,
            "effective_batch_size": batch_size * grad_accum_steps,
            "total_optimizer_steps": total_optimizer_steps,
            "warmup_steps": warmup_steps,
            "max_grad_norm": 1.0,
        },
        "epochs": epoch_records,
        "total_training_seconds": round(total_time, 2),
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"DAPT MLM 继续预训练完成，总耗时: {total_time:.1f}s")
    print(f"DAPT 模型已保存至: {output_model_dir} (文件: {', '.join(saved_files)})")
    print(f"MLM 曲线图已保存至: {curve_png}")
    print(f"MLM 汇总已保存至: {summary_json}")


if __name__ == "__main__":
    main()
