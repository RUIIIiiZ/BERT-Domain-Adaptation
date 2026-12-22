import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs" / "reports"
FIGURE_DIR = ROOT / "outputs" / "figures"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def plot_comparison(comp_df: pd.DataFrame, output_path: Path) -> None:
    """绘制 Baseline vs DAPT 在三个测试集上的 Accuracy 与 Macro-F1 对比图。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    labels = [
        f"{row['dataset']}\n({row['eval_type']})"
        for _, row in comp_df.iterrows()
    ]
    x = np.arange(len(labels))
    width = 0.34

    configs = [
        ("accuracy", "Accuracy (%)", axes[0]),
        ("f1_macro", "Macro-F1 (%)", axes[1]),
    ]

    for metric_key, ylabel, ax in configs:
        base_vals = comp_df[f"baseline_{metric_key}"].values * 100
        dapt_vals = comp_df[f"dapt_{metric_key}"].values * 100
        gains = dapt_vals - base_vals

        bars_base = ax.bar(
            x - width / 2,
            base_vals,
            width,
            color="#4472C4",
            label="Baseline (Books Fine-Tuning)",
            edgecolor="white",
        )
        bars_dapt = ax.bar(
            x + width / 2,
            dapt_vals,
            width,
            color="#ED7D31",
            label="DAPT (DVD MLM + Books Fine-Tuning)",
            edgecolor="white",
        )

        for bar in bars_base:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                (bar.get_x() + bar.get_width() / 2, h),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=9,
            )

        for bar, gain in zip(bars_dapt, gains):
            h = bar.get_height()
            gain_color = "#2E7D32" if gain > 0 else ("#C62828" if gain < 0 else "#555555")
            ax.annotate(
                f"{h:.2f}%\n({gain:+.2f} pp)",
                (bar.get_x() + bar.get_width() / 2, h),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8.8,
                fontweight="bold",
                color=gain_color,
            )

        ymin = max(0.0, float(min(base_vals.min(), dapt_vals.min())) - 10.0)
        ymax = min(103.5, float(max(base_vals.max(), dapt_vals.max())) + 7.5)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Baseline vs. DAPT - {ylabel.replace(' (%)', '')}")
        ax.legend(loc="upper right", fontsize=8.8)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Cross-Domain Sentiment Analysis: Baseline BERT vs. DAPT BERT (DVD Unlabeled MLM)",
        fontsize=12.5,
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def main() -> None:
    base_df = pd.read_csv(REPORT_DIR / "baseline_test_metrics.csv")
    dapt_df = pd.read_csv(REPORT_DIR / "dapt_test_metrics.csv")

    merged = pd.merge(
        base_df,
        dapt_df,
        on=["dataset", "domain", "eval_type", "samples"],
        suffixes=("_base", "_dapt"),
    )

    comp_rows = []
    for _, r in merged.iterrows():
        comp_rows.append(
            {
                "dataset": r["dataset"],
                "domain": r["domain"],
                "eval_type": r["eval_type"],
                "samples": int(r["samples"]),
                "baseline_loss": r["loss_base"],
                "dapt_loss": r["loss_dapt"],
                "baseline_accuracy": r["accuracy_base"],
                "dapt_accuracy": r["accuracy_dapt"],
                "accuracy_gain_pp": (r["accuracy_dapt"] - r["accuracy_base"]) * 100,
                "baseline_f1_macro": r["f1_macro_base"],
                "dapt_f1_macro": r["f1_macro_dapt"],
                "f1_macro_gain_pp": (r["f1_macro_dapt"] - r["f1_macro_base"]) * 100,
                "baseline_precision": r["precision_macro_base"],
                "dapt_precision": r["precision_macro_dapt"],
                "baseline_recall": r["recall_macro_base"],
                "dapt_recall": r["recall_macro_dapt"],
                "baseline_fp": int(r["fp_base"]),
                "dapt_fp": int(r["fp_dapt"]),
                "baseline_fn": int(r["fn_base"]),
                "dapt_fn": int(r["fn_dapt"]),
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    out_csv = REPORT_DIR / "baseline_vs_dapt_comparison.csv"
    out_png = FIGURE_DIR / "baseline_vs_dapt_comparison.png"
    out_json = REPORT_DIR / "baseline_vs_dapt_comparison.json"

    comp_df.to_csv(out_csv, index=False, encoding="utf-8-sig", float_format="%.6f")
    plot_comparison(comp_df, out_png)

    out_json.write_text(
        json.dumps(comp_rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 80)
    print("Baseline vs. DAPT 三领域最终对比汇总")
    print("=" * 80)
    for r in comp_rows:
        print(
            f"{r['dataset']:17s} | "
            f"Acc: {r['baseline_accuracy']*100:6.2f}% -> {r['dapt_accuracy']*100:6.2f}% ({r['accuracy_gain_pp']:+6.2f} pp) | "
            f"F1: {r['baseline_f1_macro']*100:6.2f}% -> {r['dapt_f1_macro']*100:6.2f}% ({r['f1_macro_gain_pp']:+6.2f} pp) | "
            f"Loss: {r['baseline_loss']:.4f} -> {r['dapt_loss']:.4f}"
        )
    print("=" * 80)
    print(f"对比表已保存至: {out_csv}")
    print(f"对比图已保存至: {out_png}")


if __name__ == "__main__":
    main()
