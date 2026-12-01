"""Matplotlib plotting helpers for ablation, ROC/PR curves, and confusion matrix."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def plot_ablation_comparison(df: pd.DataFrame, output_path: Path) -> None:
    """Grouped bar chart comparing LBP, HOG, and HOG+LBP across k=1,3,5."""
    k_vals = sorted(df["k"].unique())
    feat_order = ["LBP Only", "HOG Only", "HOG + LBP"]
    colors = {
        "LBP Only": "#cbd5e1",
        "HOG Only": "#64748b",
        "HOG + LBP": "#2563eb",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    x = np.arange(len(k_vals))
    width = 0.25

    for idx, feat in enumerate(feat_order):
        sub = df[df["feature_set"] == feat].sort_values("k")
        offset = (idx - 1) * width
        accs = sub["accuracy"].values * 100
        aucs = sub["macro_roc_auc"].values * 100

        b1 = ax1.bar(x + offset, accs, width, label=feat, color=colors[feat], edgecolor="#334155", linewidth=0.4)
        b2 = ax2.bar(x + offset, aucs, width, label=feat, color=colors[feat], edgecolor="#334155", linewidth=0.4)

        for bar, val in zip(b1, accs):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        for bar, val in zip(b2, aucs):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax1.set_title("Test Accuracy by Feature Set")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"k = {k}" for k in k_vals])
    ax1.set_ylim(0, 118)
    ax1.grid(axis="y", alpha=0.5)
    ax1.legend(loc="upper center", ncol=3, fontsize=8.5)

    ax2.set_title("Macro One-vs-Rest ROC-AUC")
    ax2.set_ylabel("Macro ROC-AUC (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"k = {k}" for k in k_vals])
    ax2.set_ylim(0, 118)
    ax2.grid(axis="y", alpha=0.5)
    ax2.legend(loc="upper center", ncol=3, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_roc_pr_curves(y_true: np.ndarray, y_probas: np.ndarray, k: int, output_path: Path) -> None:
    """Side-by-side 10-class One-vs-Rest ROC and Precision-Recall curves."""
    classes = np.unique(y_true)
    y_bin = label_binarize(y_true, classes=classes)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probas[:, i])
        roc_auc = auc(fpr, tpr)
        ax1.plot(fpr, tpr, lw=1.8, label=f"Class {cls} (AUC = {roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_probas[:, i])
        ap = average_precision_score(y_bin[:, i], y_probas[:, i])
        ax2.plot(rec, prec, lw=1.8, label=f"Class {cls} (AP = {ap:.3f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=1.2)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title(f"10-Class ROC Curves (HOG + LBP, k = {k})")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8, ncol=2)

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"10-Class Precision-Recall Curves (HOG + LBP, k = {k})")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, k: int, output_path: Path) -> None:
    """Standard 10x10 confusion matrix with raw counts."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = np.arange(10)
    ax.set_xticks(classes)
    ax.set_yticks(classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix (HOG + LBP, k = {k})")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8.5,
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")
