"""Centralized Evaluation Module for Chinese Chengyu Disambiguation.

Provides standardized metric computation (Precision, Recall, F1-score, Confusion Matrix,
ROC-AUC, and Per-Class breakdown) to ensure uniform, unbiased benchmarking across:
1. Classical TF-IDF + Logistic Regression
2. Classical TF-IDF + Support Vector Classifier (RBF)
3. Deep Learning BERT Sequence Classifier
4. Zero-shot LLM Benchmark
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tabulate import tabulate

logger = logging.getLogger("chengyu_disambiguation.evaluate")


def compute_classification_metrics(
    y_true: Union[Sequence[int], np.ndarray],
    y_pred: Union[Sequence[int], np.ndarray],
    y_prob: Optional[Union[Sequence[float], np.ndarray]] = None,
    target_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute standardized classification metrics for model evaluation.

    Args:
        y_true: Ground truth binary labels (0 = literal, 1 = idiomatic).
        y_pred: Predicted binary labels (0 or 1).
        y_prob: Optional predicted probabilities for positive class (1 / idiomatic)
            or 2D probability distribution array of shape (N, 2).
        target_names: Class display names. Defaults to ['literal', 'idiomatic'].

    Returns:
        Dict[str, Any]: Comprehensive metrics dictionary containing:
            - accuracy: Overall classification accuracy
            - precision_macro: Macro-averaged precision
            - recall_macro: Macro-averaged recall
            - f1_macro: Macro-averaged F1 score
            - precision_binary: Positive class precision
            - recall_binary: Positive class recall
            - f1_binary: Positive class F1 score
            - roc_auc: Area under ROC curve (if y_prob provided)
            - confusion_matrix: 2x2 ndarray [[TN, FP], [FN, TP]]
            - confusion_breakdown: Dict of TN, FP, FN, TP counts
            - classification_report: Full sklearn text report
            - per_class: Dict with per-class metrics
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    if target_names is None:
        target_names = ["literal", "idiomatic"]

    # Compute core summary metrics
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_macro = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1_mac = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    prec_bin = float(precision_score(y_true_arr, y_pred_arr, average="binary", pos_label=1, zero_division=0))
    rec_bin = float(recall_score(y_true_arr, y_pred_arr, average="binary", pos_label=1, zero_division=0))
    f1_bin = float(f1_score(y_true_arr, y_pred_arr, average="binary", pos_label=1, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Per-class metrics
    prec_per_class = precision_score(y_true_arr, y_pred_arr, average=None, labels=[0, 1], zero_division=0)
    rec_per_class = recall_score(y_true_arr, y_pred_arr, average=None, labels=[0, 1], zero_division=0)
    f1_per_class = f1_score(y_true_arr, y_pred_arr, average=None, labels=[0, 1], zero_division=0)

    # Optional ROC-AUC
    auc_score: Optional[float] = None
    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob)
        if y_prob_arr.ndim == 2 and y_prob_arr.shape[1] == 2:
            y_prob_pos = y_prob_arr[:, 1]
        else:
            y_prob_pos = y_prob_arr

        try:
            auc_score = float(roc_auc_score(y_true_arr, y_prob_pos))
        except ValueError as err:
            logger.warning(f"Could not compute ROC-AUC: {err}")
            auc_score = None

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1],
        target_names=target_names,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_mac,
        "precision_binary": prec_bin,
        "recall_binary": rec_bin,
        "f1_binary": f1_bin,
        "roc_auc": auc_score,
        "confusion_matrix": cm,
        "confusion_breakdown": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
        "per_class": {
            target_names[0]: {
                "precision": float(prec_per_class[0]),
                "recall": float(rec_per_class[0]),
                "f1": float(f1_per_class[0]),
                "support": int(tn + fp),
            },
            target_names[1]: {
                "precision": float(prec_per_class[1]),
                "recall": float(rec_per_class[1]),
                "f1": float(f1_per_class[1]),
                "support": int(fn + tp),
            },
        },
        "classification_report": report,
        "total_samples": len(y_true_arr),
    }


def print_evaluation_summary(metrics: Dict[str, Any], model_name: str = "Model") -> None:
    """Print a visually structured evaluation summary to stdout.

    Args:
        metrics: Dictionary returned by compute_classification_metrics.
        model_name: Label identifier for the evaluated model.
    """
    separator = "=" * 68
    print(f"\n{separator}")
    print(f" EVALUATION REPORT: {model_name.upper()}")
    print(separator)

    # Core Metrics
    summary_data = [
        ["Accuracy", f"{metrics['accuracy']:.4f}"],
        ["Macro F1-Score", f"{metrics['f1_macro']:.4f}"],
        ["Macro Precision", f"{metrics['precision_macro']:.4f}"],
        ["Macro Recall", f"{metrics['recall_macro']:.4f}"],
        ["Binary F1 (Idiomatic)", f"{metrics['f1_binary']:.4f}"],
        ["ROC-AUC", f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"],
    ]
    print(tabulate(summary_data, headers=["Metric", "Score"], tablefmt="simple"))

    # Confusion Matrix
    cm = metrics["confusion_matrix"]
    cm_data = [
        ["Actual Literal (0)", f"TN={cm[0, 0]}", f"FP={cm[0, 1]}"],
        ["Actual Idiomatic (1)", f"FN={cm[1, 0]}", f"TP={cm[1, 1]}"],
    ]
    print("\nConfusion Matrix:")
    print(
        tabulate(
            cm_data,
            headers=["Ground Truth", "Pred Literal (0)", "Pred Idiomatic (1)"],
            tablefmt="grid",
        )
    )

    print("\nDetailed Classification Report:")
    print(metrics["classification_report"])
    print(f"{separator}\n")


def build_benchmark_comparison_table(
    all_results: Dict[str, Dict[str, Any]],
    table_format: str = "github",
) -> str:
    """Generate a side-by-side comparison table of all evaluated models.

    Args:
        all_results: Mapping from model name to its metrics dictionary.
        table_format: Tabulate output format (e.g. 'github', 'grid', 'latex').

    Returns:
        str: Formatted tabular string ready for display or markdown report.
    """
    headers = [
        "Model Architecture",
        "Accuracy",
        "Macro F1",
        "Macro Prec",
        "Macro Rec",
        "Idiomatic F1",
        "ROC-AUC",
    ]
    rows = []

    for name, m in all_results.items():
        auc_str = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A"
        rows.append(
            [
                name,
                f"{m['accuracy']:.4f}",
                f"{m['f1_macro']:.4f}",
                f"{m['precision_macro']:.4f}",
                f"{m['recall_macro']:.4f}",
                f"{m['f1_binary']:.4f}",
                auc_str,
            ]
        )

    return tabulate(rows, headers=headers, tablefmt=table_format)
