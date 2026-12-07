"""Centralized Evaluation, Statistical Testing, and LaTeX Reporting Module.

Provides uniform benchmarking across all four paper architectures:
1. TF-IDF (char n-grams) + Logistic Regression (L2)
2. TF-IDF (char n-grams) + Linear SVM (Hinge Loss)
3. Fine-tuned Chinese BERT (bert-base-chinese)
4. Zero-Shot Reasoning LLM (DeepSeek-R1)

Includes exact McNemar's significance testing, paired bootstrap 95% CIs,
and booktabs LaTeX table formatting matching the SYDE 522 report template.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import binomtest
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


def bootstrap_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    metric: str = "f1_macro",
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute fast vectorized percentile bootstrap CI for 'f1_macro' or 'accuracy'."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n = len(yt)
    idx = rng.integers(0, n, size=(n_boot, n))
    yt_b = yt[idx]
    yp_b = yp[idx]

    if metric == "accuracy":
        scores = np.mean(yt_b == yp_b, axis=1)
    elif metric == "f1_macro":
        tp1 = np.sum((yt_b == 1) & (yp_b == 1), axis=1)
        fp1 = np.sum((yt_b == 0) & (yp_b == 1), axis=1)
        fn1 = np.sum((yt_b == 1) & (yp_b == 0), axis=1)
        tn1 = np.sum((yt_b == 0) & (yp_b == 0), axis=1)
        f1_pos = np.where((2 * tp1 + fp1 + fn1) > 0, (2 * tp1) / (2 * tp1 + fp1 + fn1), 0.0)
        f1_neg = np.where((2 * tn1 + fn1 + fp1) > 0, (2 * tn1) / (2 * tn1 + fn1 + fp1), 0.0)
        scores = 0.5 * (f1_pos + f1_neg)
    else:
        raise ValueError(f"Unsupported bootstrap metric: {metric}")

    low = float(np.percentile(scores, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(scores, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


def mcnemar_exact_test(
    y_true: Sequence[int],
    y_pred_a: Sequence[int],
    y_pred_b: Sequence[int],
) -> Dict[str, Any]:
    """Perform exact two-sided McNemar's test comparing two models on identical samples."""
    yt = np.asarray(y_true, dtype=int)
    pa = np.asarray(y_pred_a, dtype=int)
    pb = np.asarray(y_pred_b, dtype=int)

    a_correct = pa == yt
    b_correct = pb == yt

    both_correct = int(np.sum(a_correct & b_correct))
    both_wrong = int(np.sum(~a_correct & ~b_correct))
    a_only = int(np.sum(a_correct & ~b_correct))  # b in standard notation
    b_only = int(np.sum(~a_correct & b_correct))  # c in standard notation

    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(min(a_only, b_only), discordant, 0.5, alternative="two-sided").pvalue)

    return {
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": discordant,
        "p_value": p_value,
        "significant_05": p_value < 0.05,
    }


def compute_classification_metrics(
    y_true: Union[Sequence[int], np.ndarray],
    y_pred: Union[Sequence[int], np.ndarray],
    y_score: Optional[Union[Sequence[float], np.ndarray]] = None,
    y_prob: Optional[Union[Sequence[float], np.ndarray]] = None,
    target_names: Optional[List[str]] = None,
    compute_ci: bool = True,
) -> Dict[str, Any]:
    """Compute standardized binary classification metrics and optional bootstrap CIs.

    Accepts either continuous decision scores (`y_score`) or probabilities (`y_prob`)
    for ROC-AUC calculation.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    if target_names is None:
        target_names = ["literal", "idiomatic"]

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_macro = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1_mac = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    prec_bin = float(precision_score(y_true_arr, y_pred_arr, average="binary", pos_label=1, zero_division=0))
    rec_bin = float(recall_score(y_true_arr, y_pred_arr, average="binary", pos_label=1, zero_division=0))
    f1_bin = float(f1_score(y_true_arr, y_pred_arr, average="binary", pos_label=1, zero_division=0))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    prec_per_class = precision_score(y_true_arr, y_pred_arr, average=None, labels=[0, 1], zero_division=0)
    rec_per_class = recall_score(y_true_arr, y_pred_arr, average=None, labels=[0, 1], zero_division=0)
    f1_per_class = f1_score(y_true_arr, y_pred_arr, average=None, labels=[0, 1], zero_division=0)

    # Continuous score for ROC-AUC (prefer y_score, fallback to y_prob)
    scores_in = y_score if y_score is not None else y_prob
    auc_score: Optional[float] = None
    if scores_in is not None:
        arr = np.asarray(scores_in, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 2:
            arr = arr[:, 1]
        try:
            auc_score = float(roc_auc_score(y_true_arr, arr))
        except ValueError as err:
            logger.warning(f"Could not compute ROC-AUC: {err}")
            auc_score = None

    f1_ci: Optional[Tuple[float, float]] = None
    acc_ci: Optional[Tuple[float, float]] = None
    if compute_ci and len(y_true_arr) >= 10:
        f1_ci = bootstrap_ci(y_true_arr, y_pred_arr, metric="f1_macro")
        acc_ci = bootstrap_ci(y_true_arr, y_pred_arr, metric="accuracy")

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1],
        target_names=target_names,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "accuracy_ci95": acc_ci,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_mac,
        "f1_macro_ci95": f1_ci,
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
        "total_samples": int(len(y_true_arr)),
    }


def print_evaluation_summary(metrics: Dict[str, Any], model_name: str = "Model") -> None:
    """Print a structured evaluation summary to stdout."""
    sep = "=" * 70
    print(f"\n{sep}")
    print(f" EVALUATION REPORT: {model_name.upper()}")
    print(sep)

    ci_str = (
        f"[{metrics['f1_macro_ci95'][0]:.4f}, {metrics['f1_macro_ci95'][1]:.4f}]"
        if metrics.get("f1_macro_ci95")
        else "N/A"
    )
    summary_data = [
        ["Accuracy", f"{metrics['accuracy']:.4f}"],
        ["Macro F1-Score", f"{metrics['f1_macro']:.4f} (95% CI: {ci_str})"],
        ["Literal F1 (Class 0)", f"{metrics['per_class']['literal']['f1']:.4f}"],
        ["Idiomatic F1 (Class 1)", f"{metrics['per_class']['idiomatic']['f1']:.4f}"],
        ["Idiomatic Recall", f"{metrics['recall_binary']:.4f}"],
        ["ROC-AUC", f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"],
    ]
    print(tabulate(summary_data, headers=["Metric", "Score"], tablefmt="simple"))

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
    print(f"{sep}\n")


def build_benchmark_comparison_table(
    all_results: Dict[str, Dict[str, Any]],
    table_format: str = "github",
) -> str:
    """Generate a side-by-side comparison table across all evaluated models."""
    headers = [
        "Model",
        "Acc",
        "Macro F1",
        "Lit F1",
        "Idiom F1",
        "Idiom Rec",
        "ROC-AUC",
    ]
    rows = []
    for name, m in all_results.items():
        auc_str = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "--"
        rows.append(
            [
                name,
                f"{m['accuracy']:.4f}",
                f"{m['f1_macro']:.4f}",
                f"{m['per_class']['literal']['f1']:.4f}",
                f"{m['per_class']['idiomatic']['f1']:.4f}",
                f"{m['recall_binary']:.4f}",
                auc_str,
            ]
        )
    return tabulate(rows, headers=headers, tablefmt=table_format)


def build_latex_results_table(
    all_results: Dict[str, Dict[str, Any]],
    caption: str,
    label: str = "tab:results",
) -> str:
    """Generate a booktabs LaTeX table matching the SYDE 522 report template."""
    lines = [
        r"\begin{table}[bt]",
        f"\\caption{{{caption}\\label{{{label}}}}}",
        r"\centering",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{l c c c c c c}",
        r"\toprule",
        r"Model & Acc & Macro F1 & Lit F1 & Idiom F1 & Idiom Rec & ROC-AUC \\ [0.5ex]",
        r"\midrule",
    ]
    for name, m in all_results.items():
        auc_str = f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "--"
        safe_name = name.replace("_", r"\_").replace("&", r"\&")
        lines.append(
            f"{safe_name} & {m['accuracy']:.3f} & {m['f1_macro']:.3f} & "
            f"{m['per_class']['literal']['f1']:.3f} & {m['per_class']['idiomatic']['f1']:.3f} & "
            f"{m['recall_binary']:.3f} & {auc_str} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)
