"""Paper-Faithful Classical ML Pipelines for Chinese Chengyu Disambiguation.

Implements Section 3 (Methods) of the SYDE 522 paper:
1. Overlapping character n-gram TF-IDF features (L2 unit-normalized, train-only IDF).
2. L2-regularized Logistic Regression (probabilistic & interpretable linear baseline).
3. Linear SVM with hinge loss (maximum-margin linear classifier).
4. 5-fold Idiom-Disjoint GroupKFold hyperparameter selection (ngram_range, C) strictly
   within the training set, plus feature-weight inspection and char-vs-jieba ablation.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import ClassicalModelConfig
from data_loader import IdiomSample, jieba_tokenize
from evaluate import compute_classification_metrics, print_evaluation_summary

logger = logging.getLogger("chengyu_disambiguation.classical_models")


def _make_vectorizer(
    ngram_range: Tuple[int, int],
    analyzer: str = "char",
    norm: str = "l2",
    sublinear_tf: bool = False,
    min_df: int = 1,
    max_features: Optional[int] = None,
) -> TfidfVectorizer:
    """Construct a TF-IDF vectorizer (character n-grams by default; jieba for ablation)."""
    if analyzer == "jieba":
        return TfidfVectorizer(
            tokenizer=jieba_tokenize,
            token_pattern=None,
            ngram_range=ngram_range,
            norm=norm,
            sublinear_tf=sublinear_tf,
            min_df=min_df,
            max_features=max_features,
        )
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        norm=norm,
        sublinear_tf=sublinear_tf,
        min_df=min_df,
        max_features=max_features,
    )


def build_tfidf_logreg_pipeline(
    ngram_range: Tuple[int, int] = (1, 3),
    c_value: float = 1.0,
    analyzer: str = "char",
    config: Optional[ClassicalModelConfig] = None,
) -> Pipeline:
    """Build TF-IDF + L2-regularized Logistic Regression pipeline."""
    cfg = config or ClassicalModelConfig()
    return Pipeline(
        steps=[
            (
                "tfidf",
                _make_vectorizer(
                    ngram_range=ngram_range,
                    analyzer=analyzer,
                    norm=cfg.norm,
                    sublinear_tf=cfg.sublinear_tf,
                    min_df=cfg.min_df,
                    max_features=cfg.max_features,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    max_iter=cfg.logreg_max_iter,
                    solver="lbfgs",
                    random_state=cfg.random_state,
                ),
            ),
        ]
    )


def build_tfidf_linear_svm_pipeline(
    ngram_range: Tuple[int, int] = (1, 3),
    c_value: float = 1.0,
    analyzer: str = "char",
    config: Optional[ClassicalModelConfig] = None,
) -> Pipeline:
    """Build TF-IDF + Linear SVM (hinge loss) pipeline matching Section 3."""
    cfg = config or ClassicalModelConfig()
    return Pipeline(
        steps=[
            (
                "tfidf",
                _make_vectorizer(
                    ngram_range=ngram_range,
                    analyzer=analyzer,
                    norm=cfg.norm,
                    sublinear_tf=cfg.sublinear_tf,
                    min_df=cfg.min_df,
                    max_features=cfg.max_features,
                ),
            ),
            (
                "clf",
                LinearSVC(
                    C=c_value,
                    loss=cfg.svm_loss,
                    dual=True,
                    max_iter=cfg.svm_max_iter,
                    random_state=cfg.random_state,
                ),
            ),
        ]
    )


def extract_texts_labels_groups(
    samples: List[IdiomSample],
    text_field: str = "sentence",
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Extract text field, binary labels, and idiom group IDs from samples."""
    texts = [s.get_text(text_field) for s in samples]
    labels = np.array([s.label for s in samples], dtype=int)
    groups = np.array([s.idiom for s in samples])
    return texts, labels, groups


def tune_classical_model_group_cv(
    train_samples: List[IdiomSample],
    model_type: str,
    analyzer: str = "char",
    config: Optional[ClassicalModelConfig] = None,
    text_field: str = "sentence",
) -> Dict[str, Any]:
    """Select (ngram_range, C) via Idiom-Disjoint GroupKFold CV strictly on train_samples.

    Refits the best configuration on the full train_samples set and returns the fitted
    pipeline alongside CV mean/std Macro-F1 and training wall-clock time.
    """
    cfg = config or ClassicalModelConfig()
    texts, labels, groups = extract_texts_labels_groups(train_samples, text_field=text_field)
    gkf = GroupKFold(n_splits=cfg.cv_folds)
    splits = list(gkf.split(texts, labels, groups=groups))

    ngram_grid = cfg.ngram_range_grid if analyzer == "char" else ((1, 1), (1, 2))
    best_score = -1.0
    best_std = 0.0
    best_params: Dict[str, Any] = {}
    grid_records: List[Dict[str, Any]] = []

    builder = (
        build_tfidf_logreg_pipeline
        if model_type == "logreg"
        else build_tfidf_linear_svm_pipeline
    )

    for ngram_range in ngram_grid:
        for c_val in cfg.c_grid:
            fold_f1s = []
            for tr_idx, va_idx in splits:
                x_tr = [texts[i] for i in tr_idx]
                y_tr = labels[tr_idx]
                x_va = [texts[i] for i in va_idx]
                y_va = labels[va_idx]

                pipe = builder(
                    ngram_range=ngram_range,
                    c_value=c_val,
                    analyzer=analyzer,
                    config=cfg,
                )
                pipe.fit(x_tr, y_tr)
                preds = pipe.predict(x_va)
                fold_f1s.append(float(f1_score(y_va, preds, average="macro", zero_division=0)))

            mean_f1 = float(np.mean(fold_f1s))
            std_f1 = float(np.std(fold_f1s))
            grid_records.append(
                {
                    "ngram_range": ngram_range,
                    "C": c_val,
                    "cv_f1_mean": mean_f1,
                    "cv_f1_std": std_f1,
                }
            )
            if mean_f1 > best_score:
                best_score = mean_f1
                best_std = std_f1
                best_params = {"ngram_range": ngram_range, "C": c_val}

    # Refit best pipeline on full train_samples
    t0 = time.perf_counter()
    best_pipe = builder(
        ngram_range=best_params["ngram_range"],
        c_value=best_params["C"],
        analyzer=analyzer,
        config=cfg,
    )
    best_pipe.fit(texts, labels)
    train_time_sec = time.perf_counter() - t0

    logger.info(
        f"[{model_type.upper()} | {analyzer}] Best params={best_params} | "
        f"{cfg.cv_folds}-Fold GroupCV Macro-F1={best_score:.4f} ± {best_std:.4f} | "
        f"Refit time={train_time_sec:.3f}s"
    )
    return {
        "pipeline": best_pipe,
        "best_params": best_params,
        "cv_f1_mean": best_score,
        "cv_f1_std": best_std,
        "train_time_sec": train_time_sec,
        "grid_records": grid_records,
    }


def train_classical_models(
    train_samples: List[IdiomSample],
    config: Optional[ClassicalModelConfig] = None,
    analyzer: str = "char",
    text_field: str = "sentence",
) -> Dict[str, Dict[str, Any]]:
    """Tune and train both paper classical models (LogReg + Linear SVM) on train_samples."""
    cfg = config or ClassicalModelConfig()
    logreg_bundle = tune_classical_model_group_cv(
        train_samples, model_type="logreg", analyzer=analyzer, config=cfg, text_field=text_field
    )
    svm_bundle = tune_classical_model_group_cv(
        train_samples, model_type="svm", analyzer=analyzer, config=cfg, text_field=text_field
    )
    return {
        "TF-IDF + Logistic Regression": logreg_bundle,
        "TF-IDF + Linear SVM": svm_bundle,
    }


def evaluate_classical_models(
    model_bundles: Dict[str, Dict[str, Any]],
    test_samples: List[IdiomSample],
    text_field: str = "sentence",
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate fitted classical pipelines on test_samples and store predictions/scores."""
    test_texts, test_labels, _ = extract_texts_labels_groups(test_samples, text_field=text_field)
    results: Dict[str, Dict[str, Any]] = {}

    for name, bundle in model_bundles.items():
        pipe: Pipeline = bundle["pipeline"]
        t0 = time.perf_counter()
        y_pred = pipe.predict(test_texts)
        if hasattr(pipe, "predict_proba"):
            y_score = pipe.predict_proba(test_texts)[:, 1]
        else:
            y_score = pipe.decision_function(test_texts)
        infer_time_sec = time.perf_counter() - t0

        metrics = compute_classification_metrics(
            y_true=test_labels,
            y_pred=y_pred,
            y_score=y_score,
            target_names=["literal", "idiomatic"],
        )
        metrics["y_pred"] = y_pred.tolist()
        metrics["y_score"] = np.asarray(y_score, dtype=float).tolist()
        metrics["best_params"] = bundle.get("best_params", {})
        metrics["cv_f1_mean"] = bundle.get("cv_f1_mean")
        metrics["cv_f1_std"] = bundle.get("cv_f1_std")
        metrics["train_time_sec"] = bundle.get("train_time_sec", 0.0)
        metrics["infer_time_sec"] = infer_time_sec
        metrics["avg_latency_ms"] = 1000.0 * infer_time_sec / max(1, len(test_texts))
        results[name] = metrics

        if verbose:
            print_evaluation_summary(metrics, model_name=f"{name} ({text_field})")

    return results


def extract_logreg_top_features(
    logreg_pipeline: Pipeline,
    top_k: int = 15,
) -> Dict[str, List[Tuple[str, float]]]:
    """Extract top positive (idiomatic) and negative (literal) TF-IDF weights from LogReg."""
    vectorizer: TfidfVectorizer = logreg_pipeline.named_steps["tfidf"]
    clf: LogisticRegression = logreg_pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    weights = clf.coef_[0]

    top_pos_idx = np.argsort(weights)[-top_k:][::-1]
    top_neg_idx = np.argsort(weights)[:top_k]

    return {
        "idiomatic_top": [(str(feature_names[i]), float(weights[i])) for i in top_pos_idx],
        "literal_top": [(str(feature_names[i]), float(weights[i])) for i in top_neg_idx],
    }
