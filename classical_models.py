"""Classical Machine Learning Pipelines for Chinese Chengyu Disambiguation.

This module provides:
1. TF-IDF + Logistic Regression Pipeline.
2. TF-IDF + Support Vector Classifier (SVC with RBF kernel) Pipeline.
3. Training, prediction, and evaluation wrappers using jieba-based tokenization.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# Suppress scikit-learn 1.9+ deprecation notices regarding SVC probability estimation
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")

from config import ClassicalModelConfig
from data_loader import IdiomSample, jieba_tokenize
from evaluate import compute_classification_metrics, print_evaluation_summary

logger = logging.getLogger("chengyu_disambiguation.classical_models")


def build_tfidf_logreg_pipeline(
    config: Optional[ClassicalModelConfig] = None,
) -> Pipeline:
    """Construct an end-to-end Pipeline of TF-IDF + Logistic Regression.

    Uses Chinese morphological tokenization via jieba to extract unigram and bigram
    TF-IDF features from the contextual sentence.

    Args:
        config: Optional ClassicalModelConfig specifying hyperparameters.

    Returns:
        Pipeline: Unfitted scikit-learn Pipeline.
    """
    cfg = config or ClassicalModelConfig()
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=jieba_tokenize,
                    token_pattern=None,
                    ngram_range=cfg.ngram_range,
                    max_features=cfg.max_features,
                    min_df=cfg.min_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=cfg.logreg_c,
                    max_iter=cfg.logreg_max_iter,
                    class_weight="balanced",
                    random_state=cfg.random_state,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    return pipeline


def build_tfidf_svc_pipeline(
    config: Optional[ClassicalModelConfig] = None,
) -> Pipeline:
    """Construct an end-to-end Pipeline of TF-IDF + Support Vector Classifier (RBF kernel).

    Employs an RBF kernel to capture non-linear interactions between contextual tokens
    and target idiom representations. Enables probability estimation for ROC-AUC evaluation.

    Args:
        config: Optional ClassicalModelConfig specifying hyperparameters.

    Returns:
        Pipeline: Unfitted scikit-learn Pipeline.
    """
    cfg = config or ClassicalModelConfig()
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=jieba_tokenize,
                    token_pattern=None,
                    ngram_range=cfg.ngram_range,
                    max_features=cfg.max_features,
                    min_df=cfg.min_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                SVC(
                    C=cfg.svc_c,
                    kernel=cfg.svc_kernel,
                    gamma=cfg.svc_gamma,
                    class_weight="balanced",
                    probability=True,
                    random_state=cfg.random_state,
                ),
            ),
        ]
    )
    return pipeline


def extract_features_and_labels(
    samples: List[IdiomSample],
) -> Tuple[List[str], np.ndarray]:
    """Extract input text representations and ground truth labels from samples.

    We provide the full sentence context to the vectorizer. The target Chengyu
    is registered in jieba's dictionary, ensuring it co-exists alongside its
    surrounding semantic context tokens.

    Args:
        samples: List of IdiomSample instances.

    Returns:
        Tuple of (texts, labels_array).
    """
    texts = [s.sentence for s in samples]
    labels = np.array([s.label for s in samples], dtype=int)
    return texts, labels


def train_classical_models(
    train_samples: List[IdiomSample],
    config: Optional[ClassicalModelConfig] = None,
) -> Dict[str, Pipeline]:
    """Train both Logistic Regression and SVC pipelines on the training dataset.

    Args:
        train_samples: List of training IdiomSample objects.
        config: Optional hyperparameter configuration.

    Returns:
        Dict[str, Pipeline]: Dictionary mapping model names to fitted Pipelines.
    """
    cfg = config or ClassicalModelConfig()
    train_texts, train_labels = extract_features_and_labels(train_samples)

    logger.info(f"Training TF-IDF + Logistic Regression on {len(train_texts)} samples...")
    logreg_pipe = build_tfidf_logreg_pipeline(cfg)
    logreg_pipe.fit(train_texts, train_labels)

    logger.info(f"Training TF-IDF + SVC (RBF kernel) on {len(train_texts)} samples...")
    svc_pipe = build_tfidf_svc_pipeline(cfg)
    svc_pipe.fit(train_texts, train_labels)

    return {
        "TF-IDF + Logistic Regression": logreg_pipe,
        "TF-IDF + SVC (RBF)": svc_pipe,
    }


def evaluate_classical_models(
    models: Dict[str, Pipeline],
    test_samples: List[IdiomSample],
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate fitted classical pipelines on test samples using centralized metrics.

    Args:
        models: Dictionary of model name -> fitted Pipeline.
        test_samples: List of test IdiomSample objects.
        verbose: Whether to print summary reports to console.

    Returns:
        Dict[str, Dict[str, Any]]: Dictionary mapping model name to metrics dictionary.
    """
    test_texts, test_labels = extract_features_and_labels(test_samples)
    results: Dict[str, Dict[str, Any]] = {}

    for name, pipeline in models.items():
        y_pred = pipeline.predict(test_texts)
        y_prob = None
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(test_texts)[:, 1]

        metrics = compute_classification_metrics(
            y_true=test_labels,
            y_pred=y_pred,
            y_prob=y_prob,
            target_names=["literal", "idiomatic"],
        )
        results[name] = metrics

        if verbose:
            print_evaluation_summary(metrics, model_name=name)

    return results
