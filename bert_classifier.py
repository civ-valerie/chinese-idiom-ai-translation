"""Deep Learning Sequence Classification Pipeline for Chinese Chengyu Disambiguation.

This module sets up:
1. `bert-base-chinese` sequence classification via Hugging Face `transformers`.
2. Sequence-pair contextual encoding: [CLS] Chengyu [SEP] Context Sentence [SEP].
3. Native macOS hardware acceleration mapping to Apple Silicon Metal Performance Shaders (`mps`).
4. Hugging Face `Trainer` API configuration and centralized evaluation integration.
5. Real-time single-sample and batch inference functions.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

from config import (
    BertConfig,
    ID2LABEL,
    LABEL2ID,
    LABEL_IDIOMATIC,
    LABEL_LITERAL,
    get_torch_device,
)
from data_loader import IdiomSample
from evaluate import compute_classification_metrics, print_evaluation_summary

logger = logging.getLogger("chengyu_disambiguation.bert_classifier")


def prepare_hf_dataset(
    samples: List[IdiomSample],
    tokenizer: AutoTokenizer,
    max_length: int = 128,
) -> Dataset:
    """Transform IdiomSample objects into a tokenized Hugging Face Dataset.

    Formulates the problem as a sequence-pair classification task:
    - Sequence A (First segment): Target Chengyu (idiom)
    - Sequence B (Second segment): Surrounding sentence context

    This allows BERT's bidirectional cross-attention layers and token type embeddings
    (segment IDs) to specifically learn the interaction between the idiom and its context.
    Truncation is restricted to 'only_second' to guarantee the 4-character idiom is never cut off.

    Args:
        samples: List of IdiomSample instances.
        tokenizer: Hugging Face PreTrainedTokenizer.
        max_length: Maximum combined token sequence length.

    Returns:
        Dataset: Hugging Face Dataset with input_ids, attention_mask, token_type_ids, labels.
    """
    first_sentences = [s.idiom for s in samples]
    second_sentences = [s.sentence for s in samples]
    labels = [s.label for s in samples]

    tokenized = tokenizer(
        first_sentences,
        second_sentences,
        max_length=max_length,
        truncation="only_second",
        padding=False,  # DataCollator will handle dynamic padding efficiently per batch
    )
    tokenized["labels"] = labels
    return Dataset.from_dict(tokenized)


def build_compute_metrics_fn():
    """Build a metric evaluation function compatible with Hugging Face Trainer."""

    def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
        logits, labels = eval_pred.predictions, eval_pred.label_ids
        # Handle cases where logits are returned inside a tuple
        if isinstance(logits, tuple):
            logits = logits[0]

        preds = np.argmax(logits, axis=-1)
        # Softmax probabilities for positive class (idiomatic = 1)
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, LABEL_IDIOMATIC]

        metrics = compute_classification_metrics(
            y_true=labels,
            y_pred=preds,
            y_prob=probs,
            target_names=["literal", "idiomatic"],
        )

        return {
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_binary": metrics["f1_binary"],
            "roc_auc": metrics["roc_auc"] if metrics["roc_auc"] is not None else 0.0,
        }

    return compute_metrics


def train_bert_classifier(
    train_samples: List[IdiomSample],
    val_samples: Optional[List[IdiomSample]] = None,
    config: Optional[BertConfig] = None,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, Trainer]:
    """Train bert-base-chinese for idiom disambiguation using the HF Trainer API.

    Device selection defaults to Apple Silicon 'mps' on macOS, accelerating tensor
    operations via Metal Performance Shaders.

    Args:
        train_samples: Training instances.
        val_samples: Optional validation instances for checkpoint evaluation.
        config: BertConfig instance with hyperparameters.

    Returns:
        Tuple of (trained_model, tokenizer, trainer).
    """
    cfg = config or BertConfig()
    device = get_torch_device()
    logger.info(f"Target acceleration device for training: {device}")

    # Load Tokenizer & Sequence Classification Head
    logger.info(f"Loading pretrained model and tokenizer: {cfg.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name_or_path,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # Tokenize datasets
    train_dataset = prepare_hf_dataset(train_samples, tokenizer, max_length=cfg.max_length)
    val_dataset = (
        prepare_hf_dataset(val_samples, tokenizer, max_length=cfg.max_length)
        if val_samples
        else None
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Configure TrainingArguments
    # Hugging Face Trainer automatically binds to MPS on macOS when torch.backends.mps.is_available()
    eval_strategy = cfg.eval_strategy if val_dataset is not None else "no"
    save_strategy = cfg.save_strategy if val_dataset is not None else "no"

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size * 2,
        num_train_epochs=cfg.num_train_epochs,
        weight_decay=cfg.weight_decay,
        warmup_steps=cfg.warmup_steps,
        logging_steps=cfg.logging_steps,
        load_best_model_at_end=True if val_dataset else False,
        metric_for_best_model="f1_macro" if val_dataset else None,
        greater_is_better=True,
        seed=cfg.seed,
        report_to="none",  # Avoid external telemetry in coursework environments
        use_cpu=(device.type == "cpu"),
    )

    logger.info(f"Hugging Face Trainer bound to device: {training_args.device}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics_fn(),
    )

    logger.info("Commencing BERT sequence classification fine-tuning...")
    trainer.train()
    logger.info("Fine-tuning completed successfully.")

    # Save final model artifacts
    os.makedirs(cfg.output_dir, exist_ok=True)
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    logger.info(f"Model and tokenizer persisted to '{cfg.output_dir}'.")

    return model, tokenizer, trainer


def evaluate_bert_model(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    test_samples: List[IdiomSample],
    device: Optional[torch.device] = None,
    batch_size: int = 32,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Perform batched test-set evaluation using PyTorch directly on MPS/CUDA/CPU.

    Explicitly maps tensors and model parameters to the target device.

    Args:
        model: Trained sequence classification model.
        tokenizer: Pretrained tokenizer.
        test_samples: List of test IdiomSample objects.
        device: PyTorch device (defaults to get_torch_device()).
        batch_size: Evaluation batch size.
        verbose: Whether to print summary reports.

    Returns:
        Dict[str, Any]: Centralized classification metrics dictionary.
    """
    dev = device or get_torch_device()
    model.eval()
    model.to(dev)

    logger.info(f"Evaluating BERT on {len(test_samples)} samples using device: {dev}")

    all_preds: List[int] = []
    all_probs: List[float] = []
    ground_truth: List[int] = [s.label for s in test_samples]

    for i in range(0, len(test_samples), batch_size):
        batch_samples = test_samples[i : i + batch_size]
        first_texts = [s.idiom for s in batch_samples]
        second_texts = [s.sentence for s in batch_samples]

        encoded = tokenizer(
            first_texts,
            second_texts,
            padding=True,
            truncation="only_second",
            max_length=128,
            return_tensors="pt",
        )

        # Explicit device placement
        encoded = {k: v.to(dev) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs[:, LABEL_IDIOMATIC].cpu().tolist())

    metrics = compute_classification_metrics(
        y_true=ground_truth,
        y_pred=all_preds,
        y_prob=all_probs,
        target_names=["literal", "idiomatic"],
    )

    if verbose:
        print_evaluation_summary(metrics, model_name="BERT Sequence Classifier (bert-base-chinese)")

    return metrics


def predict_sample(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    idiom: str,
    sentence: str,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Perform inference on a single (idiom, sentence) pair.

    Args:
        model: Trained AutoModelForSequenceClassification.
        tokenizer: Pretrained AutoTokenizer.
        idiom: 4-character Chengyu string.
        sentence: Sentence context.
        device: Target execution device.

    Returns:
        Dict[str, Any]: Prediction label, probabilities, and interpretation.
    """
    dev = device or get_torch_device()
    model.eval()
    model.to(dev)

    inputs = tokenizer(
        idiom,
        sentence,
        return_tensors="pt",
        truncation="only_second",
        max_length=128,
    )
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1).squeeze(0)
        pred_label_id = int(torch.argmax(probs).item())

    return {
        "idiom": idiom,
        "sentence": sentence,
        "predicted_label": ID2LABEL[pred_label_id],
        "label_id": pred_label_id,
        "probability_literal": float(probs[LABEL_LITERAL].item()),
        "probability_idiomatic": float(probs[LABEL_IDIOMATIC].item()),
    }
