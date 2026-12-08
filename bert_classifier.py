"""Deep Learning Sequence Classification Pipeline for Chinese Chengyu Disambiguation.

Implements Section 3 (Chinese BERT-Based Classification) of the SYDE 522 paper:
1. Pretrained `bert-base-chinese` (12 layers, 768 hidden, 12 heads).
2. Sequence-pair contextual encoding: [CLS] Chengyu [SEP] Context [SEP] with
   `truncation="only_second"` so the target idiom is always preserved.
3. Cross-entropy fine-tuning via Hugging Face Trainer with multi-seed support
   (reporting mean ± std across seeds) and automatic CUDA / MPS / CPU acceleration.
4. Supports arbitrary text fields (`sentence`, `dialogue`, `masked_sentence`) for
   cross-register generalization and shortcut probing.
"""

from __future__ import annotations

import inspect
import logging
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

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
    get_torch_device,
)
from data_loader import IdiomSample
from evaluate import compute_classification_metrics, print_evaluation_summary

logger = logging.getLogger("chengyu_disambiguation.bert_classifier")


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_hf_dataset(
    samples: List[IdiomSample],
    tokenizer: AutoTokenizer,
    max_length: int = 128,
    text_field: str = "sentence",
    mask_idiom_segment: bool = False,
) -> Dataset:
    """Transform IdiomSample list into a tokenized sequence-pair Hugging Face Dataset."""
    first_sentences = ["[MASK]" if mask_idiom_segment else s.idiom for s in samples]
    second_sentences = [s.get_text(text_field) for s in samples]
    labels = [s.label for s in samples]

    tokenized = tokenizer(
        first_sentences,
        second_sentences,
        max_length=max_length,
        truncation="only_second",
        padding=False,
    )
    tokenized["labels"] = labels
    return Dataset.from_dict(tokenized)


def build_compute_metrics_fn():
    """Build Trainer-compatible metric computation callback."""

    def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
        logits, labels = eval_pred.predictions, eval_pred.label_ids
        if isinstance(logits, tuple):
            logits = logits[0]

        preds = np.argmax(logits, axis=-1)
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, LABEL_IDIOMATIC]
        metrics = compute_classification_metrics(
            y_true=labels,
            y_pred=preds,
            y_score=probs,
            target_names=["literal", "idiomatic"],
            compute_ci=False,
        )
        return {
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "f1_binary": metrics["f1_binary"],
            "roc_auc": metrics["roc_auc"] if metrics["roc_auc"] is not None else 0.0,
        }

    return compute_metrics


def _build_trainer_compat(
    model: AutoModelForSequenceClassification,
    training_args: TrainingArguments,
    train_dataset: Dataset,
    eval_dataset: Optional[Dataset],
    tokenizer: AutoTokenizer,
    data_collator: DataCollatorWithPadding,
) -> Trainer:
    """Instantiate Hugging Face Trainer safely across transformers v4.40+ and v5.x."""
    trainer_sig = inspect.signature(Trainer.__init__).parameters
    kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
        "compute_metrics": build_compute_metrics_fn(),
    }
    if "processing_class" in trainer_sig:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
    return Trainer(**kwargs)


def train_bert_classifier(
    train_samples: List[IdiomSample],
    val_samples: Optional[List[IdiomSample]] = None,
    config: Optional[BertConfig] = None,
    seed: Optional[int] = None,
    save_model: bool = True,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, float]:
    """Fine-tune bert-base-chinese for sequence-pair idiom disambiguation."""
    cfg = config or BertConfig()
    run_seed = seed if seed is not None else cfg.seed
    set_global_seed(run_seed)

    device = get_torch_device()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name_or_path,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_dataset = prepare_hf_dataset(train_samples, tokenizer, max_length=cfg.max_length)
    val_dataset = (
        prepare_hf_dataset(val_samples, tokenizer, max_length=cfg.max_length)
        if val_samples
        else None
    )
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    eval_strategy = cfg.eval_strategy if val_dataset is not None else "no"
    save_strategy = cfg.save_strategy if val_dataset is not None else "no"
    run_out_dir = os.path.join(cfg.output_dir, f"seed_{run_seed}")

    # Compatibility for TrainingArguments (eval_strategy vs evaluation_strategy)
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: Dict[str, Any] = {
        "output_dir": run_out_dir,
        "save_strategy": save_strategy,
        "save_total_limit": 1,
        "learning_rate": cfg.learning_rate,
        "per_device_train_batch_size": cfg.batch_size,
        "per_device_eval_batch_size": cfg.batch_size * 2,
        "num_train_epochs": cfg.num_train_epochs,
        "weight_decay": cfg.weight_decay,
        "warmup_steps": cfg.warmup_steps,
        "logging_steps": cfg.logging_steps,
        "load_best_model_at_end": bool(val_dataset),
        "metric_for_best_model": "f1_macro" if val_dataset else None,
        "greater_is_better": True,
        "seed": run_seed,
        "data_seed": run_seed,
        "report_to": "none",
        "use_cpu": (device.type == "cpu"),
        "fp16": (device.type == "cuda"),
    }
    if "eval_strategy" in ta_params:
        ta_kwargs["eval_strategy"] = eval_strategy
    else:
        ta_kwargs["evaluation_strategy"] = eval_strategy

    training_args = TrainingArguments(**ta_kwargs)
    trainer = _build_trainer_compat(
        model=model,
        training_args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    logger.info(f"Fine-tuning bert-base-chinese (seed={run_seed}, device={device})...")
    t0 = time.perf_counter()
    trainer.train()
    train_time_sec = time.perf_counter() - t0
    logger.info(f"Finished seed={run_seed} in {train_time_sec:.2f}s.")

    if save_model:
        os.makedirs(run_out_dir, exist_ok=True)
        trainer.save_model(run_out_dir)
        tokenizer.save_pretrained(run_out_dir)

    return model, tokenizer, train_time_sec


def evaluate_bert_model(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    test_samples: List[IdiomSample],
    device: Optional[torch.device] = None,
    batch_size: int = 32,
    max_length: int = 128,
    text_field: str = "sentence",
    mask_idiom_segment: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate a fine-tuned BERT model on test_samples and return metrics + predictions."""
    dev = device or get_torch_device()
    model.eval()
    model.to(dev)

    all_preds: List[int] = []
    all_probs: List[float] = []
    ground_truth: List[int] = [s.label for s in test_samples]

    t0 = time.perf_counter()
    for i in range(0, len(test_samples), batch_size):
        batch = test_samples[i : i + batch_size]
        first_texts = ["[MASK]" if mask_idiom_segment else s.idiom for s in batch]
        second_texts = [s.get_text(text_field) for s in batch]

        encoded = tokenizer(
            first_texts,
            second_texts,
            padding=True,
            truncation="only_second",
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(dev) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)
            probs = F.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs[:, LABEL_IDIOMATIC].cpu().tolist())
    infer_time_sec = time.perf_counter() - t0

    metrics = compute_classification_metrics(
        y_true=ground_truth,
        y_pred=all_preds,
        y_score=all_probs,
        target_names=["literal", "idiomatic"],
    )
    metrics["y_pred"] = all_preds
    metrics["y_score"] = all_probs
    metrics["infer_time_sec"] = infer_time_sec
    metrics["avg_latency_ms"] = 1000.0 * infer_time_sec / max(1, len(test_samples))

    if verbose:
        print_evaluation_summary(
            metrics, model_name=f"BERT (bert-base-chinese | {text_field})"
        )
    return metrics


def train_and_evaluate_bert_multiseed(
    train_samples: List[IdiomSample],
    val_samples: List[IdiomSample],
    test_samples: List[IdiomSample],
    config: Optional[BertConfig] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train bert-base-chinese across multiple random seeds and aggregate metrics.

    Returns both per-seed metrics and the median-performing seed's model/predictions
    for fair paired statistical testing and cross-register evaluation.
    """
    cfg = config or BertConfig()
    device = get_torch_device()

    seed_runs: List[Dict[str, Any]] = []
    for seed in cfg.seeds:
        model, tokenizer, train_time = train_bert_classifier(
            train_samples=train_samples,
            val_samples=val_samples,
            config=cfg,
            seed=seed,
            save_model=True,
        )
        test_metrics = evaluate_bert_model(
            model=model,
            tokenizer=tokenizer,
            test_samples=test_samples,
            device=device,
            batch_size=cfg.batch_size * 2,
            max_length=cfg.max_length,
            text_field="sentence",
            verbose=False,
        )
        test_metrics["train_time_sec"] = train_time
        seed_runs.append(
            {
                "seed": seed,
                "model": model,
                "tokenizer": tokenizer,
                "metrics": test_metrics,
            }
        )

    # Sort by test Macro-F1 and select median seed as representative model
    sorted_runs = sorted(seed_runs, key=lambda r: r["metrics"]["f1_macro"])
    rep_run = sorted_runs[len(sorted_runs) // 2]

    agg_summary = {
        "seeds": list(cfg.seeds),
        "accuracy_mean": float(np.mean([r["metrics"]["accuracy"] for r in seed_runs])),
        "accuracy_std": float(np.std([r["metrics"]["accuracy"] for r in seed_runs])),
        "f1_macro_mean": float(np.mean([r["metrics"]["f1_macro"] for r in seed_runs])),
        "f1_macro_std": float(np.std([r["metrics"]["f1_macro"] for r in seed_runs])),
        "roc_auc_mean": float(np.mean([r["metrics"]["roc_auc"] for r in seed_runs])),
        "roc_auc_std": float(np.std([r["metrics"]["roc_auc"] for r in seed_runs])),
        "train_time_mean_sec": float(np.mean([r["metrics"]["train_time_sec"] for r in seed_runs])),
        "representative_seed": rep_run["seed"],
    }

    if verbose:
        logger.info(
            f"BERT {len(cfg.seeds)}-Seed Summary: "
            f"Acc={agg_summary['accuracy_mean']:.4f} ± {agg_summary['accuracy_std']:.4f}, "
            f"Macro-F1={agg_summary['f1_macro_mean']:.4f} ± {agg_summary['f1_macro_std']:.4f}, "
            f"AUC={agg_summary['roc_auc_mean']:.4f} ± {agg_summary['roc_auc_std']:.4f}"
        )
        print_evaluation_summary(
            rep_run["metrics"],
            model_name=f"BERT (bert-base-chinese, median seed={rep_run['seed']})",
        )

    return {
        "representative_model": rep_run["model"],
        "tokenizer": rep_run["tokenizer"],
        "representative_metrics": rep_run["metrics"],
        "seed_metrics": {r["seed"]: r["metrics"] for r in seed_runs},
        "aggregate": agg_summary,
    }
