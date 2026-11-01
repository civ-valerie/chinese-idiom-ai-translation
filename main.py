"""Main Execution Pipeline and Benchmark Runner for Chinese Chengyu Disambiguation.

This script orchestrates the end-to-end experimental workflow:
1. Data Ingestion & Preprocessing (Almheiri/MultIdiom Chinese subset).
2. Classical ML Models (TF-IDF + Logistic Regression, TF-IDF + SVC RBF).
3. Deep Learning Fine-Tuning & Evaluation (bert-base-chinese on Apple Silicon MPS).
4. Zero-Shot LLM Benchmarking (OpenAI API structure with offline fallback).
5. Centralized Multi-Model Metric Aggregation and Side-by-Side Comparison.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict

from bert_classifier import (
    evaluate_bert_model,
    predict_sample,
    train_bert_classifier,
)
from classical_models import (
    evaluate_classical_models,
    train_classical_models,
)
from config import (
    BertConfig,
    ClassicalModelConfig,
    DatasetConfig,
    LLMEvalConfig,
    get_torch_device,
)
from data_loader import load_and_preprocess_multidiom
from evaluate import build_benchmark_comparison_table
from llm_eval import evaluate_llm_zero_shot

logger = logging.getLogger("chengyu_disambiguation.main")


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark Context-Dependent Chinese Chengyu Disambiguation."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "classical", "bert", "llm"],
        help="Model family to train and evaluate (default: 'all').",
    )
    parser.add_argument(
        "--idiom-disjoint",
        action="store_true",
        help="Use idiom-disjoint splitting (tests on novel, unseen Chengyu).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of fine-tuning epochs for BERT (default: 3).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for BERT training and evaluation (default: 16).",
    )
    parser.add_argument(
        "--bert-dir",
        type=str,
        default="./saved_models/bert_chengyu",
        help="Directory to save/load BERT weights (default: './saved_models/bert_chengyu').",
    )
    parser.add_argument(
        "--skip-bert-train",
        action="store_true",
        help="Skip fine-tuning BERT if a checkpoint already exists in bert-dir.",
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="openai",
        choices=["openai", "deepseek"],
        help="LLM provider: 'openai' or 'deepseek' (default: 'openai').",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Model identifier (defaults to 'gpt-4o-mini' for OpenAI, 'deepseek-chat' for DeepSeek).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Custom API base URL (defaults to 'https://api.deepseek.com' for deepseek).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (if omitted, reads DEEPSEEK_API_KEY or OPENAI_API_KEY from environment or .env).",
    )
    parser.add_argument(
        "--llm-mock",
        action="store_true",
        help="Force offline simulated mock mode for LLM benchmarking.",
    )
    parser.add_argument(
        "--llm-max-samples",
        type=int,
        default=40,
        help="Limit number of test samples for LLM evaluation (default: 40).",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="benchmark_summary.md",
        help="Path to save markdown benchmark report (default: 'benchmark_summary.md').",
    )
    return parser.parse_args()


def run_pipeline():
    """Execute the end-to-end benchmark pipeline."""
    args = parse_arguments()
    device = get_torch_device()

    print("\n" + "=" * 72)
    print("  CHINESE CHENGYU DISAMBIGUATION: CONTEXT-DEPENDENT BENCHMARK PIPELINE")
    print("=" * 72)
    print(f"Hardware Acceleration : {device.type.upper()}")
    print(f"Target Model(s)       : {args.model.upper()}")
    print(f"Evaluation Strategy   : {'Idiom-Disjoint (Unseen Idioms)' if args.idiom_disjoint else 'Stratified Random'}")
    print("=" * 72 + "\n")

    # 1. Ingest and partition dataset
    dataset_cfg = DatasetConfig()
    train_samples, val_samples, test_samples = load_and_preprocess_multidiom(
        config=dataset_cfg,
        idiom_disjoint=args.idiom_disjoint,
    )

    benchmark_results: Dict[str, Dict[str, Any]] = {}

    # 2. Classical Models (TF-IDF + LogReg, TF-IDF + SVC)
    if args.model in ["all", "classical"]:
        logger.info("=== STEP 1: CLASSICAL ML PIPELINES ===")
        classical_cfg = ClassicalModelConfig()
        classical_models = train_classical_models(train_samples, config=classical_cfg)
        classical_results = evaluate_classical_models(classical_models, test_samples)
        benchmark_results.update(classical_results)

    # 3. Deep Learning Sequence Classifier (bert-base-chinese)
    if args.model in ["all", "bert"]:
        logger.info("=== STEP 2: BERT SEQUENCE CLASSIFIER ===")
        bert_cfg = BertConfig(
            num_train_epochs=args.epochs,
            batch_size=args.batch_size,
            output_dir=args.bert_dir,
        )

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if args.skip_bert_train and os.path.exists(args.bert_dir):
            logger.info(f"Loading existing BERT checkpoint from '{args.bert_dir}'...")
            tokenizer = AutoTokenizer.from_pretrained(args.bert_dir)
            model = AutoModelForSequenceClassification.from_pretrained(args.bert_dir)
        else:
            model, tokenizer, _ = train_bert_classifier(
                train_samples,
                val_samples,
                config=bert_cfg,
            )

        bert_results = evaluate_bert_model(
            model=model,
            tokenizer=tokenizer,
            test_samples=test_samples,
            device=device,
            batch_size=args.batch_size,
        )
        benchmark_results["BERT Sequence Classifier (bert-base-chinese)"] = bert_results

    # 4. LLM Zero-Shot Benchmark
    if args.model in ["all", "llm"]:
        logger.info("=== STEP 3: LLM ZERO-SHOT BENCHMARK ===")
        # Determine model name and provider
        provider = args.llm_provider.lower()
        if args.llm_model:
            model_name = args.llm_model
        else:
            model_name = "deepseek-chat" if provider == "deepseek" else "gpt-4o-mini"

        base_url = args.base_url or ("https://api.deepseek.com" if provider == "deepseek" else None)
        llm_cfg = LLMEvalConfig(
            provider=provider,
            model_name=model_name,
            base_url=base_url,
        )

        # Check for provider-specific or generic API key
        if provider == "deepseek":
            effective_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        else:
            effective_key = args.api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")

        use_mock = args.llm_mock or not effective_key
        llm_results = evaluate_llm_zero_shot(
            test_samples=test_samples,
            config=llm_cfg,
            api_key=args.api_key,
            mock_mode=use_mock,
            max_samples=args.llm_max_samples,
        )
        llm_name = f"LLM Zero-Shot ({provider}: {model_name}{' [MOCK]' if use_mock else ''})"
        benchmark_results[llm_name] = llm_results

    # 5. Centralized Comparison Table
    print("\n" + "=" * 72)
    print("  FINAL COMPARATIVE BENCHMARK SUMMARY")
    print("=" * 72)
    summary_table = build_benchmark_comparison_table(benchmark_results, table_format="github")
    print("\n" + summary_table + "\n")

    # Save Markdown report
    if args.output_report:
        with open(args.output_report, "w", encoding="utf-8") as f:
            f.write("# Context-Dependent Chinese Chengyu Disambiguation Benchmark\n\n")
            f.write(f"- **Acceleration Device:** `{device}`\n")
            f.write(f"- **Split Scheme:** `{'Idiom-Disjoint' if args.idiom_disjoint else 'Stratified Random'}`\n")
            f.write(f"- **Train Samples:** {len(train_samples)}\n")
            f.write(f"- **Validation Samples:** {len(val_samples)}\n")
            f.write(f"- **Test Samples:** {len(test_samples)}\n\n")
            f.write("## Model Performance Comparison\n\n")
            f.write(summary_table + "\n\n")
            f.write("## Confusion Breakdown\n\n")
            for name, res in benchmark_results.items():
                cb = res["confusion_breakdown"]
                f.write(f"### {name}\n")
                f.write(f"- True Negatives (Literal): {cb['true_negatives']}\n")
                f.write(f"- False Positives (Predicted Idiomatic, Actually Literal): {cb['false_positives']}\n")
                f.write(f"- False Negatives (Predicted Literal, Actually Idiomatic): {cb['false_negatives']}\n")
                f.write(f"- True Positives (Idiomatic): {cb['true_positives']}\n\n")

        logger.info(f"Report written to '{args.output_report}'.")

    print("=" * 72)
    print("  PIPELINE EXECUTION COMPLETE")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    run_pipeline()
