"""Main CLI Pipeline for Paper-Faithful Chinese Chengyu Disambiguation Benchmarking.

Orchestrates the SYDE 522 empirical evaluation framework:
1. Idiom-Disjoint Train/Val/Test partitioning of Almheiri/MultIdiom (Chinese).
2. Classical ML: Character N-Gram TF-IDF + L2 Logistic Regression & Linear SVM (hinge loss)
   with 5-fold GroupKFold tuning + LogReg feature-weight interpretability.
3. Deep Neural: Fine-tuned bert-base-chinese (multi-seed mean ± std).
4. Zero-Shot LLM: DeepSeek-R1 (deepseek-reasoner) strictly zero-shot on full test set.
5. Focused Diagnostics: Char vs. Jieba ablation, Idiom-Masked shortcut check, and
   Cross-Register (sentence -> dialogue) transfer evaluation.
6. Statistical Testing (exact McNemar's test + 95% bootstrap CIs) & LaTeX table export.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Dict

from bert_classifier import evaluate_bert_model, train_and_evaluate_bert_multiseed
from classical_models import (
    evaluate_classical_models,
    extract_logreg_top_features,
    train_classical_models,
)
from config import (
    BertConfig,
    ClassicalModelConfig,
    DatasetConfig,
    LLMEvalConfig,
    get_torch_device,
)
from data_loader import compute_dataset_statistics, load_and_preprocess_multidiom
from evaluate import (
    build_benchmark_comparison_table,
    build_latex_results_table,
    mcnemar_exact_test,
)
from llm_eval import evaluate_llm_zero_shot

logger = logging.getLogger("chengyu_disambiguation.main")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SYDE 522 Chinese Chengyu Disambiguation Empirical Benchmark."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "classical", "bert", "llm"],
        help="Model family to evaluate (default: 'all').",
    )
    parser.add_argument(
        "--random-split",
        action="store_true",
        help="Use Stratified Random split instead of the default Idiom-Disjoint split.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=4,
        help="Fine-tuning epochs per BERT seed (default: 4).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 123, 456],
        help="Random seeds for multi-seed BERT evaluation (default: 42 123 456).",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="deepseek-reasoner",
        help="Zero-shot LLM model name (default: 'deepseek-reasoner').",
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="deepseek",
        choices=["deepseek", "openai"],
        help="LLM API provider (default: 'deepseek').",
    )
    parser.add_argument(
        "--run-diagnostics",
        action="store_true",
        help="Run char-vs-jieba ablation, idiom-masked probe, and sentence->dialogue transfer.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for reports, caches, and LaTeX tables (default: 'results').",
    )
    return parser.parse_args()


def run_pipeline() -> None:
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)
    device = get_torch_device()
    idiom_disjoint = not args.random_split

    train_samples, val_samples, test_samples = load_and_preprocess_multidiom(
        config=DatasetConfig(),
        idiom_disjoint=idiom_disjoint,
    )
    stats = compute_dataset_statistics(train_samples + val_samples + test_samples)
    logger.info(f"Dataset stats: {json.dumps(stats, ensure_ascii=False)}")

    y_test = [s.label for s in test_samples]
    sentence_results: Dict[str, Dict[str, Any]] = {}
    dialogue_results: Dict[str, Dict[str, Any]] = {}
    classical_bundles = None
    bert_bundle = None

    if args.model in ("all", "classical"):
        classical_cfg = ClassicalModelConfig()
        classical_bundles = train_classical_models(train_samples, config=classical_cfg, analyzer="char")
        sentence_results.update(
            evaluate_classical_models(classical_bundles, test_samples, text_field="sentence")
        )
        top_feats = extract_logreg_top_features(
            classical_bundles["TF-IDF + Logistic Regression"]["pipeline"], top_k=12
        )
        logger.info(f"LogReg top literal n-grams: {top_feats['literal_top'][:6]}")
        logger.info(f"LogReg top idiomatic n-grams: {top_feats['idiomatic_top'][:6]}")

    if args.model in ("all", "bert"):
        bert_cfg = BertConfig(
            num_train_epochs=args.epochs,
            seeds=tuple(args.seeds),
            output_dir=os.path.join(args.output_dir, "bert_checkpoints"),
        )
        bert_bundle = train_and_evaluate_bert_multiseed(
            train_samples, val_samples, test_samples, config=bert_cfg
        )
        sentence_results["Chinese BERT (bert-base-chinese)"] = bert_bundle["representative_metrics"]

    if args.model in ("all", "llm"):
        llm_cfg = LLMEvalConfig(
            provider=args.llm_provider,
            model_name=args.llm_model,
            base_url="https://api.deepseek.com" if args.llm_provider == "deepseek" else None,
            cache_path=os.path.join(args.output_dir, f"{args.llm_model}_sentence_cache.jsonl"),
        )
        sentence_results[f"Zero-Shot LLM ({args.llm_model})"] = evaluate_llm_zero_shot(
            test_samples=test_samples,
            config=llm_cfg,
            text_field="sentence",
        )

    # Diagnostics (char vs jieba, idiom-masked, sentence -> dialogue transfer)
    if args.run_diagnostics:
        if classical_bundles is not None:
            logger.info("--- Diagnostic: Jieba Word-Segmentation Ablation ---")
            jieba_bundles = train_classical_models(train_samples, analyzer="jieba")
            evaluate_classical_models(jieba_bundles, test_samples, text_field="sentence")

            logger.info("--- Diagnostic: Idiom-Masked Shortcut Probe (Classical) ---")
            evaluate_classical_models(classical_bundles, test_samples, text_field="masked_sentence")

            logger.info("--- Diagnostic: Cross-Register Transfer (sentence -> dialogue) ---")
            dialogue_results.update(
                evaluate_classical_models(classical_bundles, test_samples, text_field="dialogue")
            )

        if bert_bundle is not None:
            logger.info("--- Diagnostic: Idiom-Masked Shortcut Probe (BERT) ---")
            evaluate_bert_model(
                bert_bundle["representative_model"],
                bert_bundle["tokenizer"],
                test_samples,
                device=device,
                text_field="masked_sentence",
                mask_idiom_segment=True,
            )
            logger.info("--- Diagnostic: Cross-Register Transfer (BERT sentence -> dialogue) ---")
            dialogue_results["Chinese BERT (bert-base-chinese)"] = evaluate_bert_model(
                bert_bundle["representative_model"],
                bert_bundle["tokenizer"],
                test_samples,
                device=device,
                text_field="dialogue",
            )

        if args.model in ("all", "llm"):
            llm_dlg_cfg = LLMEvalConfig(
                provider=args.llm_provider,
                model_name=args.llm_model,
                base_url="https://api.deepseek.com" if args.llm_provider == "deepseek" else None,
                cache_path=os.path.join(args.output_dir, f"{args.llm_model}_dialogue_cache.jsonl"),
            )
            dialogue_results[f"Zero-Shot LLM ({args.llm_model})"] = evaluate_llm_zero_shot(
                test_samples=test_samples,
                config=llm_dlg_cfg,
                text_field="dialogue",
            )

    # Pairwise McNemar's Tests
    model_names = list(sentence_results.keys())
    mcnemar_summary = {}
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            m1, m2 = model_names[i], model_names[j]
            mcnemar_summary[f"{m1} vs {m2}"] = mcnemar_exact_test(
                y_test, sentence_results[m1]["y_pred"], sentence_results[m2]["y_pred"]
            )

    # Summary output & LaTeX table
    md_table = build_benchmark_comparison_table(sentence_results, table_format="github")
    latex_table = build_latex_results_table(
        sentence_results,
        caption=(
            "Performance comparison on the held-out Idiom-Disjoint test set "
            "(N=120; 60 unseen idioms, 60 literal / 60 idiomatic)."
        ),
        label="tab:main_results",
    )
    print("\n=== MAIN SENTENCE BENCHMARK ===\n" + md_table + "\n")
    print("=== LATEX TABLE ===\n" + latex_table + "\n")

    report_path = os.path.join(args.output_dir, "benchmark_summary.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Chinese Chengyu Disambiguation — Empirical Benchmark Report\n\n")
        f.write(f"- **Split Scheme:** `{'Idiom-Disjoint' if idiom_disjoint else 'Stratified Random'}`\n")
        f.write(f"- **Device:** `{device}`\n")
        f.write(f"- **Splits:** Train={len(train_samples)}, Val={len(val_samples)}, Test={len(test_samples)}\n\n")
        f.write("## Main Sentence Test Set Results\n\n")
        f.write(md_table + "\n\n")
        if dialogue_results:
            f.write("## Cross-Register Generalization (Sentence -> Dialogue)\n\n")
            f.write(build_benchmark_comparison_table(dialogue_results, table_format="github") + "\n\n")
        f.write("## Pairwise Exact McNemar's Tests (Sentence Test Set)\n\n")
        for pair, res in mcnemar_summary.items():
            f.write(
                f"- **{pair}:** a_only={res['a_only_correct']}, b_only={res['b_only_correct']}, "
                f"p={res['p_value']:.4f} ({'significant' if res['significant_05'] else 'n.s.'})\n"
            )
        f.write("\n## LaTeX Table\n\n```latex\n" + latex_table + "\n```\n")
    logger.info(f"Saved report to '{report_path}'.")


if __name__ == "__main__":
    run_pipeline()
