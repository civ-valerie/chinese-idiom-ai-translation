# Evaluating Chinese Idiom Recognition Using Machine Learning Techniques

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/civ-valerie/chinese-idiom-ai-translation/blob/main/chengyu_idiom_benchmark_colab.ipynb)

An empirical evaluation developed for **SYDE 522 (Foundations of AI)** final paper: *Evaluating Chinese Idiom Recognition in Chinese-to-English Translations using Machine Learning Techniques*.

---

## 1. Research Objective

Chinese four-character idioms (*Chéngyǔ*, 成语) are non-compositional expressions whose figurative meanings cannot be derived from their individual characters. Misclassifying idiomatic usage as literal causes severe downstream failures in Chinese-to-English machine translation.

This repository benchmarks four distinct AI/ML paradigms on context-dependent binary idiomaticity detection (`literal` = `0` vs. `idiomatic` = `1`) using the Chinese subset of [`Almheiri/MultIdiom`](https://huggingface.co/datasets/Almheiri/MultIdiom) ($N = 600$ instances across 299 unique *Chéngyǔ*, balanced 300 literal / 300 idiomatic):

1. **TF-IDF (Character N-Grams) + Logistic Regression (L2):** Interpretable probabilistic linear baseline using overlapping character n-grams (L2 unit-normalized, train-only IDF), with 5-fold Idiom-Disjoint `GroupKFold` tuning and feature weight auditing.
2. **TF-IDF (Character N-Grams) + Linear SVM (Hinge Loss):** Maximum-margin linear classifier (`LinearSVC(loss="hinge")`) over the same character n-gram space, tuned via 5-fold Idiom-Disjoint `GroupKFold`.
3. **Fine-Tuned `bert-base-chinese`:** Bidirectional Transformer sequence-pair classifier (`[CLS] Chéngyǔ [SEP] Context [SEP]`, `truncation="only_second"`) fine-tuned across 3 random seeds (`42, 123, 456`) with validation Macro-F1 checkpoint selection.
4. **Zero-Shot `DeepSeek-R1` (`deepseek-reasoner`):** Strictly zero-shot reasoning LLM benchmark (zero labeled demonstrations, zero dataset idioms in prompt) evaluated on the exact same held-out test set with resumable JSONL caching.

---

## 2. Experimental Protocol & Diagnostics

### Idiom-Disjoint Partitioning
To ensure zero idiom overlap in training and testing, records are grouped by unique *Chéngyǔ* (`GroupShuffleSplit`). This ensures that test idioms are never seen during training or validation. The following 80-20 training to test splits are shown below:

| Split | Samples ($N$) | Unique Idioms | Literal | Idiomatic |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 420 | 209 | 210 | 210 |
| **Validation** | 60 | 30 | 30 | 30 |
| **Test (Held-Out)** | 120 | 60 | 60 | 60 |

### Focused Diagnostic Probes
Four additional experiments were conducted to examine model behaviour and identify potential limitations:
- Character N-Grams vs. jieba Segmentation: Compares character-level n-grams with word-level segmentation to determine which approach performs better for Chinese TF-IDF classification.
- Logistic Regression Weight Analysis: Examines the highest-weighted character n-grams for each class to understand which features contribute most to literal and idiomatic predictions.
- Idiom-Masked Context-Only Probe ([MASK]): Hides the Chéngyǔ from each sentence to test whether models can distinguish literal and idiomatic usage based on surrounding context alone.
- Cross-Register Generalization (sentence → dialogue): Tests whether models trained on sentence-based examples can generalize to conversational dialogue. Performance is evaluated on the same 60 held-out idioms (N = 120), with results compared against zero-shot DeepSeek-R1.

- 
### Metrics & Statistical Rigor
All models are evaluated on identical test instances using **Accuracy**, **Macro-F1** (primary metric), **Literal F1**, **Idiomatic F1**, **Idiomatic Recall** (translation-critical), **ROC-AUC** (for continuous-score models), **95% bootstrap confidence intervals** (5,000 resamples), and **exact two-sided McNemar's tests** for pairwise model comparisons.

---

## 3. How to Run This Code

[chengyu_idiom_benchmark_colab.ipynb](chengyu_idiom_benchmark_colab.ipynb) is 100% self-contained and requires no local file uploads. To run, either open in Google Colab or upload `chengyu_idiom_benchmark_colab.ipynb`. Ensure that the hardware is switched to **T4 GPU** for speed up runtime. Next, add a `DEEPSEEK_API_KEY` in Colab's Secrets tab. Finally, click run all to see notebook results. 

This code can also be run locally with:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt

# copy .env.example -> .env and set DEEPSEEK_API_KEY
cp .env.example .env

python main.py --model all --run-diagnostics

# Or choose to run individual models
python main.py --model classical --run-diagnostics
python main.py --model bert --epochs 4 --seeds 42 123 456
python main.py --model llm --llm-model deepseek-reasoner
```

### Generated Artifacts (`chengyu_results.zip`)
- `figures/fig1_confusion_matrices.{png,pdf}` — 2×2 confusion matrix grid across all 4 models.
- `figures/fig2_roc_curves.{png,pdf}` — ROC curves for the 4 models.
- `figures/fig3_logreg_feature_weights.{png,pdf}` — Top weighted Chinese character n-grams.
- `figures/fig4_generalization_transfer.{png,pdf}` — In-domain Sentence vs. Idiom-Masked vs. Cross-Register Dialogue Macro-F1 comparison.
- `latex_tables.tex` — Publication-ready `booktabs` LaTeX tables.
- `all_results.json` — Complete structured metrics, CIs, McNemar $p$-values, and ablations.
- `sentence_error_cases.csv` & `dialogue_error_cases.csv` — Per-sample error tables with DeepSeek-R1 reasoning snippets.
- `deepseek_r1_*_cache.jsonl` — Raw LLM responses, saved for reproducibility.

---

## 4. Repository Structure

```text
.
├── chengyu_idiom_benchmark_colab.ipynb  # Self-contained Colab GPU benchmark notebook
├── config.py                            # Hyperparameters, label mappings, CUDA/MPS/CPU device selection
├── data_loader.py                       # Almheiri/MultIdiom loader, Idiom-Disjoint splits, masking & stats
├── classical_models.py                  # Char n-gram TF-IDF + L2 LogReg & Linear SVM (GroupKFold CV + weight audit)
├── bert_classifier.py                   # Multi-seed bert-base-chinese sequence-pair Trainer & evaluator
├── llm_eval.py                          # Strictly zero-shot DeepSeek-R1 client with JSONL cache & concurrency
├── evaluate.py                          # Standardized metrics, 95% bootstrap CIs, McNemar's test & LaTeX export
├── main.py                              # Local CLI runner mirroring the Colab experimental protocol
├── requirements.txt                     # Python dependencies
├── .env.example                         # Template for API key environment variables
└── README.md                            # Project documentation
```

