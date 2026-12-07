# Evaluating Chinese Idiom Recognition Using Machine Learning Techniques

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/civ-valerie/chinese-idiom-ai-translation/blob/main/chengyu_idiom_benchmark_colab.ipynb)

Empirical evaluation codebase and self-contained Google Colab GPU notebook for **SYDE 522 (Foundations of AI)** — *Evaluating Chinese Idiom Recognition in Chinese-to-English Translations using Machine Learning Techniques*.

---

## 1. Research Objective

Chinese four-character idioms (*Chéngyǔ*, 成语) are non-compositional expressions whose figurative meanings cannot be derived from their individual characters. Misclassifying idiomatic usage as literal causes severe downstream failures in Chinese-to-English machine translation.

This repository benchmarks three distinct AI/ML paradigms on **context-dependent binary idiomaticity detection** (`literal` = `0` vs. `idiomatic` = `1`) using the Chinese subset of [`Almheiri/MultIdiom`](https://huggingface.co/datasets/Almheiri/MultIdiom) ($N = 600$ instances across 299 unique *Chéngyǔ*, balanced 300 literal / 300 idiomatic):

1. **TF-IDF (Character N-Grams) + Logistic Regression (L2):** Interpretable probabilistic linear baseline using overlapping character n-grams (L2 unit-normalized, train-only IDF), with 5-fold Idiom-Disjoint `GroupKFold` tuning and feature weight auditing.
2. **TF-IDF (Character N-Grams) + Linear SVM (Hinge Loss):** Maximum-margin linear classifier (`LinearSVC(loss="hinge")`) over the same character n-gram space, tuned via 5-fold Idiom-Disjoint `GroupKFold`.
3. **Fine-Tuned `bert-base-chinese`:** Bidirectional Transformer sequence-pair classifier (`[CLS] Chéngyǔ [SEP] Context [SEP]`, `truncation="only_second"`) fine-tuned across 3 random seeds (`42, 123, 456`) with validation Macro-F1 checkpoint selection.
4. **Zero-Shot `DeepSeek-R1` (`deepseek-reasoner`):** Strictly zero-shot reasoning LLM benchmark (zero labeled demonstrations, zero dataset idioms in prompt) evaluated on the exact same held-out test set with resumable JSONL caching.

---

## 2. Experimental Protocol & Diagnostics

### Idiom-Disjoint Partitioning (Zero Idiom Overlap)
Records are grouped by unique *Chéngyǔ* (`GroupShuffleSplit`) so that test idioms are never seen during training or validation:

| Split | Samples ($N$) | Unique Idioms | Literal | Idiomatic |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 420 | 209 | 210 | 210 |
| **Validation** | 60 | 30 | 30 | 30 |
| **Test (Held-Out)** | 120 | 60 | 60 | 60 |

### Focused Diagnostic Probes
- **Character N-Grams vs. `jieba` Word Segmentation Ablation:** Empirically tests whether whitespace-free character n-grams outperform morphological word segmentation for Chinese TF-IDF baselines.
- **Logistic Regression Weight Audit:** Extracts top literal-favoring and idiomatic-favoring character n-grams to inspect what sparse linear models rely on.
- **Idiom-Masked Context-Only Probe (`[MASK]`):** Evaluates trained models with the *Chéngyǔ* hidden to measure reliance on sentence-level stylistic cues.
- **Cross-Register Generalization (`sentence` → `dialogue`):** Evaluates sentence-trained models zero-transfer on the conversational `dialogue` contexts of the exact same 60 held-out unseen idioms ($N = 120$), directly alongside zero-shot `DeepSeek-R1`.

### Metrics & Statistical Rigor
All models are evaluated on identical test instances using **Accuracy**, **Macro-F1** (primary metric), **Literal F1**, **Idiomatic F1**, **Idiomatic Recall** (translation-critical), **ROC-AUC** (for continuous-score models), **95% bootstrap confidence intervals** (5,000 resamples), and **exact two-sided McNemar's tests** for pairwise model comparisons.

---

## 3. Running on Google Colab (Recommended)

[chengyu_idiom_benchmark_colab.ipynb](chengyu_idiom_benchmark_colab.ipynb) is 100% self-contained and requires no local file uploads.

1. Click the **Open in Colab** badge above (or upload `chengyu_idiom_benchmark_colab.ipynb` to Google Colab).
2. Switch hardware to **Runtime → Change runtime type → T4 GPU**.
3. Add `DEEPSEEK_API_KEY` in Colab **Secrets** (key icon in the left sidebar) and enable notebook access — or paste it when prompted in Cell 2.
4. Click **Runtime → Run all** (~5–7 minutes total on a T4 GPU).
5. Save the executed notebook (`File → Download → Download .ipynb`) and the auto-downloaded `chengyu_results.zip`.

### Generated Artifacts (`chengyu_results.zip`)
- `figures/fig1_confusion_matrices.{png,pdf}` — 2×2 confusion matrix grid across all 4 models.
- `figures/fig2_roc_curves.{png,pdf}` — ROC curves for TF-IDF + LogReg, Linear SVM, and BERT + DeepSeek-R1 operating point.
- `figures/fig3_logreg_feature_weights.{png,pdf}` — Top weighted Chinese character n-grams (CJK font auto-configured).
- `figures/fig4_generalization_transfer.{png,pdf}` — In-domain Sentence vs. Idiom-Masked vs. Cross-Register Dialogue Macro-F1 comparison.
- `latex_tables.tex` — Publication-ready `booktabs` LaTeX tables.
- `all_results.json` — Complete structured metrics, CIs, McNemar $p$-values, and ablations.
- `sentence_error_cases.csv` & `dialogue_error_cases.csv` — Per-sample error tables with DeepSeek-R1 reasoning snippets.
- `deepseek_r1_*_cache.jsonl` — Cached raw LLM responses and chain-of-thought traces for reproducibility.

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

---

## 5. Local CLI Usage (Optional)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt

# 2. Configure API key (copy .env.example -> .env and set DEEPSEEK_API_KEY)
cp .env.example .env

# 3. Run full benchmark + diagnostics (Idiom-Disjoint by default)
python main.py --model all --run-diagnostics

# 4. Run individual model families
python main.py --model classical --run-diagnostics
python main.py --model bert --epochs 4 --seeds 42 123 456
python main.py --model llm --llm-model deepseek-reasoner
```
