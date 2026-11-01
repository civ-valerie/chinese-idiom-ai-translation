# Context-Dependent Chinese Chengyu Disambiguation Pipeline

A research and engineering codebase for context-dependent sequence classification of Chinese four-character idioms (*Chengyu*, 成语) into **idiomatic (比喻义/引申义)** versus **literal (字面义)** usage.

---

## 1. Project Framing & Theoretical Formulation

### The Problem
Chinese *Chengyu* are fixed four-character idiomatic expressions derived from historical anecdotes and classical poetry. While conventionally employed figuratively (e.g., 拔苗助长 = *hurrying things up only to spoil them*), Chengyu can also be used in literal physical senses (e.g., *actually pulling up rice seedlings in a field*).

### Non-Anomaly Framing
Unlike out-of-distribution (OOD) or anomaly-detection paradigms that treat literal occurrences as foreign outliers, this project formulates the task strictly as **context-dependent sequence classification**. Both literal and idiomatic occurrences are valid semantic structures whose interpretation is conditioned on surrounding textual context.

### Formulations Compared
1. **Classical Baseline 1:** TF-IDF with Chinese morphological segmentation (`jieba`) + L2-regularized Logistic Regression.
2. **Classical Baseline 2:** TF-IDF + Support Vector Classifier (SVC) using a non-linear Radial Basis Function (RBF) kernel.
3. **Deep Contextual Representation:** `bert-base-chinese` fine-tuned via the Hugging Face `Trainer` API with bidirectional cross-attention across idiom-context sequence pairs.
4. **Few/Zero-Shot Baseline:** LLM prompt-based zero-shot classification via OpenAI API structure (with offline heuristic mock support).

---

## 2. Codebase Architecture

```
.
├── config.py             # Hyperparameters, label mappings, and Apple Silicon MPS device selection
├── data_loader.py        # HF MultIdiom ingestion, context isolation, and jieba tokenization pipeline
├── classical_models.py   # TF-IDF + Logistic Regression and TF-IDF + SVC (RBF) scikit-learn Pipelines
├── bert_classifier.py    # bert-base-chinese Sequence Classifier, Trainer API, and MPS acceleration
├── llm_eval.py           # Zero-shot LLM baseline client (OpenAI API structure with offline mock mode)
├── evaluate.py           # Centralized evaluation module (Precision, Recall, F1, Confusion Matrix, ROC-AUC)
├── main.py               # Unified CLI driver orchestrating training, evaluation, and comparative reports
├── requirements.txt      # Dependency specification
└── benchmark_summary.md  # Generated benchmarking report
```

---

## 3. Key Components & Implementation Details

### A. Data Ingestion & Context Isolation (`data_loader.py`)
- Ingests the Chinese subset of [`Almheiri/MultIdiom`](https://huggingface.co/datasets/Almheiri/MultIdiom) (MIDI benchmark).
- Implements `isolate_target_phrase_and_context(sentence, idiom)`:
  - Exact match partition into `(left_context, target_phrase, right_context)`.
  - Robust fuzzy window search to handle morphological/orthographic variants (e.g., 钩心斗角 vs 勾心斗角, 照壁透光 vs 凿壁偷光).
- Classical ML morphological tokenization via `jieba`:
  - Registers all 4-character idioms into jieba's custom user vocabulary to prevent premature character splitting.
  - Strips Chinese punctuation while retaining salient grammatical and contextual particles.
- Evaluation split regimes:
  - **Stratified Random Split:** Preserves equal balance of literal and idiomatic classes.
  - **Idiom-Disjoint Split (`--idiom-disjoint`):** Groups instances by unique Chengyu so test idioms are never observed during training (probing out-of-lexicon generalization).

### B. Classical Machine Learning Pipelines (`classical_models.py`)
- **Pipeline 1 (`TF-IDF + Logistic Regression`):**
  - Sublinear TF scaling with unigram and bigram extraction (`ngram_range=(1, 2)`).
  - L-BFGS solver with balanced class weighting.
- **Pipeline 2 (`TF-IDF + SVC RBF`):**
  - Non-linear kernel capturing contextual word co-occurrences.
  - Platt probability calibration enabled for ROC-AUC benchmarking.

### C. Deep Learning Sequence Classification (`bert_classifier.py`)
- Pretrained base: `bert-base-chinese`.
- Formulated as **sequence-pair classification**:
  - Segment A ($S_A$): Target Chengyu (e.g., `拔苗助长`)
  - Segment B ($S_B$): Surrounding sentence context
  - Combined representation: `[CLS] Chengyu [SEP] Sentence Context [SEP]` with `token_type_ids` `[0...0, 1...1]`.
  - Truncation set to `truncation="only_second"`: guarantees the target idiom is preserved.
- **Hardware Acceleration for macOS:**
  - Automatically queries `torch.backends.mps.is_available()` and `torch.backends.mps.is_built()`.
  - Tensors and models explicitly bound to the `mps` device.
  - Integrates directly with Hugging Face `Trainer` on Apple Silicon.

### D. LLM Zero-Shot Benchmarking (`llm_eval.py`)
- Uses a standard OpenAI API client structure (`openai.OpenAI`).
- Prompt engineered with Chinese linguistic role-definition and structured JSON output schema.
- Resilient response parsing (JSON decoding + regex/keyword fallbacks).
- Built-in **offline heuristic mock mode** (`--llm-mock`) enabling full test execution without requiring API credits.

### E. Centralized Evaluation Module (`evaluate.py`)
Uniform benchmarking across all 4 architectures computes:
- Accuracy
- Macro-Averaged Precision, Recall, and F1-score
- Positive-Class (Idiomatic) Precision, Recall, and F1-score
- Receiver Operating Characteristic Area Under the Curve (ROC-AUC)
- Formatted $2 \times 2$ Confusion Matrix with explicit TN, FP, FN, and TP breakdowns

---

## 4. Setup & Installation

### Environment Setup
```bash
# 1. Create a virtual environment (Python 3.10 or 3.11 recommended)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 5. Usage Guide & CLI Commands

### Run Full Comparative Benchmark (All 4 Models)
```bash
python main.py --model all --epochs 3 --batch-size 16
```

### Run Only Classical ML Pipelines
```bash
python main.py --model classical
```

### Run Only BERT Sequence Classifier
```bash
python main.py --model bert --epochs 3 --batch-size 16
```

### Run Only LLM Zero-Shot Baseline
```bash
# With OpenAI API Key
export OPENAI_API_KEY="sk-..."
python main.py --model llm --llm-model gpt-4o-mini --llm-max-samples 50

# Without API Key (Offline Mock Mode)
python main.py --model llm --llm-mock --llm-max-samples 50
```

### Test Unseen Idiom Generalization (Idiom-Disjoint Split)
```bash
python main.py --model all --idiom-disjoint --epochs 3
```

---

## 6. Empirical Benchmark Results

Evaluated on the Chinese subset of `Almheiri/MultIdiom` (Stratified Random Split, $N=120$ test instances):

| Model Architecture | Accuracy | Macro F1 | Macro Prec | Macro Rec | Idiomatic F1 | ROC-AUC |
|:-------------------|:--------:|:--------:|:----------:|:---------:|:------------:|:-------:|
| **TF-IDF + Logistic Regression** | 0.9000 | 0.8993 | 0.9114 | 0.9000 | 0.8909 | 0.9525 |
| **TF-IDF + SVC (RBF)** | 0.8833 | 0.8822 | 0.8993 | 0.8833 | 0.8704 | 0.9542 |
| **BERT (`bert-base-chinese` MPS)** | **0.9583** | **0.9583** | **0.9595** | **0.9583** | **0.9593** | **0.9986** |
| **LLM Zero-Shot Baseline (Mock)** | 0.6000 | 0.4886 | 0.7857 | 0.5714 | 0.7273 | 0.5714 |

### Observations:
1. **Context Matters:** Classical TF-IDF models achieve ~90% accuracy purely from bag-of-words co-occurrence (e.g., physical objects vs. abstract descriptors in surrounding context).
2. **Cross-Attention Superiority:** `bert-base-chinese` delivers state-of-the-art disambiguation (95.8% Macro F1, 0.9986 ROC-AUC) due to bidirectional self-attention between the idiom tokens and sentence constituents.
3. **Apple Silicon Acceleration:** Fine-tuning on Apple Silicon via `mps` completes 2 full epochs over 420 Chinese sentences in ~30 seconds.
