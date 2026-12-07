"""Configuration settings and hardware device detection for Chinese Chengyu Disambiguation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("chengyu_disambiguation")

# Label mappings
LABEL_LITERAL: int = 0
LABEL_IDIOMATIC: int = 1

LABEL2ID: Dict[str, int] = {
    "literal": LABEL_LITERAL,
    "figurative": LABEL_IDIOMATIC,
    "idiomatic": LABEL_IDIOMATIC,
}

ID2LABEL: Dict[int, str] = {
    LABEL_LITERAL: "literal",
    LABEL_IDIOMATIC: "idiomatic",
}


def get_torch_device() -> torch.device:
    """Detect and return the best available PyTorch acceleration device.

    Prefers NVIDIA CUDA (e.g. Google Colab GPUs), then Apple Silicon MPS, then CPU.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using NVIDIA CUDA acceleration: {torch.cuda.get_device_name(0)}.")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
        logger.info("Using Apple Silicon hardware acceleration: MPS.")
    else:
        device = torch.device("cpu")
        logger.info("Hardware acceleration unavailable. Falling back to CPU.")
    return device


@dataclass
class DatasetConfig:
    """Dataset configuration parameters."""

    dataset_name: str = "Almheiri/MultIdiom"
    subset: str = "Chinese"
    split: str = "all_"
    test_size: float = 0.20
    val_size: float = 0.10
    random_state: int = 42
    cache_dir: str | None = None


@dataclass
class ClassicalModelConfig:
    """Hyperparameters for paper-faithful Character N-Gram TF-IDF + Linear Models."""

    analyzer: str = "char"
    ngram_range: Tuple[int, int] = (1, 3)
    ngram_range_grid: Tuple[Tuple[int, int], ...] = ((1, 2), (1, 3), (1, 4), (2, 4))
    max_features: int | None = None
    min_df: int = 1
    norm: str = "l2"
    sublinear_tf: bool = False
    c_grid: Tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
    logreg_c: float = 1.0
    logreg_max_iter: int = 2000
    svm_c: float = 1.0
    svm_loss: str = "hinge"
    svm_max_iter: int = 10000
    cv_folds: int = 5
    random_state: int = 42


@dataclass
class BertConfig:
    """Hyperparameters for Chinese BERT Sequence Classification."""

    model_name_or_path: str = "bert-base-chinese"
    max_length: int = 128
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_train_epochs: int = 4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    output_dir: str = "./saved_models/bert_chengyu"
    logging_steps: int = 10
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    seeds: Tuple[int, ...] = (42, 123, 456)
    seed: int = 42


@dataclass
class LLMEvalConfig:
    """Configuration for strictly zero-shot LLM benchmarking (DeepSeek-R1 default)."""

    provider: str = "deepseek"
    model_name: str = "deepseek-reasoner"
    api_key_env_var: str = "DEEPSEEK_API_KEY"
    base_url: str | None = "https://api.deepseek.com"
    temperature: float = 0.0
    max_tokens: int = 2048
    max_workers: int = 5
    max_retries: int = 4
    retry_base_delay: float = 2.0
    cache_path: str = "results/deepseek_r1_cache.jsonl"
