"""Configuration settings and hardware device detection for Chengyu Disambiguation."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict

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
    
    Defaults to Apple Silicon Metal Performance Shaders ('mps') where available,
    falling back to CUDA if present, and finally CPU.
    
    Returns:
        torch.device: The selected execution device.
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
        logger.info("Using Apple Silicon hardware acceleration: MPS (Metal Performance Shaders).")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using NVIDIA CUDA hardware acceleration: {torch.cuda.get_device_name(0)}.")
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
    """Hyperparameters for Classical ML Pipelines (TF-IDF + LogReg / SVC)."""
    max_features: int = 5000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 1
    logreg_c: float = 1.0
    logreg_max_iter: int = 1000
    svc_c: float = 1.0
    svc_kernel: str = "rbf"
    svc_gamma: str = "scale"
    random_state: int = 42


@dataclass
class BertConfig:
    """Hyperparameters for Deep Learning Sequence Classification."""
    model_name_or_path: str = "bert-base-chinese"
    max_length: int = 128
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_train_epochs: int = 4
    warmup_steps: int = 20
    weight_decay: float = 0.01
    output_dir: str = "./saved_models/bert_chengyu"
    logging_steps: int = 10
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    seed: int = 42


@dataclass
class LLMEvalConfig:
    """Configuration for LLM zero-shot benchmarking."""
    provider: str = "openai"  # "openai" or "deepseek"
    model_name: str = "gpt-4o-mini"
    api_key_env_var: str = "OPENAI_API_KEY"
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int = 512
    batch_delay_seconds: float = 0.50
