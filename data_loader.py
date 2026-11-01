"""Data Ingestion and Preprocessing Module for Chinese Chengyu Disambiguation.

This module handles:
1. Ingestion of the Chinese subset of Almheiri/MultIdiom via Hugging Face `datasets`.
2. Target phrase isolation (separating the 4-character idiom from surrounding sentence context).
3. Chinese-specific morphological segmentation and tokenization using `jieba` for classical ML models.
4. Dataset train/validation/test splitting with stratification or idiom-disjoint grouping.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import jieba
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from config import DatasetConfig, LABEL2ID, LABEL_IDIOMATIC, LABEL_LITERAL

logger = logging.getLogger("chengyu_disambiguation.data_loader")

# Common Chinese punctuation and grammatical particles for optional token filtering
CHINESE_PUNCTUATION = set("，。！？；：、“”‘’（）《》【】…—～ \t\n\r")


@dataclass
class IdiomSample:
    """Structured representation of an individual idiom context instance."""

    idiom: str
    sentence: str
    target_phrase: str
    left_context: str
    right_context: str
    label: int
    label_name: str
    dialogue: Optional[str] = None
    definition: Optional[str] = None

    @property
    def surrounding_context(self) -> str:
        """Surrounding context excluding the target idiom."""
        return f"{self.left_context} {self.right_context}".strip()

    @property
    def tagged_sentence(self) -> str:
        """Sentence with target phrase wrapped in explicit structural tags."""
        return f"{self.left_context}[IDIOM]{self.target_phrase}[/IDIOM]{self.right_context}"

    @property
    def sequence_pair(self) -> Tuple[str, str]:
        """Sequence pair for BERT (Target Idiom, Surrounding Sentence)."""
        return (self.idiom, self.sentence)


def isolate_target_phrase_and_context(
    sentence: str, idiom: str
) -> Tuple[str, str, str]:
    """Isolate the target 4-character Chengyu from its surrounding sentence context.

    Handles exact matches as well as linguistic surface variants (e.g., character
    substitutions, traditional/simplified variations, or colloquial reformulations).

    Args:
        sentence: The context sentence containing the idiom.
        idiom: The canonical 4-character Chengyu string.

    Returns:
        Tuple[str, str, str]: (left_context, matched_target_phrase, right_context)
    """
    if not sentence or not idiom:
        return ("", idiom, sentence or "")

    # 1. Exact Substring Search
    exact_idx = sentence.find(idiom)
    if exact_idx != -1:
        left = sentence[:exact_idx]
        target = sentence[exact_idx : exact_idx + len(idiom)]
        right = sentence[exact_idx + len(idiom) :]
        return (left, target, right)

    # 2. Fuzzy Window Search for Variants (e.g., 钩心斗角 vs 勾心斗角, 照壁透光 vs 凿壁偷光)
    # Search for any window of length 4 to 7 that shares >= 3 characters with the idiom
    idiom_chars = set(idiom)
    best_match_span: Optional[Tuple[int, int]] = None
    best_overlap = 0

    for window_len in range(len(idiom), len(idiom) + 3):
        for start_i in range(0, max(1, len(sentence) - window_len + 1)):
            window = sentence[start_i : start_i + window_len]
            overlap = sum(1 for c in window if c in idiom_chars)
            if overlap > best_overlap and overlap >= 3:
                best_overlap = overlap
                best_match_span = (start_i, start_i + window_len)

    if best_match_span is not None:
        start_i, end_i = best_match_span
        left = sentence[:start_i]
        target = sentence[start_i:end_i]
        right = sentence[end_i:]
        return (left, target, right)

    # 3. Fallback: Idiom not matched within sentence; treat sentence as surrounding context
    return ("", idiom, sentence)


class JiebaTokenizer:
    """Chinese tokenization pipeline using jieba with punctuation filtering.
    
    Designed to be directly compatible with scikit-learn's TfidfVectorizer.
    """

    def __init__(
        self,
        strip_punctuation: bool = True,
        user_words: Optional[List[str]] = None,
    ) -> None:
        """Initialize the tokenizer.

        Args:
            strip_punctuation: Whether to filter out standard punctuation marks.
            user_words: Optional list of custom domain vocabulary to register with jieba.
        """
        self.strip_punctuation = strip_punctuation
        if user_words:
            for word in user_words:
                jieba.add_word(word)

    def __call__(self, text: str) -> List[str]:
        """Tokenize a Chinese string into words.

        Args:
            text: Input Chinese text.

        Returns:
            List[str]: List of segmented word tokens.
        """
        tokens = jieba.lcut(text, cut_all=False)
        if self.strip_punctuation:
            tokens = [
                token.strip()
                for token in tokens
                if token.strip() and token not in CHINESE_PUNCTUATION
            ]
        return tokens


def jieba_tokenize(text: str) -> List[str]:
    """Default module-level tokenizer callable for scikit-learn Pipelines."""
    default_tokenizer = JiebaTokenizer(strip_punctuation=True)
    return default_tokenizer(text)


def segment_chinese_text(text: str) -> str:
    """Segment Chinese text into space-delimited words.

    Useful for inspection, manual feature engineering, and fast vectorizer caching.

    Args:
        text: Input Chinese text.

    Returns:
        str: Space-separated segmented tokens.
    """
    tokens = jieba_tokenize(text)
    return " ".join(tokens)


def parse_raw_sample(row: Dict[str, Any]) -> IdiomSample:
    """Transform a raw dataset record into a strongly-typed IdiomSample.

    Args:
        row: Dictionary from Almheiri/MultIdiom.

    Returns:
        IdiomSample: Preprocessed idiom sample with isolated contexts.
    """
    idiom = str(row.get("idiom", "")).strip()
    sentence = str(row.get("sentence", "")).strip()
    raw_type = str(row.get("type", "literal")).strip().lower()

    # Map label to binary integer (0 = literal, 1 = idiomatic/figurative)
    label = LABEL2ID.get(raw_type, LABEL_LITERAL)
    label_name = "idiomatic" if label == LABEL_IDIOMATIC else "literal"

    left_ctx, target_phrase, right_ctx = isolate_target_phrase_and_context(
        sentence, idiom
    )

    return IdiomSample(
        idiom=idiom,
        sentence=sentence,
        target_phrase=target_phrase,
        left_context=left_ctx,
        right_context=right_ctx,
        label=label,
        label_name=label_name,
        dialogue=row.get("dialogue"),
        definition=row.get("idiom_definition_non_english")
        or row.get("idiom_definition"),
    )


def load_multidiom_raw(
    config: Optional[DatasetConfig] = None,
) -> List[Dict[str, Any]]:
    """Load raw records from Hugging Face Almheiri/MultIdiom.

    Args:
        config: DatasetConfig instance.

    Returns:
        List[Dict[str, Any]]: Raw records from the Chinese subset.
    """
    cfg = config or DatasetConfig()
    logger.info(
        f"Loading dataset '{cfg.dataset_name}' (subset='{cfg.subset}', split='{cfg.split}')..."
    )
    dataset = load_dataset(
        cfg.dataset_name,
        cfg.subset,
        split=cfg.split,
        cache_dir=cfg.cache_dir,
    )
    logger.info(f"Loaded {len(dataset)} records from Hugging Face.")
    return [dict(item) for item in dataset]


def load_and_preprocess_multidiom(
    config: Optional[DatasetConfig] = None,
    idiom_disjoint: bool = False,
) -> Tuple[List[IdiomSample], List[IdiomSample], List[IdiomSample]]:
    """Load, preprocess, and partition Almheiri/MultIdiom into Train/Val/Test splits.

    Supports two evaluation paradigms:
    1. Stratified Random Split (default): Guarantees identical class balance across splits.
    2. Idiom-Disjoint Split (`idiom_disjoint=True`): Groups records by unique Chengyu,
       ensuring unseen idioms are evaluated during testing (measuring true generalization).

    Args:
        config: Optional dataset configuration.
        idiom_disjoint: If True, partitions by unique idiom groups.

    Returns:
        Tuple of (train_samples, val_samples, test_samples).
    """
    cfg = config or DatasetConfig()
    raw_records = load_multidiom_raw(cfg)
    samples: List[IdiomSample] = [parse_raw_sample(r) for r in raw_records]

    # Register all four-character Chengyu into jieba dictionary to prevent
    # segmentation into isolated unigrams during classical ML processing
    for s in samples:
        if len(s.idiom) == 4:
            jieba.add_word(s.idiom)

    labels = [s.label for s in samples]

    if idiom_disjoint:
        logger.info("Partitioning data with Idiom-Disjoint Grouping (zero idiom overlap).")
        groups = [s.idiom for s in samples]

        # First split into train_val and test
        gss_test = GroupShuffleSplit(
            n_splits=1, test_size=cfg.test_size, random_state=cfg.random_state
        )
        train_val_idx, test_idx = next(gss_test.split(samples, labels, groups=groups))

        train_val_samples = [samples[i] for i in train_val_idx]
        train_val_labels = [labels[i] for i in train_val_idx]
        train_val_groups = [groups[i] for i in train_val_idx]

        test_samples = [samples[i] for i in test_idx]

        # Next split train_val into train and val
        val_relative_size = cfg.val_size / (1.0 - cfg.test_size)
        gss_val = GroupShuffleSplit(
            n_splits=1, test_size=val_relative_size, random_state=cfg.random_state
        )
        train_sub_idx, val_sub_idx = next(
            gss_val.split(train_val_samples, train_val_labels, groups=train_val_groups)
        )

        train_samples = [train_val_samples[i] for i in train_sub_idx]
        val_samples = [train_val_samples[i] for i in val_sub_idx]
    else:
        logger.info("Partitioning data with Stratified Random Splitting.")
        # Train+Val vs Test
        train_val_samples, test_samples, train_val_y, _ = train_test_split(
            samples,
            labels,
            test_size=cfg.test_size,
            stratify=labels,
            random_state=cfg.random_state,
        )

        # Train vs Val
        val_relative_size = cfg.val_size / (1.0 - cfg.test_size)
        train_samples, val_samples = train_test_split(
            train_val_samples,
            test_size=val_relative_size,
            stratify=train_val_y,
            random_state=cfg.random_state,
        )

    logger.info(
        f"Data partitioned: Train={len(train_samples)}, Val={len(val_samples)}, Test={len(test_samples)}"
    )
    return train_samples, val_samples, test_samples
