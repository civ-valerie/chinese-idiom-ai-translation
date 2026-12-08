"""Data Ingestion and Preprocessing Module for Chinese Chengyu Disambiguation.

Handles:
1. Loading the Chinese subset of Almheiri/MultIdiom via Hugging Face `datasets`.
2. Target phrase isolation (separating the 4-character Chengyu from surrounding context)
   and masked-context generation for shortcut/ablation probing.
3. Idiom-disjoint partitioning (primary evaluation regime, zero idiom overlap) and
   stratified random splitting (secondary baseline comparison).
4. Optional jieba segmentation preserved strictly for the char-vs-word ablation.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import jieba
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from config import DatasetConfig, LABEL2ID, LABEL_IDIOMATIC, LABEL_LITERAL

logger = logging.getLogger("chengyu_disambiguation.data_loader")

CHINESE_PUNCTUATION = set("，。！？；：、“”‘’（）《》【】…—～ \t\n\r\"'")


@dataclass
class IdiomSample:
    """Structured representation of an individual Chinese idiom context instance."""

    sample_id: int
    idiom: str
    sentence: str
    target_phrase: str
    left_context: str
    right_context: str
    label: int
    label_name: str
    dialogue: str = ""
    definition: Optional[str] = None

    @property
    def masked_sentence(self) -> str:
        """Sentence with the target idiom replaced by [MASK] for shortcut ablation."""
        if self.target_phrase and self.target_phrase in self.sentence:
            return self.sentence.replace(self.target_phrase, "[MASK]", 1)
        return self.sentence

    def get_text(self, field: str = "sentence") -> str:
        """Retrieve text representation by field name ('sentence', 'dialogue', 'masked_sentence')."""
        if field == "sentence":
            return self.sentence
        if field == "dialogue":
            return self.dialogue
        if field == "masked_sentence":
            return self.masked_sentence
        raise ValueError(f"Unsupported text field: {field}")


def isolate_target_phrase_and_context(
    sentence: str, idiom: str
) -> Tuple[str, str, str]:
    """Isolate the target 4-character Chengyu from its surrounding sentence context.

    Supports exact substring matches and fuzzy window matching for surface variants.
    """
    if not sentence or not idiom:
        return ("", idiom, sentence or "")

    exact_idx = sentence.find(idiom)
    if exact_idx != -1:
        return (
            sentence[:exact_idx],
            sentence[exact_idx : exact_idx + len(idiom)],
            sentence[exact_idx + len(idiom) :],
        )

    # Fuzzy window search for orthographic variants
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
        return (sentence[:start_i], sentence[start_i:end_i], sentence[end_i:])

    return ("", idiom, sentence)


@lru_cache(maxsize=4096)
def _jieba_tokenize_cached(text: str) -> Tuple[str, ...]:
    tokens = jieba.lcut(text, cut_all=False)
    return tuple(t.strip() for t in tokens if t.strip() and t not in CHINESE_PUNCTUATION)


def jieba_tokenize(text: str) -> List[str]:
    """Word-level Chinese tokenizer using jieba (cached; used for char vs. word ablation)."""
    return list(_jieba_tokenize_cached(text))


def parse_raw_sample(row: Dict[str, Any], sample_id: int) -> IdiomSample:
    """Transform a raw Almheiri/MultIdiom record into a typed IdiomSample."""
    idiom = str(row.get("idiom", "")).strip()
    sentence = str(row.get("sentence", "")).strip()
    dialogue = str(row.get("dialogue", "") or "").strip()
    raw_type = str(row.get("type", "literal")).strip().lower()

    label = LABEL2ID.get(raw_type, LABEL_LITERAL)
    label_name = "idiomatic" if label == LABEL_IDIOMATIC else "literal"

    left_ctx, target_phrase, right_ctx = isolate_target_phrase_and_context(sentence, idiom)

    return IdiomSample(
        sample_id=sample_id,
        idiom=idiom,
        sentence=sentence,
        target_phrase=target_phrase,
        left_context=left_ctx,
        right_context=right_ctx,
        label=label,
        label_name=label_name,
        dialogue=dialogue,
        definition=row.get("idiom_definition_non_english") or row.get("idiom_definition"),
    )


def load_multidiom_raw(config: Optional[DatasetConfig] = None) -> List[Dict[str, Any]]:
    """Load raw records from Hugging Face Almheiri/MultIdiom."""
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


def compute_dataset_statistics(samples: List[IdiomSample]) -> Dict[str, Any]:
    """Compute descriptive statistics for dataset reporting in Section 4."""
    lit = [s for s in samples if s.label == LABEL_LITERAL]
    fig = [s for s in samples if s.label == LABEL_IDIOMATIC]
    idiom_counts = Counter(s.idiom for s in samples)

    return {
        "total_samples": len(samples),
        "unique_idioms": len(idiom_counts),
        "literal_count": len(lit),
        "idiomatic_count": len(fig),
        "sentence_len_literal_mean": float(np.mean([len(s.sentence) for s in lit])) if lit else 0.0,
        "sentence_len_literal_std": float(np.std([len(s.sentence) for s in lit])) if lit else 0.0,
        "sentence_len_idiomatic_mean": float(np.mean([len(s.sentence) for s in fig])) if fig else 0.0,
        "sentence_len_idiomatic_std": float(np.std([len(s.sentence) for s in fig])) if fig else 0.0,
        "dialogue_len_literal_mean": float(np.mean([len(s.dialogue) for s in lit])) if lit else 0.0,
        "dialogue_len_idiomatic_mean": float(np.mean([len(s.dialogue) for s in fig])) if fig else 0.0,
        "exact_match_sentence_rate": float(
            np.mean([s.idiom in s.sentence for s in samples])
        ) if samples else 0.0,
        "exact_match_dialogue_rate": float(
            np.mean([s.idiom in s.dialogue for s in samples])
        ) if samples else 0.0,
    }


def load_and_preprocess_multidiom(
    config: Optional[DatasetConfig] = None,
    idiom_disjoint: bool = True,
) -> Tuple[List[IdiomSample], List[IdiomSample], List[IdiomSample]]:
    """Load, preprocess, and partition Almheiri/MultIdiom into Train/Val/Test splits.

    Defaults to Idiom-Disjoint Grouping (`idiom_disjoint=True`), ensuring zero overlap
    of Chengyu between train, validation, and test sets to evaluate true generalization
    to unseen idioms.
    """
    cfg = config or DatasetConfig()
    raw_records = load_multidiom_raw(cfg)
    samples: List[IdiomSample] = [
        parse_raw_sample(r, idx) for idx, r in enumerate(raw_records)
    ]

    labels = [s.label for s in samples]

    if idiom_disjoint:
        logger.info("Partitioning data with Idiom-Disjoint Grouping (zero idiom overlap).")
        groups = [s.idiom for s in samples]

        gss_test = GroupShuffleSplit(
            n_splits=1, test_size=cfg.test_size, random_state=cfg.random_state
        )
        train_val_idx, test_idx = next(gss_test.split(samples, labels, groups=groups))

        train_val_samples = [samples[i] for i in train_val_idx]
        train_val_labels = [labels[i] for i in train_val_idx]
        train_val_groups = [groups[i] for i in train_val_idx]
        test_samples = [samples[i] for i in test_idx]

        val_relative_size = cfg.val_size / (1.0 - cfg.test_size)
        gss_val = GroupShuffleSplit(
            n_splits=1, test_size=val_relative_size, random_state=cfg.random_state
        )
        train_sub_idx, val_sub_idx = next(
            gss_val.split(train_val_samples, train_val_labels, groups=train_val_groups)
        )

        train_samples = [train_val_samples[i] for i in train_sub_idx]
        val_samples = [train_val_samples[i] for i in val_sub_idx]

        # Sanity assert zero idiom overlap
        tr_idioms = {s.idiom for s in train_samples}
        va_idioms = {s.idiom for s in val_samples}
        te_idioms = {s.idiom for s in test_samples}
        assert tr_idioms.isdisjoint(te_idioms), "Data leak: idiom overlap between train and test!"
        assert tr_idioms.isdisjoint(va_idioms), "Data leak: idiom overlap between train and val!"
        assert va_idioms.isdisjoint(te_idioms), "Data leak: idiom overlap between val and test!"
    else:
        logger.info("Partitioning data with Stratified Random Splitting.")
        train_val_samples, test_samples, train_val_y, _ = train_test_split(
            samples,
            labels,
            test_size=cfg.test_size,
            stratify=labels,
            random_state=cfg.random_state,
        )
        val_relative_size = cfg.val_size / (1.0 - cfg.test_size)
        train_samples, val_samples = train_test_split(
            train_val_samples,
            test_size=val_relative_size,
            stratify=train_val_y,
            random_state=cfg.random_state,
        )

    # Register ONLY training-split 4-character Chengyu in jieba (no val/test vocabulary leakage)
    for idiom in {s.idiom for s in train_samples}:
        if len(idiom) == 4:
            jieba.add_word(idiom)
    _jieba_tokenize_cached.cache_clear()

    logger.info(
        f"Data partitioned: Train={len(train_samples)} ({len({s.idiom for s in train_samples})} idioms), "
        f"Val={len(val_samples)} ({len({s.idiom for s in val_samples})} idioms), "
        f"Test={len(test_samples)} ({len({s.idiom for s in test_samples})} idioms)"
    )
    return train_samples, val_samples, test_samples
