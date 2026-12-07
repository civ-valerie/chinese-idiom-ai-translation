"""Strictly Zero-Shot LLM Benchmark (DeepSeek-R1) for Chinese Chengyu Disambiguation.

Implements Section 3 (Zero-Shot LLM Benchmark) of the SYDE 522 paper:
1. Strict zero-shot prompting: NO labeled demonstrations and NO dataset idioms in prompt.
2. Native support for DeepSeek-R1 (`deepseek-reasoner`), capturing both final label
   and chain-of-thought (`reasoning_content`) for qualitative error analysis.
3. Resumable JSONL disk caching, bounded concurrency, and exponential backoff retries.
4. No silent fallback to mock heuristics during real API evaluation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from config import ID2LABEL, LABEL_IDIOMATIC, LABEL_LITERAL, LLMEvalConfig
from data_loader import IdiomSample
from evaluate import compute_classification_metrics, print_evaluation_summary

logger = logging.getLogger("chengyu_disambiguation.llm_eval")

# STRICTLY ZERO-SHOT PROMPT: No labeled demonstrations, no dataset idioms.
ZERO_SHOT_SYSTEM_PROMPT = """你是一位精通现代汉语语言学与语用语义分析的专家。
你的任务是判断给定的四字成语（Chéngyǔ）在特定上下文中是作为“字面义（literal）”还是“比喻/引申义（idiomatic）”使用。

定义如下：
- literal：该成语直接按其构成汉字的字面含义或具体物理/历史情景进行字面解读，未发生抽象比喻或词义引申。
- idiomatic：该成语作为整体惯用语使用，脱离字面物理情景，用于表达约定俗成的比喻义、象征义或抽象引申义。

请仅依据上下文语境独立判断，并只输出如下合法 JSON 对象（不要输出额外说明）：
{
  "prediction": "literal" 或 "idiomatic",
  "reasoning": "简明扼要的中文判断依据（1-2句话）"
}"""


def build_zero_shot_user_prompt(idiom: str, context: str, context_type: str = "sentence") -> str:
    """Build strictly zero-shot user prompt for a target Chengyu and context."""
    label_cn = "上下文句子" if context_type == "sentence" else "上下文对话"
    return (
        f"目标成语：【{idiom}】\n"
        f"{label_cn}：\n{context}\n\n"
        f"请判断目标成语在上述语境中的用法是 \"literal\" 还是 \"idiomatic\"，并按要求输出 JSON。"
    )


def _sample_cache_key(sample_id: int, idiom: str, context: str, model_name: str) -> str:
    digest = hashlib.sha256(f"{model_name}|{sample_id}|{idiom}|{context}".encode("utf-8")).hexdigest()
    return digest[:16]


def parse_llm_prediction(response_text: str) -> Tuple[Optional[int], str]:
    """Parse JSON or fallback label from LLM response text.

    Returns (label_id_or_None, reasoning_str).
    """
    cleaned = (response_text or "").strip()
    if not cleaned:
        return None, ""

    # 1. JSON block extraction
    try:
        json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        json_text = json_match.group(0) if json_match else cleaned
        data = json.loads(json_text)
        pred_str = str(data.get("prediction", "")).strip().lower()
        reason = str(data.get("reasoning", "")).strip()

        if pred_str in ("literal", "字面", "字面义") or "literal" in pred_str:
            return LABEL_LITERAL, reason
        if pred_str in ("idiomatic", "figurative", "比喻", "比喻义", "引申义") or any(
            k in pred_str for k in ("idiomatic", "figurative", "比喻", "引申")
        ):
            return LABEL_IDIOMATIC, reason
    except Exception:
        pass

    # 2. Explicit keyword fallback
    lower_text = cleaned.lower()
    has_lit = bool(re.search(r"\bliteral\b|字面义", lower_text))
    has_idiom = bool(re.search(r"\b(idiomatic|figurative)\b|比喻义|引申义", lower_text))
    if has_lit and not has_idiom:
        return LABEL_LITERAL, "Parsed via keyword fallback"
    if has_idiom and not has_lit:
        return LABEL_IDIOMATIC, "Parsed via keyword fallback"

    return None, f"Unparseable response: {cleaned[:120]}"


class ZeroShotLLMClassifier:
    """Strictly zero-shot OpenAI-compatible LLM classifier (DeepSeek-R1 default)."""

    def __init__(
        self,
        config: Optional[LLMEvalConfig] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.cfg = config or LLMEvalConfig()
        provider = self.cfg.provider.lower()

        if provider == "deepseek" or "deepseek" in self.cfg.model_name.lower():
            self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
            self.base_url = (
                base_url
                or self.cfg.base_url
                or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
            )
        else:
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            self.base_url = base_url or self.cfg.base_url or os.environ.get("OPENAI_BASE_URL")

        if not self.api_key:
            raise RuntimeError(
                f"Missing API key for provider '{provider}'. "
                f"Set DEEPSEEK_API_KEY / OPENAI_API_KEY in environment or .env."
            )

        from openai import OpenAI

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        logger.info(
            f"Initialized zero-shot client ({self.base_url or 'api.openai.com'}) "
            f"with model '{self.cfg.model_name}'."
        )

    def predict_one(
        self,
        idiom: str,
        context: str,
        context_type: str = "sentence",
    ) -> Dict[str, Any]:
        """Query the LLM for a single zero-shot classification with retry backoff."""
        user_prompt = build_zero_shot_user_prompt(idiom, context, context_type=context_type)
        is_reasoner = "reasoner" in self.cfg.model_name.lower() or self.cfg.model_name.lower().startswith("o1") or self.cfg.model_name.lower().startswith("o3")

        extra_kwargs: Dict[str, Any] = {}
        if not is_reasoner:
            extra_kwargs["temperature"] = self.cfg.temperature
            extra_kwargs["response_format"] = {"type": "json_object"}

        last_err: Optional[Exception] = None
        for attempt in range(1, self.cfg.max_retries + 1):
            t0 = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.cfg.model_name,
                    messages=[
                        {"role": "system", "content": ZERO_SHOT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=self.cfg.max_tokens,
                    **extra_kwargs,
                )
                latency_sec = time.perf_counter() - t0
                msg = response.choices[0].message
                raw_text = msg.content or ""
                cot_text = getattr(msg, "reasoning_content", "") or ""
                pred_id, parsed_reason = parse_llm_prediction(raw_text)

                if pred_id is None and cot_text:
                    # Secondary parse attempt if model answered only in reasoning_content
                    pred_id, _ = parse_llm_prediction(cot_text[-400:])

                parse_failed = pred_id is None
                if parse_failed:
                    pred_id = LABEL_IDIOMATIC  # Explicit fallback flag tracked in metrics

                return {
                    "idiom": idiom,
                    "context": context,
                    "label_id": int(pred_id),
                    "predicted_label": ID2LABEL[int(pred_id)],
                    "parse_failed": parse_failed,
                    "reasoning": parsed_reason,
                    "reasoning_content": cot_text,
                    "raw_response": raw_text,
                    "latency_sec": latency_sec,
                }
            except Exception as exc:
                last_err = exc
                wait_s = self.cfg.retry_base_delay * (2 ** (attempt - 1))
                logger.warning(
                    f"LLM API error on '{idiom}' (attempt {attempt}/{self.cfg.max_retries}): "
                    f"{exc}. Retrying in {wait_s:.1f}s..."
                )
                time.sleep(wait_s)

        raise RuntimeError(f"LLM API failed after {self.cfg.max_retries} attempts for '{idiom}': {last_err}")


def evaluate_llm_zero_shot(
    test_samples: List[IdiomSample],
    config: Optional[LLMEvalConfig] = None,
    api_key: Optional[str] = None,
    text_field: str = "sentence",
    cache_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run strictly zero-shot LLM evaluation across ALL test_samples with JSONL caching."""
    cfg = config or LLMEvalConfig()
    effective_cache = cache_path or cfg.cache_path
    os.makedirs(os.path.dirname(effective_cache) or ".", exist_ok=True)

    # Load existing cached responses
    cache: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(effective_cache):
        with open(effective_cache, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cache[rec["cache_key"]] = rec
        logger.info(f"Loaded {len(cache)} cached LLM predictions from '{effective_cache}'.")

    # Identify uncached samples
    pending: List[Tuple[str, IdiomSample]] = []
    for s in test_samples:
        ctx = s.get_text(text_field)
        key = _sample_cache_key(s.sample_id, s.idiom, ctx, cfg.model_name)
        if key not in cache:
            pending.append((key, s))

    if pending:
        classifier = ZeroShotLLMClassifier(config=cfg, api_key=api_key)
        cache_lock = threading.Lock()
        logger.info(
            f"Querying {cfg.model_name} on {len(pending)} uncached samples "
            f"(field='{text_field}', workers={cfg.max_workers})..."
        )

        def _worker(item: Tuple[str, IdiomSample]) -> Tuple[str, Dict[str, Any]]:
            key, sample = item
            ctx = sample.get_text(text_field)
            res = classifier.predict_one(sample.idiom, ctx, context_type=text_field)
            res["cache_key"] = key
            res["sample_id"] = sample.sample_id
            res["gold_label"] = sample.label
            return key, res

        completed = 0
        with ThreadPoolExecutor(max_workers=cfg.max_workers) as pool:
            futures = [pool.submit(_worker, item) for item in pending]
            for fut in as_completed(futures):
                key, res = fut.result()
                with cache_lock:
                    cache[key] = res
                    with open(effective_cache, "a", encoding="utf-8") as f:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    completed += 1
                    if completed % 15 == 0 or completed == len(pending):
                        logger.info(f"Completed {completed}/{len(pending)} LLM calls.")

    # Assemble ordered predictions matching test_samples 1-for-1
    records: List[Dict[str, Any]] = []
    y_true: List[int] = []
    y_pred: List[int] = []
    latencies: List[float] = []
    parse_failures = 0

    for s in test_samples:
        ctx = s.get_text(text_field)
        key = _sample_cache_key(s.sample_id, s.idiom, ctx, cfg.model_name)
        rec = cache[key]
        records.append(rec)
        y_true.append(s.label)
        y_pred.append(int(rec["label_id"]))
        latencies.append(float(rec.get("latency_sec", 0.0)))
        if rec.get("parse_failed"):
            parse_failures += 1

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_score=None,  # Discrete zero-shot label output (no calibrated probability)
        target_names=["literal", "idiomatic"],
    )
    metrics["y_pred"] = y_pred
    metrics["y_score"] = None
    metrics["records"] = records
    metrics["parse_failures"] = parse_failures
    metrics["avg_latency_ms"] = 1000.0 * float(sum(latencies) / max(1, len(latencies)))
    metrics["total_infer_time_sec"] = float(sum(latencies))

    if verbose:
        print_evaluation_summary(
            metrics,
            model_name=f"Zero-Shot LLM ({cfg.model_name} | {text_field})",
        )
    return metrics
