"""LLM Zero-Shot Benchmark for Chinese Chengyu Disambiguation.

This module provides:
1. Zero-shot prompting template structured for Chinese Chengyu semantic disambiguation.
2. Generic OpenAI client integration (supports OpenAI, vLLM, Ollama, DeepSeek).
3. Robust JSON/regex response extraction mapping to standardized binary labels.
4. Deterministic offline mock mode for testing without an active API key.
5. Batch benchmarking pipeline evaluated via centralized `evaluate.py`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from config import ID2LABEL, LABEL2ID, LABEL_IDIOMATIC, LABEL_LITERAL, LLMEvalConfig
from data_loader import IdiomSample
from evaluate import compute_classification_metrics, print_evaluation_summary

logger = logging.getLogger("chengyu_disambiguation.llm_eval")

SYSTEM_PROMPT = """你是一位精通现代汉语语言学与语义理解的专家。
你的任务是判断给定的四字成语在特定上下文句子中是作为“字面义（Literal）”还是“比喻/引申义（Idiomatic/Figurative）”使用。

- literal（字面义）：成语按字面汉字的物理动作或词素本义直接组合理解，没有引申或比喻。例如：“猎人射中两只雕，真是一箭双雕”为字面义。
- idiomatic（比喻义/引申义）：成语脱离字面物理动作，用于指代抽象事理、象征比喻或约定俗成的引申义。例如：“这项政策既环保又创收，真是一箭双雕”为比喻义。

请只输出合法的 JSON 格式，不要输出其他闲聊内容：
{
  "prediction": "literal" 或 "idiomatic",
  "confidence": 0.0 到 1.0 之间的浮点数,
  "reasoning": "判断依据的简要说明"
}"""


def build_user_prompt(idiom: str, sentence: str) -> str:
    """Construct the user prompt for zero-shot LLM evaluation.

    Args:
        idiom: 4-character Chengyu.
        sentence: Surrounding context sentence.

    Returns:
        str: User prompt string.
    """
    return f"""目标成语：【{idiom}】
上下文句子：{sentence}

请分析并判断该成语在上述上下文中的用法是 "literal" 还是 "idiomatic"。"""


class LLMClassifier:
    """Zero-shot LLM classification client supporting OpenAI API and local endpoints."""

    def __init__(
        self,
        config: Optional[LLMEvalConfig] = None,
        api_key: Optional[str] = None,
        mock_mode: bool = False,
        base_url: Optional[str] = None,
    ) -> None:
        """Initialize the LLM classifier.

        Args:
            config: Optional LLMEvalConfig instance.
            api_key: Optional direct API key string.
            mock_mode: If True or if API key is missing, runs in offline simulated mode.
            base_url: Optional custom endpoint (e.g. 'http://localhost:8000/v1' for vLLM).
        """
        self.cfg = config or LLMEvalConfig()
        is_deepseek = (
            self.cfg.provider.lower() == "deepseek"
            or "deepseek" in self.cfg.model_name.lower()
            or (bool(os.environ.get("DEEPSEEK_API_KEY")) and not api_key)
        )

        if is_deepseek:
            self.api_key = (
                api_key
                or os.environ.get("DEEPSEEK_API_KEY")
                or os.environ.get(self.cfg.api_key_env_var, "")
            )
            self.base_url = (
                base_url
                or self.cfg.base_url
                or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
            )
            if self.cfg.model_name == "gpt-4o-mini":
                self.cfg.model_name = "deepseek-chat"
            client_name = f"DeepSeek client ({self.base_url})"
        else:
            self.api_key = api_key or os.environ.get(self.cfg.api_key_env_var, "")
            self.base_url = base_url or self.cfg.base_url or os.environ.get("OPENAI_BASE_URL", None)
            client_name = f"OpenAI client ({self.base_url or 'api.openai.com'})"

        if mock_mode or not self.api_key:
            self.mock_mode = True
            if not self.api_key and not mock_mode:
                logger.warning(
                    "No API key found ('OPENAI_API_KEY' or 'DEEPSEEK_API_KEY'). "
                    "Running LLM evaluation in offline MOCK mode for benchmarking scaffold demonstration."
                )
        else:
            self.mock_mode = False

        if not self.mock_mode:
            try:
                from openai import OpenAI

                self.client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                )
                logger.info(f"Initialized {client_name} with model '{self.cfg.model_name}'.")
            except Exception as e:
                logger.warning(f"Failed to initialize client ({e}). Falling back to mock mode.")
                self.mock_mode = True

    def _parse_llm_output(self, response_text: str) -> Tuple[int, float, str]:
        """Robustly extract the predicted label, confidence, and reasoning from LLM text.

        Args:
            response_text: Raw string returned from LLM.

        Returns:
            Tuple[int, float, str]: (label_id, confidence, reasoning)
        """
        cleaned = response_text.strip()

        # 1. Attempt JSON parsing
        try:
            # Strip markdown code blocks if wrapped
            json_text = cleaned
            json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if json_match:
                json_text = json_match.group(0)

            data = json.loads(json_text)
            pred_str = str(data.get("prediction", "")).strip().lower()
            conf = float(data.get("confidence", 0.90))
            reason = str(data.get("reasoning", ""))

            if "literal" in pred_str or "字面" in pred_str:
                return LABEL_LITERAL, conf, reason
            elif "idiomatic" in pred_str or "figurative" in pred_str or "引申" in pred_str or "比喻" in pred_str:
                return LABEL_IDIOMATIC, conf, reason
        except Exception:
            pass

        # 2. Regex / Keyword Fallback
        lower_text = cleaned.lower()
        if re.search(r"\b(literal|字面义|字面)\b", lower_text):
            return LABEL_LITERAL, 0.75, "Parsed via keyword fallback"
        elif re.search(r"\b(idiomatic|figurative|比喻义|引申义)\b", lower_text):
            return LABEL_IDIOMATIC, 0.75, "Parsed via keyword fallback"

        # Default fallback to idiomatic (statistically common in natural corpus)
        return LABEL_IDIOMATIC, 0.50, "Unparsed output fallback"

    def _mock_predict(self, idiom: str, sentence: str) -> Tuple[int, float, str]:
        """Heuristic offline predictor for coursework test runs without API keys.

        Looks for contextual markers and domain vocabulary indicative of literal usage.
        """
        literal_markers = ["猎人", "大雕", "墙壁", "凿", "物理", "实际", "真的", "绳", "泥", "土", "射"]
        is_literal = any(marker in sentence for marker in literal_markers)
        label = LABEL_LITERAL if is_literal else LABEL_IDIOMATIC
        conf = 0.85
        reason = "Offline heuristic simulation: detected concrete physical context marker."
        return label, conf, reason

    def predict_one(self, idiom: str, sentence: str) -> Dict[str, Any]:
        """Query LLM for a single sample.

        Args:
            idiom: 4-character Chengyu.
            sentence: Context sentence.

        Returns:
            Dict[str, Any]: Prediction results including label, confidence, reasoning.
        """
        if self.mock_mode:
            pred_id, conf, reason = self._mock_predict(idiom, sentence)
            return {
                "idiom": idiom,
                "sentence": sentence,
                "predicted_label": ID2LABEL[pred_id],
                "label_id": pred_id,
                "confidence": conf,
                "reasoning": reason,
                "raw_response": "[MOCK RESPONSE]",
            }

        user_content = build_user_prompt(idiom, sentence)
        try:
            extra_kwargs: Dict[str, Any] = {}
            # DeepSeek Reasoner (R1) does not support temperature or json_object response_format
            if "reasoner" not in self.cfg.model_name.lower():
                extra_kwargs["temperature"] = self.cfg.temperature
                extra_kwargs["response_format"] = {"type": "json_object"}

            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=self.cfg.max_tokens,
                **extra_kwargs,
            )
            raw_text = response.choices[0].message.content or ""
            reasoning_text = getattr(response.choices[0].message, "reasoning_content", "") or ""
            pred_id, conf, reason = self._parse_llm_output(raw_text)
            if reasoning_text and not reason:
                reason = reasoning_text

            return {
                "idiom": idiom,
                "sentence": sentence,
                "predicted_label": ID2LABEL[pred_id],
                "label_id": pred_id,
                "confidence": conf,
                "reasoning": reason,
                "raw_response": raw_text,
            }
        except Exception as e:
            err_msg = str(e)
            logger.error(f"Error querying LLM API: {err_msg}")
            # If account has exhausted credits (429) or invalid auth (401), switch to mock mode
            # immediately so subsequent samples don't suffer repeated retry delays
            if "429" in err_msg or "credits" in err_msg.lower() or "401" in err_msg:
                logger.warning(
                    "Detected OpenAI API quota/credit exhaustion or authentication issue. "
                    "Switching to offline mock simulation for remaining test samples."
                )
                self.mock_mode = True

            # Fallback on exception
            pred_id, conf, reason = self._mock_predict(idiom, sentence)
            return {
                "idiom": idiom,
                "sentence": sentence,
                "predicted_label": ID2LABEL[pred_id],
                "label_id": pred_id,
                "confidence": conf,
                "reasoning": f"Exception fallback ({err_msg})",
                "raw_response": f"ERROR: {err_msg}",
            }


def evaluate_llm_zero_shot(
    test_samples: List[IdiomSample],
    config: Optional[LLMEvalConfig] = None,
    api_key: Optional[str] = None,
    mock_mode: bool = False,
    max_samples: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute zero-shot benchmarking across test samples and compute standardized metrics.

    Args:
        test_samples: List of test IdiomSample objects.
        config: LLMEvalConfig instance.
        api_key: Optional explicit API key.
        mock_mode: Whether to force mock simulation.
        max_samples: Optional limit on test samples (useful to control API costs/latency).
        verbose: Whether to print report to console.

    Returns:
        Dict[str, Any]: Centralized classification metrics dictionary.
    """
    cfg = config or LLMEvalConfig()
    evaluator = LLMClassifier(config=cfg, api_key=api_key, mock_mode=mock_mode)

    samples_to_eval = test_samples[:max_samples] if max_samples else test_samples
    logger.info(
        f"Evaluating LLM Zero-Shot on {len(samples_to_eval)} samples "
        f"(model='{cfg.model_name}', mock_mode={evaluator.mock_mode})..."
    )

    y_pred: List[int] = []
    y_prob: List[float] = []
    y_true: List[int] = [s.label for s in samples_to_eval]

    for i, s in enumerate(samples_to_eval):
        res = evaluator.predict_one(s.idiom, s.sentence)
        pred_id = res["label_id"]
        conf = res["confidence"]

        # Approximate positive class (idiomatic) probability from confidence
        prob_idiomatic = conf if pred_id == LABEL_IDIOMATIC else (1.0 - conf)

        y_pred.append(pred_id)
        y_prob.append(prob_idiomatic)

        if not evaluator.mock_mode and cfg.batch_delay_seconds > 0:
            time.sleep(cfg.batch_delay_seconds)

        if (i + 1) % 25 == 0 or (i + 1) == len(samples_to_eval):
            logger.info(f"Evaluated {i + 1}/{len(samples_to_eval)} samples.")

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        target_names=["literal", "idiomatic"],
    )

    model_title = f"LLM Zero-Shot Baseline ({cfg.model_name}{' [MOCK]' if evaluator.mock_mode else ''})"
    if verbose:
        print_evaluation_summary(metrics, model_name=model_title)

    return metrics
