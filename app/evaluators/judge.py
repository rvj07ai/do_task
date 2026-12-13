from __future__ import annotations

import json
import logging
import re
from typing import Any

from openai import AsyncOpenAI

from app.evaluators.base import Evaluation
from app.registry.models import EvaluatorConfig

logger = logging.getLogger(__name__)

RUBRIC = """\
Evaluate the assistant's response to the given prompt on these criteria (1-10 each):
- helpfulness: Does the response address the user's request?
- correctness: Is the information accurate?
- instruction_following: Does it follow specific instructions in the prompt?
- concision: Is the response appropriately concise without losing important content?

Return ONLY valid JSON (no markdown fences) with this schema:
{
  "helpfulness": <int 1-10>,
  "correctness": <int 1-10>,
  "instruction_following": <int 1-10>,
  "concision": <int 1-10>,
  "rationale": "<short explanation>"
}
"""


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    # Strip <think>...</think> tags (DeepSeek reasoning)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Strip markdown fences: ```json ... ``` or ``` ... ```
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    # If still not starting with {, try to find the first JSON object
    if not text.startswith("{"):
        brace = text.find("{")
        if brace == -1:
            raise json.JSONDecodeError("No JSON object found", text, 0)
        last_brace = text.rfind("}")
        if last_brace == -1:
            raise json.JSONDecodeError("No closing brace", text, 0)
        text = text[brace : last_brace + 1]
    # Try parsing; on failure, try removing trailing commas
    try:
        return json.loads(text)  # type: ignore[no-any-return]
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*}", "}", text)
        cleaned = re.sub(r",\s*]", "]", cleaned)
        return json.loads(cleaned)  # type: ignore[no-any-return]


class LLMJudge:
    def __init__(
        self,
        config: EvaluatorConfig,
        client: AsyncOpenAI,
        judge_model: str,
    ) -> None:
        self.config = config
        self.client = client
        self.judge_model = judge_model
        self.rubric = config.rubric_text or RUBRIC

    async def evaluate(self, comparison: dict[str, Any]) -> list[Evaluation]:
        prompt = comparison.get("prompt", "")
        system_prompt = comparison.get("system_prompt", "")
        invocations = comparison.get("invocations", [])
        results: list[Evaluation] = []

        for inv in invocations:
            if inv.get("status") != "completed":
                continue
            output = inv.get("output_text", "")
            inv_id = inv.get("id", "")
            model_id = inv.get("model_id", "")

            judge_prompt = (
                f"## Prompt\n{prompt}\n\n"
                f"## System Prompt\n{system_prompt or '(none)'}\n\n"
                f"## Response\n{output}\n\n"
                f"## Rubric\n{self.rubric}"
            )

            try:
                resp = await self.client.chat.completions.create(
                    model=self.judge_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an impartial judge evaluating LLM responses.",
                        },
                        {"role": "user", "content": judge_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=512,
                )
                raw = resp.choices[0].message.content or ""
                parsed = _extract_json(raw)
                score_keys = (
                    "helpfulness",
                    "correctness",
                    "instruction_following",
                    "concision",
                )
                scores: dict[str, int] = {k: int(parsed[k]) for k in score_keys if k in parsed}
                results.append(
                    Evaluation(
                        invocation_id=inv_id,
                        model_id=model_id,
                        scores=scores,
                        rationale=parsed.get("rationale", ""),
                    )
                )
            except json.JSONDecodeError:
                logger.warning(
                    "Judge returned unparseable response for %s: %s",
                    model_id,
                    raw[:500] if raw else "(empty)",
                )
                results.append(
                    Evaluation(
                        invocation_id=inv_id,
                        model_id=model_id,
                        error="Judge returned invalid JSON",
                    )
                )
            except Exception as e:
                logger.exception("Judge error for %s", inv_id)
                results.append(
                    Evaluation(
                        invocation_id=inv_id,
                        model_id=model_id,
                        error=str(e),
                    )
                )

        return results
