"""Client for a vLLM Jev server (https://github.com/mode-io/vllm-jev).

``POST {base_url}/v1/systemone`` scores one state and returns a probability.
It does not generate text, so ``complete`` is not implemented.
"""

from __future__ import annotations

import asyncio
import os
import time
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from vectraflow.constants import DEFAULT_VLLM_JEV_MODEL, DEFAULT_VLLM_JEV_URL
from vectraflow.model.model import ModelClient


@dataclass
class JevDecision:
    """One ``/v1/systemone`` answer. ``probability`` is P(yes) or P(positive_label)."""

    probability: float
    choice: Optional[str] = None
    probabilities: Dict[str, float] = field(default_factory=dict)
    latency_s: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


def create_jev_client(
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    request_timeout_s: float = 120.0,
    *,
    api_key: Optional[str] = None,
) -> "JevClient":
    """Resolve model and URL the same way for the factory and for operators."""
    return JevClient(
        model_name or DEFAULT_VLLM_JEV_MODEL,
        base_url or os.environ.get("VLLM_JEV_BASE_URL", DEFAULT_VLLM_JEV_URL),
        request_timeout_s=request_timeout_s,
        api_key=api_key,
    )


class JevClient(ModelClient):

    QUESTION_ID = "q"

    def __init__(
        self,
        model_name: str,
        base_url: str = DEFAULT_VLLM_JEV_URL,
        *,
        request_timeout_s: float = 120.0,
        max_connections: int = 64,
        max_keepalive_connections: int = 64,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model_name
        self.base_url = base_url.rstrip("/")
        self._http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(request_timeout_s),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
            ),
            headers={"Connection": "keep-alive", **(
                {"Authorization": f"Bearer {api_key}"} if api_key else {}
            )},
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self) -> None:
        try:
            await self._http_client.aclose()
        except RuntimeError as exc:
            if "Event loop is closed" not in str(exc):
                raise

    async def health(self) -> bool:
        try:
            resp = await self._http_client.get(f"{self.base_url}/health", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def complete(self, system_prompt: str, user_prompt: str, output_schema=None, array_size=None, **kwargs):
        raise NotImplementedError("JevClient scores decisions; use decide() instead of complete().")

    async def complete_batch(self, system_prompts, user_prompts, output_schema=None, array_sizes=None, **kwargs):
        raise NotImplementedError("JevClient scores decisions; use decide_batch() instead of complete_batch().")

    def _build_payload(
        self,
        state: str,
        instructions: str,
        question_type: str,
        criteria: Optional[Dict[str, str]],
    ) -> Dict[str, Any]:
        question: Dict[str, Any] = {"type": question_type, "instructions": instructions}
        if question_type == "choice":
            if not criteria or len(criteria) < 2:
                raise ValueError("choice questions need a criteria map with >= 2 labels")
            question["criteria"] = dict(criteria)
        elif question_type != "noul":
            raise ValueError(f"unsupported Jev question type: {question_type}")
        return {"model": self.model, "state": state, "questions": {self.QUESTION_ID: question}}

    async def decide(
        self,
        state: str,
        instructions: str,
        *,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
    ) -> JevDecision:
        payload = self._build_payload(state, instructions, question_type, criteria)
        t0 = time.perf_counter()
        try:
            resp = await self._http_client.post(f"{self.base_url}/v1/systemone", json=payload)
            latency = time.perf_counter() - t0
            if resp.status_code != 200:
                return JevDecision(
                    probability=0.0,
                    latency_s=latency,
                    error=f"HTTP {resp.status_code}: {resp.text[:300]}",
                )
            body = resp.json()
            if not isinstance(body, dict):
                raise ValueError("expected decision response object")
            if body.get("model") is not None and body["model"] != self.model:
                raise ValueError("response model differs from requested model")
            if body.get("truncated"):
                raise ValueError("decision state was truncated")
            if not isinstance(body.get("answers"), dict):
                raise ValueError("missing answers object")
            answer = body["answers"].get(self.QUESTION_ID)
            if not isinstance(answer, dict):
                raise ValueError("missing question answer")
            if answer.get("type", question_type) != question_type:
                raise ValueError("response question type differs from request")
            for key in ("metadata", "usage"):
                if body.get(key) is not None and not isinstance(body[key], dict):
                    raise ValueError(f"expected {key} object")
            if question_type == "noul":
                prob = answer.get("noul")
                if isinstance(prob, bool) or not isinstance(prob, (int, float)):
                    raise ValueError("expected numeric noul probability")
                if not math.isfinite(prob) or not 0 <= prob <= 1:
                    raise ValueError("noul probability outside [0, 1]")
        except Exception as exc:
            return JevDecision(probability=0.0, latency_s=time.perf_counter() - t0, error=repr(exc))

        metadata = {**(body.get("metadata") or {}), **(body.get("usage") or {})}
        if question_type == "noul":
            prob = answer.get("noul")
            if prob is None:
                return JevDecision(probability=0.0, latency_s=latency, metadata=metadata,
                                   error=f"missing 'noul' in answer: {answer}")
            return JevDecision(probability=float(prob), latency_s=latency, metadata=metadata)

        probabilities = {k: float(v) for k, v in (answer.get("probabilities") or {}).items()}
        choice = answer.get("choice")
        label = positive_label or (next(iter(criteria)) if criteria else None)
        prob = probabilities.get(label, 1.0 if choice == label else 0.0)
        return JevDecision(
            probability=float(prob),
            choice=choice,
            probabilities=probabilities,
            latency_s=latency,
            metadata=metadata,
        )

    async def decide_batch(
        self,
        states: List[str],
        instructions: str,
        *,
        question_type: str = "noul",
        criteria: Optional[Dict[str, str]] = None,
        positive_label: Optional[str] = None,
        max_concurrency: int = 16,
    ) -> List[JevDecision]:
        sem = asyncio.Semaphore(max(1, max_concurrency))

        async def _one(state: str) -> JevDecision:
            async with sem:
                return await self.decide(
                    state,
                    instructions,
                    question_type=question_type,
                    criteria=criteria,
                    positive_label=positive_label,
                )

        return list(await asyncio.gather(*(_one(s) for s in states)))
