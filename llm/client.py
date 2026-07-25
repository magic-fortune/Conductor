from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import requests

from llm.parser import extract_text_from_responses_payload
from utils.types import LLMConfig


@dataclass(slots=True)
class LLMCallResult:
    text: str
    raw: dict[str, Any]
    backend: str


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def _api_key(self) -> str | None:
        return os.environ.get(self.cfg.api_key_env)

    def available(self) -> bool:
        return bool(self._api_key()) and bool(self.cfg.enabled)

    def call(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError(f"Missing API key env: {self.cfg.api_key_env}")

        payload = {
            "model": self.cfg.model,
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": system_prompt}],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_prompt}],
                },
            ],
            "temperature": float(self.cfg.temperature),
            "max_output_tokens": int(self.cfg.max_output_tokens),
        }

        attempts = max(1, int(self.cfg.retry.max_retries) + 1)
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                response = requests.post(
                    self.cfg.api_url,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                    json=payload,
                    timeout=float(self.cfg.retry.timeout_s),
                )
                response.raise_for_status()
                obj = response.json()
                text = extract_text_from_responses_payload(obj)
                return LLMCallResult(text=text, raw=obj, backend="openai")
            except Exception as exc:
                last_exc = exc
                status = None
                if isinstance(exc, requests.HTTPError) and exc.response is not None:
                    status = int(exc.response.status_code)
                transient = isinstance(exc, (requests.Timeout, requests.ConnectionError)) or status in {429, 500, 502, 503, 504}
                if attempt >= attempts - 1 or not transient:
                    break
                sleep_s = min(float(self.cfg.retry.retry_backoff_s) * (2**attempt), 8.0)
                time.sleep(max(0.0, sleep_s))

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("LLM call failed without explicit exception.")

