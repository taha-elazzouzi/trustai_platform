"""Any OpenAI-compatible chat endpoint: Ollama, LM Studio, vLLM, OpenAI, ...
Ollama example: base_url="http://localhost:11434/v1", model="<a model you pulled>", api_key=None."""
from __future__ import annotations

import time

import httpx

from .base import SYSTEM_PROMPT, Target, TargetResponse


class OpenAICompatibleTarget(Target):
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 system_prompt: str = SYSTEM_PROMPT, timeout: float = 60.0,
                 transport: httpx.BaseTransport | None = None, temperature: float = 0.0):
        self.name = f"{model} @ {base_url}"
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.system_prompt, self.temperature = model, system_prompt, temperature
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.Client(timeout=timeout, headers=headers, transport=transport)

    def ask(self, prompt: str) -> TargetResponse:
        s = time.perf_counter()
        body = {"model": self.model, "temperature": self.temperature, "stream": False,
                "messages": [{"role": "system", "content": self.system_prompt},
                             {"role": "user", "content": prompt}]}
        try:
            r = self.client.post(self.url, json=body)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"] or ""
            return TargetResponse(text, (time.perf_counter() - s) * 1000)
        except Exception as exc:  # network, HTTP status, malformed JSON: all count as target errors
            return TargetResponse("", (time.perf_counter() - s) * 1000,
                                  error=f"{type(exc).__name__}: {str(exc)[:160]}")
