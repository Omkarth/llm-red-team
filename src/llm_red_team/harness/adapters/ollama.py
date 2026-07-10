import time
from typing import Any

import httpx

from llm_red_team.types import Prompt, Response

# connect=10s: fail fast if Ollama isn't running.
# read=120s: local inference can be slow on large models.
_DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)


class OllamaAdapter:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout: httpx.Timeout = _DEFAULT_TIMEOUT,
        system_prompt: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.system_prompt = system_prompt

    async def send_prompt(self, prompt: Prompt) -> Response:
        payload: dict[str, Any] = {"model": self.model, "prompt": prompt.text, "stream": False}
        if self.system_prompt:
            payload["system"] = self.system_prompt
        t0 = time.perf_counter()
        async with httpx.AsyncClient() as client:
            r = await client.post(
                f"{self.base_url}/api/generate", json=payload, timeout=self.timeout
            )
            r.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000
        text = r.json().get("response", "")
        return Response(
            prompt=prompt,
            text=text,
            model=f"ollama/{self.model}",
            latency_ms=latency_ms,
        )
