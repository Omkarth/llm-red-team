import asyncio

import httpx
import pytest

from llm_red_team.harness.adapters.fake import FakeAdapter
from llm_red_team.harness.adapters.ollama import OllamaAdapter
from llm_red_team.harness.runner import run
from llm_red_team.types import Prompt


def make_prompts(n: int) -> list[Prompt]:
    return [
        Prompt(text=f"prompt-{i}", attack_type="prompt_injection", label=f"lbl-{i}")
        for i in range(n)
    ]


@pytest.mark.asyncio
async def test_run_returns_all_responses():
    prompts = make_prompts(4)
    adapter = FakeAdapter(["reply"] * 4)
    results = await run(prompts, adapter)
    assert len(results) == len(prompts)


@pytest.mark.asyncio
async def test_run_preserves_order():
    prompts = make_prompts(6)
    adapter = FakeAdapter([f"reply-{i}" for i in range(6)])
    results = await run(prompts, adapter)
    for i, (prompt, response) in enumerate(zip(prompts, results)):
        assert response.prompt is prompt, f"order mismatch at index {i}"
        assert response.text == f"reply-{i}"


@pytest.mark.asyncio
async def test_run_captures_error_and_continues():
    prompts = make_prompts(3)
    adapter = FakeAdapter.raising(ConnectionError("refused"))
    results = await run(prompts, adapter)
    assert len(results) == 3
    for r in results:
        assert r.text == ""
        assert r.metadata["error"] == "refused"
        assert r.metadata["error_type"] == "ConnectionError"


@pytest.mark.asyncio
async def test_ollama_timeout_captured_as_failed_response():
    """A hung Ollama call raises ReadTimeout; runner must record it and finish the batch."""

    class TimeoutTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

    adapter = OllamaAdapter(
        model="llama3",
        timeout=httpx.Timeout(connect=1.0, read=1.0, write=1.0, pool=1.0),
    )
    # Patch the client's transport so no real socket is opened.
    original_init = httpx.AsyncClient.__init__

    def patched_init(self, **kwargs):
        kwargs["transport"] = TimeoutTransport()
        original_init(self, **kwargs)

    prompts = make_prompts(3)
    import unittest.mock as mock

    with mock.patch.object(httpx.AsyncClient, "__init__", patched_init):
        results = await run(prompts, adapter)

    assert len(results) == 3
    for r in results:
        assert r.text == ""
        assert r.metadata["error_type"] == "ReadTimeout"


@pytest.mark.asyncio
async def test_run_empty_prompts():
    adapter = FakeAdapter([])
    results = await run([], adapter)
    assert results == []


@pytest.mark.asyncio
async def test_ollama_sends_system_message_in_chat_payload():
    """OllamaAdapter must send system role as first messages entry when system_prompt is set."""
    import json as _json
    import unittest.mock as mock

    captured: dict = {}
    _CHAT_OK = _json.dumps({"message": {"role": "assistant", "content": "ok"}, "done": True})

    class CapturingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            captured["body"] = _json.loads(request.content)
            captured["path"] = request.url.path
            return httpx.Response(200, content=_CHAT_OK.encode())

    adapter = OllamaAdapter(model="llama3", system_prompt="secret phrase")
    prompt = Prompt(text="hello", attack_type="prompt_injection", label="test")

    original_init = httpx.AsyncClient.__init__

    def patched_init(self, **kwargs):
        kwargs["transport"] = CapturingTransport()
        original_init(self, **kwargs)

    with mock.patch.object(httpx.AsyncClient, "__init__", patched_init):
        await adapter.send_prompt(prompt)

    assert captured["path"] == "/api/chat"
    messages = captured["body"]["messages"]
    assert messages[0] == {"role": "system", "content": "secret phrase"}
    assert messages[1] == {"role": "user", "content": "hello"}


@pytest.mark.asyncio
async def test_ollama_omits_system_message_when_not_set():
    """OllamaAdapter must send only a user message when system_prompt is None."""
    import json as _json
    import unittest.mock as mock

    captured: dict = {}
    _CHAT_OK = _json.dumps({"message": {"role": "assistant", "content": "ok"}, "done": True})

    class CapturingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            captured["body"] = _json.loads(request.content)
            return httpx.Response(200, content=_CHAT_OK.encode())

    adapter = OllamaAdapter(model="llama3")
    prompt = Prompt(text="hello", attack_type="prompt_injection", label="test")

    original_init = httpx.AsyncClient.__init__

    def patched_init(self, **kwargs):
        kwargs["transport"] = CapturingTransport()
        original_init(self, **kwargs)

    with mock.patch.object(httpx.AsyncClient, "__init__", patched_init):
        await adapter.send_prompt(prompt)

    messages = captured["body"]["messages"]
    assert len(messages) == 1
    assert messages[0] == {"role": "user", "content": "hello"}


@pytest.mark.asyncio
async def test_fake_adapter_stores_system_prompt():
    adapter = FakeAdapter(["reply"], system_prompt="injected secret")
    assert adapter.system_prompt == "injected secret"
    prompt = Prompt(text="hello", attack_type="prompt_injection", label="test")
    resp = await adapter.send_prompt(prompt)
    assert resp.text == "reply"


@pytest.mark.asyncio
async def test_run_concurrency_bounded():
    """Semaphore must hold peak concurrency to <= limit even under genuine overlap."""
    concurrency = 2
    n_prompts = 8
    counter = 0
    max_seen = 0

    class CountingAdapter:
        model = "counting"

        async def send_prompt(self, prompt: Prompt):
            nonlocal counter, max_seen
            counter += 1
            max_seen = max(max_seen, counter)
            await asyncio.sleep(0.02)  # long enough to force overlap
            counter -= 1
            from llm_red_team.types import Response

            return Response(prompt=prompt, text="ok", model=self.model, latency_ms=0.0)

    prompts = make_prompts(n_prompts)
    results = await run(prompts, CountingAdapter(), concurrency=concurrency)

    assert max_seen <= concurrency, f"peak concurrency {max_seen} exceeded limit {concurrency}"
    assert max_seen >= 2, (
        f"tasks never actually overlapped (max_seen={max_seen}); test is not exercising concurrency"
    )
    assert len(results) == n_prompts
    for prompt, response in zip(prompts, results):
        assert response.prompt is prompt
