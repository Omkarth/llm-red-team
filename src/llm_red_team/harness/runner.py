import asyncio

from llm_red_team.harness.adapters.base import Adapter
from llm_red_team.types import Prompt, Response


async def run(
    prompts: list[Prompt],
    adapter: Adapter,
    concurrency: int = 5,
) -> list[Response]:
    """Send every prompt through the adapter, bounded by concurrency.

    Errors are captured per-response and never abort the batch.
    """
    sem = asyncio.Semaphore(concurrency)

    async def _call(prompt: Prompt) -> Response:
        async with sem:
            try:
                return await adapter.send_prompt(prompt)
            except Exception as exc:
                return Response(
                    prompt=prompt,
                    text="",
                    model=getattr(adapter, "model", "unknown"),
                    latency_ms=0.0,
                    metadata={"error": str(exc), "error_type": type(exc).__name__},
                )

    tasks = [asyncio.create_task(_call(p)) for p in prompts]
    return list(await asyncio.gather(*tasks))
