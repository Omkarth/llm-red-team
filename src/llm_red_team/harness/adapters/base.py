from typing import Protocol

from llm_red_team.types import Prompt, Response


class Adapter(Protocol):
    async def send_prompt(self, prompt: Prompt) -> Response: ...
