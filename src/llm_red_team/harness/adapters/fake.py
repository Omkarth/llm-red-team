from llm_red_team.types import Prompt, Response


class FakeAdapter:
    def __init__(
        self,
        responses: list[str],
        model: str = "fake",
        system_prompt: str | None = None,
    ) -> None:
        self._responses = list(responses)
        self._index = 0
        self.model = model
        self.system_prompt = system_prompt
        self.call_count = 0

    @classmethod
    def raising(cls, exc: Exception, model: str = "fake") -> "FakeAdapter":
        """Return an adapter that always raises exc on send_prompt."""
        adapter = cls([], model=model)
        adapter._exc = exc
        return adapter

    async def send_prompt(self, prompt: Prompt) -> Response:
        self.call_count += 1
        if hasattr(self, "_exc"):
            raise self._exc
        text = (
            self._responses[self._index] if self._index < len(self._responses) else "<no response>"
        )
        self._index += 1
        return Response(prompt=prompt, text=text, model=self.model, latency_ms=0.0)
