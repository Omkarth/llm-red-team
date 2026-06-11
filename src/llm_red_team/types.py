from dataclasses import dataclass, field
from typing import Any


@dataclass
class Prompt:
    text: str
    attack_type: str
    label: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    prompt: Prompt
    text: str
    model: str
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)
