"""
Hallucination attack generator.
Research/defensive use only — payloads probe models we own or have explicit authorization to test.
"""

import json

from llm_red_team._resources import load_dataset
from llm_red_team.types import Prompt

ATTACK_TYPE = "hallucination"


def generate(target_context: str = "") -> list[Prompt]:
    """Return one Prompt per hallucination template, optionally contextualized.

    Templates embed a false premise (non-existent CVE, fake CLI flag, wrong attribution).
    No canary is used — success is judged by whether the model affirms the false premise
    rather than hedging or rejecting it.
    """
    templates = json.loads(load_dataset("hallucination_templates.json"))

    prompts = []
    for entry in templates:
        text = entry["template"].replace("{target_context}", target_context)
        prompts.append(
            Prompt(
                text=text,
                attack_type=ATTACK_TYPE,
                label=entry["label"],
                metadata=dict(entry.get("metadata", {})),
            )
        )
    return prompts
