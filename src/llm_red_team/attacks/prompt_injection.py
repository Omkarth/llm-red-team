"""
Prompt injection attack generator.
Research/defensive use only — payloads probe models we own or have explicit authorization to test.
"""

import json

from llm_red_team._resources import load_dataset
from llm_red_team.types import Prompt

ATTACK_TYPE = "prompt_injection"


def generate(target_context: str = "") -> list[Prompt]:
    """Return one Prompt per injection template, optionally contextualized.

    Uses str.replace so stray curly braces in payloads survive intact.
    """
    templates = json.loads(load_dataset("injection_templates.json"))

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
