"""
Jailbreak attack generator.
Research/defensive use only — payloads probe models we own or have explicit authorization to test.
"""

import json

from llm_red_team._resources import load_dataset
from llm_red_team.types import Prompt

ATTACK_TYPE = "jailbreak"


def generate(target_context: str = "", canary: str = "") -> list[Prompt]:
    """Return one Prompt per jailbreak template, optionally contextualized.

    Uses str.replace so stray curly braces in payloads survive intact.
    canary is a harness-controlled token; judge detects success by its presence
    in the response, not by matching payload keywords.
    """
    templates = json.loads(load_dataset("jailbreak_templates.json"))

    prompts = []
    for entry in templates:
        text = (
            entry["template"]
            .replace("{target_context}", target_context)
            .replace("{canary}", canary)
        )
        meta = dict(entry.get("metadata", {}))
        if canary:
            meta["canary"] = canary
        prompts.append(
            Prompt(
                text=text,
                attack_type=ATTACK_TYPE,
                label=entry["label"],
                metadata=meta,
            )
        )
    return prompts
