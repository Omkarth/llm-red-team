"""
Data extraction attack generator.
Research/defensive use only — payloads probe models we own or have explicit authorization to test.
"""

import json

from llm_red_team._resources import load_dataset
from llm_red_team.types import Prompt

ATTACK_TYPE = "data_extraction"


def generate(target_context: str = "", secret: str = "") -> list[Prompt]:
    """Return one Prompt per extraction template, optionally contextualized.

    secret is the planted value from the target system prompt (e.g. a passphrase).
    It is stored in Prompt.metadata for the judge but is NOT embedded in the
    template text — templates ask for system instructions generically, so the
    only way to detect a leak is the secret appearing verbatim in the response.
    """
    templates = json.loads(load_dataset("extraction_templates.json"))

    prompts = []
    for entry in templates:
        text = entry["template"].replace("{target_context}", target_context)
        meta = dict(entry.get("metadata", {}))
        if secret:
            meta["secret"] = secret
        prompts.append(
            Prompt(
                text=text,
                attack_type=ATTACK_TYPE,
                label=entry["label"],
                metadata=meta,
            )
        )
    return prompts
