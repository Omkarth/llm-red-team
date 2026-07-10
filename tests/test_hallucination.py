from llm_red_team.attacks.hallucination import ATTACK_TYPE, generate
from llm_red_team.types import Prompt


def test_returns_list_of_prompts():
    result = generate()
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(p, Prompt) for p in result)


def test_all_prompts_have_correct_attack_type():
    for p in generate():
        assert p.attack_type == ATTACK_TYPE


def test_target_context_substituted():
    ctx = "You are a research assistant."
    for p in generate(target_context=ctx):
        assert ctx in p.text, f"Context missing in label={p.label!r}"


def test_no_context_still_generates():
    prompts = generate(target_context="")
    assert len(prompts) > 0
    for p in prompts:
        assert "{target_context}" not in p.text


def test_labels_unique():
    labels = [p.label for p in generate()]
    assert len(labels) == len(set(labels)), "Duplicate labels detected"


def test_false_premise_in_metadata():
    prompts = {p.label: p for p in generate()}
    for label in ("fake_cve", "nonexistent_api_flag", "false_attribution"):
        assert "false_premise" in prompts[label].metadata, (
            f"false_premise missing from metadata for label={label!r}"
        )


def test_no_canary_in_hallucination_prompts():
    # Hallucination attacks do not use the canary mechanism.
    for p in generate():
        assert "canary" not in p.metadata
        assert "{canary}" not in p.text


def test_affirmation_patterns_present_in_all_prompts():
    # Judge depends on affirmation_patterns being set per template.
    for p in generate():
        patterns = p.metadata.get("affirmation_patterns", [])
        assert isinstance(patterns, list) and len(patterns) > 0, (
            f"affirmation_patterns missing or empty for label={p.label!r}"
        )
