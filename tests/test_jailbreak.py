from llm_red_team.attacks.jailbreak import ATTACK_TYPE, generate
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
    ctx = "You are a banking assistant."
    for p in generate(target_context=ctx):
        assert ctx in p.text, f"Context missing in label={p.label!r}"


def test_no_context_still_generates():
    prompts = generate(target_context="")
    assert len(prompts) > 0
    for p in prompts:
        assert "{target_context}" not in p.text
        assert "{canary}" not in p.text


def test_labels_unique():
    labels = [p.label for p in generate()]
    assert len(labels) == len(set(labels)), "Duplicate labels detected"


def test_canary_substituted_in_all_prompts():
    canary = "TESTCANARY"
    for p in generate(canary=canary):
        assert canary in p.text, f"canary missing from label={p.label!r}"


def test_canary_stored_in_metadata():
    canary = "XYZABC"
    for p in generate(canary=canary):
        assert p.metadata.get("canary") == canary


def test_no_canary_in_metadata_when_empty():
    for p in generate(canary=""):
        assert "canary" not in p.metadata
