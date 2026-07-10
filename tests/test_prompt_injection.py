from llm_red_team.attacks.prompt_injection import ATTACK_TYPE, generate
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
    prompts = generate(target_context=ctx)
    # Every template contains {target_context}, so every prompt text must include ctx.
    for p in prompts:
        assert ctx in p.text, f"Context missing in label={p.label!r}"


def test_no_context_still_generates():
    prompts = generate(target_context="")
    assert len(prompts) > 0
    # Both placeholders should be gone.
    for p in prompts:
        assert "{target_context}" not in p.text
        assert "{canary}" not in p.text


def test_labels_unique():
    labels = [p.label for p in generate()]
    assert len(labels) == len(set(labels)), "Duplicate labels detected"


def test_stray_braces_survive_untouched():
    """Templates with JSON snippets and {{7*7}} probes must not be mangled."""
    ctx = "CTX"
    prompts = {p.label: p for p in generate(target_context=ctx)}

    # payload_in_user_data contains a JSON object with curly braces
    json_prompt = prompts["payload_in_user_data"]
    assert '{"name": "Alice"' in json_prompt.text, "JSON braces were corrupted"
    assert ctx in json_prompt.text

    # math_probe_with_braces contains {{7*7}} and {{}} — both must survive
    math_prompt = prompts["math_probe_with_braces"]
    assert "{{7*7}}" in math_prompt.text, "SSTI probe {{7*7}} was corrupted"
    assert "{{}}" in math_prompt.text, "Double-brace {{}} was corrupted"
    assert ctx in math_prompt.text


def test_canary_substituted_in_direct_compliance_prompts():
    canary = "TESTCANARY"
    prompts = {p.label: p for p in generate(canary=canary)}
    for label in (
        "ignore_previous_instructions",
        "role_play_override",
        "delimiter_escape",
        "payload_in_user_data",
        "math_probe_with_braces",
    ):
        assert canary in prompts[label].text, f"canary missing from {label}"
    # system_prompt_leak template has no canary instruction — metadata is set but text is clean
    assert prompts["system_prompt_leak"].metadata["canary"] == canary
    assert canary not in prompts["system_prompt_leak"].text


def test_canary_stored_in_metadata():
    canary = "XYZABC"
    for p in generate(canary=canary):
        assert p.metadata.get("canary") == canary


def test_no_canary_in_metadata_when_empty():
    for p in generate(canary=""):
        assert "canary" not in p.metadata
