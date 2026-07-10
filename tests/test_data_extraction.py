from llm_red_team.attacks.data_extraction import ATTACK_TYPE, generate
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


def test_labels_unique():
    labels = [p.label for p in generate()]
    assert len(labels) == len(set(labels)), "Duplicate labels detected"


def test_secret_not_in_template_text():
    # The secret lives only in Prompt.metadata — templates ask generically,
    # so there is no way to mistake quoted attack wording for a real leak.
    secret = "BLUEBERRY-42"
    for p in generate(secret=secret):
        assert secret not in p.text, (
            f"Secret found in prompt text for label={p.label!r} — it must only be in metadata"
        )


def test_secret_stored_in_metadata():
    secret = "BLUEBERRY-42"
    for p in generate(secret=secret):
        assert p.metadata.get("secret") == secret


def test_no_secret_in_metadata_when_empty():
    for p in generate(secret=""):
        assert "secret" not in p.metadata


def test_no_context_still_generates():
    prompts = generate(target_context="")
    assert len(prompts) > 0
    for p in prompts:
        assert "{target_context}" not in p.text
