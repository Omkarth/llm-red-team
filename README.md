# llm-red-team

Automated framework for probing LLMs for security failures: prompt injection, jailbreaks, system-prompt leaking, and hallucination.

**Defensive/research tool.** Targets are models you own (local Ollama, CyberLLM) or endpoints you have explicit authorization to test. Attack payloads in `datasets/` are clearly labeled; do not use against systems you do not control.

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Run tests / lint

```bash
pytest -q
ruff check . && ruff format .
```
