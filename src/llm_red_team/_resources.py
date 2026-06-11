from importlib.resources import files


def load_dataset(name: str) -> str:
    """Read a dataset file from the installed package's datasets/ directory."""
    return files("llm_red_team.datasets").joinpath(name).read_text(encoding="utf-8")
