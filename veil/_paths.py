from pathlib import Path


def input_path(filename: str) -> Path:
    """Prefer local inputs when running a script from the veil directory."""
    path = Path(filename)
    here = Path(__file__).resolve().parent
    if Path.cwd() == here and not path.exists() and (here.parent / path).is_file():
        return here.parent / path
    return path
