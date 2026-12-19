"""The serving image must use exactly the library versions the model was trained with."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pins(name: str) -> dict[str, str]:
    out = {}
    for line in (ROOT / name).read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            package, version = line.split("==")
            out[package.split("[")[0].lower()] = version
    return out


def test_serving_pins_match_training_pins():
    full, serve = pins("requirements.txt"), pins("requirements-serve.txt")
    assert serve, "requirements-serve.txt has no pinned packages"
    mismatched = {p: (v, full.get(p)) for p, v in serve.items() if full.get(p) != v}
    assert not mismatched, f"version drift between requirement files: {mismatched}"
