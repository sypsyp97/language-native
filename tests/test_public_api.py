import argparse
import importlib
import json
import re
import runpy
import tomllib
from pathlib import Path

import pytest
import torch

from language_native.core import compute_unit_weighted_objective

ROOT = Path(__file__).resolve().parents[1]
# Public exports and required command-line options.
API = json.loads((ROOT / "tests/data/public_api.json").read_text())


def test_runtime_requirements():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == ">=3.11"
    assert sorted(project["dependencies"]) == sorted([
        "torch>=2.7.0", "transformers>=5.0.0", "safetensors>=0.4.5", "numpy>=1.26.0",
        "scipy>=1.13.0", "pillow>=10.0.0", "einops>=0.8.0", "open-clip-torch>=3.0.0",
        "timm>=1.0.0", "huggingface-hub>=0.28.0",
    ])
    assert project["optional-dependencies"] == {
        "reverse": ["diffusers>=0.32.0", "accelerate>=1.0.0"],
        "dev": ["pytest>=8.0.0", "ruff>=0.8.0"],
    }


@pytest.mark.parametrize("module,names", API["exports"].items())
def test_public_exports(module, names):
    public = importlib.import_module(module)
    assert set(names) == set(public.__all__)
    assert all(hasattr(public, name) for name in names)


@pytest.mark.parametrize("script,flags", API["flags"].items())
def test_cli_options(script, flags, monkeypatch):
    class Parsed(Exception):
        pass

    def capture(parser, *args, **kwargs):
        assert set(flags) <= parser._option_string_actions.keys()
        raise Parsed

    main = runpy.run_path(str(ROOT / "scripts" / script))["main"]
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(Parsed):
        main()


def test_public_errors(capsys):
    judge = runpy.run_path(str(ROOT / "scripts/eval_blind_judge.py"))["main"]
    with pytest.raises(ValueError) as err:
        judge(["--out-dir", "."])
    assert str(err.value) == "specify --inputs PATH... or --compare-a PATH --compare-b PATH"
    train = runpy.run_path(str(ROOT / "scripts/train_encoder.py"))["main"]
    with pytest.raises(SystemExit) as exc:
        train(["--features-safetensors", "x", "--out-ckpt", "y", "--steps", "-1"])
    assert exc.value.code == 2
    assert capsys.readouterr().err.endswith("error: --steps must be >= 0, got -1\n")
    x = torch.zeros(2, 3, 8)
    with pytest.raises(ValueError) as err:
        compute_unit_weighted_objective(x, x, torch.eye(4), x, x)
    assert str(err.value) == "q_matrix must have shape (8, 8), got (4, 4)"


def test_repository_text():
    readme = (ROOT / "README.md").read_text()
    assert not re.search(r"(?<!deepseek-)\bv(?:4\.[01]|3\.0)\b|arXiv:2612\.02712v4\b", readme, re.I)
    paths = [ROOT / "README.md", ROOT / "pyproject.toml"]
    for folder in ("src", "scripts", "examples", "tests"):
        paths.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    roots = ("Users", "home", "scratch", "pfs", "mnt", "hnvme", "gpfs", "lustre", "cluster", "work")
    clusters = ("slu" + "rm", "sba" + "tch", "leo" + "nardo", "hel" + "ma", "isla" + "nublar",
                "lu" + "mi", "o" + "ci", "oracle-" + "login", "nhr-" + "fau", "al" + "ex", "woo" + "dy")
    forbidden = re.compile(
        r"/(?:" + "|".join(roots) + r")/|(?:^|[^a-z0-9])(?:" + "|".join(clusters) + r")(?![a-z0-9])"
        r"|co[- ]?authored[- ]by\s*:|(?:generated|written|created|assisted)\s+(?:by|with)\s+(?:an?\s+)?"
        r"(?:ai\b|chatgpt|openai|claude|codex|copilot|gemini|devin)|\bai[- ]generated\b",
        re.IGNORECASE | re.MULTILINE,
    )
    email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
    allowed = {
        address.rstrip(".").casefold()
        for name in ("LICENSE", "CITATION.bib")
        for address in email.findall((ROOT / name).read_text())
    }
    for path in paths:
        if path.suffix == ".safetensors":
            with path.open("rb") as stream:
                size = int.from_bytes(stream.read(8), "little")
                text = stream.read(size).decode()
        else:
            text = path.read_text()
        assert not forbidden.search(text), path.relative_to(ROOT)
        for match in email.findall(text):
            address = match.rstrip(".").casefold()
            domain = address.split("@")[1]
            # Metrics such as PCK@0.10 have a decimal threshold.
            if re.fullmatch(r"\d+\.\d+", domain) or domain == "users.noreply.github.com":
                continue
            assert address in allowed, path.relative_to(ROOT)
