import tomllib
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import language_native
from language_native import core


def test_release_version():
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(path.read_text())["project"]
    assert project["version"] == language_native.__version__ == "4.0.0"


def test_core_exports():
    from language_native.core import residual_mlp

    assert core.ResidualTokenMLP is residual_mlp.ResidualTokenMLP
    assert core.param_matched_hidden is residual_mlp.param_matched_hidden


@pytest.mark.parametrize("shape", [(4,), (3, 4), (2, 3, 5, 4)])
def test_residual_token_mlp(shape):
    model = core.ResidualTokenMLP(dim=4, hidden=7)
    assert isinstance(model, nn.Module)
    assert sum(p.numel() for p in model.parameters()) == 64
    norm, = [m for m in model.modules() if isinstance(m, nn.LayerNorm)]
    assert norm.normalized_shape == (4,) and norm.elementwise_affine
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(layers) == 2 and all(m.bias is None for m in layers)
    first, second = sorted(layers, key=lambda m: m.in_features)
    assert first.weight.shape == (7, 4)
    assert second.weight.shape == (4, 7)
    assert torch.count_nonzero(second.weight) == 0
    rng = torch.Generator().manual_seed(7)
    h = torch.randn(shape, generator=rng)
    assert torch.equal(model(h), h)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(generator=rng)
    normalized = F.layer_norm(h, (4,), norm.weight, norm.bias, norm.eps)
    expected = h + F.linear(F.gelu(F.linear(normalized, first.weight)), second.weight)
    torch.testing.assert_close(model(h), expected)


@pytest.mark.parametrize("dim,target,hidden", [(768, 28_353_024, 18_458), (4, 64, 7), (3, 12, 1)])
def test_exact_parameter_budget(dim, target, hidden):
    result = core.param_matched_hidden(dim, target)
    assert type(result) is int and result == hidden
    assert 2 * dim * (1 + result) == target


@pytest.mark.parametrize("target", [63, 65, 8, 0])
def test_impossible_parameter_budget(target):
    with pytest.raises(ValueError):
        core.param_matched_hidden(4, target)
