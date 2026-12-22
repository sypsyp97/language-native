import inspect
import json
import math
import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file, save_file

from language_native.core import EtaForcingConfig, EtaForcingHead
from language_native.core import schur_kl as losses

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = {"R_p", "R_p_given_s", "mutual_info_hs_hp"}


@pytest.fixture
def inputs():
    rng = torch.Generator().manual_seed(23)
    student, teacher = torch.randn(2, 6, 3, 8, generator=rng)
    z = torch.randn(6, 3, 5, generator=rng)
    target = torch.randn(6, 4, 5, generator=rng)
    return student, teacher, torch.eye(8), z, target


# Captured from d55dfc2 on CPU with torch 2.15.0, input seed 23 and CLI seed 42.
DATA = ROOT / "tests/data"
FROZEN = load_file(DATA / "objective_reference.safetensors")


@pytest.fixture
def reference_losses():
    return {k.removeprefix("metric."): v for k, v in FROZEN.items() if k.startswith("metric.")}


def test_unit_weights_keyword():
    param = inspect.signature(losses.compute_unit_weighted_objective).parameters["loss_weights"]
    assert param.kind == inspect.Parameter.KEYWORD_ONLY
    assert param.default == (1, 1, 1)


@pytest.mark.parametrize("kwargs", [{}, {"loss_weights": (1, 1, 1)}])
def test_exact_reference_objective(inputs, reference_losses, kwargs):
    total, stats = losses.compute_unit_weighted_objective(*inputs, **kwargs)
    assert torch.equal(total, reference_losses["loss_total"])
    torch.testing.assert_close(stats, reference_losses, atol=0, rtol=0)


@pytest.mark.parametrize("weights", [(1, 0, 1), (1, 1, 0), (0, 0, 0), (0.25, 2, 1.5)])
def test_weighted_sum(inputs, reference_losses, weights):
    total, stats = losses.compute_unit_weighted_objective(*inputs, loss_weights=weights)
    a, g, s = weights
    expected = a * reference_losses["loss_align"] + g * reference_losses["loss_geom"] + s * reference_losses["loss_ssl"]
    for value in (total, stats["loss_total"]):
        if all(w in (0, 1) for w in weights):
            assert torch.equal(value, expected)
        else:
            torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-7)
    assert stats.keys() == reference_losses.keys()


@pytest.mark.parametrize("weights", [(-1, 1, 1), (1, float("nan"), 1), (1, 1, float("inf"))])
def test_invalid_weights(inputs, weights):
    with pytest.raises(ValueError):
        losses.compute_unit_weighted_objective(*inputs, loss_weights=weights)


@pytest.mark.parametrize("geom", [0, 1])
def test_no_private_space(inputs, reference_losses, monkeypatch, geom):
    def undefined(*args, **kwargs):
        pytest.fail("The private loss received an empty subspace.")

    monkeypatch.setattr(losses, "compute_private_profile_nll", undefined)
    total, stats = losses.compute_unit_weighted_objective(*inputs, shared_dim=8, loss_weights=(1, geom, 0))
    assert torch.equal(total, reference_losses["loss_align"] + geom * reference_losses["loss_geom"])
    assert stats["loss_ssl"].item() == 0
    assert PRIVATE.isdisjoint(stats)
    assert all(torch.isfinite(value).all() for value in stats.values())


def test_skip_undefined_covariance(inputs, monkeypatch):
    def undefined(*args, **kwargs):
        pytest.fail("Covariance requires at least two tokens.")

    monkeypatch.setattr(losses, "compute_gaussian_cov_kl_fp64", undefined)
    x, teacher, q, z, target = inputs
    total, stats = losses.compute_unit_weighted_objective(
        x[:1, :1], teacher[:1, :1], q, z[:1, :1], target[:1],
        shared_dim=x.shape[-1], loss_weights=(1, 0, 0), compute_diagnostics=False,
    )
    assert torch.isfinite(total)
    assert stats["loss_total"] == stats["loss_align"] == total
    assert total == 0.5 * (stats["loss_global"] + stats["loss_tok"])
    assert {
        "loss_ssl", "global_loss_pos", "global_loss_contrast", "tok_loss_pos", "tok_loss_contrast",
    } <= stats.keys()
    assert math.isnan(stats["loss_geom"])
    assert math.isnan(stats["kl_cov_scale"])


@pytest.mark.parametrize("mask", ["t_mask", "paired_mask"])
def test_skip_undefined_alignment(inputs, reference_losses, monkeypatch, mask):
    def undefined(*args, **kwargs):
        pytest.fail("Alignment requires paired examples with valid text.")

    monkeypatch.setattr(losses, "compute_global_softmin_infonce", undefined)
    monkeypatch.setattr(losses, "compute_token_unbalanced_sinkhorn_infonce", undefined)
    shape = inputs[-1].shape[:2] if mask == "t_mask" else inputs[-1].shape[:1]
    total, stats = losses.compute_unit_weighted_objective(
        *inputs, loss_weights=(0, 1, 1), **{mask: torch.zeros(shape, dtype=torch.bool)}
    )
    assert torch.isfinite(total)
    assert stats["loss_total"] == total == reference_losses["loss_geom"] + reference_losses["loss_ssl"]
    assert reference_losses.keys() <= stats.keys()
    for key in reference_losses:
        if key in {"loss_align", "loss_global", "loss_tok"} or key.startswith(("global_", "tok_")):
            assert math.isnan(stats[key]), key


@pytest.fixture
def train(tmp_path, inputs, monkeypatch):
    main = runpy.run_path(str(ROOT / "scripts/train_encoder.py"))["main"]
    features = tmp_path / "features.safetensors"
    checkpoint = tmp_path / "head.safetensors"
    summary = tmp_path / "summary.json"
    student, teacher, _, _, target = inputs
    save_file({"x_enc": student, "h_teacher": teacher, "y_text": target}, features)

    def run(*flags, steps=1):
        if steps == 0:
            evaluate = Mock(wraps=main.__globals__["compute_step_losses"])
            monkeypatch.setitem(main.__globals__, "compute_step_losses", evaluate)
        with torch.random.fork_rng(devices=[]):
            status = main(
                [
                    "--features-safetensors",
                    str(features),
                    "--steps",
                    str(steps),
                    "--out-ckpt",
                    str(checkpoint),
                    "--summary-json",
                    str(summary),
                    *flags,
                ]
            )
        assert status == 0
        if steps == 0:
            evaluate.assert_called_once()
        return load_file(checkpoint), json.loads(summary.read_text(), parse_constant=pytest.fail)

    return run


@pytest.mark.parametrize("weights", ["0:1:0", "0:0:1", "0:0:0"])
def test_training_requires_alignment(train, weights, capsys):
    with pytest.raises(SystemExit) as exc:
        train("--loss-weights", weights)
    assert exc.value.code == 2
    _, marker, error = capsys.readouterr().err.lower().partition("error:")
    assert marker and "align" in error and "only" in error
    assert any(word in error for word in ("train", "gradient", "update"))


def test_zero_steps_evaluates_once(train):
    _, summary = train("--loss-weights", "1:1:1", steps=0)
    assert summary["steps"] == 0
    assert summary["unfreeze_top_k"] == 4
    assert summary["final_losses"] == json.loads((DATA / "cli_reference.json").read_text())["final_losses"]


def check_recipe(summary, weights, frac):
    assert summary["loss_weights"] == weights
    assert all(type(w) is float for w in summary["loss_weights"])
    assert type(summary["shared_frac"]) is float
    assert summary["shared_frac"] == frac


@pytest.mark.parametrize("flags", [(), ("--optimizer", "adamw"), ("--loss-weights", "1:1:1", "--shared-frac", "0.5")])
def test_train_default_equals_explicit_recipe(train, flags, inputs):
    state, summary = train(*flags)
    assert summary["optimizer"] == "adamw"
    expected = {k: v for k, v in FROZEN.items() if not k.startswith("metric.")}
    torch.testing.assert_close(state, expected, rtol=0, atol=0)
    assert summary["final_losses"] == json.loads((DATA / "cli_reference.json").read_text())["final_losses"]
    check_update(inputs, state, summary, 1, 1, 1, 0.5)
    check_recipe(summary, [1.0, 1.0, 1.0], 0.5)


@pytest.mark.parametrize(
    "weights,frac",
    [
        ("1:0:1", 0.5),
        ("1:1:0", 0.5),
        ("0.5:2:1", 0.75),
        ("1:0:0", 1.0),
        ("1e-7:1:1", 0.5),
    ],
)
def test_training_recipe(train, inputs, weights, frac):
    state, summary = train("--loss-weights", weights, "--shared-frac", str(frac))
    assert state["shared_proj.weight"].shape == (5, int(8 * frac))
    a, g, s = map(float, weights.split(":"))

    check_update(inputs, state, summary, a, g, s, frac)
    check_recipe(summary, [a, g, s], frac)


def check_update(inputs, state, summary, a, g, s, frac):
    # Only alignment reaches the head. Geometry uses frozen inputs and SSL detaches Q.
    # A small alignment weight makes AdamW sensitive to scaling even on step one.
    x, teacher, _, _, target = inputs
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        head = EtaForcingHead(
            EtaForcingConfig(
                feature_dim=8, shared_dim=int(8 * frac), text_dim=5, subspace_mode="ortho"
            )
        )
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    q = head.orthogonal_matrix()
    shared, private = head.split_tokens(x, frame=q)
    z = head.project_shared(shared)
    mask = torch.ones(target.shape[:2], dtype=torch.bool)
    glob, _ = losses.compute_global_softmin_infonce(z, target, t_mask=mask)
    tok, _ = losses.compute_token_unbalanced_sinkhorn_infonce(
        z, target, t_mask=mask, n_iters=15, tau_a=0.5, tau_b=2.0
    )
    expected = a * (0.5 * (glob + tok)).float()
    if g:
        geom, _ = losses.compute_gaussian_cov_kl_fp64(x, teacher, delta=0.05)
        expected = expected + g * geom.float()
    if s:
        ssl = losses.compute_private_profile_nll(
            private.detach(), teacher @ q.detach()[:, int(8 * frac) :], delta=0.05
        )
        expected = expected + s * ssl.float()
    expected.backward()
    opt.step()
    torch.testing.assert_close(state, head.state_dict(), rtol=1e-6, atol=1e-8)
    terms = summary["final_losses"]
    assert terms["loss_total"] == pytest.approx(expected.item())
    reported = a * terms["loss_align"] + g * terms["loss_geom"] + s * terms["loss_ssl"]
    assert terms["loss_total"] == pytest.approx(reported)
    if frac == 1:
        assert PRIVATE.isdisjoint(summary)
        assert PRIVATE.isdisjoint(terms)
        assert terms["loss_ssl"] == 0


@pytest.mark.parametrize(
    "flags",
    [
        ("--loss-weights", value)
        for value in ("1:2", "1:2:3:4", "1,2,3", "1:x:1", "1:-1:0", "nan:1:1", "1:1:inf")
    ]
    + [("--shared-frac", value) for value in ("0", "-0.1", "1.1", "nan", "inf", "1.0")]
    + [("--shared-frac", "1", "--loss-weights", "1:0:0.1")],
)
def test_training_argparse_errors(train, flags, capsys):
    with pytest.raises(SystemExit) as exc:
        train(*flags)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "error:" in err and "unrecognized arguments" not in err


def test_normuon_training_step(train):
    state, summary = train("--optimizer", "normuon")
    assert summary["optimizer"] == "normuon"
    assert summary["final_losses"] == json.loads((DATA / "cli_reference.json").read_text())["final_losses"]
    assert torch.isfinite(state["shared_proj.weight"]).all()
    assert not torch.equal(state["shared_proj.weight"], FROZEN["shared_proj.weight"])
