"""Offline CPU contracts for core objectives, adapters, and splicing."""

import json
import math
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from language_native.bridge.text_bridge import LinearBridge
from language_native import core
from language_native.core import math_upgrades, schur_kl
from language_native.core import intrinsic_geometry as intrinsic
from language_native.core.orthogonal_split import EtaForcingConfig, EtaForcingHead
from language_native.core.step_objective import (
    PUBLISHED_STEP_CONFIG,
    compute_step_losses,
)
from language_native.encoders import chronos3_ts as series
from language_native.encoders import loaders, registry
from language_native.reverse import flux3_klein as flux
from language_native.splicing import non_ar
from language_native.splicing import qwen4_hybrid as hybrid
from language_native.vlm_sft.metrics import compute_delta_vis_metrics

ROOT = Path(__file__).resolve().parents[1]
LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)


@pytest.fixture(autouse=True)
def cpu_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        yield


def test_covariance_kl_joint_rotation_and_anisotropy():
    q = torch.tensor([[0.6, -0.8], [0.8, 0.6]], dtype=torch.float64)
    teacher = torch.tensor([[4, 0], [-4, 0], [0, 1], [0, -1]], dtype=q.dtype)
    student = teacher @ torch.tensor([[0.7, 0.2], [0.1, 1.5]], dtype=q.dtype)
    kl = core.compute_gaussian_cov_kl_fp64
    assert abs(kl(student, student)[0].item()) < 1e-10
    original = kl(student, teacher)[0]
    assert original > 1e-3
    torch.testing.assert_close(kl(student @ q, teacher @ q)[0], original, atol=1e-6, rtol=0)
    assert kl(teacher @ q, teacher)[0] > 1e-3


def test_frame_free_losses_have_separate_zero_frame_gradients(monkeypatch):
    # Capture the actual objective terms before the metrics detach them.
    terms = {}

    def record_geom(*args, **kwargs):
        loss, stats = core.compute_gaussian_cov_kl_fp64(*args, **kwargs)
        terms["loss_geom"] = loss
        return loss, stats

    def record_ssl(*args, **kwargs):
        loss = core.compute_private_profile_nll(*args, **kwargs)
        terms["loss_ssl"] = loss
        return loss

    monkeypatch.setattr(schur_kl, "compute_gaussian_cov_kl_fp64", record_geom)
    monkeypatch.setattr(schur_kl, "compute_private_profile_nll", record_ssl)
    student = torch.randn(3, 5, 4, requires_grad=True)
    teacher = torch.randn_like(student)
    q = torch.eye(4).roll(2, 1).requires_grad_()
    z = student @ q[:, :2]
    total, stats = core.compute_unit_weighted_objective(
        student, teacher, q, z, torch.randn_like(z), paired_mask=torch.zeros(3, dtype=torch.bool)
    )
    assert stats["loss_align"] == 0
    assert set(terms) == {"loss_geom", "loss_ssl"}
    expected_geom, _ = core.compute_gaussian_cov_kl_fp64(student, teacher)
    expected_ssl = core.compute_private_profile_nll(student[..., :2], teacher[..., :2])
    torch.testing.assert_close(terms["loss_geom"], expected_geom)
    torch.testing.assert_close(terms["loss_ssl"], expected_ssl)
    for key, loss in terms.items():
        torch.testing.assert_close(loss.float(), stats[key])
        dh, dq = torch.autograd.grad(loss, (student, q), materialize_grads=True, retain_graph=True)
        assert torch.isfinite(dh).all() and dh.norm() > 0
        assert torch.count_nonzero(dq) == 0
    total.backward()
    assert q.grad is None or torch.count_nonzero(q.grad) == 0


@pytest.mark.parametrize("correlated", [False, True])
def test_schur_rates(correlated):
    shared = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]])
    private = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]])
    if correlated:
        private += shared
    rates = core.compute_schur_coding_rate_diagnostics(shared, private, scale=1.0)
    conditional = rates["R_p_given_s"]
    torch.testing.assert_close(rates["R_total"], rates["R_s"] + conditional, atol=1e-6, rtol=0)
    assert rates["R_p"] >= conditional >= 0
    info = rates["mutual_info_hs_hp"]
    assert info >= -1e-7
    torch.testing.assert_close(info, rates["R_p"] - conditional, atol=1e-7, rtol=0)
    if correlated:
        assert info > 0.01
    else:
        assert info < 1e-7


def test_log_polar_angular_and_radial_terms():
    dist = core.compute_log_polar_distance
    x = torch.eye(3, dtype=torch.float64)
    y = 3 * x[:2]
    torch.testing.assert_close(dist(x, y), dist(y, x).T)
    torch.testing.assert_close(dist(x, x), 1 - x, atol=1e-10, rtol=0)
    assert dist(x[0], y[0]).item() == pytest.approx(0.5 * math.log(3) ** 2)


def test_published_step_config():
    assert "eta_target" not in PUBLISHED_STEP_CONFIG
    # The published configuration names the loss mode "recipe".
    assert PUBLISHED_STEP_CONFIG["recipe"] == "unit_weighted"
    if "loss_mode" in PUBLISHED_STEP_CONFIG:
        assert PUBLISHED_STEP_CONFIG["loss_mode"] == "unit_weighted"
    assert PUBLISHED_STEP_CONFIG["k_neg"] == 0
    assert PUBLISHED_STEP_CONFIG["delta"] == 0.05


@pytest.mark.parametrize("use_step", [False, True], ids=["objective", "step"])
def test_unit_weighted_backward(use_step):
    student = torch.randn(4, 3, 6, requires_grad=True)
    teacher = torch.randn_like(student)
    target = torch.randn(4, 5, 4)
    if use_step:
        head = EtaForcingHead(EtaForcingConfig(6, 3, 4, subspace_mode="ortho"))
        stats = compute_step_losses(head, student, teacher, target)
        total = stats["loss_total"]
        frame = head.ortho_frame.A
    else:
        frame = torch.eye(6, requires_grad=True)
        z = (student @ frame[:, :3]) @ torch.randn(3, 4)
        total, stats = core.compute_unit_weighted_objective(student, teacher, frame, z, target)
    torch.testing.assert_close(stats["loss_align"], (stats["loss_global"] + stats["loss_tok"]) / 2)
    torch.testing.assert_close(total, stats["loss_align"] + stats["loss_ssl"] + stats["loss_geom"])
    assert min(stats["loss_align"], stats["loss_ssl"], stats["loss_geom"]) > 0
    total.backward()
    for param in (student, frame):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0


@pytest.mark.parametrize("count", [1, 3, 8])
def test_modal_columns_preserve_single_key_mass(count):
    dtype = torch.float64
    bias = math_upgrades.modality_attention_log_bias(count, dtype=dtype)
    assert torch.equal(bias, torch.full_like(bias, -math.log(count)))
    keys = torch.arange(count + 3)[None]
    mask = math_upgrades.build_mass_invariant_sdpa_mask(
        torch.tensor([[0, count + 2]]), keys, keys != count + 2,
        insert_pos=1, stream_lengths=count, dtype=dtype,
    )
    assert mask.shape == (1, 1, 2, count + 3)
    assert torch.equal(mask[0, 0, 1, 1:count + 1], bias)
    scores = torch.tensor([0.75] + [1.25] * count + [-0.5, 9.0], dtype=dtype)
    first, last = (mask[0, 0] + scores).softmax(-1)
    assert first[0] == 1 and last[-1] == 0
    expected = torch.tensor([0.75, 1.25, -0.5], dtype=dtype).softmax(-1)
    actual = torch.stack([last[0], last[1:count + 1].sum(), last[-2]])
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)


def test_sinkhorn_valid_marginals_and_padding():
    cost = torch.tensor([[[0.0, 1.0, -5.0], [1.0, 0.0, -5.0], [-5.0, -5.0, -5.0]]])
    valid = torch.tensor([[True, True, False]])
    result = math_upgrades.solve_unbalanced_sinkhorn_plan(cost, z_mask=valid, y_mask=valid)
    plan = result["plan"]
    assert torch.isfinite(plan).all() and (plan >= 0).all()
    assert plan[0, 0, 0] > plan[0, 0, 1] and plan[0, 1, 1] > plan[0, 1, 0]
    normalized = plan / plan.sum()
    torch.testing.assert_close(result["p_norm"], normalized)
    for axis in (1, 2):
        torch.testing.assert_close(normalized.sum(axis), valid.float() / 2)
    torch.testing.assert_close(result["w_col"].sum(1), valid.float())
    torch.testing.assert_close(result["r_norm"], valid.float() / 2)


def test_msa_orthogonal_frame_and_anisotropic_distortion():
    q = torch.tensor([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    stretch = torch.diag(torch.tensor([3.0, 1.0, 0.5]))
    assert intrinsic.validate_ortho_frame(q) < 1e-6
    with pytest.raises(ValueError, match="orthonormality"):
        intrinsic.validate_ortho_frame(stretch)

    def phi(p):
        return torch.stack((p[0], p[1], p[0] * p[1]))

    point = torch.tensor([0.2, -0.3])
    base = intrinsic.compute_tangent_basis(phi, point)
    rotated = intrinsic.compute_tangent_basis(lambda p: phi(p) @ q, point)
    distorted = intrinsic.compute_tangent_basis(lambda p: phi(p) @ stretch, point)
    result = intrinsic.compute_msa_distance(base, rotated)
    assert result["valid"] and result["d_msa"] < 1e-5 and result["sim_msa"] > 0.99999
    assert intrinsic.compute_msa_distance(base, distorted)["d_msa"] > 0.05


def test_pullback_metric_and_isotropy():
    jac = torch.tensor([[1, 2], [0, 1], [2, 0]])
    metric = intrinsic.pullback_metric_tensor(jac)
    np.testing.assert_array_equal(metric, [[5, 2], [2, 5]])
    np.testing.assert_array_equal(metric, metric.T)
    assert np.linalg.eigvalsh(metric).min() >= 0
    assert intrinsic.metric_self_isotropy(torch.eye(4)[:, :2])["iso"] == 1.0


def test_manifold_identity_translation_and_brightness():
    image = torch.arange(64).reshape(1, 8, 8).float() / 64
    torch.testing.assert_close(intrinsic.apply_manifold_transform(image, torch.zeros(4)), image)
    shift = torch.tensor([0.0, 0.0, 0.0625, 0.0])
    moved = intrinsic.apply_manifold_transform(image, shift)
    torch.testing.assert_close(moved[..., :-1], image[..., :-1] + 0.25 / 64)
    batch = image.repeat(2, 1, 1, 1)
    bright = intrinsic.apply_manifold_transform(batch, shift, "M_photo_geom")
    torch.testing.assert_close(bright, batch + 0.0625)


def test_flux_lengths_and_positions():
    assert flux.FLUX3_PAD_MULTIPLE == 80
    assert flux.FLUX3_OUT_LAYERS == LAYERS
    lengths = [1, 79, 80, 81, 160, 161, 8192]
    assert [flux.compute_flux3_padded_len(n) for n in lengths] == [80, 80, 80, 160, 160, 240, 8192]
    with pytest.raises(ValueError):
        flux.compute_flux3_padded_len(0)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
    positions = flux.build_flux3_position_ids(mask)
    assert torch.equal(positions, torch.tensor([[0, 1, 2, 3], [0, 1, 2, 1]]))


def test_flux_recommended_routes():
    for modality in ("text", "llm"):
        assert flux.recommended_flux3_route(modality) == "r2_splice"
    for modality in ("image", "audio", "video", "fmri", "vision", "timeseries"):
        assert flux.recommended_flux3_route(modality) == "r1_direct"


@pytest.mark.parametrize("per_layer", [False, True])
@pytest.mark.parametrize("target_norm", [None, 2.5])
def test_flux_direct_projection_padding_and_layer_order(per_layer, target_norm):
    tokens = torch.randn(2, 5, 3)
    weight = torch.randn(3, 4)
    bias = torch.arange(4).float()
    bridges = LinearBridge(weight, bias)
    if per_layer:
        bridges = {k: LinearBridge(weight, bias + k) for k in reversed(LAYERS)}
    prefix = {k: torch.full((1, 4), -float(k)) for k in LAYERS}
    suffix = {k: torch.full((1, 4), float(k)) for k in LAYERS}
    result = flux.transport_flux3_route1_direct(
        tokens, bridges, prefix_states=prefix, suffix_states=suffix, target_norm=target_norm,
    )
    assert result.shape == (2, 80, 32)
    expected = []
    for k in LAYERS:
        mapped = tokens @ weight + (bias + k if per_layer else bias)
        if target_norm is not None:
            mapped = F.normalize(mapped, dim=-1) * target_norm
        expected.append(torch.cat((prefix[k].expand(2, -1, -1), mapped, suffix[k].expand(2, -1, -1)), 1))
    torch.testing.assert_close(result[:, :7], torch.cat(expected, -1))
    active = result.ne(0).any(-1)
    assert torch.equal(active, (torch.arange(80) < 7).expand(2, -1))


class ResidualLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16)

    def forward(self, x, attention_mask, position_ids):
        allowed = attention_mask[:, 0] == 0
        valid = allowed.diagonal(dim1=1, dim2=2)
        assert torch.equal(position_ids, torch.where(valid, torch.arange(x.size(1)), 1))
        context = F.normalize(allowed.float(), p=1, dim=-1) @ x
        out = x + 0.1 * self.proj(context).tanh()
        return (out * valid.unsqueeze(-1),)


class TinyTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 16, padding_idx=0)
        self.layers = nn.ModuleList(ResidualLayer() for _ in range(32))

    def forward(self, input_ids, attention_mask, position_ids, output_hidden_states=True, use_cache=False):
        states = [self.embedding(input_ids)]
        length = input_ids.shape[1]
        allowed = torch.ones(length, length).tril().bool() & attention_mask[:, None, :].bool()
        bias = torch.zeros_like(allowed, dtype=torch.float32).masked_fill(~allowed, -torch.inf)
        for layer in self.layers:
            states.append(layer(states[-1], bias[:, None], position_ids)[0])
        return SimpleNamespace(hidden_states=states)


@torch.no_grad()
def test_flux_splice_native_parity_and_direct_lower_layers():
    encoder = TinyTextEncoder().eval()
    ids = torch.tensor([[1, 3, 2, 7, 9], [6, 8, 2, 1, 5]])
    padded_ids = F.pad(ids, (0, 75))
    mask = padded_ids.ne(0)
    states = encoder(padded_ids, mask, flux.build_flux3_position_ids(mask)).hidden_states
    parity = flux.verify_flux3_splice_parity(encoder, padded_ids, mask, atol=1e-5)
    assert parity["passed"] and parity["max_abs_diff"] < 1e-5
    assert set(parity["per_start_layer"]) == {"4", "12"}
    for start in (4, 12):
        upper = flux.forward_flux3_text_encoder_from_layer(encoder, states[start], mask, start_layer=start)
        assert set(upper) == {k for k in LAYERS if k >= start}
        for k, hidden in upper.items():
            torch.testing.assert_close(hidden, states[k], rtol=0, atol=1e-6)
        source = states[start][:, :5]
        bridges = {k: LinearBridge(torch.eye(16) * k, torch.zeros(16)) for k in LAYERS if k < start}
        bridges[start] = LinearBridge(torch.eye(16), torch.zeros(16))
        actual = flux.transport_flux3_route2_splice(source, bridges, encoder, splice_layer=start)
        expected = [states[start] * k if k < start else states[k] for k in LAYERS]
        assert actual.shape == (2, 80, 128)
        torch.testing.assert_close(actual, torch.cat(expected, -1), atol=1e-5, rtol=0)


def test_flux_direct_cli(tmp_path):
    tokens = torch.tensor([[[1.0, -2.0], [3.0, 4.0]]])
    weights = {}
    for k in LAYERS:
        weights[f"layer_{k}.weight"] = torch.eye(2) * k
        weights[f"layer_{k}.bias"] = torch.ones(2)
    save_file(weights, tmp_path / "bridge.safetensors")
    save_file({"tokens": tokens}, tmp_path / "tokens.safetensors")
    subprocess.run(
        [
            sys.executable, "-B", str(ROOT / "scripts/eval_reverse_synthesis.py"),
            "--generator", "flux3_klein", "--route", "r1_direct",
            "--bridge-safetensors", "bridge.safetensors", "--tokens-safetensors", "tokens.safetensors",
            "--out-conditioning", "out.safetensors", "--summary-json", "summary.json",
        ],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "HF_HUB_OFFLINE": "1"},
        cwd=tmp_path, check=True, timeout=10,
    )
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary == {"generator": "flux3_klein", "route": "r1_direct", "conditioning_shape": [1, 80, 16]}
    output = load_file(tmp_path / "out.safetensors")["conditioning"]
    expected = torch.cat([tokens * k + 1 for k in LAYERS], -1)
    torch.testing.assert_close(output, F.pad(expected, (0, 0, 0, 78)))


def test_non_ar_mid_layer_selection():
    scores = {0: 1.0, 3: 0.4, 5: {"val_cos": 0.8}, 6: 0.8, 7: 0.99}
    assert non_ar.select_non_ar_mid_layer(scores, num_layers=8) == 5
    assert non_ar.select_non_ar_mid_layer({**scores, 6: 0.9}, num_layers=8) == 6
    for invalid in ({0: 0.8, 7: 1.0}, {3: math.nan}):
        with pytest.raises(ValueError):
            non_ar.select_non_ar_mid_layer(invalid, num_layers=8)


def test_flung_block_causality_and_bidirectional_visibility():
    masks = non_ar.build_flung_splice_masks(1, 2, 2, block_size=3)
    assert masks["pad_offset"] == 1
    assert masks["positions"].tolist() == [[1, 2, 3, 4, 5]]
    post = torch.tensor([[1, 1, 0, 0, 0]] * 2 + [[1] * 5] * 3, dtype=torch.bool)
    pre = post.clone()
    pre[:, 1:3] = False
    pre[1, 1] = pre[2, 2] = True
    assert torch.equal(masks["post_mask"], post[None, None])
    assert torch.equal(masks["pre_mask"], pre[None, None])
    assert masks["kv_mask_pre"].tolist() == [[True, False, False, True, True]]
    assert masks["kv_mask_post"].all()


class FlowBlock(nn.Module):
    def forward(self, h, c, pe, *, attn_mask, past_kv, return_kv):
        key = (h + pe + c).unsqueeze(1)
        value = h.unsqueeze(1)
        current = (key, value)
        if past_kv is not None:
            key = torch.cat((past_kv[0], key), dim=2)
            value = torch.cat((past_kv[1], value), dim=2)
        update = F.scaled_dot_product_attention(current[0], key, value, attn_mask=attn_mask)
        return h + 0.2 * update.squeeze(1), current


class TinyFlung(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(sampler_fixed={"block_size": 4})
        self.clean_state_from_ids = nn.Embedding(13, 6)
        self.input_head = nn.Linear(6, 6)
        self.blocks = nn.ModuleList(FlowBlock() for _ in range(4))
        self.norm_out = nn.LayerNorm(6)
        self.output_head = nn.Linear(6, 13)

    def rope(self, batch, length, positions, device):
        return positions.float().unsqueeze(-1) / 10

    def _time_cond(self, sigma, reference):
        return sigma.unsqueeze(-1)

    def _embed_inputs(self, state, self_cond):
        return state

    def forward_decode(self, clean, sigma, positions, caches, self_cond=None):
        h = self.input_head(clean)
        pe = self.rope(*clean.shape[:2], positions, clean.device)
        current = []
        for block, past in zip(self.blocks, caches, strict=True):
            h, kv = block(h, self._time_cond(sigma, None), pe, attn_mask=None, past_kv=past, return_kv=True)
            current.append(kv)
        return self.output_head(self.norm_out(h)), current


@torch.no_grad()
def test_flung_empty_splice_matches_stock_prefill_and_decode():
    model = TinyFlung().eval()
    ids = torch.arange(1, 7)[None]
    caches, pre, post, offset = non_ar.flung_prefill_spliced(
        model, ids[:, :3], ids[:, 3:], torch.empty(1, 0, 6), 2
    )
    assert offset == 2 and pre.all() and post.all()
    # The first block has two free slots, followed by one complete block.
    clean = model.clean_state_from_ids(ids)
    _, first = model.forward_decode(clean[:, :2], torch.zeros(1, 2), torch.tensor([[2, 3]]), [None] * 4)
    _, second = model.forward_decode(clean[:, 2:], torch.zeros(1, 4), torch.arange(4, 8)[None], first)
    stock = [
        (torch.cat([k1, k2], 2), torch.cat([v1, v2], 2))
        for (k1, v1), (k2, v2) in zip(first, second, strict=True)
    ]
    torch.testing.assert_close(caches, stock, rtol=0, atol=0)
    args = (torch.randn(1, 2, 6), torch.full((1, 2), 0.3), torch.tensor([[8, 9]]))
    decoded = non_ar.flung_forward_decode_spliced(model, *args, caches, pre, post, 2)
    torch.testing.assert_close(decoded, model.forward_decode(*args, stock), rtol=0, atol=0)


def test_flung_mid_splice_isolates_dummy_keys_until_injection():
    model = TinyFlung().eval()
    ids = torch.arange(1, 7)[None]
    modal = torch.randn(1, 2, 6)
    x = torch.randn(1, 2, 6)

    def run(tokens, dummy):
        caches, pre, post, offset = non_ar.flung_prefill_spliced(
            model, ids[:, :3], ids[:, 3:], tokens, 2, dummy_token_id=dummy
        )
        assert offset == 0
        assert pre.tolist() == [[True] * 3 + [False] * 2 + [True] * 3]
        assert post.all()
        assert torch.equal(caches[2][1][:, 0, 3:5], tokens)
        logits, current = non_ar.flung_forward_decode_spliced(
            model, x, torch.ones(1, 2), torch.tensor([[8, 9]]), caches, pre, post, 2
        )
        assert logits.shape == (1, 2, 13) and torch.isfinite(logits).all()
        return caches, current, logits

    caches, current, logits = run(modal, 0)
    other, other_current, other_logits = run(-modal, 0)
    torch.testing.assert_close(caches[:2], other[:2], atol=0, rtol=0)
    torch.testing.assert_close(current[:3], other_current[:3], atol=0, rtol=0)
    assert not torch.allclose(logits, other_logits)
    changed, changed_current, changed_logits = run(modal, 10)
    assert not torch.equal(caches[0][1], changed[0][1])
    torch.testing.assert_close(caches[2:], changed[2:], atol=0, rtol=0)
    torch.testing.assert_close(current, changed_current, atol=0, rtol=0)
    torch.testing.assert_close(logits, changed_logits, atol=0, rtol=0)


def test_llada_bias_masks_only_padding_and_modal_keys():
    valid = torch.tensor([[1, 1, 1, 1, 0], [0, 1, 1, 1, 1]])
    base, pre = non_ar.build_llada_pre_splice_bias(
        valid, batch_size=2, seq_len=5, modal_starts=[1, 2], modal_len=2
    )
    assert base.shape == pre.shape == (2, 1, 1, 5)
    assert torch.equal(base[:, 0, 0].softmax(-1), valid / 4)
    assert pre[:, 0, 0].softmax(-1).tolist() == [[0.5, 0, 0, 0.5, 0], [0, 0.5, 0, 0, 0.5]]
    with pytest.raises(ValueError, match="every key"):
        non_ar.build_llada_pre_splice_bias(None, batch_size=1, seq_len=2, modal_starts=0, modal_len=2)


class DenoisingBlock(nn.Module):
    def forward(self, x, *, attention_bias, layer_past=None, use_cache=False):
        self.last_input = x.clone()
        q = x.unsqueeze(1)
        update = F.scaled_dot_product_attention(q, q, q, attn_mask=attention_bias)
        return (x + 0.1 * update.squeeze(1),)


class TinyLlada(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(d_model=6, weight_tying=True)
        self.transformer = nn.Module()
        self.transformer.wte = nn.Embedding(13, 6)
        self.transformer.blocks = nn.ModuleList(DenoisingBlock() for _ in range(8))
        self.transformer.ln_f = nn.LayerNorm(6)

    def forward(self, ids, valid):
        tr = self.transformer
        x = tr.wte(ids)
        for block in tr.blocks:
            x = block(x, attention_bias=valid[:, None, None, :].bool())[0]
        return tr.ln_f(x) @ tr.wte.weight.T


@torch.no_grad()
def test_llada_stock_parity_and_layer_six_injection():
    model = TinyLlada().eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 0]])
    valid = ids.ne(0)
    stock = model(ids, valid)
    empty = non_ar.llada_forward_spliced(model, ids, valid, torch.empty(1, 0, 6), 2)
    torch.testing.assert_close(empty, stock, atol=0, rtol=0)
    modal = torch.randn(1, 2, 6)
    logits = non_ar.llada_forward_spliced(model, ids, valid, modal, 2)
    assert logits.shape == (1, 6, 13) and torch.isfinite(logits).all()
    blocks = model.transformer.blocks
    assert torch.equal(blocks[6].last_input[:, 2:4], modal)
    early = [block.last_input for block in blocks[:6]]
    changed = non_ar.llada_forward_spliced(model, ids, valid, -modal, 2)
    for block, before in zip(blocks[:6], early, strict=True):
        assert torch.equal(block.last_input, before)
    assert not torch.allclose(changed[:, 0], logits[:, 0])
    ids[:, 2:4] = 9
    replaced = non_ar.llada_forward_spliced(model, ids, valid, modal, 2)
    torch.testing.assert_close(replaced, logits, atol=0, rtol=0)


def test_hybrid_layer_kinds_and_boundaries():
    config = SimpleNamespace(
        num_hidden_layers=8, ple_layer_ids=[5, 1],
        layer_types=["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3
        + ["indexed_attention"],
    )
    for layer, kind in [(6, "gdn"), (7, "qsa")]:
        result = hybrid.validate_qwen4_split_layer(config, layer, expected_kind=kind)
        assert result["layer_kind"] == kind and result["split_layer"] == layer
        assert result["lower_full_attn_count"] == result["upper_full_attn_count"] == 1
    for layer in (-1, 0, 4, 5, 8, 9):
        with pytest.raises(ValueError):
            hybrid.validate_qwen4_split_layer(config, layer)
    with pytest.raises(ValueError, match="expected"):
        hybrid.validate_qwen4_split_layer(config, 6, expected_kind="qsa")


@pytest.mark.parametrize("flatten", [False, True])
def test_multistream_projection_and_splice(flatten):
    weights = torch.arange(24).reshape(4, 3, 2).float()
    biases = torch.arange(8).reshape(4, 2).float()
    tokens = torch.arange(12).reshape(2, 2, 3).half()
    projector = hybrid.MultiStreamBWProjector(weights, biases)
    projected = projector(tokens, flatten=flatten)
    expected = torch.stack([tokens.float() @ weights[i] + biases[i] for i in range(4)], 2)
    if flatten:
        expected = expected.flatten(2)
    assert projected.shape == ((2, 2, 8) if flatten else (2, 2, 4, 2))
    torch.testing.assert_close(projected, expected, rtol=0, atol=0)
    hidden = torch.randn(2, 5, *expected.shape[2:]).half()
    original = hidden.clone()
    result = hybrid.splice_qwen4_hc_streams(hidden, projected, insert_pos=2)
    assert result.dtype == hidden.dtype
    assert torch.equal(result[:, :2], original[:, :2])
    assert torch.equal(result[:, 2:4], expected.half())
    assert torch.equal(result[:, 4:], original[:, 2:])
    assert torch.equal(hidden, original) and torch.equal(projected, expected)


class PromptTokenizer:
    def convert_tokens_to_ids(self, token):
        return {"<|vision_start|>": 248053, "<|vision_end|>": 248054}[token]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text == "<|im_start|>user\n":
            return [31, 32, 33]
        return list(text.encode("ascii"))


@pytest.mark.parametrize("modality", ["image", "video"])
def test_vision_delimiters_wrap_exact_visual_span(modality):
    tokenizer = PromptTokenizer()
    assert hybrid.resolve_qwen4_vision_delimiter_ids(tokenizer) == (248053, 248054)
    ids, pos, meta = hybrid.build_qwen4_vdelim_prompt(
        tokenizer, modality=modality, question="What?", assistant_prefill="Answer:"
    )
    assert meta["modality"] == modality
    assert ids[:pos] == [31, 32, 33, 248053]
    assert ids[pos] == 248054
    assert bytes(ids[pos + 1:]).startswith(b"\nQuestion: What?")
    assert bytes(ids[pos + 1:]).endswith(b"Answer:")
    with pytest.raises(ValueError, match="disagrees"):
        model = SimpleNamespace(config=SimpleNamespace(vision_start_token_id=10))
        hybrid.resolve_qwen4_vision_delimiter_ids(tokenizer, model=model)


@pytest.mark.parametrize(("video", "ids", "pos", "delimiter"), [
    (True, [3, 248054, 7, 8, 248054, 9], 5, b"\nAudio: "),
    (False, [31, 32, 8, 31, 32, 33, 9], 6, b"Audio: "),
])
def test_audio_marker_and_spliced_inputs(video, ids, pos, delimiter):
    tokenizer = PromptTokenizer()
    assert hybrid.find_qwen4_audio_plugin_pos(ids, tokenizer, has_video=video) == pos
    mask = [0] + [1] * (len(ids) - 1)
    types = [2] * len(ids)
    inputs, insert = hybrid.build_qwen4_audio_plugin_inputs(
        torch.tensor([ids]), torch.tensor([mask]), tokenizer=tokenizer, has_video=video,
        mm_token_type_ids=torch.tensor([types]),
    )
    assert insert == pos + len(delimiter)
    assert inputs["input_ids"].tolist() == [ids[:pos] + list(delimiter) + ids[pos:]]
    assert inputs["attention_mask"].tolist() == [mask[:pos] + [1] * len(delimiter) + mask[pos:]]
    assert inputs["mm_token_type_ids"].tolist() == [types[:pos] + [0] * len(delimiter) + types[pos:]]

    assert "audio" not in hybrid._DEFAULT_MODALITY_QUESTIONS
    suffixed, index = hybrid.build_qwen4_audio_plugin_inputs(
        torch.tensor([ids]), torch.tensor([mask]), tokenizer=tokenizer, has_video=video,
        mm_token_type_ids=torch.tensor([types]), audio_suffix="\n",
    )
    assert index == insert
    for key, token in [("input_ids", 10), ("attention_mask", 1), ("mm_token_type_ids", 0)]:
        row = inputs[key][0].tolist()
        assert suffixed[key].tolist() == [row[:index] + [token] + row[index:]]


class TinySeriesBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(4))
        self.norm = nn.LayerNorm(4)
        self.decode = nn.Linear(4, 103, bias=False)

    def encode_numerical(self, context, context_mask):
        x = context.masked_fill(~context_mask.bool(), 0).unfold(1, 4, 4)
        for layer in self.layers:
            x = x + layer(x).tanh()
        return self.norm(x)


@pytest.fixture
def adapter():
    model = series.SplitChronos3Adapter(TinySeriesBackbone(), feature_dim=4, shared_dim=2)
    with torch.no_grad():
        model.ortho_frame.A[0, 2] = 1.2
    return model


@pytest.mark.parametrize("text", ["", "context", 0, [], torch.tensor([1, 2])])
def test_series_rejects_non_none_text(adapter, text):
    for entry in (adapter.encode, adapter.forecast, adapter.forward_student_and_teacher):
        with pytest.raises(ValueError, match="text must be None"):
            entry(torch.ones(1, 8), torch.ones(1, 8), text=text)


def test_series_padding_trimming_and_valid_pooling():
    context, mask = series.left_pad_series_batch(
        [torch.arange(9), torch.tensor([3, 7])], max_context_len=6, patch_size=4
    )
    assert context.shape == (2, 8)
    assert mask.tolist() == [[0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 1, 1]]
    assert torch.equal(context.isnan(), mask == 0)
    assert context[mask.bool()].tolist() == [3, 4, 5, 6, 7, 8, 3, 7]
    hidden = torch.tensor([[[99.0], [1], [3], [5], [7]], [[99.0], [99], [99], [99], [8]]])
    valid = torch.tensor([[0, 1, 1, 1, 1], [0, 0, 0, 0, 1]])
    pooled = series.pool_valid_context_tokens(hidden, valid, pool_tokens=2)
    assert pooled.tolist() == [[[2.0], [6.0]], [[8.0], [8.0]]]
    with pytest.raises(ValueError, match="zero valid"):
        series.pool_valid_context_tokens(hidden, torch.zeros_like(valid), pool_tokens=2)


def test_series_top_k_unfreezing_and_teacher_copy(adapter):
    assert not any(p.requires_grad for p in adapter.backbone.parameters())
    assert adapter.configure_top_k_unfreezing(2, keep_teacher_copy=True) == 2
    for i, block in enumerate(adapter.backbone.layers):
        assert all(p.requires_grad == (i >= 2) for p in block.parameters())
    assert all(p.requires_grad for p in adapter.backbone.norm.parameters())
    assert all(p.requires_grad for p in adapter.ortho_frame.parameters())
    assert not adapter.backbone.decode.weight.requires_grad
    assert not any(p.requires_grad for p in adapter.teacher_top_blocks.parameters())
    for teacher, student in zip(adapter.teacher_top_blocks, adapter.backbone.layers[2:], strict=True):
        assert teacher.weight.data_ptr() != student.weight.data_ptr()
        torch.testing.assert_close(teacher.weight, student.weight)


def test_series_orthogonal_split_and_forecast_modes(adapter):
    context, mask = series.left_pad_series_batch([torch.arange(8), torch.arange(5)], patch_size=4)
    h, shared, private = adapter.encode(context, mask, text=None)
    assert shared.shape == private.shape == (2, 2, 2)
    energy = shared.square().sum(-1) + private.square().sum(-1)
    torch.testing.assert_close(energy, h.square().sum(-1), rtol=0, atol=1e-5)
    torch.testing.assert_close(adapter.reconstruct_tokens(shared, private), h, rtol=0, atol=1e-5)
    q = adapter.orthogonal_matrix()
    torch.testing.assert_close(torch.cat([shared, private], -1), h @ q)
    outputs = {
        mode: adapter.forecast(context, mask, mode=mode)
        for mode in ("stock", "full", "hp_only", "hs_only")
    }
    for value in outputs.values():
        assert value.shape == (2, 2, 103) and torch.isfinite(value).all()
    decode = adapter.backbone.decode
    torch.testing.assert_close(outputs["stock"], decode(h))
    torch.testing.assert_close(outputs["full"], outputs["stock"], rtol=0, atol=1e-5)
    torch.testing.assert_close(outputs["hp_only"], decode(private @ q[:, 2:].T))
    torch.testing.assert_close(outputs["hs_only"], decode(shared @ q[:, :2].T))
    assert not torch.allclose(outputs["hp_only"], outputs["hs_only"])
    for mode in ("hp_only", "hs_only"):
        assert not torch.allclose(outputs[mode], outputs["full"])


def test_registry_and_split_adapters():
    # Exact sets also catch accidental reintroduction of retired entries.
    assert set(registry.SOTA_ENCODERS) == {
        "dinov3_vitb16", "dinov3_vitl16", "openvision2_vitl14_224", "c_radiov3_l",
        "pe_spatial_l14_448", "tipsv2_vitl14", "siglip2_vitl16_512", "dasheng_0_6b",
        "vjepa2_1_vitl_384", "brain_jepa", "brain_mae", "chronos3_base",
    }
    assert set(registry.SOTA_LLMS) == {
        "qwen3_14b", "llama3_2_3b_instruct", "smollm3_3b", "nemotron3_4b",
        "olmo3_7b", "qwen3_8b", "qwen3_5_27b", "qwen3_32b", "nemotron3_30b_a3b",
        "llama3_3_70b_instruct_fp8", "qwen4_35b_a3b", "deepseek_v4_flash_0731", "inkling_2_mini",
        "flung_8b", "llada_8b", "k2_horizon_3_7b",
    }
    assert set(registry.SOTA_GENERATORS) == {"z_image_turbo", "flux3_image_klein"}
    for table in (registry.SOTA_ENCODERS, registry.SOTA_LLMS, registry.SOTA_GENERATORS):
        assert all(spec.key == key for key, spec in table.items())
    generator = registry.get_generator("flux3_image_klein")
    assert generator.conditioning_layers == LAYERS
    assert generator.default_route_text == "r2_splice" and generator.default_route_sensory == "r1_direct"
    assert set(loaders.SUPPORTED_SOTA_ADAPTERS) == {
        key for key, spec in registry.SOTA_ENCODERS.items() if spec.modality in {"image", "audio", "video"}
    }
    assert all(issubclass(cls, loaders.SplitSotaEncoder) for cls in loaders.SUPPORTED_SOTA_ADAPTERS.values())


def test_cradio_missing_local_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises((FileNotFoundError, ValueError), match="missing-checkpoint"):
        loaders.load_cradio_direct_safetensors(tmp_path / "missing-checkpoint", local_files_only=True)


@pytest.mark.parametrize(("matched", "expected"), [
    ((80, 60), (70, 30, 40, 0.8)),
    ((0, 0), (0, 30, -30, 0.0)),
])
def test_visual_delta_and_share_of_gain(matched, expected):
    vis, blind, delta, share = expected
    metrics = compute_delta_vis_metrics(
        {"a": matched[0], "b": matched[1]}, {"b": 40, "a": 20},
        baseline_matched_scores={"a": 30, "b": 10},
    )
    assert metrics["vis_mean"] == vis
    assert metrics["blind_mean"] == blind
    assert metrics["delta_vis"] == delta
    assert metrics["true_visual_share"] == share
    assert metrics["per_benchmark_delta_vis"] == {"a": matched[0] - 20, "b": matched[1] - 40}


def test_blind_judge_calibrated_family_and_default_model():
    judge = runpy.run_path(str(ROOT / "scripts/eval_blind_judge.py"))
    family = ("glm-5-3-flash-low", "deepseek-v4.1-flash-at-hzdr")
    assert judge["CALIBRATED_DUAL_JUDGES"] == family
    parser = judge["build_arg_parser"]()
    args = parser.parse_args(["--out-dir", "."])
    assert args.model == family[0]
    assert judge["SECONDARY_MODEL"] == family[1]
    explicit = parser.parse_args(["--out-dir", ".", "--model", family[1]])
    assert explicit.model == family[1]
