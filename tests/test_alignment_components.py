"""Offline contracts for alignment, transport, and evaluation."""

import importlib.util
import inspect
import itertools
import json
import math
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

import language_native as ln
from language_native import core, encoders, reverse, splicing
from language_native.bridge.text_bridge import LinearBridge
from language_native.core import geometry as geo
from language_native.core import math_upgrades, optimizers, orthogonal_split, utils
from language_native.encoders import loaders, registry
from language_native.splicing import base, looped_moe as loop, non_ar, prompts, sharded_frontier
from language_native.vlm_sft import stitching, trainer

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(autouse=True)
def deterministic_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        yield


def test_retired_interfaces():
    for name in ("lora_adapters", "token_compression", "perf", "objectives"):
        assert importlib.util.find_spec(f"language_native.core.{name}") is None
    head = core.EtaForcingHead(core.EtaForcingConfig(6, 3, 4))
    assert tuple(inspect.signature(core.EtaForcingConfig).parameters) == (
        "feature_dim", "shared_dim", "text_dim", "subspace_mode"
    )
    assert head.config.subspace_mode == "ortho"
    with pytest.raises(ValueError):
        core.EtaForcingConfig(6, 3, 4, "slice")
    assert set(utils.__all__) == {"atomic_write_text", "atomic_write_json", "derange_indices"}
    for objects, names in [
        ([stitching, trainer], "MID_LAYER_ARMS MidLayerVisualSpliceHook FlamingoXAttnHook "
         "fit_pure_text_bw_warmstart fit_closed_form_ridge_warmstart FlamingoConnector "
         "DeepStackMidLayerConnector PerceiverQFormerConnector RidgeWarmMidLayerConnector "
         "LanguageNativeDualBranchConnector VjepaLmSpectralConnector"),
        ([head], "ssl_readout res_shared reconstruct_ssl folded_shared_projection"),
        ([orthogonal_split], "ssl_preservation_loss eta_variance_loss decorr_rank_loss "
         "token_soft_align_loss compute_eta_forcing_losses"),
        ([geo], "rmt_gamma rmt_edge rmt_rc rmt_invert_gamma shared_subspace_cca shared_variance_share "
         "portal_audit fit_portal_map fit_seq_map fit_mlp_map fit_rescaled_ridge_loocv "
         "token_maxsim_alignment token_dispersion_stats token_variance_decomposition text_bridge_eval"),
        ([math_upgrades], "_BiasedPastKV MassInvariantCedWrapper"),
        ([encoders, loaders], "ESMC_PURE_TORCH_MIRRORS SplitEsmcEncoder SplitIJepaEncoder "
         "SplitEatSotaEncoder SplitCRadioV4Encoder"),
        ([base, sharded_frontier, splicing], "GlobalKvProjector benchmark_prefill_latency"),
    ]:
        for obj, name in itertools.product(objects, names.split()):
            assert not hasattr(obj, name), name
    assert not hasattr(loaders, "_signature_param_names")
    for method in (base.CedMultimodalLM._run_decoder_layer, base.CedMultimodalLM._call_layer):
        assert {"modal_kv", "cos_m", "sin_m", "insert_pos"}.isdisjoint(inspect.signature(method).parameters)
    assert "ced_b2_kv_compatible" not in registry.LLMSpec.__dataclass_fields__
    assert "$LN_MODEL_CACHE_DIR" not in inspect.getsource(trainer)
    assert "medsiglip" not in inspect.getsource(loaders).lower()
    for module in (base, sharded_frontier):
        assert "b2_kv" not in inspect.getsource(module)
    with pytest.raises(ValueError, match="b2_kv"):
        base.CedConfig("b2_kv", 1, 4, 8, 2, 2, 1, 4)
    with pytest.raises(KeyError):
        registry.get_llm("deepseek_v4_1_284b")


@pytest.mark.parametrize("shared", [2, 6])
def test_inverse_rotation(shared):
    head = core.EtaForcingHead(core.EtaForcingConfig(6, shared, 4))
    with torch.no_grad():
        head.ortho_frame.A.normal_(std=0.2)
    x = torch.randn(2, 5, 6)
    for frame in (None, torch.eye(6).roll(1, 0)):
        q = head.orthogonal_matrix() if frame is None else frame
        s, p = head.split_tokens(x, frame=frame)
        rotated = torch.cat((s, p), -1)
        torch.testing.assert_close(rotated, x @ q)
        torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))
        torch.testing.assert_close(head.ortho_frame.inverse_rotate(rotated, frame=frame), x)
        torch.testing.assert_close(head.reconstruct_tokens(h_s=s, h_p=p, frame=frame), x)
    with pytest.raises(ValueError):
        head.ortho_frame.inverse_rotate(x[..., :-1])
    for a, b in [(s[..., :-1], p), (s, p[:, :-1]), (s, x)]:
        with pytest.raises(ValueError):
            head.reconstruct_tokens(a, b)


def test_geometry_exports_and_spectrum():
    for name in ("linear_cka spherical_cka_star spectral_effective_rank covariance_condition_number "
                 "eval_retrieval_metrics compute_2afc_and_delta_nll calibrate_pope_log_odds "
                 "clustered_sign_flip_pvalue").split():
        assert getattr(ln, name) is getattr(core, name) is getattr(geo, name)
    x = torch.tensor([[2., 0], [-2., 0], [0, 1], [0, -1]])
    assert geo.linear_cka(x + 7, x[:, :1] - 4) == pytest.approx(4 / math.sqrt(17), abs=1e-12)
    rank = math.exp(-0.8 * math.log(0.8) - 0.2 * math.log(0.2))
    assert geo.spectral_effective_rank(x + 5) == pytest.approx(rank, abs=1e-12)
    assert geo.spectral_effective_rank(x[:3:2], center=False) == pytest.approx(rank)
    assert geo.covariance_condition_number(x + 4) == pytest.approx(4)
    assert geo.covariance_condition_number(x, delta=1) == pytest.approx(2)
    assert math.isinf(geo.covariance_condition_number(x * torch.tensor([1, 0])))


def unbiased(a, b):
    # Average the four-distinct-index kernel directly.
    k, l = (a @ a.T).tolist(), (b @ b.T).tolist()
    return sum(
        k[i][j] * (l[i][j] + l[u][v] - 2 * l[i][u])
        for i, j, u, v in itertools.permutations(range(len(k)), 4)
    ) / math.perm(len(k), 4)


@pytest.mark.parametrize("top_r", [None, 2])
def test_caption_reliability(top_r):
    x = torch.randn(8, 4, dtype=torch.double)
    views = torch.stack([x, x + .2 * torch.randn_like(x), x + .5 * torch.randn_like(x)], 1)
    result = geo.spherical_cka_star(x, views, top_r=top_r)
    a = F.normalize(x)
    if top_r:
        a = a - a.mean(0)
        a = a @ torch.linalg.eigh(a.T @ a).eigenvectors[:, -top_r:]
    ys = F.normalize(views, dim=-1).unbind(1)
    xx = unbiased(a, a)
    xy = sum(unbiased(a, y) for y in ys) / 3
    obs = sum(unbiased(y, y) for y in ys) / 3
    signal = sum(unbiased(y, z) for y, z in itertools.combinations(ys, 2)) / 3
    assert result == pytest.approx(dict(
        hsic_x=xx, hsic_cross=xy, hsic_y_signal=signal, text_reliability_ratio=signal / obs,
        raw_cka=xy / math.sqrt(xx * obs), cka_star=xy / math.sqrt(xx * signal),
    ), abs=1e-10)


def test_nonpositive_signal():
    x = torch.tensor([[1.], [1.], [-1.], [-1.]])
    out = geo.spherical_cka_star(x, torch.stack([x, x.roll(1, 0)], 1))
    assert out["hsic_y_signal"] < 0 and out["cka_star"] is None
    out = geo.spherical_cka_star(x, torch.ones(4, 2, 1))
    assert out["raw_cka"] is out["cka_star"] is out["text_reliability_ratio"] is None


def test_constant_caption_reliability():
    out = geo.spherical_cka_star(torch.ones(5, 1), torch.ones(5, 2, 1))
    assert out["cka_star"] is out["raw_cka"] is out["text_reliability_ratio"] is None


@pytest.mark.parametrize("indices, ranks", [([0, 0, 1, 1], [2, 2, 2, 2]), ([0, 0, 1, 2], [2, 2, 1, 1])])
def test_tied_retrieval(indices, ranks):
    x = torch.eye(3)[indices]
    out = geo.eval_retrieval_metrics(x, x)
    assert out["r1"] == ranks.count(1) / len(ranks)
    assert out["mean_rank"] == sum(ranks) / len(ranks)
    assert out["median_rank"] == torch.tensor(ranks, dtype=torch.float64).quantile(.5).item()


def test_directional_retrieval():
    x, y = F.normalize(torch.randn(17, 6).double()), F.normalize(torch.randn(17, 6).double())
    sim = x @ y.T
    ranks = [(m > m.diag()[:, None]).sum(1).double() + 1 for m in (sim, sim.T)]
    out = geo.eval_retrieval_metrics(x, y)
    for k in (1, 5, 10):
        recall = [float((r <= k).double().mean()) for r in ranks]
        assert out[f"r{k}"] == pytest.approx(sum(recall) / 2)
        if k == 10:
            assert [out["r10_i2t"], out["r10_t2i"]] == pytest.approx(recall)
    assert out["median_rank"] == sum(float(r.median()) for r in ranks) / 2
    assert out["mean_rank"] == pytest.approx(float(torch.stack(ranks).mean()))
    assert out["mean_cos"] == pytest.approx(float(sim.diag().mean()))
    assert out["cosine_gap"] == pytest.approx(float(sim.diag().mean() - sim[~torch.eye(17).bool()].mean()))
    assert out["centered_cos"] == pytest.approx(float(F.cosine_similarity(x-x.mean(0), y-y.mean(0)).mean()))
    assert out["foscttm"] == pytest.approx((out["mean_rank"] - 1) / 16)


def test_diagonal_cosine_contract():
    x = torch.eye(4)
    assert geo.eval_retrieval_metrics(x, x)["diag_cos"] == pytest.approx(1.0)


def test_forced_choice_and_calibration():
    assert geo.compute_2afc_and_delta_nll([1, 2, 3, 4], [3, 2, 1, 5]) == {
        "n_items": 4, "n_wins": 2, "n_losses": 1, "n_ties": 1, "delta_nll": .25, "two_afc": .5,
    }
    assert geo.calibrate_pope_log_odds([1., 3.])["median_threshold"] == 2.
    assert geo.calibrate_pope_log_odds(
        [7, 1, 4], log_odds_text=[1, 2, 3], log_odds_vis=[4, 5, 6], log_odds_mismatched=[1, 3]
    ) == dict(vs_text=[6, -1, 1], vs_vis=[3, -4, -2], median_threshold=4,
              median_calibrated=[3, -3, 0], mismatched_threshold=2, mismatched_calibrated=[5, -1, 2])


def test_sign_flip_cutoff():
    p = geo.clustered_sign_flip_pvalue
    assert p([1e-14, 1e-14]) == p([1., 1.]) == .5
    assert p([1, 1, 1, -1]) == 10 / 16
    assert p([0] + [1] * 20, n_resamples=3) == 2 / 2**20
    assert p([1] * 21, n_resamples=99, seed=7) == .01
    sample = [1] * 14 + [-1] * 7
    assert .1 < p(sample, seed=7) == p(sample, seed=7) < .3


@pytest.mark.parametrize("positions", [[1, 3], [1, 5]])
@pytest.mark.parametrize("normalize", [False, True])
def test_stream_mass_and_causality(positions, normalize):
    pos = torch.arange(9)[None]
    kwargs = dict(stream_lengths=[2, 3], normalize_across_streams=normalize, dtype=torch.double)
    build = math_upgrades.build_mass_invariant_sdpa_mask
    bias = build(pos, pos, None, insert_positions=positions, **kwargs)
    if positions == [1, 3]:
        torch.testing.assert_close(bias, build(pos, pos, None, insert_pos=1, **kwargs))
    logits = torch.arange(9, dtype=torch.double) / 10
    a, b = positions
    logits[a:a+2], logits[b:b+3] = 2., -1.
    probs = (bias[0, 0] + logits).softmax(-1)
    assert torch.equal(probs > 0, pos.T >= pos)
    weight = .5 if normalize else 1.
    expected = torch.stack([logits[0], logits[a] + math.log(weight), logits[b] + math.log(weight),
                            *logits[a+2:b], *logits[b+3:]]).softmax(0)
    z = probs[-1]
    actual = torch.stack([z[0], z[a:a+2].sum(), z[b:b+3].sum(), *z[a+2:b], *z[b+3:]])
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("kwargs", [
    {}, {"insert_pos": 0, "insert_positions": [1, 4]}, {"insert_positions": [0]},
    {"insert_positions": [-1, 4]}, {"insert_positions": [1, 2]}, {"insert_positions": [0, 6]},
])
def test_invalid_spans(kwargs):
    pos = torch.arange(8)[None]
    with pytest.raises(ValueError):
        core.build_mass_invariant_sdpa_mask(pos, pos, None, stream_lengths=[2, 3], **kwargs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fully_masked_causal_row(dtype):
    pos = torch.arange(3)[None]
    valid = torch.tensor([[False, True, True]])
    mask = core.build_mass_invariant_sdpa_mask(pos, pos, key_valid=valid, insert_pos=1,
                                              stream_lengths=[2], dtype=dtype)
    assert torch.equal(mask[0, 0] != torch.finfo(dtype).min, valid & (pos.T >= pos))
    q, k, v = torch.randn(3, 1, 1, 3, 4, dtype=dtype)
    assert F.scaled_dot_product_attention(q, k, v, attn_mask=mask).isfinite().all()


@pytest.mark.parametrize("include_backbone", [False, True])
def test_normuon_groups_and_step(monkeypatch, include_backbone):
    head = core.EtaForcingHead(core.EtaForcingConfig(8, 4, 5))
    x = nn.Parameter(torch.randn(4, 6, 8), requires_grad=include_backbone)
    polar = Mock(wraps=optimizers.zeropower_via_polar_express5)
    monkeypatch.setattr(optimizers, "zeropower_via_polar_express5", polar)
    opt = core.build_ln_alignment_optimizer(head, [x, head.shared_proj.weight] if include_backbone else None)
    expected = {
        head.shared_proj.weight: (True, .001, .01),
        head.ortho_frame.A: (False, .001, 0),
        head.shared_proj.bias: (False, .001, 0),
    }
    if include_backbone:
        expected[x] = (False, .0001, .01)
    groups = {p: g for g in opt.param_groups for p in g["params"]}
    assert sum(len(g["params"]) for g in opt.param_groups) == len(expected)
    assert {p: (g["use_muon"], g["lr"], g["weight_decay"]) for p, g in groups.items()} == expected
    for param, group in groups.items():
        assert group["cautious_wd"] is (param is head.shared_proj.weight)
    g = groups[head.shared_proj.weight]
    assert (g["muon_variant"], g["polar_method"], g["ns_steps"], g["cautious_wd"]) == (
        "normuon", "polar_express", 5, True
    )
    before = {p: p.detach().clone() for p in groups}

    def loss():
        return head.project_shared(head.split_tokens(x)[0]).square().mean()

    initial = loss()
    initial.backward()
    opt.step()
    polar.assert_called_once()
    assert "normuon_v" in opt.state[head.shared_proj.weight]
    assert all(not torch.equal(p, before[p]) for p in groups)
    assert loss().item() < initial.item()


def test_backbone_decoupled_decay():
    head = core.EtaForcingHead(core.EtaForcingConfig(8, 4, 5))
    param = nn.Parameter(torch.tensor([[2., -3.]], dtype=torch.double))
    reference = nn.Parameter(param.detach().clone())
    opt = core.build_ln_alignment_optimizer(head, [param], backbone_lr=.1, weight_decay=.2)
    adam = torch.optim.AdamW([reference], lr=.1, weight_decay=.2)
    param.grad = reference.grad = torch.tensor([[-1., 1.]], dtype=torch.double)
    adam.step()
    opt.step()
    torch.testing.assert_close(param, reference, rtol=0, atol=1e-14)


def test_wsd_phases():
    assert [core.wsd_lr_multiplier(i, 100) for i in [0, 1, 2, 50, 80, 90, 100, 101]] == pytest.approx(
        [1/3, 2/3, 1, 1, 1, .525, .05, .05]
    )
    with pytest.raises(ValueError):
        core.wsd_lr_multiplier(0, 10, warmup_frac=.9, decay_frac=.2)


def test_registry():
    for key, spec in {
        "deepseek_v4_flash_0731": ("deepseek-ai/DeepSeek-V4-Flash-0731", 4096, 43, 64, 1, 512),
        "inkling_2_mini": ("thinkingmachines/Inkling-2-Mini", 2304, 24, 24, 8, 128),
        "nemotron3_4b": ("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", 3136, 42, 40, 8, 128),
        "k2_horizon_3_7b": ("IFM/K2-Horizon-3.7B", 2560, 36, 32, 8, 128),
    }.items():
        s = registry.get_llm(key)
        assert (s.hf_id, s.hidden_dim, s.num_layers, s.num_attention_heads, s.num_key_value_heads, s.head_dim) == spec
    flash = registry.get_llm("deepseek_v4_flash_0731")
    assert (flash.model_type, flash.architecture_class) == ("deepseek_v4", "DeepseekV4ForCausalLM")
    ink = registry.get_llm("inkling_2_mini")
    assert (ink.params_b, ink.active_params_b, ink.nested_text_config) == (26.4, 5.4, True)
    assert (ink.model_type, ink.architecture_class) == ("inkling2_loop", "Inkling2LoopForConditionalGeneration")
    assert registry.get_llm("flung_8b").num_layers == 34
    for key, pattern in [("olmo3_7b", "dense_swa"), ("smollm3_3b", "dense_nope"), ("nemotron3_4b", "hybrid_mamba2")]:
        assert registry.get_llm(key).attention_pattern == pattern
    ts = registry.get_encoder("chronos3_base")
    assert (ts.hidden_dim, ts.num_layers) == (1024, 24)
    for key in ["brain_jepa", "brain_mae"]:
        s = registry.get_encoder(key)
        assert (s.num_layers, s.hidden_dim, s.params_m) == (6, 768, 42.5)
    for key in ("navi_3d imagenet_1k pope mmstar mvbench perception_test tempcompass video_mme valor_avqa nocaps").split():
        assert registry.get_benchmark(key).key == key
    for key, spec in encoders.SOTA_GENERATORS.items():
        assert isinstance(spec, encoders.GeneratorSpec)
        assert encoders.get_generator(key) is spec
    adapters = loaders.SUPPORTED_SOTA_ADAPTERS
    assert adapters["c_radiov3_l"] is encoders.SplitCRadioV3Encoder
    concrete = {cls for cls in vars(loaders).values() if inspect.isclass(cls)
                and issubclass(cls, loaders.SplitSotaEncoder) and cls is not loaders.SplitSotaEncoder}
    for target in (*concrete, loaders.wrap_split_sota_encoder, loaders.build_split_sota_encoder):
        assert inspect.signature(target).parameters["unfreeze_top_k"].default == 4
    for cls, key in [(loaders.SplitVjepa2Encoder, "vjepa2_1_vitl_384"),
                     (loaders.SplitDashengEncoder, "dasheng_0_6b"),
                     (loaders.SplitTipsv2HfEncoder, "tipsv2_vitl14"),
                     (loaders.SplitCRadioV3Encoder, "c_radiov3_l")]:
        assert inspect.signature(cls).parameters["spec_key"].default == key


class SeriesEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Sequential(nn.Linear(4, 4), nn.Tanh()) for _ in range(3))
        self.norm = nn.LayerNorm(4)

    def encode_numerical(self, context, context_mask):
        h = (context * context_mask).reshape(len(context), -1, 4)
        for block in self.layers:
            h = block(h)
        return self.norm(h)


def test_frozen_series_teacher():
    from language_native.encoders.chronos3_ts import SplitChronos3Adapter

    model = SeriesEncoder()
    adapter = SplitChronos3Adapter(model, feature_dim=4, shared_dim=2, unfreeze_top_k=2, keep_teacher_copy=True)
    x = torch.randn(2, 12)
    mask = torch.ones_like(x)
    expected = model.encode_numerical(x, mask).detach()
    with torch.no_grad():
        model.layers[-1][0].weight.neg_()
        model.norm.bias.add_(1)
    student, teacher = adapter.forward_student_and_teacher(x, mask)
    torch.testing.assert_close(student, model.encode_numerical(x, mask))
    torch.testing.assert_close(teacher, expected)
    assert not teacher.requires_grad and not torch.equal(student, teacher)
    student.square().sum().backward()
    assert model.layers[-1][0].weight.grad is not None
    with pytest.raises(ValueError, match="text"):
        adapter.forward_student_and_teacher(x, mask, text="")


@pytest.mark.parametrize("keyword_only", [False, True])
def test_series_teacher_layer_arguments(keyword_only):
    from language_native.encoders.chronos3_ts import SplitChronos3Adapter

    class Block(nn.Linear):
        def forward(self, hidden_states, scale, /, *, position_bias):
            return super().forward(hidden_states) * scale + position_bias

    class KeywordBlock(nn.Linear):
        def forward(self, *, hidden_states, position_bias):
            return super().forward(hidden_states) + position_bias

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            block = KeywordBlock if keyword_only else Block
            self.layers = nn.ModuleList(block(4, 4) for _ in range(3))

        def encode_numerical(self, context, context_mask):
            h = (context * context_mask).reshape(len(context), -1, 4)
            for i, block in enumerate(self.layers, 1):
                bias = torch.arange(4, dtype=h.dtype) * i
                if keyword_only:
                    h = block(hidden_states=h, position_bias=bias)
                else:
                    h = block(h, i, position_bias=bias)
            return h

    model = Encoder()
    adapter = SplitChronos3Adapter(model, feature_dim=4, shared_dim=2, unfreeze_top_k=2, keep_teacher_copy=True)
    x = torch.randn(2, 12)
    mask = torch.ones_like(x)
    expected = model.encode_numerical(x, mask).detach()
    for updated in (False, True):
        if updated:
            with torch.no_grad():
                for block in model.layers[-2:]:
                    block.weight.neg_()
        student, teacher = adapter.forward_student_and_teacher(x, mask)
        torch.testing.assert_close(teacher, expected, rtol=0, atol=0)
        torch.testing.assert_close(student, model.encode_numerical(x, mask), rtol=0, atol=0)
        assert not teacher.requires_grad
        assert torch.equal(student, teacher) is (not updated)


def test_bfloat16_projectors():
    from language_native.splicing.qwen4_hybrid import MultiStreamBWProjector

    x = torch.randn(2, 3, 5).bfloat16()
    w = torch.randn(4, 5, 6).bfloat16()
    b = torch.randn(4, 6).bfloat16()
    expected = torch.stack([x.float() @ a.float() + c.float() for a, c in zip(w, b)], dim=2)
    dual = loop.TwoStreamBWProjector(w[:2], b[:2]).bfloat16()
    multi = MultiStreamBWProjector(w, b).bfloat16()
    torch.testing.assert_close(torch.stack(dual(x), dim=2), expected[:, :, :2].bfloat16())
    torch.testing.assert_close(multi(x).float(), expected.flatten(2))


def test_dual_splice():
    assert (loop.INKLING2_DEFAULT_PRELUDE_LAYER, loop.INKLING2_DEFAULT_EMBED_LAYER,
            loop.INKLING2_HIDDEN_SIZE, loop.INKLING2_DEFAULT_K) == (5, 0, 2304, 64)
    assert non_ar.FLUNG_DEFAULT_SPLIT_LAYER == 14
    w, b = torch.randn(2, 3, 4), torch.randn(2, 4)
    x = torch.randn(2, 3, 3)
    modal = loop.TwoStreamBWProjector(w, b)(x)
    streams = torch.randn(2, 2, 2, 4)
    out = loop.splice_dual_stream_loop_state(*streams, *modal, insert_pos=1)
    for i, t in enumerate(streams):
        torch.testing.assert_close(out[i], torch.cat([t[:, :1], x @ w[i] + b[i], t[:, 1:]], 1))
    mask = loop.expand_loop_attention_mask(torch.tensor([[0, 1]]), insert_pos=1, n_modal=3)
    assert mask.tolist() == [[0, 1, 1, 1, 1]]


def test_prompts():
    assert prompts.SINGLE_STREAM_PREFILLS == {
        "image": "The scene shows", "vision": "The scene shows", "video": "The scene shows", "audio": "The sound is"
    }
    assert prompts.AV_JOINT_PREFILL == "The clip shows"
    assert set(prompts.UNPREFILLED_TARGETS) == {"qwen3_32b", "nemotron3_30b_a3b", "deepseek_v4_flash_0731"}
    for kind, label in [("vision", "Image"), ("fmri", "Image"), ("video", "Video"),
                        ("audio", "Audio"), ("timeseries", "Time series")]:
        assert prompts.format_single_stream_prompt(kind, sentinel="@") == (
            f"{label}: @\nQuestion: Describe this {label.lower()} concisely.\nAnswer:"
        )
    assert prompts.format_joint_av_prompt() == (
        "Video: <|video_input|>\nAudio: <|audio_input|>\n"
        "Question: Describe what happens in this video and audio clip concisely."
    )
    assert prompts.is_model_refusal("I CANNOT see the image.")
    assert not prompts.is_model_refusal("A train passes through the valley.")


class CausalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, x, attention_mask, position_ids, use_cache=False):
        assert not use_cache
        torch.testing.assert_close(position_ids, torch.arange(x.size(1)).expand(x.shape[:2]))
        context = attention_mask[:, 0].softmax(-1) @ x
        return (x + .1 * self.proj(context),)


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(CausalLayer() for _ in range(36))

    def forward(self, x):
        states = [x]
        mask = torch.full((len(x), 1, x.size(1), x.size(1)), -torch.inf).triu(1)
        for layer in self.layers:
            states.append(layer(states[-1], mask, torch.arange(x.size(1)).expand(x.shape[:2]))[0])
        return states


def test_route_two_parity():
    assert (reverse.ZIMAGE_DEFAULT_DIRECT_LAYER, reverse.ZIMAGE_DEFAULT_SPLICE_LAYER) == (35, 12)
    model = TextEncoder().eval()
    states = model(torch.randn(2, 5, 4))
    resumed = reverse.forward_zimage_text_encoder_from_layer(model, states[12], torch.ones(2, 5))
    torch.testing.assert_close(resumed, states[35])
    actual = reverse.transport_zimage_route2_splice(
        states[12][:, 1:-1] / 2, LinearBridge(2 * torch.eye(4), torch.zeros(4)), model,
        prefix_states=states[12][:, :1], suffix_states=states[12][:, -1:],
    )
    torch.testing.assert_close(actual, states[35])


def test_zimage_requires_encoder(tmp_path, capsys):
    main = runpy.run_path(str(SCRIPTS / "eval_reverse_synthesis.py"))["main"]
    data = tmp_path / "input.safetensors"
    save_file({"weight": torch.eye(4), "bias": torch.zeros(4), "tokens": torch.ones(1, 2, 4)}, data)
    with pytest.raises(SystemExit) as exc:
        main(["--generator", "zimage", "--route", "r2_splice", "--tokens-safetensors", str(data),
              "--bridge-safetensors", str(data), "--out-conditioning", str(tmp_path / "out.safetensors")])
    assert exc.value.code == 2
    assert "transport_zimage_route2_splice" in capsys.readouterr().err


def test_visual_improvement():
    from language_native.vlm_sft.metrics import compute_delta_vis_metrics

    args = ({"a": 59.1}, {"a": 36.1})
    base_scores = {"a": 33.7}
    blind = {"a": 34.6}
    out = compute_delta_vis_metrics(*args, baseline_matched_scores=base_scores, baseline_blind_scores=blind)
    assert out["baseline_delta_vis"] == pytest.approx(-.9)
    assert out["total_improvement_over_baseline"] == pytest.approx(25.4)
    assert out["true_visual_share"] == pytest.approx((23 - (-.9)) / (59.1 - 33.7))
    assert f"{out['true_visual_share']:.1%}" == "94.1%"
    old = compute_delta_vis_metrics(*args, baseline_matched_scores=base_scores)
    assert old["baseline_delta_vis"] == 0
    assert old["true_visual_share"] == pytest.approx(23 / 25.4)
    with pytest.raises(ValueError, match="baseline_matched_scores"):
        compute_delta_vis_metrics(*args, baseline_blind_scores=blind)


def test_stitching_protocol():
    assert stitching.VLM_STITCH_ARMS == trainer.VLM_STITCH_ARMS == ("llava_mlp", "lit_mlp", "ln_l0")
    for arm in stitching.VLM_STITCH_ARMS:
        connector = stitching.build_stitching_connector(arm, vis_dim=4, llm_dim=8)
        assert connector(torch.ones(1, 3, 4)).shape == (1, 3, 8)
    for arm in ("vjepa_lm_spectral deepstack_l12 ln_dual_l12_bw perceiver_qformer flamingo_xattn "
                "ridge_warm_l12 ln_hs_only_l12").split():
        with pytest.raises(ValueError):
            stitching.build_stitching_connector(arm, vis_dim=4, llm_dim=8)
    for family in ("qwen3", "llama32"):
        with pytest.raises(ValueError):
            stitching.get_prompt_format_spec(family)
    layer = stitching.LoRALinear(nn.Linear(4, 4))
    assert (layer.r, layer.alpha, layer.scaling) == (64, 32., .5)
    args = trainer.parse_args(["--arm", "ln_l0", "--vision-path", ".", "--llm-path", ".",
                               "--manifest-path", "manifest.json", "--out-dir", "."])
    assert (args.llm_family, args.token_budget, args.lora_r) == ("k2_horizon", 200_000_000, 64)
    assert trainer.DEFAULT_MILESTONES == (0, 10_000_000, 50_000_000, 200_000_000)
    assert args.save_token_budgets == "0,10000000,50000000,200000000"


@pytest.mark.parametrize("size", [4096, 4097])
def test_bridge_summary_boundary(size, tmp_path, monkeypatch):
    main = runpy.run_path(str(SCRIPTS / "fit_text_bridge.py"))["main"]
    pairs = tmp_path / "pairs.safetensors"
    out = tmp_path / "report.json"
    src = torch.randn(size, 3)
    save_file({"src": src, "dst": src * 2 + 1}, pairs)
    # Check dispatch at the exact boundary without allocating quadratic matrices.
    metrics = Mock(return_value={"r1": .5, "r10": .75})
    monkeypatch.setitem(main.__globals__, "eval_retrieval_metrics", metrics)
    fit = Mock(wraps=main.__globals__["fit_pure_text_bridge_with_diagnostics"])
    monkeypatch.setitem(main.__globals__, "fit_pure_text_bridge_with_diagnostics", fit)
    flags = ["--val-frac", ".2"] if size == 4096 else []
    assert main(["--pairs-safetensors", str(pairs), "--out-bridge", str(tmp_path / "bridge.safetensors"),
                 "--summary-json", str(out), "--ridge-rel", "1.0", *flags]) == 0
    assert fit.call_args.kwargs["val_frac"] == (.2 if flags else .1)
    assert fit.call_args.kwargs["ridge_rels"] == (1.,)
    summary = json.loads(out.read_text())
    assert summary["num_pairs"] == size
    diag = summary["bridge_fit"]
    assert diag["best_ridge_rel"] == 1.
    assert all(math.isfinite(diag[k]) for k in ("val_cos", "cov_rel_err", "train_r2"))
    if size == 4096:
        metrics.assert_called_once()
        assert summary["metrics"] == metrics.return_value
    else:
        metrics.assert_not_called()
        assert "metrics" not in summary


@pytest.fixture(scope="module")
def calibration():
    return runpy.run_path(str(SCRIPTS / "eval_human_calibration.py"))


def test_human_packet(calibration, capsys):
    source = (SCRIPTS / "eval_human_calibration.py").read_text()
    assert "Three-Family" not in source and '"stage"' not in source
    assert calibration["_normalize_condition"]("test/aligned") == "BW"
    assert calibration["_normalize_condition"]("test/mismatched") == "SH"
    assert calibration["SCORING_RUBRIC"] == {
        "0": "Unrelated, largely hallucinated, generic filler that ignores the media, refusal, or empty.",
        "1": "Partially grounded (captures a real core element or gist, but misses key details or adds minor unverified claims).",
        "2": "Accurate semantic match to key objects, actions, sounds, or counts in the references without major hallucination.",
    }
    validate = calibration["_validate_blind_domain_label"]
    validate("Natural scenes", stratum="group", arm="variant")
    for label in ("Matched samples", "sample_bw", "bw_0", "sh-1"):
        with pytest.raises(ValueError):
            validate(label, stratum="group", arm="variant")
    for tag in ("deepseek glm nemotron bures wasserstein shuffled mismatched aligned ov2 dinov3 d3l dasheng "
                "vjepa qwen llama olmo smollm flung llada inkling chronos k2 radiov3 tipsv2 siglip pe_spatial "
                "zimage flux 284b 27b nsd subj05 bw sh").split():
        with pytest.raises(ValueError):
            validate("Sample " + tag.upper(), stratum="group", arm="variant")
    with pytest.raises(SystemExit) as exc:
        calibration["main"](["export", "--out-dir", "."])
    assert exc.value.code == 2
    assert "--strata-json" in capsys.readouterr().err.partition("error:")[2]


def test_agreement(calibration):
    alpha = calibration["krippendorff_alpha"]
    ratings = [[0, 1, 2], [0, 2, 1]]
    assert alpha(ratings=ratings, metric="nominal") == pytest.approx(1/6)
    assert alpha(ratings, metric="ordinal") == pytest.approx(7/12)
    for metric in ("ordinal", "nominal"):
        assert alpha([[1, 1], [1, 1]], metric=metric) is None


def test_judge_calibration(calibration, tmp_path):
    key = tmp_path / "key.json"
    rows = [dict(blind_id=str(i), condition="BW" if i < 2 else "SH", stratum="images",
                 judge_scores={"glm": score, "deepseek": 2 - score})
            for i, score in enumerate([0, 2, 0, 2])]
    key.write_text(json.dumps({"items": rows}))
    forms = []
    for index, scores in enumerate([[1, 0, 0, 2], [0, 2, 0, 2], [2, 0, 1, 2]]):
        form = tmp_path / f"form{index}.json"
        form.write_text(json.dumps([dict(blind_id=str(i), human_score=s) for i, s in enumerate(scores)]))
        forms.append(form)
    report = calibration["score_human_eval_forms"](filled_forms=forms, key_json=key, out_dir=tmp_path)
    for rater, (fn, fp) in zip(report["per_rater"], [(1, 1), (0, 0), (2, 1)], strict=True):
        stats = rater["vs_judges"]["glm"]
        assert (stats["fn_ge1_count"], stats["fp_ge1_count"]) == (fn, fp)
        assert (stats["fn_ge1_rate"], stats["fp_ge1_rate"]) == (fn / 4, fp / 4)
    median = report["human_median_vs_judges"]
    assert set(median) == {"glm", "deepseek"}
    assert (median["glm"]["fn_ge1_count"], median["glm"]["fp_ge1_count"]) == (1, 1)


@pytest.mark.parametrize("arm", ["llava_mlp", "lit_mlp"])
def test_sft_effective_defaults(tmp_path, monkeypatch, arm):
    class EncoderRequested(Exception):
        pass

    ckpt = tmp_path / "weights.pt"
    torch.save({"wrapper": {}}, ckpt)
    model = nn.Module()
    model.layers = nn.ModuleList()
    build = Mock(side_effect=EncoderRequested)
    inject = Mock(return_value=[])
    monkeypatch.setattr(trainer, "_init_dist", lambda: (0, 1, 0, torch.device("cpu")))
    monkeypatch.setattr(trainer, "verify_vlm_pack_fail_closed", lambda path: {})
    monkeypatch.setattr(trainer, "load_vlm_pack_samples", lambda *args: ([{}], []))
    monkeypatch.setattr(trainer, "inject_native_lora", inject)
    monkeypatch.setattr(trainer.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(trainer, "random", Mock())
    monkeypatch.setattr(loaders, "build_split_sota_encoder", build)
    baseline = arm == "llava_mlp"
    with pytest.raises(ValueError if baseline else EncoderRequested, match="--vision-ckpt" if baseline else None):
        trainer.main(
            ["--arm", arm, "--vision-path", ".", "--llm-path", ".", "--manifest-path", "manifest.json",
             "--out-dir", str(tmp_path), "--vision-ckpt", str(ckpt)],
            llm_override=lambda device: (model, SimpleNamespace(), 8, 2),
        )
    if baseline:
        build.assert_not_called()
        return
    inject.assert_called_once_with(model.layers, start_layer=0, r=64, alpha=32.)
    assert build.call_args.kwargs["unfreeze_top_k"] == 4


def test_encoder_schedule(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    main = runpy.run_path(str(SCRIPTS / "train_encoder.py"))["main"]
    data = Path(__file__).parent / "data"
    features = tmp_path / "features.safetensors"
    checkpoint = tmp_path / "head.safetensors"
    summary = tmp_path / "summary.json"
    rng = torch.Generator().manual_seed(23)
    student, teacher = torch.randn(2, 6, 3, 8, generator=rng)
    torch.randn(6, 3, 5, generator=rng)  # The frozen fixture draws the projection before the target.
    target = torch.randn(6, 4, 5, generator=rng)
    save_file({"x_enc": student, "h_teacher": teacher, "y_text": target}, features)
    rates = []
    step = torch.optim.AdamW.step

    def record(opt, *args, **kwargs):
        rates.append(opt.param_groups[0]["lr"])
        return step(opt, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", record)

    def run(steps, *flags):
        rates.clear()
        assert main(["--features-safetensors", str(features), "--steps", str(steps),
                     "--out-ckpt", str(checkpoint), "--summary-json", str(summary), *flags]) == 0
        return json.loads(summary.read_text())

    frozen = load_file(data / "objective_reference.safetensors")
    expected = {k: v for k, v in frozen.items() if not k.startswith("metric.")}
    for flags in ((), ("--optimizer", "adamw", "--schedule", "constant")):
        result = run(1, *flags)
        assert (result["optimizer"], result["schedule"]) == ("adamw", "constant")
        assert result["final_losses"] == json.loads((data / "cli_reference.json").read_text())["final_losses"]
        torch.testing.assert_close(load_file(checkpoint), expected, rtol=0, atol=0)

    run(10, "--schedule", "constant")
    assert rates == [.001] * 10
    assert run(10, "--schedule", "wsd")["schedule"] == "wsd"
    assert rates == pytest.approx([.001] * 9 + [.000525])
