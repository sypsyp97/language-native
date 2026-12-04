"""Offline CPU tests for the standalone Language-Native release."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file


RELEASE = Path(__file__).absolute().parents[1]
if not (RELEASE / "src/language_native").is_dir():
    pytest.skip("Run this suite from the exported tree.", allow_module_level=True)

from language_native import OrthogonalFrame
from language_native.bridge.text_bridge import LinearBridge, fit_pure_text_bridge
from language_native.core.orthogonal_split import EtaForcingConfig, EtaForcingHead
from language_native.reverse.zimage_turbo import transport_to_diffusion_conditioning
from language_native.splicing.hyper_connections import splice_hyper_connection_streams
from language_native.splicing.vlm_audio_omni import pool_audio_tokens_masked
from language_native.vlm_sft.pooling import pool_vjepa21_tokens
from language_native.vlm_sft.runtime import prepare_llm_for_lora_sft


def test_orthogonal_frame_is_a_proper_rotation():
    frame = OrthogonalFrame(dim=3)
    with torch.no_grad():
        frame.A.copy_(torch.tensor([[2.0, -0.8, 0.3], [0.7, 0.0, 0.2], [-0.5, 0.1, 0.5]]))

    rotation = frame()
    identity = torch.eye(3)
    assert not torch.allclose(rotation, identity)
    torch.testing.assert_close(rotation.T @ rotation, identity, atol=1e-6, rtol=0)
    torch.testing.assert_close(torch.linalg.det(rotation), torch.tensor(1.0), atol=1e-6, rtol=0)


WEIGHT = torch.tensor([[2.0, -1.0, 0.5], [0.25, 3.0, 2.0]])
BIAS = torch.tensor([4.0, -7.0, 2.0])


@pytest.fixture
def affine_pairs():
    grid = torch.arange(-3, 4, dtype=torch.float32)
    src = torch.cartesian_prod(grid, grid)
    held_out = torch.tensor([[0.5, 1.5], [-2.5, 4.5], [3.25, -0.5], [-1.25, -2.0]])
    return src, src @ WEIGHT + BIAS, held_out, held_out @ WEIGHT + BIAS


def test_text_bridge_fits_held_out_affine_targets(affine_pairs):
    src, dst, held_out, expected = affine_pairs
    bridge = fit_pure_text_bridge(src, dst, ridge_rels=(1e-6,))

    assert isinstance(bridge, LinearBridge)
    torch.testing.assert_close(bridge(held_out), expected, atol=2e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        LinearBridge(torch.eye(3), torch.zeros(2))


def test_hyper_connection_splicing_preserves_unmasked_tokens():
    streams = torch.arange(64.0).reshape(2, 4, 4, 2)
    original = streams.clone()
    visual = torch.tensor([[[-1.0, -2.0], [-3.0, -4.0]], [[-5.0, -6.0], [-7.0, -8.0]]])
    mask = torch.tensor([[True, False, False, True], [False, True, True, False]])

    result = splice_hyper_connection_streams(streams, visual, mask)
    torch.testing.assert_close(streams, original)
    torch.testing.assert_close(result[~mask], original[~mask])
    for stream in result.unbind(dim=2):
        torch.testing.assert_close(stream[mask], visual.reshape(-1, 2))
    mask[1, 2] = False
    with pytest.raises(ValueError):
        splice_hyper_connection_streams(streams, visual, mask)


def test_masked_audio_pool_averages_only_valid_frames():
    tokens = torch.tensor([
        [[2.0, 4.0], [100.0, 200.0], [6.0, 12.0], [300.0, 400.0]],
        [[500.0, 600.0], [7.0, -3.0], [700.0, 800.0], [900.0, 1000.0]],
    ])
    mask = torch.tensor([[True, False, True, False], [False, True, False, False]])
    expected = torch.tensor([[[4.0, 8.0]], [[7.0, -3.0]]])
    torch.testing.assert_close(pool_audio_tokens_masked(tokens, mask, 1), expected)


def test_half_precision_audio_pool_is_finite_and_ignores_padding():
    tokens = torch.tensor([
        [[10000.0, 20000.0], [7.0, -3.0], [-20000.0, 30000.0]],
        [[60000.0, -60000.0], [-10000.0, 20000.0], [52000.0, -52000.0]],
    ], dtype=torch.float16)
    mask = torch.tensor([[False, True, False], [True, False, True]])
    expected = tokens.new_tensor([[[7.0, -3.0]], [[56000.0, -56000.0]]])

    pooled = pool_audio_tokens_masked(tokens, mask, pool_tokens=1)
    assert torch.isfinite(pooled).all()
    torch.testing.assert_close(pooled, expected, rtol=0, atol=0, check_dtype=False)


@pytest.mark.parametrize("empty_row", [0, 1])
def test_half_precision_audio_pool_rejects_an_all_pad_clip(empty_row):
    tokens = torch.ones((2, 2, 2), dtype=torch.float16)
    mask = torch.tensor([[True, False], [True, False]])
    mask[empty_row] = False

    with pytest.raises(ValueError) as error:
        pool_audio_tokens_masked(tokens, mask, pool_tokens=1)
    assert str(error.value) == f"token_mask row {empty_row} has no valid audio tokens"


def test_diffusion_transport_applies_affine_map_and_token_norm():
    bridge = LinearBridge(WEIGHT, BIAS)
    tokens = torch.tensor([[[-0.5, 1.0], [1.0, -1.0]], [[0.0, 0.0], [1.0, 1.0]]])
    expected = tokens @ WEIGHT + BIAS
    torch.testing.assert_close(transport_to_diffusion_conditioning(tokens, bridge), expected)
    normalized = transport_to_diffusion_conditioning(tokens, bridge, target_norm=2.0)
    torch.testing.assert_close(normalized, 2.0 * torch.nn.functional.normalize(expected, dim=-1))


@pytest.mark.parametrize("checkpointing", [False, True], ids=["disabled", "enabled"])
def test_lora_setup_recomputes_frozen_layers_during_backward(checkpointing):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=16, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, use_cache=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        llm = LlamaForCausalLM(config).requires_grad_(False).eval()
        connector = torch.nn.Linear(3, config.hidden_size).eval()
    prepare_llm_for_lora_sft(llm, connector, grad_checkpointing=checkpointing)
    assert llm.training and connector.training

    layer_calls = []
    projection = llm.model.layers[0].self_attn.q_proj
    with projection.register_forward_pre_hook(lambda *_: layer_calls.append(1)):
        inputs = connector(torch.arange(12.0).reshape(1, 4, 3) / 12)
        loss = llm(inputs_embeds=inputs).logits.square().mean()
        assert len(layer_calls) == 1
        loss.backward()
    assert len(layer_calls) == (2 if checkpointing else 1)
    assert connector.weight.grad is not None
    assert torch.isfinite(connector.weight.grad).all()
    assert torch.count_nonzero(connector.weight.grad) > 0
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in llm.parameters())


def test_vjepa_pool_keeps_spatial_neighborhoods_and_video_time_order():
    first = torch.arange(16.0)
    video_steps = torch.cat((first, first + 100))
    image = torch.stack((first, -first), dim=-1).unsqueeze(0)
    video = torch.stack((video_steps, -video_steps), dim=-1).unsqueeze(0)
    image_means = torch.tensor([2.5, 4.5, 10.5, 12.5])
    video_means = torch.cat((image_means, image_means + 100))

    torch.testing.assert_close(
        pool_vjepa21_tokens(image, is_video=False, img_grid_out=2),
        torch.stack((image_means, -image_means), dim=-1).unsqueeze(0),
    )
    torch.testing.assert_close(
        pool_vjepa21_tokens(video, is_video=True, video_temporal_patches=2, vid_grid_out=2),
        torch.stack((video_means, -video_means), dim=-1).unsqueeze(0),
    )


def run_cli(tmp_path, name, *args):
    code = (
        "import runpy, sys\n"
        "sys.path.insert(0, sys.argv.pop(1))\n"
        "sys.argv.pop(0)\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    result = subprocess.run(
        [
            sys.executable, "-I", "-B", "-c", code, str(RELEASE / "src"),
            str(RELEASE / "scripts" / name), *map(str, args),
        ],
        cwd=tmp_path, env={**os.environ, "HF_HUB_OFFLINE": "1"},
        capture_output=True, text=True, timeout=60, check=False,
    )
    if result.returncode:
        pytest.fail(f"{name} exited with {result.returncode}\n{result.stdout}{result.stderr}", pytrace=False)


def read_summary(path):
    def reject_constant(value):
        pytest.fail(f"{path.name} contains the non-finite value {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def test_fit_text_bridge_writes_weights_that_predict_held_out_pairs(tmp_path, affine_pairs):
    src, dst, held_out, expected = affine_pairs
    pairs = tmp_path / "pairs.safetensors"
    bridge = tmp_path / "bridge.safetensors"
    summary = tmp_path / "fit.json"
    save_file({"src": src, "dst": dst}, pairs)

    run_cli(
        tmp_path, "fit_text_bridge.py", "--pairs-safetensors", pairs,
        "--out-bridge", bridge, "--summary-json", summary,
    )
    learned = load_file(bridge)
    assert set(learned) == {"weight", "bias"}
    torch.testing.assert_close(held_out @ learned["weight"] + learned["bias"], expected, atol=0.03, rtol=0.003)
    assert read_summary(summary)["num_pairs"] == len(src)


def test_eval_zero_pair_forward_scores_a_known_bridge(tmp_path, affine_pairs):
    _, _, held_out, expected = affine_pairs
    bridge = tmp_path / "bridge.safetensors"
    evaluation = tmp_path / "eval.safetensors"
    eval_summary = tmp_path / "eval.json"
    save_file({"weight": WEIGHT, "bias": BIAS}, bridge)
    save_file({"src": held_out, "dst": expected}, evaluation)

    run_cli(
        tmp_path, "eval_zero_pair_forward.py", "--bridge-safetensors", bridge,
        "--eval-safetensors", evaluation, "--out-json", eval_summary,
    )
    summary = read_summary(eval_summary)
    assert summary["num_eval"] == len(held_out)
    assert summary["metrics"]["r1"] == pytest.approx(1.0)
    assert summary["metrics"]["r2"] == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["bw", "ridge"])
def test_fit_vlm_warmstart_writes_connector_weights(tmp_path, affine_pairs, method):
    src, dst, held_out, expected = affine_pairs
    pairs = tmp_path / "pairs.safetensors"
    weights = tmp_path / "warmstart.safetensors"
    summary_path = tmp_path / "warmstart.json"
    save_file({"src": src, "dst": dst}, pairs)

    run_cli(
        tmp_path, "fit_vlm_bw_warmstart.py", "--pairs-safetensors", pairs,
        "--method", method, "--out-safetensors", weights, "--summary-json", summary_path,
    )
    state = load_file(weights)
    assert set(state) == {"weight", "bias"}
    assert state["weight"].shape == (dst.shape[1], src.shape[1])
    prediction = torch.nn.functional.linear(held_out, state["weight"], state["bias"])
    torch.testing.assert_close(prediction, expected, atol=0.65, rtol=0.04)
    assert read_summary(summary_path) == {
        "method": method, "weight_shape": [3, 2], "bias_shape": [3],
    }


@pytest.mark.parametrize("steps", [0, 2])
def test_train_encoder_writes_a_loadable_published_head(tmp_path, steps):
    from language_native.core.orthogonal_split import resolve_shared_dim
    from language_native.core.step_objective import PUBLISHED_STEP_CONFIG

    features_path = tmp_path / "features.safetensors"
    checkpoint = tmp_path / "head.safetensors"
    summary_path = tmp_path / "train.json"
    seed = 23
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(8, 3, 8, generator=generator)
    targets = torch.randn(8, 5, 6, generator=generator)
    save_file({"x_enc": features, "y_text": targets}, features_path)

    run_cli(
        tmp_path, "train_encoder.py", "--features-safetensors", features_path,
        "--steps", steps, "--lr", 0.01, "--seed", seed,
        "--out-ckpt", checkpoint, "--summary-json", summary_path,
    )
    state = load_file(checkpoint)
    enc_dim = features.shape[-1]
    text_dim = targets.shape[-1]
    config = PUBLISHED_STEP_CONFIG
    head_config = EtaForcingConfig(
        feature_dim=enc_dim,
        shared_dim=resolve_shared_dim(enc_dim, shared_frac=config["shared_frac"]),
        text_dim=text_dim,
        eta_target=config["eta_target"],
        subspace_mode=config["subspace_mode"],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = EtaForcingHead(head_config)
    initial = head.state_dict()
    assert state.keys() == initial.keys()
    assert any(key.startswith("ortho_frame.") for key in state)
    assert not any(key.startswith("ssl_readout.") for key in state)
    assert all(torch.isfinite(tensor).all() for tensor in state.values())
    if steps == 0:
        torch.testing.assert_close(state, initial, rtol=0, atol=0)
    else:
        assert any(not torch.equal(state[key], tensor) for key, tensor in initial.items())
    head.load_state_dict(state, strict=True)

    summary = read_summary(summary_path)
    assert (summary["steps"], summary["enc_dim"], summary["text_dim"]) == (steps, enc_dim, text_dim)
    assert "final_loss" not in summary
    losses = summary["final_losses"]
    assert isinstance(losses, dict)
    total = losses["loss_total"]
    assert isinstance(total, float) and math.isfinite(total)
    other_losses = [value for key, value in losses.items() if key.startswith("loss_") and key != "loss_total"]
    assert other_losses
    assert all(value is None or isinstance(value, float) for value in other_losses)


def test_reverse_synthesis_writes_normalized_diffusion_conditioning(tmp_path):
    bridge = tmp_path / "bridge.safetensors"
    tokens = tmp_path / "tokens.safetensors"
    conditioning = tmp_path / "conditioning.safetensors"
    summary_path = tmp_path / "reverse.json"
    source = torch.tensor([[[0.0, 0.0], [-0.5, 1.0]], [[1.0, -1.0], [1.0, 1.0]]])
    save_file({"weight": WEIGHT, "bias": BIAS}, bridge)
    save_file({"tokens": source}, tokens)

    run_cli(
        tmp_path, "eval_reverse_synthesis.py", "--bridge-safetensors", bridge,
        "--tokens-safetensors", tokens, "--target-norm", 2.0,
        "--out-conditioning", conditioning, "--summary-json", summary_path,
    )
    values = load_file(conditioning)
    assert set(values) == {"conditioning"}
    expected = 2.0 * torch.nn.functional.normalize(source @ WEIGHT + BIAS, dim=-1)
    torch.testing.assert_close(values["conditioning"], expected)
    assert read_summary(summary_path)["conditioning_shape"] == [2, 2, 3]
