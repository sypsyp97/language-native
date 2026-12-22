"""Offline unit tests for standalone token splicing and scoring."""

import math

import pytest
import torch

from language_native.splicing.hyper_connections import score_pmi_mcq
from language_native.splicing.vlm_audio_omni import (
    apply_audio_delimiter,
    format_prompt_with_splice_marker,
    is_audio_meta_complaint,
    normalize_audio_delimiter,
    validate_modality_token_grids,
)


@pytest.mark.parametrize(
    ("delimiter", "has_video", "expected"),
    [
        ("", True, ""),
        ("", False, ""),
        ("\n\n[Audio]\n", True, "\n\n[Audio]\n"),
        ("\n\n[Audio]\n", False, "[Audio]\n"),
        ("\n [Audio]", False, " [Audio]"),
        ("\n\n", False, ""),
    ],
)
def test_normalize_audio_delimiter_removes_only_leading_newlines_without_video(delimiter, has_video, expected):
    assert normalize_audio_delimiter(delimiter, has_video=has_video) == expected


class StubTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        token_ids = {
            "[Audio]": [10, 11],
            "\n[Audio]": [12, 10, 11],
            "\n": [20],
            " | ": [21, 22],
            "[Empty]": [],
        }
        return token_ids[text]

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        vocabulary = {1: "<BOS>", 2: "prompt", 3: "<EOS>"}
        return "".join(vocabulary[token] for token in ids)


@pytest.fixture
def audio_prompt():
    return (
        torch.tensor([[1, 2, 3]], dtype=torch.int32),
        torch.tensor([[0, 1, 0]], dtype=torch.int16),
        torch.tensor([[2, 1, 2]], dtype=torch.uint8),
    )


@pytest.mark.parametrize("delimiter", ["", "\n\n"], ids=["empty", "normalizes-to-empty"])
def test_empty_audio_delimiter_returns_original_tensors_without_tokenizing(audio_prompt, delimiter):
    snapshots = [tensor.clone() for tensor in audio_prompt]

    *result, position = apply_audio_delimiter(
        *audio_prompt, base_insert_pos=1, tokenizer=object(), delimiter=delimiter, has_video=False,
    )

    assert position == 1
    for returned, snapshot in zip(result, snapshots):
        torch.testing.assert_close(returned, snapshot, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("has_video", "post_separator", "inserted", "position"),
    [(False, " | ", [10, 11, 21, 22], 3), (True, "\n", [12, 10, 11, 20], 4)],
)
def test_audio_delimiter_and_separator_surround_splice_position(
    audio_prompt, has_video, post_separator, inserted, position,
):
    out_ids, out_mask, out_types, splice_pos = apply_audio_delimiter(
        *audio_prompt, base_insert_pos=1, tokenizer=StubTokenizer(), delimiter="\n[Audio]",
        has_video=has_video, post_separator=post_separator,
    )

    assert splice_pos == position
    torch.testing.assert_close(out_ids, torch.tensor([[1, *inserted, 2, 3]], dtype=torch.int32))
    torch.testing.assert_close(out_mask, torch.tensor([[0, 1, 1, 1, 1, 1, 0]], dtype=torch.int16))
    torch.testing.assert_close(out_types, torch.tensor([[2, 0, 0, 0, 0, 1, 2]], dtype=torch.uint8))


def test_audio_delimiter_can_append_without_separator_or_type_ids(audio_prompt):
    ids, mask, _ = audio_prompt

    out_ids, out_mask, out_types, splice_pos = apply_audio_delimiter(
        ids, mask, None, base_insert_pos=3, tokenizer=StubTokenizer(), delimiter="[Audio]",
        has_video=False, post_separator="",
    )

    assert splice_pos == 5
    assert out_types is None
    torch.testing.assert_close(out_ids, torch.tensor([[1, 2, 3, 10, 11]], dtype=torch.int32))
    torch.testing.assert_close(out_mask, torch.tensor([[0, 1, 0, 1, 1]], dtype=torch.int16))


@pytest.mark.parametrize("position", [-1, 4])
def test_audio_delimiter_rejects_out_of_bounds_splice_positions(audio_prompt, position):
    with pytest.raises(ValueError):
        apply_audio_delimiter(
            *audio_prompt, base_insert_pos=position, tokenizer=StubTokenizer(),
            delimiter="[Audio]", has_video=False,
        )


def test_audio_delimiter_rejects_nonempty_string_that_encodes_to_zero_tokens(audio_prompt):
    with pytest.raises(ValueError):
        apply_audio_delimiter(
            *audio_prompt,
            base_insert_pos=1,
            tokenizer=StubTokenizer(),
            delimiter="[Empty]",
            has_video=False,
        )


@pytest.mark.parametrize(
    ("position", "expected"),
    [
        (None, "<BOS>prompt<EOS>"),
        (0, "<AUDIO_SPLICE@0><BOS>prompt<EOS>"),
        (1, "<BOS><AUDIO_SPLICE@1>prompt<EOS>"),
        (3, "<BOS>prompt<EOS><AUDIO_SPLICE@3>"),
    ],
)
def test_prompt_splice_marker_preserves_special_tokens(position, expected):
    ids = [1, 2, 3]
    tokenizer = StubTokenizer()

    assert format_prompt_with_splice_marker(ids, tokenizer, insert_pos=position) == expected
    assert format_prompt_with_splice_marker(torch.tensor(ids), tokenizer, insert_pos=position) == expected


@pytest.mark.parametrize("position", [-1, 4])
def test_prompt_splice_marker_rejects_out_of_bounds_positions(position):
    with pytest.raises(ValueError):
        format_prompt_with_splice_marker([1, 2, 3], StubTokenizer(), insert_pos=position)


def test_modality_grid_validation_reports_post_merge_dimensions():
    result = validate_modality_token_grids(
        video_grid_thw=torch.tensor([[1, 4, 4], [2, 6, 8]]), audio_tokens=torch.ones(1, 3, 4),
        spatial_merge_size=2,
    )

    assert result["video_grid_thw"] == [[1, 4, 4], [2, 6, 8]]
    assert result["video_grid_thw_post_merge"] == [[1, 2, 2], [2, 3, 4]]
    assert result["spatial_merge_size"] == 2
    assert result["audio_tokens_shape"] == [1, 3, 4]


@pytest.mark.parametrize("bad_row", [[1, 2, 8], [1, 8, 2], [0, 4, 4]], ids=["height", "width", "time"])
def test_modality_grid_validation_rejects_collapsed_video_dimensions(bad_row):
    with pytest.raises(ValueError):
        validate_modality_token_grids(
            video_grid_thw=torch.tensor([[1, 4, 4], bad_row]), audio_tokens=torch.ones(1, 3, 4),
            spatial_merge_size=2,
        )


@pytest.mark.parametrize("audio_shape", [None, (3, 4), (2, 3, 4), (1, 0, 4), (1, 3, 0)])
def test_modality_grid_validation_rejects_invalid_audio_banks(audio_shape):
    audio = None if audio_shape is None else torch.zeros(audio_shape)

    with pytest.raises(ValueError):
        validate_modality_token_grids(video_grid_thw=torch.tensor([[1, 4, 4]]), audio_tokens=audio)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("garbled text", True), ("  That was GARBLED TEXT.  ", True), ("garbled voice", False), ("  ", False)],
)
def test_audio_meta_complaint_detection(text, expected):
    assert is_audio_meta_complaint(text) is expected


def test_pmi_scoring_calibrates_over_the_full_vocab_in_option_order():
    # Logits are logs of weights. The conditional and blind weights sum to 15 and 19.
    cond = torch.tensor([8.0, 4.0, 2.0, 1.0]).log()
    blind = torch.tensor([8.0, 1.0, 8.0, 2.0]).log()

    result = score_pmi_mcq(cond, blind, [3, 0, 1])

    assert result["pmi_scores"] == pytest.approx([math.log(19 / 30), math.log(19 / 15), math.log(76 / 15)])
    assert result["raw_margins"] == pytest.approx([-math.log(2), 0.0, math.log(4)])
    assert result["pred_idx"] == 2


def test_pmi_scoring_breaks_rounded_pmi_tie_with_larger_raw_margin():
    # The perturbation is representable near zero and rounds away near log(1/2).
    epsilon = 2.0**-26
    cond = torch.tensor([0.0, 0.0], dtype=torch.float32)
    blind = torch.tensor([0.0, -epsilon], dtype=torch.float32)

    result = score_pmi_mcq(cond, blind, [0, 1])

    assert result["pmi_scores"] == [0.0, 0.0]
    assert result["raw_margins"] == [0.0, epsilon]
    assert result["pred_idx"] == 1


def test_pmi_scoring_preserves_option_order_when_both_scores_tie():
    logits = torch.tensor([3.0, -1.0, 2.0])

    result = score_pmi_mcq(logits, logits, [2, 0])

    assert result["pmi_scores"] == result["raw_margins"] == [0.0, 0.0]
    assert result["pred_idx"] == 0


@pytest.mark.parametrize("nonfinite", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "negative-inf"])
@pytest.mark.parametrize("stream", ["conditional", "blind"])
def test_pmi_scoring_rejects_nonfinite_logits_even_for_unlisted_tokens(nonfinite, stream):
    cond = torch.zeros(3)
    blind = torch.zeros(3)
    logits = cond if stream == "conditional" else blind
    logits[1] = nonfinite

    with pytest.raises(ValueError):
        score_pmi_mcq(cond, blind, [0, 2])


@pytest.mark.parametrize(
    ("cond_shape", "blind_shape", "option_ids"),
    [
        pytest.param((2,), (2,), [], id="no-options"),
        pytest.param((0,), (0,), [0], id="empty-logits"),
        pytest.param((2,), (2,), [-1], id="negative-option-id"),
        pytest.param((2,), (2,), [2], id="option-id-at-vocab-size"),
        pytest.param((2,), (3,), [0], id="different-vocabs"),
        pytest.param((1, 2), (1, 2), [0], id="rank-2-logits"),
    ],
)
def test_pmi_scoring_rejects_invalid_logit_shapes_and_option_ids(cond_shape, blind_shape, option_ids):
    with pytest.raises(ValueError):
        score_pmi_mcq(torch.zeros(cond_shape), torch.zeros(blind_shape), option_ids)


def test_hybrid_split_excludes_both_endpoints():
    from types import SimpleNamespace
    from language_native.splicing.gated_deltanet import inspect_hybrid_compatibility

    config = SimpleNamespace(layer_types=["linear_attention", "full_attention"])
    text = SimpleNamespace(config=config, layers=[object(), object()], embed_tokens=object(),
                           norm=object(), rotary_emb=object())
    model = SimpleNamespace(model=text, lm_head=object())
    assert inspect_hybrid_compatibility(model, 1).compatible
    for boundary in (0, len(text.layers)):
        report = inspect_hybrid_compatibility(model, boundary)
        assert not report.compatible
        assert any("split_layer" in reason for reason in report.reasons)
