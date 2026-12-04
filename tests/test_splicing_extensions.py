"""Offline unit tests for standalone token splicing and scoring."""

import math

import pytest
import torch

from language_native.splicing.hyper_connections import score_pmi_mcq
from language_native.splicing.interleaved_2d import (
    pool_item_image_tokens_interleaved,
    splice_multi_slot_tokens,
    strip_multi_slot_tokens,
)
from language_native.splicing.looped_moe import (
    expand_loop_attention_mask,
    splice_dual_stream_loop_state,
)
from language_native.splicing.vlm_audio_omni import (
    apply_audio_delimiter,
    format_prompt_with_splice_marker,
    is_audio_meta_complaint,
    normalize_audio_delimiter,
    validate_modality_token_grids,
)


@pytest.mark.parametrize(
    ("position", "order"),
    [(0, [4, 5, 0, 1, 2, 3]), (2, [0, 1, 4, 5, 2, 3]), (4, [0, 1, 2, 3, 4, 5])],
)
def test_dual_stream_splice_preserves_values_and_each_stream_dtype(position, order):
    hidden = torch.arange(24, dtype=torch.float64).reshape(2, 6, 2) / 4
    blocks = -torch.arange(32, 56, dtype=torch.float16).reshape(2, 6, 2)

    out_hidden, out_blocks = splice_dual_stream_loop_state(
        hidden[:, :4],
        blocks[:, :4],
        hidden[:, 4:].float(),
        blocks[:, 4:].int(),
        insert_pos=position,
    )

    torch.testing.assert_close(out_hidden, hidden[:, order], atol=0, rtol=0)
    torch.testing.assert_close(out_blocks, blocks[:, order], atol=0, rtol=0)


def test_loop_splicing_preserves_non_cpu_devices_without_accelerators():
    hidden = torch.empty(1, 3, 2, device="meta", dtype=torch.float64)
    blocks = torch.ones(1, 3, 2, dtype=torch.float32)
    modal = torch.zeros(1, 2, 2, dtype=torch.int16)
    mask = torch.empty(1, 3, device="meta", dtype=torch.bool)

    out_hidden, out_blocks = splice_dual_stream_loop_state(hidden, blocks, modal, modal, insert_pos=1)
    out_mask = expand_loop_attention_mask(mask, insert_pos=1, n_modal=2)

    assert out_hidden.shape == out_blocks.shape == (1, 5, 2)
    assert out_hidden.device == hidden.device
    assert out_hidden.dtype == hidden.dtype
    assert out_blocks.device == blocks.device
    assert out_blocks.dtype == blocks.dtype
    assert out_mask.shape == (1, 5)
    assert out_mask.device == mask.device
    assert out_mask.dtype == mask.dtype


@pytest.mark.parametrize(
    ("argument", "shape"),
    [
        ("hidden_states", (3, 4)),
        ("block_states", (1, 2, 3, 4)),
        ("block_states", (2, 4, 4)),
        ("modal_hidden", (1, 2, 2, 4)),
        ("modal_block", (2, 4)),
        ("modal_block", (2, 1, 4)),
    ],
)
def test_dual_stream_splice_rejects_bad_ranks_and_unmatched_streams(argument, shape):
    streams = {
        "hidden_states": torch.zeros(2, 3, 4),
        "block_states": torch.zeros(2, 3, 4),
        "modal_hidden": torch.zeros(2, 2, 4),
        "modal_block": torch.zeros(2, 2, 4),
    }
    streams[argument] = torch.zeros(shape)

    with pytest.raises(ValueError):
        splice_dual_stream_loop_state(**streams, insert_pos=1)


@pytest.mark.parametrize("modal_shape", [(1, 2, 4), (2, 2, 5)], ids=["batch", "width"])
def test_dual_stream_splice_rejects_modal_dimensions_incompatible_with_text(modal_shape):
    streams = torch.zeros(2, 3, 4)
    modal = torch.zeros(modal_shape)

    with pytest.raises(ValueError):
        splice_dual_stream_loop_state(streams, streams, modal, modal, insert_pos=1)


@pytest.mark.parametrize("position", [-1, 4])
def test_dual_stream_splice_rejects_out_of_bounds_positions(position):
    streams = torch.zeros(2, 3, 4)
    modal = torch.zeros(2, 1, 4)

    with pytest.raises(ValueError):
        splice_dual_stream_loop_state(streams, streams, modal, modal, insert_pos=position)


@pytest.mark.parametrize(
    ("position", "expected"),
    [
        (0, [[1, 1, 0, 0, 1], [1, 1, 1, 0, 0]]),
        (1, [[0, 1, 1, 0, 1], [1, 1, 1, 0, 0]]),
        (3, [[0, 0, 1, 1, 1], [1, 0, 0, 1, 1]]),
    ],
)
def test_expand_loop_attention_mask_inserts_active_tokens(position, expected):
    mask = torch.tensor([[0, 0, 1], [1, 0, 0]], dtype=torch.int16)

    result = expand_loop_attention_mask(mask, insert_pos=position, n_modal=2)

    torch.testing.assert_close(result, torch.tensor(expected, dtype=torch.int16))


def test_zero_modal_tokens_leave_loop_attention_mask_unchanged():
    mask = torch.tensor([[True, False], [False, True]])
    original = mask.clone()

    result = expand_loop_attention_mask(mask, insert_pos=1, n_modal=0)

    torch.testing.assert_close(result, original)


@pytest.mark.parametrize(
    ("shape", "position", "n_modal"),
    [((3,), 1, 1), ((1, 2, 3), 1, 1), ((2, 3), -1, 1), ((2, 3), 4, 0), ((2, 3), 1, -1)],
    ids=["rank-1", "rank-3", "before-start", "after-end", "negative-count"],
)
def test_expand_loop_attention_mask_rejects_invalid_inputs(shape, position, n_modal):
    with pytest.raises(ValueError):
        expand_loop_attention_mask(torch.zeros(shape), insert_pos=position, n_modal=n_modal)


def test_image_pooling_uses_both_grid_axes_and_preserves_image_order():
    # Each feature encodes a different axis, so flattened 1D pooling cannot match both.
    images = [
        torch.cartesian_prod(torch.arange(side), torch.arange(side)).to(torch.float16)
        for side in (16, 14, 10)
    ]
    expected_centers = [
        [0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5],
        [0.5, 2.0, 4.0, 5.5, 7.5, 9.0, 11.0, 12.5],
        [0.5, 1.5, 2.5, 3.5, 5.5, 6.5, 7.5, 8.5],
    ]

    pooled = pool_item_image_tokens_interleaved(images, target_tokens_per_image=64)

    assert len(pooled) == len(images)
    for result, centers in zip(pooled, expected_centers):
        axis = torch.tensor(centers)
        expected = torch.cartesian_prod(axis, axis).to(torch.float16)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


def test_equal_image_pooling_budget_preserves_float64_bits():
    image = torch.arange(128, dtype=torch.float64).reshape(64, 2) + 2.0**-30

    (result,) = pool_item_image_tokens_interleaved([image], target_tokens_per_image=64)

    assert result.dtype == image.dtype
    assert torch.equal(result.view(torch.int64), image.view(torch.int64))


@pytest.mark.parametrize(
    ("shapes", "budget"),
    [
        pytest.param([(50, 2)], 64, id="non-square-grid"),
        pytest.param([(64, 2), (50, 2)], 64, id="bad-second-image"),
        pytest.param([(64, 2)], 50, id="non-square-budget"),
        pytest.param([(64, 2)], 0, id="zero-budget"),
        pytest.param([(64, 2)], -1, id="negative-budget"),
        pytest.param([(64,)], 64, id="rank-1"),
        pytest.param([(1, 64, 2)], 64, id="rank-3"),
        pytest.param([(0, 2)], 64, id="zero-patches"),
        pytest.param([], 64, id="no-images"),
    ],
)
def test_image_pooling_rejects_invalid_grids_and_budgets(shapes, budget):
    images = [torch.zeros(shape) for shape in shapes]

    with pytest.raises(ValueError):
        pool_item_image_tokens_interleaved(images, target_tokens_per_image=budget)


def test_multi_slot_splice_returns_exact_spans_and_strips_bit_identically():
    hidden = torch.tensor([[[-0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]], dtype=torch.float32)
    original = hidden.clone()
    slots = [
        torch.tensor([[[8, 9]]]),
        torch.tensor([[[10, 11], [12, 13]]]),
        torch.tensor([[[14, 15]]]),
    ]
    expected = torch.tensor(
        [[[8, 9], [-0.0, 1], [2, 3], [10, 11], [12, 13], [4, 5], [6, 7], [14, 15]]],
        dtype=torch.float32,
    )

    spliced, spans = splice_multi_slot_tokens(hidden, slots, [0, 2, 4])
    assert spans == [(0, 1), (3, 5), (7, 8)]
    torch.testing.assert_close(spliced, expected, atol=0, rtol=0)

    restored = strip_multi_slot_tokens(spliced, spans)

    assert restored.dtype == original.dtype
    assert restored.device == original.device
    assert torch.equal(restored.view(torch.int32), original.view(torch.int32))


def test_multi_slot_splice_retains_order_for_slots_at_same_position():
    hidden = torch.tensor([[[1], [2]]])
    slots = [torch.tensor([[[3]]]), torch.tensor([[[4]]])]

    spliced, spans = splice_multi_slot_tokens(hidden, slots, [1, 1])

    assert spans == [(1, 2), (2, 3)]
    torch.testing.assert_close(spliced, torch.tensor([[[1], [3], [4], [2]]]))
    torch.testing.assert_close(strip_multi_slot_tokens(spliced, spans), hidden)


@pytest.mark.parametrize(
    "positions", [[-1, 2], [1, 5], [2, 1], [1]],
    ids=["before-start", "after-end", "decreasing", "missing-position"],
)
def test_multi_slot_splice_rejects_invalid_positions(positions):
    with pytest.raises(ValueError):
        splice_multi_slot_tokens(torch.zeros(1, 4, 2), [torch.zeros(1, 1, 2)] * 2, positions)


@pytest.mark.parametrize("slot_shape", [(1, 2), (2, 1, 2), (1, 1, 3)], ids=["rank", "batch", "width"])
def test_multi_slot_splice_rejects_invalid_slot_shapes(slot_shape):
    with pytest.raises(ValueError):
        splice_multi_slot_tokens(torch.zeros(1, 4, 2), [torch.zeros(slot_shape)], [1])


@pytest.mark.parametrize(
    "spans", [[(-1, 1)], [(2, 1)], [(1, 5)], [(0, 2), (1, 3)], [(2, 3), (0, 1)]],
    ids=["before-start", "reversed", "after-end", "overlapping", "out-of-order"],
)
def test_multi_slot_strip_rejects_invalid_spans(spans):
    with pytest.raises(ValueError):
        strip_multi_slot_tokens(torch.zeros(1, 4, 2), spans)


def test_multi_slot_strip_can_remove_every_token():
    hidden = torch.ones(1, 4, 2, dtype=torch.float64)

    result = strip_multi_slot_tokens(hidden, [(0, 2), (2, 4)])

    torch.testing.assert_close(result, hidden[:, :0])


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
