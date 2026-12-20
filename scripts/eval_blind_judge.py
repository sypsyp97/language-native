#!/usr/bin/env python3
"""Blind pooled semantic grounding judge.

Two backends grade the same blinded batches with the same rubric and JSON verdict format:
``http`` calls the HZDR Blablador OpenAI-compatible HTTP API, and ``devin`` runs the Devin CLI
headless (``devin --model <model> -p -- <prompt>``) once per batch.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

DEFAULT_API_URL = "https://api.blablador.fz-juelich.de/v1/chat/completions"
DEFAULT_MODEL = "glm-5-3-flash-low"
SECONDARY_MODEL = "deepseek-v4.1-flash-at-hzdr"
CALIBRATED_DUAL_JUDGES: tuple[str, str] = (DEFAULT_MODEL, SECONDARY_MODEL)
FALLBACK_MODEL = ""
VALID_REASONING_EFFORTS = ("low", "high", "xhigh", "max")
RUBRIC_VERSION = "v3"
DEFAULT_BATCH_SIZE = 50
DEFAULT_MAX_RPM = 18.0
DEFAULT_N_BOOT = 10000
DEFAULT_SEED = 42
CONTROL_CELLS = ("shuffled", "shuffled_bw", "blind_mean", "no_media")
DEFAULT_BACKEND = "http"
VALID_BACKENDS = ("http", "devin")
DEFAULT_DEVIN_BIN = "devin"
DEFAULT_DEVIN_MAX_TURNS = 6
DEFAULT_DEVIN_PERMISSION_MODE = "normal"

_SYSTEM_PROMPT = (
    "You are a strict blind semantic grounding evaluator for vision and audio descriptions. "
    "Each item contains a modality, task name, human reference description(s), and an anonymized model prediction. "
    "Grade strictly on semantic accuracy against the references:\n"
    "- score 2: accurate semantic match to key objects, actions, sounds, or counts in the references without major hallucination.\n"
    "- score 1: partially grounded (captures a real core element or gist, but misses key details or adds minor unverified claims).\n"
    "- score 0: unrelated, largely hallucinated, generic filler that ignores the media, refusal, or empty.\n"
    "Set refusal=true ONLY when the prediction declines to answer or states the image/audio is missing or unavailable.\n"
    "Return ONLY valid JSON of the form:\n"
    '{"items": [{"idx": 0, "score": 0, "refusal": false, "reason": "short justification"}]}'
)

# The Devin CLI is an agent: the judge prompt forbids tool use so the reply is the verdict JSON only.
DEVIN_NO_TOOL_DIRECTIVE = (
    "IMPORTANT: Do NOT call any tools, do NOT read or write any files, do NOT run shell commands.\n"
    "Act strictly as a pure JSON evaluator.\n\n"
)


@dataclass(frozen=True)
class SampleItem:
    """Normalized prediction item aligned by strict ``(task, item_id)`` identity."""

    run_label: str
    cell: str
    task: str
    modality: str
    item_id: str
    pred: str
    refs: tuple[str, ...]
    answer: str
    split: str = ""


def validate_reasoning_effort(reasoning_effort: str) -> str:
    """Validate HZDR DeepSeek reasoning effort (`low|high|xhigh|max` only; reject `medium`/`off`)."""
    val = str(reasoning_effort).strip()
    if val not in VALID_REASONING_EFFORTS:
        raise ValueError(
            f"invalid reasoning_effort {reasoning_effort!r}; expected one of {VALID_REASONING_EFFORTS}"
        )
    return val


def is_deepseek_model(model_name: str) -> bool:
    """Return True iff model_name belongs to the DeepSeek family."""
    return "deepseek" in str(model_name).lower()


def uses_top_level_reasoning_effort(model_name: str, *, force_top_level: bool = False) -> bool:
    """Return True when payload should use top-level `reasoning_effort` instead of `chat_template_kwargs`."""
    del model_name
    return bool(force_top_level)


def resolve_effective_fallback_model(
    active_model: str,
    fallback_model: str | None = None,
    *,
    fallback_explicit: bool = False,
) -> str:
    """Resolve optional fallback judge model without silent cross-family switching."""
    del active_model
    if fallback_explicit and fallback_model is not None:
        return str(fallback_model).strip()
    if fallback_model is None:
        return ""
    return str(fallback_model).strip()


def build_chat_template_kwargs(*, enable_thinking: bool, reasoning_effort: str) -> dict[str, Any]:
    """Construct validated `chat_template_kwargs` payload for HZDR Blablador."""
    validated_effort = validate_reasoning_effort(reasoning_effort)
    if not enable_thinking:
        return {"enable_thinking": False}
    return {"enable_thinking": True, "reasoning_effort": validated_effort}


def resolve_api_key(explicit_key: str | None = None) -> str:
    """Resolve Blablador API key from override, `BLABLADOR_API_KEY`, or macOS Keychain."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.environ.get("BLABLADOR_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        proc = subprocess.run(
            ["security", "find-generic-password", "-s", "blablador-api", "-w"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Blablador API key unavailable: set BLABLADOR_API_KEY or add macOS keychain item 'blablador-api'"
        ) from exc
    key = proc.stdout.strip()
    if not key:
        raise RuntimeError("Blablador API key resolved to an empty string")
    return key


def infer_modality(task_name: str) -> str:
    """Infer modality label from normalized task name."""
    lower = str(task_name).lower()
    if any(tok in lower for tok in ("clotho", "audio", "sound", "music", "speech")):
        return "audio"
    if any(tok in lower for tok in ("coco", "flickr", "image", "vision", "vqa", "count")):
        return "vision"
    return "multimodal"


def _normalize_refs(row: dict[str, Any]) -> tuple[str, ...]:
    raw_refs = row.get("refs")
    if isinstance(raw_refs, list) and raw_refs:
        return tuple(str(r) for r in raw_refs)
    ans = row.get("answer")
    if ans is not None and str(ans) != "":
        return (str(ans),)
    return ()


def _is_row_list(val: Any) -> bool:
    return isinstance(val, list) and (not val or isinstance(val[0], dict))


def _is_task_dict(val: Any) -> bool:
    return isinstance(val, dict) and bool(val) and all(_is_row_list(v) for v in val.values())


def _canonical_v2_item_id(task: str, row: dict[str, Any], occ_counter: Counter[tuple[str, tuple[str, ...]]]) -> str:
    if "item_id" in row and row["item_id"] is not None and str(row["item_id"]) != "":
        return str(row["item_id"])
    if "image_id" in row and row["image_id"] is not None and str(row["image_id"]) != "":
        return f"image:{row['image_id']}"
    answer = str(row.get("answer", ""))
    refs = _normalize_refs(row)
    sig = (answer, refs)
    occ = occ_counter[sig]
    occ_counter[sig] += 1
    digest = hashlib.sha256(json.dumps([task, answer, list(refs), occ], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return f"p9:{task}:{digest}"


def _extract_cell_task_maps(payload: dict[str, Any], path: Path) -> tuple[str, dict[str, dict[str, list[dict[str, Any]]]]]:
    """Auto-detect the samples JSON layout into `{cell_key -> {task -> rows}}`."""
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"samples file must be a non-empty JSON object: {path}")

    if all(_is_task_dict(v) or (isinstance(v, dict) and not v) for v in payload.values()):
        has_depth3 = any(
            isinstance(sub_v, dict) and not _is_row_list(sub_v)
            for v in payload.values()
            if isinstance(v, dict)
            for sub_v in v.values()
        )
        if not has_depth3:
            out: dict[str, dict[str, list[dict[str, Any]]]] = {}
            for cell_name, tasks in payload.items():
                out[str(cell_name)] = {str(t): list(rows) for t, rows in tasks.items()}
            return "v2", out

    flat: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for mode, mode_val in payload.items():
        if not isinstance(mode_val, dict):
            raise ValueError(f"unexpected non-dict value under mode {mode!r} in {path}")
        if _is_task_dict(mode_val):
            flat[str(mode)] = {str(t): list(rows) for t, rows in mode_val.items()}
            continue
        for sub_key, sub_val in mode_val.items():
            if not isinstance(sub_val, dict):
                raise ValueError(f"unexpected structure under {mode}/{sub_key} in {path}")
            if _is_task_dict(sub_val):
                flat[f"{mode}/{sub_key}"] = {str(t): list(rows) for t, rows in sub_val.items()}
            else:
                for cell_name, cell_val in sub_val.items():
                    if not isinstance(cell_val, dict):
                        raise ValueError(f"unexpected structure under {mode}/{sub_key}/{cell_name} in {path}")
                    flat[f"{mode}/{sub_key}/{cell_name}"] = {str(t): list(rows) for t, rows in cell_val.items()}
    return "v2", flat


def _redact_secret(text: str, secret: str | None) -> str:
    if not secret:
        return str(text)
    return str(text).replace(secret, "[REDACTED]")


def _load_sample_records_and_slots(
    path: Path,
    *,
    run_label: str,
    tasks_filter: Sequence[str] | None = None,
    cells_filter: Sequence[str] | None = None,
) -> tuple[list[SampleItem], list[tuple[str, str, str]]]:
    """Load `v2` or `v2` samples JSON into strictly keyed `SampleItem` records and declared slots."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    fmt, cell_task_map = _extract_cell_task_maps(payload, Path(path))
    task_allow = set(tasks_filter) if tasks_filter else None
    cell_allow = set(cells_filter) if cells_filter else None

    records: list[SampleItem] = []
    declared_slots: list[tuple[str, str, str]] = []
    for cell_name, task_map in cell_task_map.items():
        if cell_allow is not None and cell_name not in cell_allow:
            continue
        for task_name, rows in task_map.items():
            if task_allow is not None and task_name not in task_allow:
                continue
            declared_slots.append((run_label, task_name, cell_name))
            seen_ids: set[str] = set()
            occ_counter: Counter[tuple[str, tuple[str, ...]]] = Counter()
            for row_idx, row in enumerate(rows):
                row_split = str(row.get("split", "")).strip()
                if row_split.lower() == "sel":
                    raise ValueError(f"Sealed split=='sel' forbidden in {path} at cell={cell_name!r}, task={task_name!r}, row={row_idx}")
                if fmt == "v2":
                    raw_id = row.get("item_id")
                    if raw_id is None or str(raw_id) == "":
                        raise ValueError(
                            f"missing required 'item_id' in {path} at cell={cell_name!r}, task={task_name!r}, row={row_idx}"
                        )
                    item_id = str(raw_id)
                else:
                    item_id = _canonical_v2_item_id(task_name, row, occ_counter)
                if item_id in seen_ids:
                    raise ValueError(
                        f"duplicate item_id {item_id!r} in {path} at cell={cell_name!r}, task={task_name!r}"
                    )
                seen_ids.add(item_id)
                records.append(
                    SampleItem(
                        run_label=run_label,
                        cell=cell_name,
                        task=task_name,
                        modality=infer_modality(task_name),
                        item_id=item_id,
                        pred=str(row.get("pred", "")),
                        refs=_normalize_refs(row),
                        answer=str(row.get("answer", "")),
                        split=row_split,
                    )
                )
    return records, declared_slots


def load_sample_records(
    path: Path,
    *,
    run_label: str,
    tasks_filter: Sequence[str] | None = None,
    cells_filter: Sequence[str] | None = None,
) -> list[SampleItem]:
    """Load `v2` or `v2` samples JSON and normalize into strictly keyed `SampleItem` records."""
    records, _ = _load_sample_records_and_slots(
        path,
        run_label=run_label,
        tasks_filter=tasks_filter,
        cells_filter=cells_filter,
    )
    return records


def make_cache_key(
    *,
    modality: str,
    task: str,
    pred: str,
    refs: Sequence[str],
    judge_model: str,
    rubric_ver: str = RUBRIC_VERSION,
    reasoning_effort: str | None = None,
    backend: str = DEFAULT_BACKEND,
) -> str:
    """Compute canonical SHA-256 deduplication key for a single semantic grading query.

    Preserves bit-identical legacy 6-tuple keys for DeepSeek default ('low'/None), while
    binding reasoning_effort into the key for non-DeepSeek models or non-default effort
    to guarantee zero cross-family and cross-effort cache collisions. A non-``http`` backend
    is bound into the key, so ``http`` keys stay unchanged and backends never share an entry.
    """
    fields: list[Any] = [
        str(modality),
        str(task),
        str(pred),
        sorted(str(r) for r in refs),
        str(judge_model),
        str(rubric_ver),
    ]
    if reasoning_effort is not None:
        eff = validate_reasoning_effort(reasoning_effort)
        if (not is_deepseek_model(judge_model)) or eff != "low":
            fields.append(eff)
    if backend != DEFAULT_BACKEND:
        fields.append(f"backend={backend}")
    canonical = json.dumps(
        fields,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_cache_jsonl(cache_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load append-only JSONL judge cache keyed by `cache_key`."""
    if cache_path is None or not cache_path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        entry = json.loads(stripped)
        key = entry.get("cache_key")
        if isinstance(key, str) and key:
            cache[key] = entry
    return cache


def append_cache_entries(cache_path: Path | None, entries: Sequence[dict[str, Any]]) -> None:
    """Append newly judged entries atomically per flush to the append-only cache JSONL."""
    if cache_path is None or not entries:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        fh.flush()


class RpmRateLimiter:
    """Sequential polite rate limiter spacing requests to stay at or below `max_rpm`."""

    def __init__(
        self,
        max_rpm: float,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_rpm <= 0:
            raise ValueError(f"max_rpm must be > 0, got {max_rpm}")
        self.min_interval = 60.0 / float(max_rpm)
        self.clock_fn = clock_fn
        self.sleep_fn = sleep_fn
        self._last_request_at: float | None = None

    def wait_slot(self) -> None:
        now = float(self.clock_fn())
        if self._last_request_at is not None:
            elapsed = now - self._last_request_at
            if elapsed < self.min_interval:
                self.sleep_fn(self.min_interval - elapsed)
                now = float(self.clock_fn())
        self._last_request_at = now


def _extract_json_payload(content: str) -> Any:
    text = str(content).strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    return json.loads(text)


def scoring_judge_models(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Return the sorted distinct `judge_model` names of `rows`; local empty-answer guards are not models."""
    return sorted({r["judge_model"] for r in rows if r["judge_model"] != "local_empty_guard"})


def strict_json_int(field: str, value: object) -> int:
    """Return a JSON integer (or integral float) as int; bool, string, null and fractional values raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"judge {field} must be a JSON integer, got {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"judge {field} must be an integral number, got {value!r}")
    return int(value)


def _parse_batch_response(resp_json: dict[str, Any], batch_len: int) -> dict[int, dict[str, Any]]:
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"missing choices in judge response: {resp_json!r}")
    content = choices[0].get("message", {}).get("content", "")
    parsed = _extract_json_payload(content)
    items = parsed.get("items") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        raise ValueError(f"expected 'items' list in judge output, got: {parsed!r}")

    by_idx: dict[int, dict[str, Any]] = {}
    for entry in items:
        if not isinstance(entry, dict) or "idx" not in entry or "score" not in entry:
            raise ValueError(f"malformed item in judge output: {entry!r}")
        idx = strict_json_int("idx", entry["idx"])
        score = strict_json_int("score", entry["score"])
        if score not in (0, 1, 2):
            raise ValueError(f"judge score must be 0, 1, or 2; got {score!r}")
        if idx in by_idx:
            raise ValueError(f"duplicate idx {idx} in judge response")
        # "refusal" is optional (absent = False); when present it must be a JSON boolean.
        refusal = entry.get("refusal", False)
        if not isinstance(refusal, bool):
            raise ValueError(f"judge refusal must be a JSON boolean, got {refusal!r}")
        by_idx[idx] = {
            "score": score,
            "refusal": refusal,
            "reason": str(entry.get("reason", "")).strip(),
        }

    expected = set(range(batch_len))
    if set(by_idx.keys()) != expected:
        raise ValueError(f"judge response idx mismatch: got {sorted(by_idx.keys())}, expected {sorted(expected)}")
    return by_idx


def _default_http_transport(url: str, headers: dict[str, str], body_bytes: bytes, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def _build_blind_batch_messages(batch: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Build strictly blinded batch prompt containing zero cell/method/model/item_id identifiers."""
    blind_items = [
        {
            "idx": local_idx,
            "modality": entry["modality"],
            "task": entry["task"],
            "references": list(entry["refs"]),
            "prediction": entry["pred"],
        }
        for local_idx, entry in enumerate(batch)
    ]
    user_payload = json.dumps({"items": blind_items}, ensure_ascii=False, indent=2)
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f"Grade every item below and return JSON.\n{user_payload}"},
    ]


def _build_devin_batch_prompt(batch: Sequence[dict[str, Any]], *, correction: str | None = None) -> str:
    """Build the blinded Devin prompt: rubric plus batch items, optionally preceded by a format correction."""
    user_content = _build_blind_batch_messages(batch)[1]["content"]
    note = ""
    if correction is not None:
        note = (
            f"Your previous reply could not be parsed ({correction}). Reply again with ONLY the JSON "
            f"object, with exactly one entry for each idx from 0 to {len(batch) - 1}.\n\n"
        )
    return f"{DEVIN_NO_TOOL_DIRECTIVE}{_SYSTEM_PROMPT}\n\n{note}{user_content}"


def judge_devin_batch(
    batch: Sequence[dict[str, Any]],
    *,
    judge_model: str,
    devin_runner: Callable[..., subprocess.CompletedProcess],
    devin_bin: str = DEFAULT_DEVIN_BIN,
    devin_max_turns: int = DEFAULT_DEVIN_MAX_TURNS,
    devin_cwd: str | None = None,
    devin_permission_mode: str = DEFAULT_DEVIN_PERMISSION_MODE,
    timeout: float = 90.0,
) -> dict[int, dict[str, Any]]:
    """Grade one blinded batch with the Devin CLI; a malformed reply triggers a corrective call.

    Makes at most ``devin_max_turns`` calls and raises ``RuntimeError`` when none of them returns a
    valid verdict. A non-zero CLI exit status raises ``RuntimeError`` at once.
    """
    correction: str | None = None
    for _ in range(devin_max_turns):
        prompt = _build_devin_batch_prompt(batch, correction=correction)
        argv = [
            str(devin_bin),
            "--model",
            str(judge_model),
            "--permission-mode",
            str(devin_permission_mode),
            "-p",
            "--",
            prompt,
        ]
        proc = devin_runner(
            argv,
            cwd=devin_cwd or None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            err_text = str(proc.stderr or proc.stdout or "").strip()[:500]
            raise RuntimeError(f"Devin CLI exited with code {proc.returncode} on model={judge_model}: {err_text}")
        try:
            return _parse_batch_response({"choices": [{"message": {"content": proc.stdout or ""}}]}, len(batch))
        except ValueError as err:
            correction = str(err)[:300]
    raise RuntimeError(
        f"Devin judge returned malformed output in {devin_max_turns} calls on model={judge_model}: {correction}"
    )


def judge_batch_with_retry(
    batch: Sequence[dict[str, Any]],
    *,
    api_url: str,
    api_key: str,
    active_model: str,
    fallback_model: str | None = None,
    enable_thinking: bool,
    reasoning_effort: str,
    rate_limiter: RpmRateLimiter,
    timeout: float = 90.0,
    max_retries: int = 4,
    backoff_base: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    transport_fn: Callable[[str, dict[str, str], bytes, float], dict[str, Any]] | None = None,
    top_level_reasoning_effort: bool = False,
    max_tokens: int | None = None,
    fallback_explicit: bool = False,
) -> tuple[dict[int, dict[str, Any]], str]:
    """Call Blablador chat completions with RPM throttle, HZDR 400 booster fallback, and 429/5xx backoff."""
    send = transport_fn or _default_http_transport
    validated_effort = validate_reasoning_effort(reasoning_effort)
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1):
        raise ValueError(f"max_tokens must be int >= 1, got {max_tokens!r}")
    eff_fallback = resolve_effective_fallback_model(
        active_model,
        fallback_model,
        fallback_explicit=fallback_explicit,
    )
    messages = _build_blind_batch_messages(batch)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    current_model = active_model
    switched_to_fallback = False
    attempt = 0
    while True:
        rate_limiter.wait_slot()
        use_top_level = uses_top_level_reasoning_effort(current_model, force_top_level=top_level_reasoning_effort)
        if use_top_level:
            payload: dict[str, Any] = {
                "model": current_model,
                "temperature": 0.0,
                "reasoning_effort": validated_effort,
                "messages": messages,
            }
        else:
            chat_kwargs = build_chat_template_kwargs(
                enable_thinking=enable_thinking,
                reasoning_effort=validated_effort,
            )
            payload = {
                "model": current_model,
                "temperature": 0.0,
                "chat_template_kwargs": chat_kwargs,
                "messages": messages,
            }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        body_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        try:
            resp_json = send(api_url, headers, body_bytes, timeout)
            parsed = _parse_batch_response(resp_json, len(batch))
            for item in parsed.values():
                item["reason"] = _redact_secret(item["reason"], api_key)
            return parsed, current_model
        except urllib.error.HTTPError as err:
            err_body = ""
            try:
                err_body = err.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = str(err)
            safe_body = _redact_secret(err_body, api_key)
            if (
                err.code == 400
                and "no available clients" in err_body.lower()
                and not switched_to_fallback
                and eff_fallback
                and current_model != eff_fallback
            ):
                current_model = eff_fallback
                switched_to_fallback = True
                attempt = 0
                continue
            if err.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                sleep_fn(backoff_base * (2**attempt))
                attempt += 1
                continue
            if (
                err.code in (502, 503, 504)
                and not switched_to_fallback
                and eff_fallback
                and current_model != eff_fallback
            ):
                current_model = eff_fallback
                switched_to_fallback = True
                attempt = 0
                continue
            raise RuntimeError(f"Blablador HTTP {err.code} on model={current_model}: {safe_body}") from err
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as err:
            if attempt < max_retries:
                sleep_fn(backoff_base * (2**attempt))
                attempt += 1
                continue
            is_timeout = isinstance(err, TimeoutError) or (
                isinstance(err, urllib.error.URLError) and isinstance(err.reason, TimeoutError)
            )
            if (
                is_timeout
                and not switched_to_fallback
                and eff_fallback
                and current_model != eff_fallback
            ):
                current_model = eff_fallback
                switched_to_fallback = True
                attempt = 0
                continue
            safe_err = _redact_secret(str(err), api_key)
            raise RuntimeError(f"Blablador request failed after retries on model={current_model}: {safe_err}") from err


def exact_mcnemar_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value (`H0: p=0.5`, returns `1.0` when `n10 + n01 == 0`)."""
    if n10 < 0 or n01 < 0:
        raise ValueError(f"discordant counts must be non-negative, got n10={n10}, n01={n01}")
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    if m <= 1000:
        tail_sum = sum(math.comb(m, j) for j in range(k + 1))
        p_val = (2.0 * float(tail_sum)) / float(1 << m)
        return float(min(1.0, p_val))
    log_half_pow = -m * math.log(2.0)
    log_fact_m = math.lgamma(m + 1)
    tail_prob = sum(
        math.exp(log_fact_m - math.lgamma(j + 1) - math.lgamma(m - j + 1) + log_half_pow)
        for j in range(k + 1)
    )
    return float(min(1.0, 2.0 * tail_prob))


def bootstrap_mean_ci(values: Sequence[float], *, n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED) -> list[float]:
    """Deterministic percentile 95% bootstrap confidence interval matching repo `v2` convention."""
    n = len(values)
    if n == 0:
        raise ValueError("cannot compute bootstrap CI on empty outcomes")
    vals = [float(v) for v in values]
    if n == 1 or n_boot <= 0:
        return [vals[0], vals[0]]
    rng = random.Random(seed)
    means: list[float] = []
    inv_n = 1.0 / float(n)
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s * inv_n)
    means.sort()
    lo_idx = max(0, min(n_boot - 1, int(round(0.025 * (n_boot - 1)))))
    hi_idx = max(0, min(n_boot - 1, int(round(0.975 * (n_boot - 1)))))
    return [float(means[lo_idx]), float(means[hi_idx])]


def _bootstrap_cell_cis(
    exacts: Sequence[float],
    groundeds: Sequence[float],
    scores: Sequence[float],
    refusals: Sequence[float],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, list[float]]:
    n = len(scores)
    if n == 0:
        raise ValueError("cannot summarize empty cell")
    if n == 1 or n_boot <= 0:
        return {
            "exact_rate_ci95": [float(exacts[0]), float(exacts[0])],
            "grounded_rate_ci95": [float(groundeds[0]), float(groundeds[0])],
            "mean_score_ci95": [float(scores[0]), float(scores[0])],
            "refusal_rate_ci95": [float(refusals[0]), float(refusals[0])],
        }
    rng = random.Random(seed)
    inv_n = 1.0 / float(n)
    b_ex: list[float] = []
    b_gr: list[float] = []
    b_sc: list[float] = []
    b_rf: list[float] = []
    for _ in range(n_boot):
        se = sg = ss = sr = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            se += exacts[idx]
            sg += groundeds[idx]
            ss += scores[idx]
            sr += refusals[idx]
        b_ex.append(se * inv_n)
        b_gr.append(sg * inv_n)
        b_sc.append(ss * inv_n)
        b_rf.append(sr * inv_n)

    lo_idx = max(0, min(n_boot - 1, int(round(0.025 * (n_boot - 1)))))
    hi_idx = max(0, min(n_boot - 1, int(round(0.975 * (n_boot - 1)))))

    def _ci(arr: list[float]) -> list[float]:
        arr.sort()
        return [float(arr[lo_idx]), float(arr[hi_idx])]

    return {
        "exact_rate_ci95": _ci(b_ex),
        "grounded_rate_ci95": _ci(b_gr),
        "mean_score_ci95": _ci(b_sc),
        "refusal_rate_ci95": _ci(b_rf),
    }


def _compute_paired_contrast(
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    *,
    label_a: str,
    label_b: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute paired contrast (`label_a - label_b`) requiring identical `(task, item_id)` key sets."""
    keys_a = set(rows_a.keys())
    keys_b = set(rows_b.keys())
    if keys_a != keys_b:
        missing_in_b = sorted(keys_a - keys_b)[:5]
        missing_in_a = sorted(keys_b - keys_a)[:5]
        raise ValueError(
            f"item_id mismatch between {label_a!r} (n={len(keys_a)}) and {label_b!r} (n={len(keys_b)}): "
            f"missing_in_b={missing_in_b}, missing_in_a={missing_in_a}"
        )
    ordered_ids = sorted(keys_a)
    n = len(ordered_ids)
    for iid in ordered_ids:
        if rows_a[iid]["refs"] != rows_b[iid]["refs"]:
            raise ValueError(
                f"reference mismatch for item_id={iid!r} between {label_a!r} and {label_b!r}"
            )

    ex_a = [1 if rows_a[i]["score"] == 2 else 0 for i in ordered_ids]
    ex_b = [1 if rows_b[i]["score"] == 2 else 0 for i in ordered_ids]
    gr_a = [1 if rows_a[i]["score"] >= 1 else 0 for i in ordered_ids]
    gr_b = [1 if rows_b[i]["score"] >= 1 else 0 for i in ordered_ids]
    rf_a = [1 if rows_a[i]["refusal"] else 0 for i in ordered_ids]
    rf_b = [1 if rows_b[i]["refusal"] else 0 for i in ordered_ids]
    sc_a = [float(rows_a[i]["score"]) for i in ordered_ids]
    sc_b = [float(rows_b[i]["score"]) for i in ordered_ids]

    d_ex = [float(a - b) for a, b in zip(ex_a, ex_b)]
    d_gr = [float(a - b) for a, b in zip(gr_a, gr_b)]
    d_rf = [float(a - b) for a, b in zip(rf_a, rf_b)]
    d_sc = [a - b for a, b in zip(sc_a, sc_b)]

    cis = _bootstrap_cell_cis(d_ex, d_gr, d_sc, d_rf, n_boot=n_boot, seed=seed)

    def _mcnemar_block(arr_a: Sequence[int], arr_b: Sequence[int], deltas: Sequence[float], ci: list[float]) -> dict[str, Any]:
        n10 = sum(1 for a, b in zip(arr_a, arr_b) if a == 1 and b == 0)
        n01 = sum(1 for a, b in zip(arr_a, arr_b) if a == 0 and b == 1)
        return {
            "delta": float(sum(deltas) / n),
            "ci95": ci,
            "mcnemar_n10": int(n10),
            "mcnemar_n01": int(n01),
            "mcnemar_p": exact_mcnemar_pvalue(n10, n01),
        }

    return {
        "n": int(n),
        "exact_rate": _mcnemar_block(ex_a, ex_b, d_ex, cis["exact_rate_ci95"]),
        "grounded_rate": _mcnemar_block(gr_a, gr_b, d_gr, cis["grounded_rate_ci95"]),
        "refusal_rate": _mcnemar_block(rf_a, rf_b, d_rf, cis["refusal_rate_ci95"]),
        "mean_score": {
            "delta": float(sum(d_sc) / n),
            "ci95": cis["mean_score_ci95"],
        },
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _cell_basename(cell: str) -> str:
    return cell.rsplit("/", 1)[-1]


def _cell_group_prefix(cell: str) -> str:
    return cell.rsplit("/", 1)[0] if "/" in cell else ""


def run_blind_judge(
    *,
    input_specs: Sequence[tuple[str, Path]],
    out_dir: Path,
    compare_pair: tuple[str, str] | None = None,
    tasks_filter: Sequence[str] | None = None,
    cells_filter: Sequence[str] | None = None,
    cache_jsonl: Path | None = None,
    judge_model: str = DEFAULT_MODEL,
    fallback_model: str | None = None,
    api_url: str = DEFAULT_API_URL,
    api_key: str | None = None,
    enable_thinking: bool = True,
    reasoning_effort: str = "low",
    top_level_reasoning_effort: bool = False,
    max_tokens: int | None = None,
    fallback_explicit: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_rpm: float = DEFAULT_MAX_RPM,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    rubric_ver: str = RUBRIC_VERSION,
    timeout: float = 90.0,
    max_retries: int = 4,
    backoff_base: float = 2.0,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    transport_fn: Callable[[str, dict[str, str], bytes, float], dict[str, Any]] | None = None,
    backend: str = DEFAULT_BACKEND,
    devin_bin: str = DEFAULT_DEVIN_BIN,
    devin_max_turns: int = DEFAULT_DEVIN_MAX_TURNS,
    devin_cwd: str | None = None,
    devin_permission_mode: str = DEFAULT_DEVIN_PERMISSION_MODE,
    devin_runner: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict[str, Any]:
    """Execute pooled blind grading, caching, bootstrap CIs, and paired McNemar summaries.

    ``backend="devin"`` grades each batch through ``devin_runner`` (default ``subprocess.run``);
    the HTTP-only settings (API URL and key, fallback model, thinking, rate limit) do not apply.
    The summary counts batches in ``n_api_calls`` and Devin CLI invocations, corrective calls
    included, in ``n_devin_calls`` (0 for HTTP).
    """
    if backend not in VALID_BACKENDS:
        raise ValueError(f"invalid backend {backend!r}; expected one of {VALID_BACKENDS}")
    if isinstance(devin_max_turns, bool) or not isinstance(devin_max_turns, int) or devin_max_turns < 1:
        raise ValueError(f"devin_max_turns must be int >= 1, got {devin_max_turns!r}")
    if not input_specs:
        raise ValueError("at least one input file is required")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1):
        raise ValueError(f"max_tokens must be int >= 1, got {max_tokens!r}")
    validate_reasoning_effort(reasoning_effort)

    all_records: list[SampleItem] = []
    declared_slots: list[tuple[str, str, str]] = []
    for run_label, path in input_specs:
        recs, slots = _load_sample_records_and_slots(
            path,
            run_label=run_label,
            tasks_filter=tasks_filter,
            cells_filter=cells_filter,
        )
        all_records.extend(recs)
        declared_slots.extend(slots)
    if not all_records:
        raise ValueError("no matching sample items loaded after filters")

    cache = load_cache_jsonl(cache_jsonl)
    unique_pending: dict[str, dict[str, Any]] = {}
    resolved_local: dict[str, dict[str, Any]] = {}

    for rec in all_records:
        ck = make_cache_key(
            modality=rec.modality,
            task=rec.task,
            pred=rec.pred,
            refs=rec.refs,
            judge_model=judge_model,
            rubric_ver=rubric_ver,
            reasoning_effort=reasoning_effort,
            backend=backend,
        )
        if not rec.pred.strip():
            resolved_local[ck] = {
                "cache_key": ck,
                "modality": rec.modality,
                "task": rec.task,
                "pred": rec.pred,
                "refs": list(rec.refs),
                "judge_model": "local_empty_guard",
                "rubric_ver": rubric_ver,
                "score": 0,
                "refusal": False,
                "reason": "empty prediction",
            }
            continue
        if ck in cache:
            cached_model = str(cache[ck].get("judge_model", ""))
            if backend == "devin":
                if cached_model == judge_model:
                    continue
            elif (
                fallback_explicit
                or not cached_model
                or cached_model == "local_empty_guard"
                or is_deepseek_model(cached_model) == is_deepseek_model(judge_model)
            ):
                continue
        if ck not in unique_pending:
            unique_pending[ck] = {
                "cache_key": ck,
                "modality": rec.modality,
                "task": rec.task,
                "pred": rec.pred,
                "refs": list(rec.refs),
            }

    # Pool and globally shuffle ALL unique uncached items across ALL cells/runs before batching.
    pooled_queue = [unique_pending[k] for k in sorted(unique_pending.keys())]
    random.Random(seed).shuffle(pooled_queue)

    n_api_calls = 0
    n_devin_calls = 0
    active_model = judge_model
    if pooled_queue:
        if backend == "devin":
            base_runner = devin_runner or subprocess.run

            def counting_runner(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess:
                nonlocal n_devin_calls
                n_devin_calls += 1
                return base_runner(*args, **kwargs)

        if backend == "http":
            key = resolve_api_key(api_key)
            limiter = RpmRateLimiter(max_rpm, clock_fn=clock_fn, sleep_fn=sleep_fn)
        for start in range(0, len(pooled_queue), batch_size):
            batch = pooled_queue[start : start + batch_size]
            if backend == "devin":
                graded = judge_devin_batch(
                    batch,
                    judge_model=judge_model,
                    devin_runner=counting_runner,
                    devin_bin=devin_bin,
                    devin_max_turns=devin_max_turns,
                    devin_cwd=devin_cwd,
                    devin_permission_mode=devin_permission_mode,
                    timeout=timeout,
                )
            else:
                graded, active_model = judge_batch_with_retry(
                    batch,
                    api_url=api_url,
                    api_key=key,
                    active_model=active_model,
                    fallback_model=fallback_model,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    rate_limiter=limiter,
                    timeout=timeout,
                    max_retries=max_retries,
                    backoff_base=backoff_base,
                    sleep_fn=sleep_fn,
                    transport_fn=transport_fn,
                    top_level_reasoning_effort=top_level_reasoning_effort,
                    max_tokens=max_tokens,
                    fallback_explicit=fallback_explicit,
                )
            n_api_calls += 1
            new_entries: list[dict[str, Any]] = []
            for local_idx, pending in enumerate(batch):
                g = graded[local_idx]
                entry = {
                    "cache_key": pending["cache_key"],
                    "modality": pending["modality"],
                    "task": pending["task"],
                    "pred": pending["pred"],
                    "refs": pending["refs"],
                    "judge_model": active_model,
                    "rubric_ver": rubric_ver,
                    "score": int(g["score"]),
                    "refusal": bool(g["refusal"]),
                    "reason": str(g["reason"]),
                }
                cache[pending["cache_key"]] = entry
                new_entries.append(entry)
            append_cache_entries(cache_jsonl, new_entries)

    scored_rows: list[dict[str, Any]] = []
    by_run_task_cell: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in all_records:
        ck = make_cache_key(
            modality=rec.modality,
            task=rec.task,
            pred=rec.pred,
            refs=rec.refs,
            judge_model=judge_model,
            rubric_ver=rubric_ver,
            reasoning_effort=reasoning_effort,
            backend=backend,
        )
        judged = resolved_local[ck] if ck in resolved_local else cache[ck]
        row_out = {
            "run_label": rec.run_label,
            "cell": rec.cell,
            "task": rec.task,
            "modality": rec.modality,
            "item_id": rec.item_id,
            "split": rec.split,
            "pred": rec.pred,
            "refs": list(rec.refs),
            "answer": rec.answer,
            "score": int(judged["score"]),
            "refusal": bool(judged["refusal"]),
            "reason": str(judged["reason"]),
            "judge_model": str(judged["judge_model"]),
            "cache_key": ck,
        }
        scored_rows.append(row_out)
        by_run_task_cell[(rec.run_label, rec.task, rec.cell)][rec.item_id] = row_out

    multi_run = len({rl for rl, _ in input_specs}) > 1
    cells_summary: dict[str, Any] = {}
    for (run_label, task_name, cell_name) in sorted(by_run_task_cell.keys()):
        id_map = by_run_task_cell[(run_label, task_name, cell_name)]
        ordered_ids = sorted(id_map.keys())
        exacts = [1.0 if id_map[i]["score"] == 2 else 0.0 for i in ordered_ids]
        groundeds = [1.0 if id_map[i]["score"] >= 1 else 0.0 for i in ordered_ids]
        scores = [float(id_map[i]["score"]) for i in ordered_ids]
        refusals = [1.0 if id_map[i]["refusal"] else 0.0 for i in ordered_ids]
        n = len(ordered_ids)
        cis = _bootstrap_cell_cis(exacts, groundeds, scores, refusals, n_boot=n_boot, seed=seed)
        cell_key = f"{run_label}::{cell_name}" if multi_run else cell_name
        task_bucket = cells_summary.setdefault(cell_key, {})
        task_bucket[task_name] = {
            "n": int(n),
            "exact_rate": float(sum(exacts) / n),
            "grounded_rate": float(sum(groundeds) / n),
            "mean_score": float(sum(scores) / n),
            "refusal_rate": float(sum(refusals) / n),
            **cis,
        }

    # Same-run paired contrasts: every target cell vs every present control (`shuffled`, `shuffled_bw`, `blind_mean`, `no_media`).
    contrasts_summary: dict[str, Any] = {}
    by_run_task: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
    for run_label, task_name, cell_name in declared_slots:
        by_run_task[(run_label, task_name)].setdefault(cell_name, {})
    for (run_label, task_name, cell_name), id_map in by_run_task_cell.items():
        by_run_task[(run_label, task_name)][cell_name] = id_map

    for (run_label, task_name), cell_maps in sorted(by_run_task.items()):
        # Assert paired item_id set consistency across all cells within the same (run_label, task_name).
        sorted_cells = sorted(cell_maps.keys())
        if len(sorted_cells) >= 2:
            ref_cell = sorted_cells[0]
            ref_keys = set(cell_maps[ref_cell].keys())
            for other_cell in sorted_cells[1:]:
                other_keys = set(cell_maps[other_cell].keys())
                if other_keys != ref_keys:
                    raise ValueError(
                        f"paired item_id mismatch within run={run_label!r} task={task_name!r} "
                        f"between {ref_cell!r} and {other_cell!r}"
                    )

        task_contrasts: dict[str, Any] = {}
        # Group by encoder prefix (handles both flat v2 cells and v2 `mode/enc/cell` + sibling `mode/blind_mean`).
        by_prefix: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
        for c_name, id_map in cell_maps.items():
            by_prefix[_cell_group_prefix(c_name)][c_name] = id_map

        for prefix, sub_cells in sorted(by_prefix.items()):
            targets = [c for c in sorted(sub_cells.keys()) if _cell_basename(c) not in CONTROL_CELLS]
            controls = {c: sub_cells[c] for c in sorted(sub_cells.keys()) if _cell_basename(c) in CONTROL_CELLS}
            if "/" in prefix:
                mode_prefix = prefix.split("/", 1)[0]
                bm_key = f"{mode_prefix}/blind_mean"
                if bm_key in cell_maps:
                    controls[bm_key] = cell_maps[bm_key]

            for tgt in targets:
                for ctrl_name, ctrl_map in sorted(controls.items()):
                    tgt_short = _cell_basename(tgt)
                    ctrl_short = _cell_basename(ctrl_name)
                    base_label = f"{tgt} - {ctrl_short}" if "/" in tgt else f"{tgt_short} - {ctrl_short}"
                    contrast_label = f"{run_label}::{base_label}" if multi_run else base_label
                    task_contrasts[contrast_label] = _compute_paired_contrast(
                        sub_cells[tgt],
                        ctrl_map,
                        label_a=tgt,
                        label_b=ctrl_name,
                        n_boot=n_boot,
                        seed=seed,
                    )
        if task_contrasts:
            contrasts_summary.setdefault(task_name, {}).update(task_contrasts)

    # Cross-run `--compare-a` vs `--compare-b` contrasts (`B - A` for every shared `(cell, task)`).
    if compare_pair is not None:
        label_a, label_b = compare_pair
        tasks_a = {t for (rl, t, _) in declared_slots if rl == label_a}
        tasks_b = {t for (rl, t, _) in declared_slots if rl == label_b}
        tasks_in_pair = sorted(tasks_a & tasks_b)
        for task_name in tasks_in_pair:
            cells_a = {c for (rl, t, c) in declared_slots if rl == label_a and t == task_name}
            cells_b = {c for (rl, t, c) in declared_slots if rl == label_b and t == task_name}
            shared_cells = sorted(cells_a & cells_b)
            if not shared_cells:
                raise ValueError(
                    f"no shared cells between {label_a!r} and {label_b!r} for task={task_name!r}"
                )
            task_bucket = contrasts_summary.setdefault(task_name, {})
            for cell_name in shared_cells:
                cname = f"compare::{label_b} - {label_a}::{cell_name}"
                task_bucket[cname] = _compute_paired_contrast(
                    by_run_task_cell.get((label_b, task_name, cell_name), {}),
                    by_run_task_cell.get((label_a, task_name, cell_name), {}),
                    label_a=f"{label_b}::{cell_name}",
                    label_b=f"{label_a}::{cell_name}",
                    n_boot=n_boot,
                    seed=seed,
                )

    # Attribution comes from the scored items: cached items keep the model that actually scored them.
    judge_models_in_items = scoring_judge_models(scored_rows)
    if not judge_models_in_items:
        judge_model_used = judge_model
    elif len(judge_models_in_items) == 1:
        judge_model_used = judge_models_in_items[0]
    else:
        judge_model_used = "mixed"
    summary = {
        "rubric_version": rubric_ver,
        "backend": backend,
        "judge_model": judge_model_used,
        "judge_model_requested": judge_model,
        "judge_model_used": judge_model_used,
        "judge_models_in_items": judge_models_in_items,
        "enable_thinking": bool(enable_thinking),
        "reasoning_effort": validate_reasoning_effort(reasoning_effort),
        "top_level_reasoning_effort": uses_top_level_reasoning_effort(
            active_model, force_top_level=top_level_reasoning_effort
        ),
        "max_tokens": int(max_tokens) if max_tokens is not None else None,
        "batch_size": int(batch_size),
        "devin_max_turns": int(devin_max_turns),
        "max_rpm": float(max_rpm),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_total_records": len(scored_rows),
        "n_unique_api_queries": len(pooled_queue),
        "n_api_calls": int(n_api_calls),
        "n_devin_calls": int(n_devin_calls),
        "n_local_empty": sum(1 for r in scored_rows if r["judge_model"] == "local_empty_guard"),
        "cells": cells_summary,
        "contrasts": contrasts_summary,
    }

    out_dir = Path(out_dir)
    _atomic_write_text(
        out_dir / "blind_judge_summary.json",
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    items_text = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in scored_rows
    )
    _atomic_write_text(out_dir / "blind_judge_items.jsonl", items_text)
    return summary


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {value}")
    return number


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Blind pooled semantic grounding judge over samples JSON files.")
    parser.add_argument("--inputs", nargs="+", default=None, help="One or more samples JSON paths.")
    parser.add_argument("--compare-a", default=None, help="Baseline samples JSON for paired cross-run comparison.")
    parser.add_argument("--compare-b", default=None, help="Candidate samples JSON for paired cross-run comparison.")
    parser.add_argument("--label-a", default="compare_a", help="Run label for --compare-a.")
    parser.add_argument("--label-b", default="compare_b", help="Run label for --compare-b.")
    parser.add_argument("--out-dir", required=True, help="Output directory for summary JSON and items JSONL.")
    parser.add_argument("--tasks", nargs="+", default=None, help="Optional task filter (e.g. coco_caption clotho_caption).")
    parser.add_argument("--cells", nargs="+", default=None, help="Optional cell filter.")
    parser.add_argument("--cache-jsonl", default=None, help="Append-only SHA-256 deduplication cache JSONL path.")
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default=DEFAULT_BACKEND,
        help="Judge transport: Blablador HTTP API (default) or the headless Devin CLI.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--fallback-model", default=None)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--top-level-reasoning-effort", action="store_true", default=False)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-rpm", type=float, default=DEFAULT_MAX_RPM)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--devin-bin", default=DEFAULT_DEVIN_BIN, help="Devin CLI executable (devin backend).")
    parser.add_argument(
        "--devin-max-turns",
        type=_positive_int,
        default=DEFAULT_DEVIN_MAX_TURNS,
        help="Maximum Devin CLI calls per batch, including corrective calls after malformed replies.",
    )
    parser.add_argument(
        "--devin-cwd", default=None, help="Working directory of the Devin CLI (default: current directory)."
    )
    parser.add_argument("--devin-permission-mode", default=DEFAULT_DEVIN_PERMISSION_MODE)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    validate_reasoning_effort(args.reasoning_effort)

    if bool(args.compare_a) != bool(args.compare_b):
        raise ValueError("--compare-a and --compare-b must be provided together")

    input_specs: list[tuple[str, Path]] = []
    compare_pair: tuple[str, str] | None = None
    if args.compare_a and args.compare_b:
        if args.label_a == args.label_b:
            raise ValueError("--label-a and --label-b must be distinct")
        input_specs.append((str(args.label_a), Path(args.compare_a)))
        input_specs.append((str(args.label_b), Path(args.compare_b)))
        compare_pair = (str(args.label_a), str(args.label_b))
    if args.inputs:
        for idx, raw_p in enumerate(args.inputs):
            p = Path(raw_p)
            base_label = p.parent.name or p.stem or f"run_{idx}"
            existing = {lbl for lbl, _ in input_specs}
            label = base_label if base_label not in existing else f"{base_label}_{idx}"
            input_specs.append((label, p))
    if not input_specs:
        raise ValueError("specify --inputs PATH... or --compare-a PATH --compare-b PATH")

    cache_path = Path(args.cache_jsonl) if args.cache_jsonl else Path(args.out_dir) / "blind_judge_cache.jsonl"
    return run_blind_judge(
        input_specs=input_specs,
        out_dir=Path(args.out_dir),
        compare_pair=compare_pair,
        tasks_filter=args.tasks,
        cells_filter=args.cells,
        cache_jsonl=cache_path,
        judge_model=str(args.model),
        fallback_model=args.fallback_model,
        api_url=str(args.api_url),
        enable_thinking=bool(args.enable_thinking),
        reasoning_effort=str(args.reasoning_effort),
        top_level_reasoning_effort=bool(args.top_level_reasoning_effort),
        max_tokens=args.max_tokens,
        fallback_explicit=(args.fallback_model is not None),
        batch_size=int(args.batch_size),
        max_rpm=float(args.max_rpm),
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        timeout=float(args.timeout),
        max_retries=int(args.max_retries),
        backend=str(args.backend),
        devin_bin=str(args.devin_bin),
        devin_max_turns=int(args.devin_max_turns),
        devin_cwd=args.devin_cwd,
        devin_permission_mode=str(args.devin_permission_mode),
    )


if __name__ == "__main__":
    main()
