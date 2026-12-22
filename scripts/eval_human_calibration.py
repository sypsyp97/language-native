#!/usr/bin/env python3
"""Double-Blind Human Evaluation Packet Exporter & Dual-Judge Calibration Scorer.

Pure stdlib CLI with two subcommands:
  - export: builds strictly blind human-evaluation packets (JSON + CSV) and a sealed answer key
    from audited non-sel blind-judge item JSONLs across modalities.
  - score: validates completed single- or multi-rater human forms against the sealed key and
    computes BW vs SH Wilson 95% CIs, exact paired McNemar / Fisher p-values, Human vs dual
    LLM judge calibration (QWK, Cohen's kappa, exact agreement, Spearman rho, FN/FP at >=1,
    direction-flip audit), per-rater and median calibration, and multi-rater Fleiss' kappa,
    Krippendorff's alpha (ordinal / nominal / >=1), and pairwise QWK.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import tempfile
from typing import Any, Sequence

JUDGE_FAMILIES: tuple[str, ...] = ("glm", "deepseek")
VALID_SCORES: tuple[int, ...] = (0, 1, 2)
BW_CELL_ALIASES: frozenset[str] = frozenset({"bures_wasserstein", "bw", "matched", "aligned"})
SH_CELL_ALIASES: frozenset[str] = frozenset({"shuffled", "shuffled_bw", "sh", "mismatched"})
BLIND_CSV_COLUMNS: tuple[str, ...] = (
    "blind_id",
    "domain_label",
    "references",
    "prediction",
    "human_score",
    "notes",
)
SCORING_RUBRIC: dict[str, str] = {
    "0": "Unrelated, largely hallucinated, generic filler that ignores the media, refusal, or empty.",
    "1": "Partially grounded (captures a real core element or gist, but misses key details or adds minor unverified claims).",
    "2": "Accurate semantic match to key objects, actions, sounds, or counts in the references without major hallucination.",
}
WILSON_Z_95: float = 1.959963984540054

_DOMAIN_LABEL_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "deepseek",
    "glm",
    "nemotron",
    "bures",
    "wasserstein",
    "shuffled",
    "mismatched",
    "matched",
    "aligned",
    "ov2",
    "dinov3",
    "d3l",
    "dasheng",
    "vjepa",
    "qwen",
    "llama",
    "olmo",
    "smollm",
    "flung",
    "llada",
    "inkling",
    "chronos",
    "k2",
    "radiov3",
    "tipsv2",
    "siglip",
    "pe_spatial",
    "zimage",
    "flux",
    "284b",
    "27b",
    "nsd",
    "subj05",
)
_DOMAIN_LABEL_FORBIDDEN_WORDS_RE = re.compile(r"(?:^|[^a-z0-9])(?:bw|sh)(?:$|[^a-z0-9])", re.IGNORECASE)


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant forbidden: {token!r}")


def _parse_strict_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float forbidden: {token!r}")
    return val


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key forbidden: {k!r}")
        out[k] = v
    return out


def loads_strict_json(raw_text: str, *, context: str = "<string>") -> Any:
    """Parse strict RFC-8259 JSON, rejecting NaN/Infinity, overflowing floats, and duplicate keys."""
    try:
        return json.loads(
            raw_text,
            parse_constant=_reject_non_finite_constant,
            parse_float=_parse_strict_float,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except ValueError as exc:
        raise ValueError(f"strict JSON parse failed ({context}): {exc}") from exc


def load_strict_json(path: Path) -> Any:
    return loads_strict_json(path.read_text(encoding="utf-8"), context=str(path))


def _atomic_write_batch(files: Sequence[tuple[Path, str]]) -> None:
    """Stage and fsync all files to temp paths before replacing any target path."""
    staged: list[tuple[Path, Path]] = []
    try:
        for target, _ in files:
            if target.exists() and target.is_dir():
                raise IsADirectoryError(f"output target is a directory: {target}")
        for target, text in files:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{target.name}.",
                suffix=".tmp",
                dir=str(target.parent),
            )
            tmp_path = Path(tmp_name)
            staged.append((tmp_path, target))
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
        for tmp_path, target in staged:
            os.replace(tmp_path, target)
    except Exception:
        for tmp_path, _ in staged:
            if tmp_path.exists():
                tmp_path.unlink()
        raise


def _dumps_strict_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_no_sel_split(obj: Any, *, context: str) -> None:
    """Recursively reject any nested dict/list containing split=='sel'."""
    if isinstance(obj, dict):
        split_val = obj.get("split")
        if isinstance(split_val, str) and split_val.strip().lower() == "sel":
            raise ValueError(f"sealed split=='sel' forbidden ({context})")
        for key, val in obj.items():
            _check_no_sel_split(val, context=f"{context}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, val in enumerate(obj):
            _check_no_sel_split(val, context=f"{context}[{idx}]")


def _validate_blind_domain_label(domain_label: str, *, stratum: str, arm: str) -> None:
    """Fail closed if domain_label leaks stratum/arm, judge names, condition tokens, or model/dataset tags."""
    low = domain_label.lower()
    if len(stratum) >= 2 and stratum.lower() in low:
        raise ValueError(f"domain_label {domain_label!r} leaks stratum name {stratum!r}")
    if len(arm) >= 2 and arm.lower() in low:
        raise ValueError(f"domain_label {domain_label!r} leaks arm name {arm!r}")
    for tok in _DOMAIN_LABEL_FORBIDDEN_SUBSTRINGS:
        if tok in low:
            raise ValueError(f"domain_label {domain_label!r} leaks forbidden token {tok!r}")
    if _DOMAIN_LABEL_FORBIDDEN_WORDS_RE.search(domain_label):
        raise ValueError(f"domain_label {domain_label!r} leaks condition token (BW/SH)")


def _is_exact_score(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val in VALID_SCORES


def _parse_human_score(val: Any, *, context: str, allow_str: bool) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"invalid human_score {val!r} ({context})")
    if isinstance(val, int):
        if val not in VALID_SCORES:
            raise ValueError(f"human_score out of {{0,1,2}}: {val!r} ({context})")
        return val
    if allow_str and isinstance(val, str):
        s = val.strip()
        if s not in ("0", "1", "2"):
            raise ValueError(f"invalid human_score string {val!r} ({context})")
        return int(s)
    raise ValueError(f"invalid human_score type {type(val).__name__}: {val!r} ({context})")


def _normalize_refs(raw_refs: Any, *, context: str) -> list[str]:
    if isinstance(raw_refs, list):
        if not raw_refs:
            raise ValueError(f"empty refs list ({context})")
        out: list[str] = []
        for idx, elem in enumerate(raw_refs):
            if not isinstance(elem, str) or not elem.strip():
                raise ValueError(
                    f"invalid non-string or empty ref element at refs[{idx}]: {elem!r} ({context})"
                )
            out.append(elem)
        return out
    if isinstance(raw_refs, str) and raw_refs.strip():
        return [raw_refs]
    raise ValueError(f"missing or invalid refs ({context})")


def _normalize_condition(
    cell: str,
    *,
    bw_cell: str | None = None,
    sh_cell: str | None = None,
) -> str | None:
    base = cell.rsplit("/", 1)[-1].strip()
    if bw_cell is not None and base == bw_cell:
        return "BW"
    if sh_cell is not None and base == sh_cell:
        return "SH"
    if bw_cell is None and base in BW_CELL_ALIASES:
        return "BW"
    if sh_cell is None and base in SH_CELL_ALIASES:
        return "SH"
    return None


def _load_strata_config(strata_json: Path) -> list[dict[str, Any]]:
    raw = load_strict_json(strata_json)
    _check_no_sel_split(raw, context=str(strata_json))
    if isinstance(raw, dict):
        if "strata" not in raw or not isinstance(raw["strata"], list):
            raise ValueError(f"strata config dict must contain list key 'strata': {strata_json}")
        strata = raw["strata"]
    elif isinstance(raw, list):
        strata = raw
    else:
        raise ValueError(f"strata config must be a JSON list or dict with 'strata': {strata_json}")
    if not strata:
        raise ValueError(f"strata config is empty: {strata_json}")
    return strata


def _resolve_stratum_quotas(strata: Sequence[dict[str, Any]], n_total: int | None) -> list[int]:
    explicit: dict[int, int] = {}
    unspecified: list[int] = []
    for idx, spec in enumerate(strata):
        if "n_items" in spec and spec["n_items"] is not None:
            ni = spec["n_items"]
            if not isinstance(ni, int) or isinstance(ni, bool) or ni < 2 or ni % 2 != 0:
                raise ValueError(
                    f"stratum {spec.get('stratum')!r}: n_items must be an even integer >= 2, got {ni!r}"
                )
            explicit[idx] = ni
        else:
            unspecified.append(idx)

    quotas = [0] * len(strata)
    for idx, ni in explicit.items():
        quotas[idx] = ni

    if not unspecified:
        total_explicit = sum(explicit.values())
        if n_total is not None:
            if not isinstance(n_total, int) or isinstance(n_total, bool) or n_total < 2 or n_total % 2 != 0:
                raise ValueError(f"n_total must be a positive even integer >= 2, got {n_total!r}")
            if total_explicit != n_total:
                raise ValueError(
                    f"explicit stratum n_items sum ({total_explicit}) != --n-total ({n_total})"
                )
        return quotas

    eff_n_total = 200 if n_total is None else n_total
    if not isinstance(eff_n_total, int) or isinstance(eff_n_total, bool) or eff_n_total < 2 or eff_n_total % 2 != 0:
        raise ValueError(f"n_total must be a positive even integer >= 2, got {eff_n_total!r}")

    remaining = eff_n_total - sum(explicit.values())
    if remaining < 2 * len(unspecified) or remaining % 2 != 0:
        raise ValueError(
            f"cannot allocate remaining n_total={remaining} evenly across {len(unspecified)} strata"
        )
    rem_pairs = remaining // 2
    base_pairs = rem_pairs // len(unspecified)
    extra_pairs = rem_pairs % len(unspecified)
    for pos, idx in enumerate(unspecified):
        pairs = base_pairs + (1 if pos < extra_pairs else 0)
        quotas[idx] = 2 * pairs

    return quotas


def _load_judge_jsonl(
    path: Path,
    *,
    stratum_name: str,
    bw_cell: str | None = None,
    sh_cell: str | None = None,
    task_filter: set[str] | None = None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], str]:
    """Load one blind_judge_items.jsonl file, validating strict JSON, non-sel, and unique keys."""
    if not path.is_file():
        raise FileNotFoundError(f"missing judge items file for stratum {stratum_name!r}: {path}")
    file_sha = _sha256_file(path)
    records: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            ctx = f"{path}:{lineno}"
            row = loads_strict_json(stripped, context=ctx)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object ({ctx})")
            _check_no_sel_split(row, context=ctx)

            task = str(row.get("task", ""))
            if task_filter is not None and task not in task_filter:
                continue

            raw_cell = row.get("cell")
            if not isinstance(raw_cell, str) or not raw_cell.strip():
                raise ValueError(f"missing cell field ({ctx})")
            condition = _normalize_condition(raw_cell, bw_cell=bw_cell, sh_cell=sh_cell)
            if condition is None:
                continue

            raw_item_id = row.get("item_id")
            if raw_item_id is None or str(raw_item_id).strip() == "":
                raise ValueError(f"missing item_id ({ctx})")
            item_id = str(raw_item_id)

            score = row.get("score")
            if not _is_exact_score(score):
                raise ValueError(f"invalid score {score!r}; expected exact int in {{0,1,2}} ({ctx})")

            pred = row.get("pred")
            if not isinstance(pred, str):
                raise ValueError(f"missing or non-string pred ({ctx})")
            refs = _normalize_refs(row.get("refs"), context=ctx)

            key = (condition, item_id)
            if key in records:
                raise ValueError(
                    f"duplicate (stratum, condition, item_id) row: ({stratum_name!r}, {condition!r}, {item_id!r}) ({ctx})"
                )
            records[key] = {
                "condition": condition,
                "item_id": item_id,
                "task": task,
                "pred": pred,
                "refs": refs,
                "score": int(score),
            }
    return records, file_sha


def _load_stratum_pool(
    spec: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    """Load and cross-validate all judge files for one stratum."""
    if not isinstance(spec, dict):
        raise ValueError("each stratum entry must be a JSON object")
    stratum_name = str(spec.get("stratum", "")).strip()
    if not stratum_name:
        raise ValueError("stratum entry missing non-empty 'stratum' name")
    arm_name = str(spec.get("arm", stratum_name)).strip()
    domain_label = str(spec.get("domain_label", "")).strip()
    if not domain_label:
        raise ValueError(f"stratum {stratum_name!r} missing non-empty 'domain_label'")
    _validate_blind_domain_label(domain_label, stratum=stratum_name, arm=arm_name)
    _check_no_sel_split(spec, context=f"stratum:{stratum_name}")

    judge_files_raw = spec.get("judge_files")
    if not isinstance(judge_files_raw, dict) or not judge_files_raw:
        raise ValueError(f"stratum {stratum_name!r} must specify non-empty 'judge_files' mapping")

    bw_cell = spec.get("bw_cell")
    sh_cell = spec.get("sh_cell")
    raw_tf = spec.get("task_filter")
    task_filter: set[str] | None = None
    if isinstance(raw_tf, str):
        task_filter = {raw_tf}
    elif isinstance(raw_tf, list):
        task_filter = {str(t) for t in raw_tf}

    loaded_by_fam: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    sources_meta: dict[str, dict[str, str]] = {}
    for fam, raw_path in judge_files_raw.items():
        if fam not in JUDGE_FAMILIES:
            raise ValueError(
                f"stratum {stratum_name!r}: unsupported judge family {fam!r}; expected subset of {JUDGE_FAMILIES}"
            )
        if raw_path is None:
            continue
        p = Path(str(raw_path))
        recs, sha = _load_judge_jsonl(
            p,
            stratum_name=stratum_name,
            bw_cell=str(bw_cell) if bw_cell is not None else None,
            sh_cell=str(sh_cell) if sh_cell is not None else None,
            task_filter=task_filter,
        )
        loaded_by_fam[fam] = recs
        sources_meta[fam] = {"path": str(p), "sha256": sha}

    if not loaded_by_fam:
        raise ValueError(f"stratum {stratum_name!r} has zero configured judge files")

    fams_present = [f for f in JUDGE_FAMILIES if f in loaded_by_fam]
    base_fam = fams_present[0]
    base_keys = set(loaded_by_fam[base_fam].keys())
    if not base_keys:
        raise ValueError(f"stratum {stratum_name!r} has zero BW/SH items in {base_fam}")

    for fam in fams_present[1:]:
        other_keys = set(loaded_by_fam[fam].keys())
        if other_keys != base_keys:
            raise ValueError(
                f"stratum {stratum_name!r}: key mismatch between {base_fam} ({len(base_keys)}) and {fam} ({len(other_keys)})"
            )

    bw_map: dict[str, dict[str, Any]] = {}
    sh_map: dict[str, dict[str, Any]] = {}
    for key in sorted(base_keys):
        condition, item_id = key
        base_row = loaded_by_fam[base_fam][key]
        base_pred = base_row["pred"]
        base_refs = tuple(base_row["refs"])
        for fam in fams_present[1:]:
            other_row = loaded_by_fam[fam][key]
            if other_row["pred"] != base_pred:
                raise ValueError(
                    f"stratum {stratum_name!r}: pred mismatch across judges for ({condition}, {item_id})"
                )
            if tuple(other_row["refs"]) != base_refs:
                raise ValueError(
                    f"stratum {stratum_name!r}: refs mismatch across judges for ({condition}, {item_id})"
                )

        judge_scores: dict[str, int | None] = {
            fam: (loaded_by_fam[fam][key]["score"] if fam in loaded_by_fam else None)
            for fam in JUDGE_FAMILIES
        }
        merged = {
            "stratum": stratum_name,
            "arm": arm_name,
            "domain_label": domain_label,
            "condition": condition,
            "item_id": item_id,
            "task": base_row["task"],
            "pred": base_pred,
            "refs": list(base_row["refs"]),
            "source_sha256": {fam: sources_meta[fam]["sha256"] for fam in fams_present},
            "judge_scores": judge_scores,
        }
        if condition == "BW":
            bw_map[item_id] = merged
        else:
            sh_map[item_id] = merged

    if len(bw_map) != len(sh_map):
        raise ValueError(
            f"stratum {stratum_name!r}: imbalanced BW != SH counts ({len(bw_map)} BW vs {len(sh_map)} SH)"
        )
    return bw_map, sh_map, sources_meta


def export_human_eval_packet(
    *,
    out_dir: Path,
    strata_json: Path,
    n_total: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Export strictly blind human-evaluation packet (JSON + CSV) and sealed answer key."""
    if strata_json is None:
        raise ValueError("--strata-json is required to specify strata and judge item files")
    strata = _load_strata_config(Path(strata_json))
    seen_strata: set[str] = set()
    for spec in strata:
        sname = str(spec.get("stratum", "")).strip()
        if not sname:
            raise ValueError("stratum entry missing 'stratum'")
        if sname in seen_strata:
            raise ValueError(f"duplicate stratum name in config: {sname!r}")
        seen_strata.add(sname)

    quotas = _resolve_stratum_quotas(strata, n_total)
    rng = random.Random(seed)

    selected_records: list[dict[str, Any]] = []
    strata_summary: dict[str, Any] = {}

    for spec, quota in zip(strata, quotas):
        sname = str(spec["stratum"]).strip()
        bw_map, sh_map, sources_meta = _load_stratum_pool(spec)
        k_pairs = quota // 2
        if len(bw_map) < k_pairs or len(sh_map) < k_pairs:
            raise ValueError(
                f"stratum {sname!r}: requested {k_pairs} BW + {k_pairs} SH items, "
                f"but only {len(bw_map)} BW / {len(sh_map)} SH available"
            )

        paired_ids = sorted(set(bw_map.keys()) & set(sh_map.keys()))
        if len(paired_ids) >= k_pairs:
            chosen_paired = rng.sample(paired_ids, k_pairs)
            chosen_bw = [bw_map[i] for i in chosen_paired]
            chosen_sh = [sh_map[i] for i in chosen_paired]
            n_paired_chosen = len(chosen_paired)
        else:
            extra_needed = k_pairs - len(paired_ids)
            unpaired_bw = sorted(set(bw_map.keys()) - set(paired_ids))
            unpaired_sh = sorted(set(sh_map.keys()) - set(paired_ids))
            chosen_bw = [bw_map[i] for i in paired_ids] + [
                bw_map[i] for i in rng.sample(unpaired_bw, extra_needed)
            ]
            chosen_sh = [sh_map[i] for i in paired_ids] + [
                sh_map[i] for i in rng.sample(unpaired_sh, extra_needed)
            ]
            n_paired_chosen = len(paired_ids)

        selected_records.extend(chosen_bw)
        selected_records.extend(chosen_sh)
        strata_summary[sname] = {
            "arm": str(spec.get("arm", sname)).strip(),
            "domain_label": str(spec["domain_label"]).strip(),
            "n_total": int(quota),
            "n_bw": int(k_pairs),
            "n_sh": int(k_pairs),
            "n_paired_item_ids": int(n_paired_chosen),
            "available_judges": [f for f in JUDGE_FAMILIES if f in sources_meta],
            "sources": sources_meta,
        }

    rng.shuffle(selected_records)
    pad_width = max(4, len(str(len(selected_records))))

    digest_payload = {
        "seed": int(seed),
        "items": [
            [
                rec["stratum"],
                rec["condition"],
                rec["item_id"],
                sorted(rec["source_sha256"].items()),
            ]
            for rec in selected_records
        ],
    }
    packet_hex = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()[:8]

    blind_items: list[dict[str, Any]] = []
    key_items: list[dict[str, Any]] = []
    for idx, rec in enumerate(selected_records, start=1):
        blind_id = f"EVAL-{packet_hex}-{idx:0{pad_width}d}"
        blind_items.append(
            {
                "blind_id": blind_id,
                "domain_label": rec["domain_label"],
                "references": list(rec["refs"]),
                "prediction": rec["pred"],
                "human_score": None,
                "notes": "",
            }
        )
        key_items.append(
            {
                "blind_id": blind_id,
                "stratum": rec["stratum"],
                "arm": rec["arm"],
                "domain_label": rec["domain_label"],
                "condition": rec["condition"],
                "item_id": rec["item_id"],
                "task": rec["task"],
                "source_sha256": dict(rec["source_sha256"]),
                "judge_scores": dict(rec["judge_scores"]),
            }
        )

    blind_sheet = {
        "schema_version": "human_eval_blind_sheet_v1",
        "n_items": len(blind_items),
        "scoring_rubric": dict(SCORING_RUBRIC),
        "items": blind_items,
    }
    answer_key = {
        "schema_version": "human_eval_answer_key_v1",
        "seed": int(seed),
        "n_items": len(key_items),
        "strata_summary": strata_summary,
        "items": key_items,
    }

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(BLIND_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for item in blind_items:
        writer.writerow(
            {
                "blind_id": item["blind_id"],
                "domain_label": item["domain_label"],
                "references": " | ".join(item["references"]),
                "prediction": item["prediction"],
                "human_score": "",
                "notes": "",
            }
        )

    out_dir = Path(out_dir)
    blind_json_path = out_dir / "human_eval_blind_sheet.json"
    blind_csv_path = out_dir / "human_eval_form.csv"
    key_json_path = out_dir / "human_eval_key.json"

    _atomic_write_batch(
        [
            (blind_json_path, _dumps_strict_json(blind_sheet)),
            (blind_csv_path, buf.getvalue()),
            (key_json_path, _dumps_strict_json(answer_key)),
        ]
    )

    return {
        "n_items": len(blind_items),
        "n_strata": len(strata_summary),
        "seed": int(seed),
        "blind_json": str(blind_json_path),
        "blind_csv": str(blind_csv_path),
        "key_json": str(key_json_path),
    }


def wilson_ci(k: int, n: int, z: float = WILSON_Z_95) -> dict[str, Any]:
    """Exact Wilson score confidence interval for binomial proportion k/n."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid binomial counts: k={k}, n={n}")
    if n == 0:
        return {"k": 0, "n": 0, "rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return {"k": int(k), "n": int(n), "rate": float(p), "ci_low": float(lo), "ci_high": float(hi)}


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value."""
    if n10 < 0 or n01 < 0:
        raise ValueError(f"discordant counts must be non-negative: n10={n10}, n01={n01}")
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    log_denom = n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
        for i in range(0, k + 1)
    ]
    m = max(log_terms)
    p_one = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return float(min(1.0, 2.0 * p_one))


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact_two_sided_p(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test p-value for 2x2 table [[a, b], [c, d]]."""
    if min(a, b, c, d) < 0:
        raise ValueError(f"2x2 counts must be non-negative: ({a}, {b}, {c}, {d})")
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n == 0:
        return 1.0
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    log_denom = _log_comb(n, c1)

    def _prob(x: int) -> float:
        return math.exp(_log_comb(r1, x) + _log_comb(r2, c1 - x) - log_denom)

    p_obs = _prob(a)
    cutoff = p_obs * (1.0 + 1e-12)
    p_total = sum(p for x in range(lo, hi + 1) if (p := _prob(x)) <= cutoff)
    return float(min(1.0, p_total))


def cohen_kappa_binary(y1: Sequence[int], y2: Sequence[int]) -> dict[str, Any]:
    """Exact binary Cohen's kappa over {0, 1} sequences; returns kappa=None when undefined (n==0 or 1-pe==0)."""
    if len(y1) != len(y2):
        raise ValueError(f"length mismatch: {len(y1)} != {len(y2)}")
    n = len(y1)
    if n == 0:
        return {"n": 0, "po": 0.0, "pe": 0.0, "kappa": None}
    a = sum(1 for u, v in zip(y1, y2) if u == 1 and v == 1)
    b = sum(1 for u, v in zip(y1, y2) if u == 1 and v == 0)
    c = sum(1 for u, v in zip(y1, y2) if u == 0 and v == 1)
    d = sum(1 for u, v in zip(y1, y2) if u == 0 and v == 0)
    po = float(a + d) / float(n)
    pe = float((a + b) * (a + c) + (c + d) * (b + d)) / float(n * n)
    if abs(1.0 - pe) <= 1e-12:
        kappa: float | None = None
    else:
        kappa = float((po - pe) / (1.0 - pe))
    return {"n": int(n), "po": float(po), "pe": float(pe), "kappa": kappa}


def cohen_kappa_ordinal(s1: Sequence[int], s2: Sequence[int], weight: str = "quadratic") -> dict[str, Any]:
    """Exact weighted/unweighted Cohen's kappa on {0, 1, 2}; returns kappa=None when undefined."""
    if len(s1) != len(s2):
        raise ValueError(f"length mismatch: {len(s1)} != {len(s2)}")
    n = len(s1)
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for u, v in zip(s1, s2):
        if not _is_exact_score(u) or not _is_exact_score(v):
            raise ValueError(f"ordinal scores must be exact int in {{0,1,2}}, got ({u!r}, {v!r})")
        cm[u][v] += 1
    if n == 0:
        return {"n": 0, "kappa": None, "exact_agree": 0.0, "cm": cm}
    r_tot = [sum(cm[i]) for i in range(3)]
    c_tot = [sum(cm[i][j] for i in range(3)) for j in range(3)]
    obs_dis = 0.0
    exp_dis = 0.0
    for i in range(3):
        for j in range(3):
            if weight == "quadratic":
                w = ((i - j) ** 2) / 4.0
            elif weight == "linear":
                w = abs(i - j) / 2.0
            elif weight == "unweighted":
                w = 0.0 if i == j else 1.0
            else:
                raise ValueError(f"unsupported weight={weight!r}")
            obs_dis += w * (cm[i][j] / float(n))
            exp_dis += w * (r_tot[i] * c_tot[j]) / float(n * n)
    if exp_dis <= 1e-12:
        kappa: float | None = None
    else:
        kappa = float(1.0 - (obs_dis / exp_dis))
    exact_agree = float(sum(cm[i][i] for i in range(3))) / float(n)
    return {"n": int(n), "kappa": kappa, "exact_agree": float(exact_agree), "cm": cm}


def krippendorff_alpha(
    ratings: Sequence[Sequence[int]],
    metric: str = "ordinal",
) -> float | None:
    """Exact Krippendorff's alpha (ordinal or nominal) over complete ``(M raters, N items)`` ratings.

    Matches the paper's three-rater calibration protocol (Appendix C). Returns ``None`` when
    expected disagreement ``D_e`` is zero (e.g., all ratings identical across all items).
    """
    if metric not in ("ordinal", "nominal"):
        raise ValueError(f"metric must be 'ordinal' or 'nominal', got {metric!r}")
    m = len(ratings)
    if m < 2:
        raise ValueError(f"Krippendorff's alpha requires >= 2 raters, got {m}")
    n_items = len(ratings[0])
    if n_items == 0:
        return None
    for r_idx, row in enumerate(ratings):
        if len(row) != n_items:
            raise ValueError(f"inconsistent item count for rater {r_idx}: {len(row)} != {n_items}")

    values = sorted({int(v) for row in ratings for v in row})
    k = len(values)
    if k <= 1:
        return None
    val_to_idx = {v: i for i, v in enumerate(values)}
    c = [[0.0] * k for _ in range(k)]
    scale = 1.0 / float(m - 1)
    for item_idx in range(n_items):
        col = [val_to_idx[int(ratings[r][item_idx])] for r in range(m)]
        for i in range(m):
            ci = col[i]
            for j in range(m):
                if i != j:
                    c[ci][col[j]] += scale

    n_v = [sum(row) for row in c]
    n_tot = sum(n_v)
    if n_tot <= 1.0:
        return None

    d = [[0.0] * k for _ in range(k)]
    if metric == "nominal":
        for g in range(k):
            for h in range(k):
                if g != h:
                    d[g][h] = 1.0
    else:
        for g in range(k):
            for h in range(k):
                if g != h:
                    lo, hi = (g, h) if g < h else (h, g)
                    span = sum(n_v[lo : hi + 1]) - 0.5 * (n_v[lo] + n_v[hi])
                    d[g][h] = span * span

    do = sum(c[g][h] * d[g][h] for g in range(k) for h in range(k))
    de = sum(n_v[g] * n_v[h] * d[g][h] for g in range(k) for h in range(k)) / (n_tot - 1.0)
    if de <= 1e-12:
        return None
    return float(1.0 - do / de)


def fleiss_kappa(ratings_by_item: Sequence[Sequence[int]], categories: Sequence[int]) -> dict[str, Any]:
    """Exact multi-rater Fleiss' kappa; returns kappa=None when undefined (n==0 or 1-p_e==0)."""
    n_items = len(ratings_by_item)
    if n_items == 0:
        return {"n": 0, "n_raters": 0, "p_bar": 0.0, "p_e": 0.0, "kappa": None}
    n_raters = len(ratings_by_item[0])
    if n_raters < 2:
        raise ValueError(f"Fleiss' kappa requires >= 2 raters, got {n_raters}")
    cat_list = list(categories)
    cat_index = {c: idx for idx, c in enumerate(cat_list)}
    k = len(cat_list)
    col_totals = [0] * k
    p_i_sum = 0.0
    denom_i = float(n_raters * (n_raters - 1))

    for row_idx, row in enumerate(ratings_by_item):
        if len(row) != n_raters:
            raise ValueError(f"inconsistent rater count at item {row_idx}: {len(row)} != {n_raters}")
        counts = [0] * k
        for val in row:
            if val not in cat_index:
                raise ValueError(f"rating {val!r} not in categories {cat_list!r}")
            c_idx = cat_index[val]
            counts[c_idx] += 1
            col_totals[c_idx] += 1
        sum_sq = sum(c * c for c in counts)
        p_i_sum += (float(sum_sq) - float(n_raters)) / denom_i

    p_bar = p_i_sum / float(n_items)
    total_ratings = float(n_items * n_raters)
    p_j = [float(ct) / total_ratings for ct in col_totals]
    p_e = sum(p * p for p in p_j)
    if abs(1.0 - p_e) <= 1e-12:
        kappa: float | None = None
    else:
        kappa = float((p_bar - p_e) / (1.0 - p_e))
    return {
        "n": int(n_items),
        "n_raters": int(n_raters),
        "p_bar": float(p_bar),
        "p_e": float(p_e),
        "kappa": kappa,
    }


def _rank_data(vals: Sequence[float | int]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return ranks


def spearman_rho(xs: Sequence[int | float], ys: Sequence[int | float]) -> float | None:
    """Finite Spearman rank correlation, or None when undefined (n < 2 or zero variance)."""
    n = len(xs)
    if n != len(ys) or n < 2:
        return None
    rx = _rank_data(xs)
    ry = _rank_data(ys)
    mx = sum(rx) / float(n)
    my = sum(ry) / float(n)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-15 or dy <= 1e-15:
        return None
    val = num / (dx * dy)
    if not math.isfinite(val):
        return None
    return float(max(-1.0, min(1.0, val)))


def _sign_label(delta: Fraction) -> str:
    if delta > 0:
        return "positive"
    if delta < 0:
        return "negative"
    return "zero"


def _load_key_json(key_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    raw = load_strict_json(key_path)
    if not isinstance(raw, dict):
        raise ValueError(f"answer key must be a JSON object: {key_path}")
    _check_no_sel_split(raw, context=str(key_path))
    items = raw.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError(f"answer key missing non-empty 'items' list: {key_path}")
    by_id: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(items):
        ctx = f"{key_path}:items[{idx}]"
        if not isinstance(row, dict):
            raise ValueError(f"expected item dict ({ctx})")
        _check_no_sel_split(row, context=ctx)
        bid = row.get("blind_id")
        if not isinstance(bid, str) or not bid.strip():
            raise ValueError(f"missing blind_id ({ctx})")
        if bid in by_id:
            raise ValueError(f"duplicate blind_id in key: {bid!r} ({ctx})")
        cond = row.get("condition")
        if cond not in ("BW", "SH"):
            raise ValueError(f"invalid condition {cond!r} in key ({ctx})")
        jscores_raw = row.get("judge_scores")
        if not isinstance(jscores_raw, dict):
            raise ValueError(f"missing judge_scores dict ({ctx})")
        jscores: dict[str, int | None] = {}
        for fam in JUDGE_FAMILIES:
            val = jscores_raw.get(fam)
            if val is None:
                jscores[fam] = None
            elif _is_exact_score(val):
                jscores[fam] = int(val)
            else:
                raise ValueError(f"invalid judge score for {fam}: {val!r} ({ctx})")
        by_id[bid] = {
            "blind_id": bid,
            "stratum": str(row.get("stratum", "")),
            "arm": str(row.get("arm", "")),
            "domain_label": str(row.get("domain_label", "")),
            "condition": cond,
            "item_id": str(row.get("item_id", "")),
            "task": str(row.get("task", "")),
            "judge_scores": jscores,
        }
    return raw, by_id


def _load_filled_form(form_path: Path, expected_ids: set[str]) -> dict[str, int]:
    """Load one filled CSV or JSON form and validate 100% blind_id coverage and valid {0,1,2} scores."""
    if not form_path.is_file():
        raise FileNotFoundError(f"missing filled form: {form_path}")
    suffix = form_path.suffix.lower()
    scores: dict[str, int] = {}

    if suffix == ".json":
        raw = load_strict_json(form_path)
        _check_no_sel_split(raw, context=str(form_path))
        if isinstance(raw, dict):
            rows = raw.get("items")
            if not isinstance(rows, list):
                raise ValueError(f"JSON filled form dict must contain 'items' list: {form_path}")
        elif isinstance(raw, list):
            rows = raw
        else:
            raise ValueError(f"JSON filled form must be a list or dict with 'items': {form_path}")

        for idx, row in enumerate(rows):
            ctx = f"{form_path}:items[{idx}]"
            if not isinstance(row, dict):
                raise ValueError(f"expected object row ({ctx})")
            _check_no_sel_split(row, context=ctx)
            bid = row.get("blind_id")
            if not isinstance(bid, str) or not bid.strip():
                raise ValueError(f"missing blind_id ({ctx})")
            if bid in scores:
                raise ValueError(f"duplicate blind_id {bid!r} ({ctx})")
            if "human_score" not in row:
                raise ValueError(f"missing human_score for {bid!r} ({ctx})")
            scores[bid] = _parse_human_score(row["human_score"], context=ctx, allow_str=False)
    elif suffix == ".csv":
        with form_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"empty CSV form: {form_path}")
            if len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError(f"duplicate CSV header columns forbidden: {form_path}")
            if "blind_id" not in reader.fieldnames or "human_score" not in reader.fieldnames:
                raise ValueError(
                    f"CSV form must have 'blind_id' and 'human_score' columns: {form_path}"
                )
            for row_num, row in enumerate(reader, start=2):
                ctx = f"{form_path}:{row_num}"
                if None in row:
                    raise ValueError(f"extra unquoted CSV columns forbidden ({ctx})")
                _check_no_sel_split(row, context=ctx)
                bid = (row.get("blind_id") or "").strip()
                if not bid:
                    raise ValueError(f"empty blind_id ({ctx})")
                if bid in scores:
                    raise ValueError(f"duplicate blind_id {bid!r} ({ctx})")
                scores[bid] = _parse_human_score(row.get("human_score"), context=ctx, allow_str=True)
    else:
        raise ValueError(f"unsupported filled form extension {suffix!r} (expected .csv or .json): {form_path}")

    found_ids = set(scores.keys())
    missing = sorted(expected_ids - found_ids)
    extra = sorted(found_ids - expected_ids)
    if missing:
        raise ValueError(
            f"filled form {form_path} missing {len(missing)} blind_id(s), e.g. {missing[:5]}"
        )
    if extra:
        raise ValueError(
            f"filled form {form_path} has {len(extra)} unknown extra blind_id(s), e.g. {extra[:5]}"
        )
    return scores


def _consensus_score(rater_scores: Sequence[int]) -> int:
    """Deterministic consensus score in {0,1,2}: strict plurality if unique, else conservative lower median."""
    if len(rater_scores) == 1:
        return int(rater_scores[0])
    counts = Counter(rater_scores)
    top_count = max(counts.values())
    winners = [s for s, c in counts.items() if c == top_count]
    if len(winners) == 1:
        return int(winners[0])
    ordered = sorted(rater_scores)
    return int(ordered[(len(ordered) - 1) // 2])


def _compute_bw_sh_block(rows: Sequence[tuple[dict[str, Any], int]]) -> dict[str, Any]:
    """Compute BW vs SH >=1 / =2 rates, Wilson 95% CIs, paired McNemar p, and Fisher exact p."""
    bw_scores: list[int] = []
    sh_scores: list[int] = []
    by_pair_key: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)

    for meta, sc in rows:
        cond = meta["condition"]
        pkey = (meta["stratum"], meta["item_id"])
        if cond == "BW":
            bw_scores.append(sc)
            by_pair_key[pkey]["BW"] = sc
        else:
            sh_scores.append(sc)
            by_pair_key[pkey]["SH"] = sc

    n_bw = len(bw_scores)
    n_sh = len(sh_scores)
    k_bw_ge1 = sum(1 for x in bw_scores if x >= 1)
    k_bw_eq2 = sum(1 for x in bw_scores if x == 2)
    k_sh_ge1 = sum(1 for x in sh_scores if x >= 1)
    k_sh_eq2 = sum(1 for x in sh_scores if x == 2)

    bw_ge1 = wilson_ci(k_bw_ge1, n_bw)
    bw_eq2 = wilson_ci(k_bw_eq2, n_bw)
    sh_ge1 = wilson_ci(k_sh_ge1, n_sh)
    sh_eq2 = wilson_ci(k_sh_eq2, n_sh)

    paired = [
        (pair["BW"], pair["SH"])
        for pair in by_pair_key.values()
        if "BW" in pair and "SH" in pair
    ]
    n_paired = len(paired)
    if n_paired > 0:
        n10_ge1 = sum(1 for b, s in paired if b >= 1 and s == 0)
        n01_ge1 = sum(1 for b, s in paired if b == 0 and s >= 1)
        n10_eq2 = sum(1 for b, s in paired if b == 2 and s < 2)
        n01_eq2 = sum(1 for b, s in paired if b < 2 and s == 2)
        mcnemar_ge1_p: float | None = exact_mcnemar_p(n10_ge1, n01_ge1)
        mcnemar_eq2_p: float | None = exact_mcnemar_p(n10_eq2, n01_eq2)
    else:
        mcnemar_ge1_p = None
        mcnemar_eq2_p = None

    fisher_ge1_p = fisher_exact_two_sided_p(k_bw_ge1, n_bw - k_bw_ge1, k_sh_ge1, n_sh - k_sh_ge1)
    fisher_eq2_p = fisher_exact_two_sided_p(k_bw_eq2, n_bw - k_bw_eq2, k_sh_eq2, n_sh - k_sh_eq2)

    return {
        "n_bw": int(n_bw),
        "n_sh": int(n_sh),
        "n_paired_item_ids": int(n_paired),
        "bw_ge1": bw_ge1,
        "bw_eq2": bw_eq2,
        "sh_ge1": sh_ge1,
        "sh_eq2": sh_eq2,
        "delta_ge1": float(bw_ge1["rate"] - sh_ge1["rate"]),
        "delta_eq2": float(bw_eq2["rate"] - sh_eq2["rate"]),
        "mcnemar_ge1_p": mcnemar_ge1_p,
        "mcnemar_eq2_p": mcnemar_eq2_p,
        "fisher_ge1_p": float(fisher_ge1_p),
        "fisher_eq2_p": float(fisher_eq2_p),
    }


def _compute_human_vs_judge(
    ordered_ids: Sequence[str],
    key_by_id: dict[str, dict[str, Any]],
    human_by_id: dict[str, int],
    judge_family: str,
) -> dict[str, Any] | None:
    h_scores: list[int] = []
    j_scores: list[int] = []
    by_stratum: dict[str, list[tuple[str, int, int]]] = defaultdict(list)

    for bid in ordered_ids:
        meta = key_by_id[bid]
        jval = meta["judge_scores"].get(judge_family)
        if jval is None:
            continue
        hval = human_by_id[bid]
        h_scores.append(hval)
        j_scores.append(jval)
        by_stratum[meta["stratum"]].append((meta["condition"], hval, jval))

    n = len(h_scores)
    if n == 0:
        return None

    qw = cohen_kappa_ordinal(h_scores, j_scores, "quadratic")
    uw = cohen_kappa_ordinal(h_scores, j_scores, "unweighted")
    k_ge1 = cohen_kappa_binary([int(x >= 1) for x in h_scores], [int(x >= 1) for x in j_scores])
    k_eq2 = cohen_kappa_binary([int(x == 2) for x in h_scores], [int(x == 2) for x in j_scores])
    rho = spearman_rho(h_scores, j_scores)
    fn_ge1_count = sum(1 for h, j in zip(h_scores, j_scores) if h >= 1 and j == 0)
    fp_ge1_count = sum(1 for h, j in zip(h_scores, j_scores) if h == 0 and j >= 1)

    per_stratum_dir: dict[str, Any] = {}
    flipped_ge1: list[str] = []
    flipped_eq2: list[str] = []
    all_bw_gt_sh_ge1 = True
    all_bw_gt_sh_eq2 = True

    for sname in sorted(by_stratum.keys()):
        srows = by_stratum[sname]
        h_bw = [h for c, h, _ in srows if c == "BW"]
        h_sh = [h for c, h, _ in srows if c == "SH"]
        j_bw = [j for c, _, j in srows if c == "BW"]
        j_sh = [j for c, _, j in srows if c == "SH"]
        if not h_bw or not h_sh:
            continue

        h_d_ge1 = Fraction(sum(1 for x in h_bw if x >= 1), len(h_bw)) - Fraction(
            sum(1 for x in h_sh if x >= 1), len(h_sh)
        )
        j_d_ge1 = Fraction(sum(1 for x in j_bw if x >= 1), len(j_bw)) - Fraction(
            sum(1 for x in j_sh if x >= 1), len(j_sh)
        )
        h_d_eq2 = Fraction(sum(1 for x in h_bw if x == 2), len(h_bw)) - Fraction(
            sum(1 for x in h_sh if x == 2), len(h_sh)
        )
        j_d_eq2 = Fraction(sum(1 for x in j_bw if x == 2), len(j_bw)) - Fraction(
            sum(1 for x in j_sh if x == 2), len(j_sh)
        )

        h_sign_ge1 = _sign_label(h_d_ge1)
        j_sign_ge1 = _sign_label(j_d_ge1)
        h_sign_eq2 = _sign_label(h_d_eq2)
        j_sign_eq2 = _sign_label(j_d_eq2)

        flip_ge1 = h_sign_ge1 != j_sign_ge1
        flip_eq2 = h_sign_eq2 != j_sign_eq2
        if flip_ge1:
            flipped_ge1.append(sname)
        if flip_eq2:
            flipped_eq2.append(sname)

        bw_gt_sh_agree_ge1 = (h_d_ge1 > 0) == (j_d_ge1 > 0)
        bw_gt_sh_agree_eq2 = (h_d_eq2 > 0) == (j_d_eq2 > 0)
        if not bw_gt_sh_agree_ge1:
            all_bw_gt_sh_ge1 = False
        if not bw_gt_sh_agree_eq2:
            all_bw_gt_sh_eq2 = False

        per_stratum_dir[sname] = {
            "human_delta_ge1": float(h_d_ge1),
            "judge_delta_ge1": float(j_d_ge1),
            "human_sign_ge1": h_sign_ge1,
            "judge_sign_ge1": j_sign_ge1,
            "flip_ge1": bool(flip_ge1),
            "bw_gt_sh_agree_ge1": bool(bw_gt_sh_agree_ge1),
            "human_delta_eq2": float(h_d_eq2),
            "judge_delta_eq2": float(j_d_eq2),
            "human_sign_eq2": h_sign_eq2,
            "judge_sign_eq2": j_sign_eq2,
            "flip_eq2": bool(flip_eq2),
            "bw_gt_sh_agree_eq2": bool(bw_gt_sh_agree_eq2),
        }

    return {
        "n": int(n),
        "qwk": qw["kappa"],
        "kappa_ge1": k_ge1["kappa"],
        "kappa_eq2": k_eq2["kappa"],
        "kappa_3way": uw["kappa"],
        "exact_agree": float(qw["exact_agree"]),
        "spearman_rho": rho,
        "fn_ge1_count": int(fn_ge1_count),
        "fp_ge1_count": int(fp_ge1_count),
        "fn_ge1_rate": float(fn_ge1_count) / float(n),
        "fp_ge1_rate": float(fp_ge1_count) / float(n),
        "confusion_matrix_3x3": qw["cm"],
        "direction_flip_check": {
            "n_strata": len(per_stratum_dir),
            "n_flips_ge1": len(flipped_ge1),
            "n_flips_eq2": len(flipped_eq2),
            "flipped_strata_ge1": flipped_ge1,
            "flipped_strata_eq2": flipped_eq2,
            "all_strata_bw_gt_sh_agree_ge1": bool(all_bw_gt_sh_ge1),
            "all_strata_bw_gt_sh_agree_eq2": bool(all_bw_gt_sh_eq2),
            "per_stratum": per_stratum_dir,
        },
    }


def _compute_inter_annotator(
    ordered_ids: Sequence[str],
    rater_maps: Sequence[dict[str, int]],
) -> dict[str, Any] | None:
    n_raters = len(rater_maps)
    if n_raters < 2:
        return None
    rows_3way = [[rm[bid] for rm in rater_maps] for bid in ordered_ids]
    rows_ge1 = [[int(rm[bid] >= 1) for rm in rater_maps] for bid in ordered_ids]
    rows_eq2 = [[int(rm[bid] == 2) for rm in rater_maps] for bid in ordered_ids]

    pairwise: dict[str, Any] = {}
    qwk_vals: list[float] = []
    for i in range(n_raters):
        for j in range(i + 1, n_raters):
            s1 = [rater_maps[i][bid] for bid in ordered_ids]
            s2 = [rater_maps[j][bid] for bid in ordered_ids]
            qw = cohen_kappa_ordinal(s1, s2, "quadratic")
            uw = cohen_kappa_ordinal(s1, s2, "unweighted")
            k_ge1 = cohen_kappa_binary([int(x >= 1) for x in s1], [int(x >= 1) for x in s2])
            k_eq2 = cohen_kappa_binary([int(x == 2) for x in s1], [int(x == 2) for x in s2])
            if qw["kappa"] is not None:
                qwk_vals.append(float(qw["kappa"]))
            pairwise[f"rater_{i}_vs_rater_{j}"] = {
                "n": len(ordered_ids),
                "qwk": qw["kappa"],
                "kappa_ge1": k_ge1["kappa"],
                "kappa_eq2": k_eq2["kappa"],
                "kappa_3way": uw["kappa"],
                "exact_agree": float(qw["exact_agree"]),
            }

    fk_3way = fleiss_kappa(rows_3way, (0, 1, 2))
    fk_ge1 = fleiss_kappa(rows_ge1, (0, 1))
    fk_eq2 = fleiss_kappa(rows_eq2, (0, 1))

    by_rater_3way = [[rm[bid] for bid in ordered_ids] for rm in rater_maps]
    by_rater_ge1 = [[int(rm[bid] >= 1) for bid in ordered_ids] for rm in rater_maps]
    ka_ordinal = krippendorff_alpha(by_rater_3way, metric="ordinal")
    ka_nominal = krippendorff_alpha(by_rater_3way, metric="nominal")
    ka_ge1 = krippendorff_alpha(by_rater_ge1, metric="nominal")

    return {
        "n_raters": int(n_raters),
        "fleiss_kappa_3way": fk_3way["kappa"],
        "fleiss_kappa_ge1": fk_ge1["kappa"],
        "fleiss_kappa_eq2": fk_eq2["kappa"],
        "krippendorff_alpha_ordinal": ka_ordinal,
        "krippendorff_alpha_nominal": ka_nominal,
        "krippendorff_alpha_ge1": ka_ge1,
        "fleiss_details": {
            "3way": fk_3way,
            "ge1": fk_ge1,
            "eq2": fk_eq2,
        },
        "pairwise_qwk": pairwise,
        "mean_pairwise_qwk": float(statistics.mean(qwk_vals)) if qwk_vals else None,
    }


def _fmt_p(val: float | None) -> str:
    if val is None:
        return "n/a"
    if val < 1e-4:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _fmt_ci(block: dict[str, Any]) -> str:
    return f"{block['rate'] * 100:.1f}% [{block['ci_low'] * 100:.1f}, {block['ci_high'] * 100:.1f}]"


def _fmt_opt(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def render_calibration_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Double-Blind Human Evaluation & Dual-Judge Calibration\n")
    lines.append(
        f"- **Items Scored**: `{report['n_items']}` | **Raters**: `{report['n_raters']}`"
    )
    ov = report["overall"]
    lines.append(
        f"- **Overall Human BW vs SH**: `>=1`: {_fmt_ci(ov['bw_ge1'])} vs {_fmt_ci(ov['sh_ge1'])} "
        f"(McNemar p={_fmt_p(ov['mcnemar_ge1_p'])}, Fisher p={_fmt_p(ov['fisher_ge1_p'])}) | "
        f"`=2`: {_fmt_ci(ov['bw_eq2'])} vs {_fmt_ci(ov['sh_eq2'])} "
        f"(McNemar p={_fmt_p(ov['mcnemar_eq2_p'])}, Fisher p={_fmt_p(ov['fisher_eq2_p'])})\n"
    )

    lines.append("## 1. Human Blind Evaluation (Overall & Per-Stratum)\n")
    lines.append(
        "| Stratum | BW/SH | Paired | BW `>=1` (95% CI) | SH `>=1` (95% CI) | BW `=2` (95% CI) | SH `=2` (95% CI) | McNemar `>=1` p | Fisher `>=1` p |"
    )
    lines.append("|---|---:|---:|---|---|---|---|---:|---:|")
    rows_to_show = [("OVERALL", ov)] + [(s, report["per_stratum"][s]) for s in sorted(report["per_stratum"])]
    for label, blk in rows_to_show:
        lines.append(
            f"| `{label}` | {blk['n_bw']}/{blk['n_sh']} | {blk['n_paired_item_ids']} | "
            f"{_fmt_ci(blk['bw_ge1'])} | {_fmt_ci(blk['sh_ge1'])} | "
            f"{_fmt_ci(blk['bw_eq2'])} | {_fmt_ci(blk['sh_eq2'])} | "
            f"{_fmt_p(blk['mcnemar_ge1_p'])} | {_fmt_p(blk['fisher_ge1_p'])} |"
        )

    lines.append("\n## 2. Human vs LLM Judge Family Calibration\n")
    lines.append(
        "| Judge Family | N | QWK | kappa(`>=1`) | kappa(`=2`) | kappa(3-class) | Exact Agree | FN(`>=1`) | FP(`>=1`) | Spearman rho | Dir Flips (`>=1` / `=2`) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for fam in JUDGE_FAMILIES:
        if fam not in report["human_vs_judges"]:
            continue
        jv = report["human_vs_judges"][fam]
        dfc = jv["direction_flip_check"]
        lines.append(
            f"| `{fam}` | {jv['n']} | {_fmt_opt(jv['qwk'])} | {_fmt_opt(jv['kappa_ge1'])} | "
            f"{_fmt_opt(jv['kappa_eq2'])} | {_fmt_opt(jv['kappa_3way'])} | {jv['exact_agree'] * 100:.2f}% | "
            f"{jv['fn_ge1_rate'] * 100:.1f}% | {jv['fp_ge1_rate'] * 100:.1f}% | "
            f"{_fmt_opt(jv['spearman_rho'])} | {dfc['n_flips_ge1']}/{dfc['n_strata']} / {dfc['n_flips_eq2']}/{dfc['n_strata']} |"
        )

    iaa = report.get("inter_annotator")
    if iaa is not None:
        lines.append("\n## 3. Multi-Rater Inter-Annotator Agreement\n")
        lines.append(
            f"- **Raters**: `{iaa['n_raters']}` | **Krippendorff's alpha (ordinal / nominal / `>=1`)**: "
            f"`{_fmt_opt(iaa['krippendorff_alpha_ordinal'])}` / `{_fmt_opt(iaa['krippendorff_alpha_nominal'])}` / "
            f"`{_fmt_opt(iaa['krippendorff_alpha_ge1'])}` | "
            f"**Fleiss' kappa (3-class / `>=1` / `=2`)**: `{_fmt_opt(iaa['fleiss_kappa_3way'])}` / "
            f"`{_fmt_opt(iaa['fleiss_kappa_ge1'])}` / `{_fmt_opt(iaa['fleiss_kappa_eq2'])}` | "
            f"**Mean Pairwise QWK**: `{_fmt_opt(iaa['mean_pairwise_qwk'])}`\n"
        )
        lines.append("| Rater Pair | N | QWK | kappa(`>=1`) | kappa(`=2`) | kappa(3-class) | Exact Agree |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for pair_name, pv in sorted(iaa["pairwise_qwk"].items()):
            lines.append(
                f"| `{pair_name}` | {pv['n']} | {_fmt_opt(pv['qwk'])} | {_fmt_opt(pv['kappa_ge1'])} | "
                f"{_fmt_opt(pv['kappa_eq2'])} | {_fmt_opt(pv['kappa_3way'])} | {pv['exact_agree'] * 100:.2f}% |"
            )

    return "\n".join(lines) + "\n"


def score_human_eval_forms(
    *,
    filled_forms: Sequence[Path],
    key_json: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Validate filled human forms against sealed key and write JSON + Markdown calibration reports."""
    if not filled_forms:
        raise ValueError("at least one --filled-form is required")

    resolved_seen: set[Path] = set()
    for fpath in filled_forms:
        rpath = Path(fpath).resolve()
        if rpath in resolved_seen:
            raise ValueError(f"duplicate --filled-form path forbidden: {fpath}")
        resolved_seen.add(rpath)

    _, key_by_id = _load_key_json(Path(key_json))
    expected_ids = set(key_by_id.keys())
    ordered_ids = sorted(expected_ids)

    rater_maps: list[dict[str, int]] = []
    for fpath in filled_forms:
        rater_maps.append(_load_filled_form(Path(fpath), expected_ids))

    consensus_by_id: dict[str, int] = {
        bid: _consensus_score([rm[bid] for rm in rater_maps]) for bid in ordered_ids
    }

    overall_rows = [(key_by_id[bid], consensus_by_id[bid]) for bid in ordered_ids]
    overall_stats = _compute_bw_sh_block(overall_rows)

    by_stratum_rows: dict[str, list[tuple[dict[str, Any], int]]] = defaultdict(list)
    for meta, sc in overall_rows:
        by_stratum_rows[meta["stratum"]].append((meta, sc))
    per_stratum_stats = {
        sname: _compute_bw_sh_block(srows) for sname, srows in sorted(by_stratum_rows.items())
    }

    human_vs_judges: dict[str, Any] = {}
    for fam in JUDGE_FAMILIES:
        jres = _compute_human_vs_judge(ordered_ids, key_by_id, consensus_by_id, fam)
        if jres is not None:
            human_vs_judges[fam] = jres

    median_by_id: dict[str, int] = {
        bid: int(round(statistics.median([rm[bid] for rm in rater_maps]))) for bid in ordered_ids
    }
    human_median_vs_judges: dict[str, Any] = {}
    for fam in JUDGE_FAMILIES:
        mres = _compute_human_vs_judge(ordered_ids, key_by_id, median_by_id, fam)
        if mres is not None:
            human_median_vs_judges[fam] = mres

    inter_annotator = _compute_inter_annotator(ordered_ids, rater_maps)

    per_rater: list[dict[str, Any]] = []
    for r_idx, (fpath, rmap) in enumerate(zip(filled_forms, rater_maps)):
        r_rows = [(key_by_id[bid], rmap[bid]) for bid in ordered_ids]
        r_vs_judges: dict[str, Any] = {}
        for fam in JUDGE_FAMILIES:
            rj = _compute_human_vs_judge(ordered_ids, key_by_id, rmap, fam)
            if rj is not None:
                r_vs_judges[fam] = rj
        per_rater.append(
            {
                "rater_index": int(r_idx),
                "form_name": Path(fpath).name,
                "overall": _compute_bw_sh_block(r_rows),
                "vs_judges": r_vs_judges,
            }
        )

    report = {
        "schema_version": "human_eval_calibration_v2",
        "n_items": len(ordered_ids),
        "n_raters": len(rater_maps),
        "overall": overall_stats,
        "per_stratum": per_stratum_stats,
        "human_vs_judges": human_vs_judges,
        "human_median_vs_judges": human_median_vs_judges,
        "inter_annotator": inter_annotator,
        "per_rater": per_rater,
    }

    out_dir = Path(out_dir)
    cal_json_path = out_dir / "human_eval_calibration.json"
    cal_md_path = out_dir / "human_eval_calibration.md"
    _atomic_write_batch(
        [
            (cal_json_path, _dumps_strict_json(report)),
            (cal_md_path, render_calibration_markdown(report)),
        ]
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Double-Blind Human Evaluation Packet Exporter & Dual-Judge Calibration Scorer."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_exp = sub.add_parser("export", help="Export strictly blind human-evaluation packet + sealed key.")
    p_exp.add_argument("--out-dir", type=Path, required=True, help="Output directory for blind packet and key.")
    p_exp.add_argument(
        "--strata-json",
        type=Path,
        required=True,
        help="JSON config listing strata, domain labels, and judge_files.",
    )
    p_exp.add_argument(
        "--n-total",
        type=int,
        default=None,
        help="Total items to sample (even, 50%% BW + 50%% SH; defaults to 200 when any stratum omits n_items).",
    )
    p_exp.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for sampling and shuffling.")

    p_sc = sub.add_parser("score", help="Score completed human form(s) against sealed key and calibrate judges.")
    p_sc.add_argument(
        "--filled-form",
        type=Path,
        action="extend",
        nargs="+",
        required=True,
        help="One or more filled .csv or .json human-evaluation forms.",
    )
    p_sc.add_argument("--key-json", type=Path, required=True, help="Path to sealed human_eval_key.json.")
    p_sc.add_argument("--out-dir", type=Path, required=True, help="Output directory for calibration JSON + MD.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.subcommand == "export":
        summary = export_human_eval_packet(
            out_dir=args.out_dir,
            strata_json=args.strata_json,
            n_total=args.n_total,
            seed=args.seed,
        )
        print(
            f"EXPORT_OK n_items={summary['n_items']} n_strata={summary['n_strata']} "
            f"seed={summary['seed']} out_dir={args.out_dir}"
        )
        return 0
    if args.subcommand == "score":
        report = score_human_eval_forms(
            filled_forms=args.filled_form,
            key_json=args.key_json,
            out_dir=args.out_dir,
        )
        ov = report["overall"]
        print(
            f"SCORE_OK n_items={report['n_items']} n_raters={report['n_raters']} "
            f"bw_ge1={ov['bw_ge1']['rate']:.4f} sh_ge1={ov['sh_ge1']['rate']:.4f} "
            f"judges={sorted(report['human_vs_judges'].keys())}"
        )
        return 0
    raise ValueError(f"unsupported subcommand: {args.subcommand!r}")


if __name__ == "__main__":
    raise SystemExit(main())
