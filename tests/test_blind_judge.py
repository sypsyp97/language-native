import inspect
import json
import re
import runpy
import subprocess
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = "glm-5-3-flash-low"
VERDICT = '{"items":[{"idx":0,"score":2,"refusal":false,"reason":"match"}]}'


HTTP = json.loads((ROOT / "tests/data/cli_reference.json").read_text())["http"]
RUBRIC, USER = [m["content"] for m in HTTP["messages"]]
INSTRUCTION, PAYLOAD = USER.split("\n", 1)


def parse_prompt(directive, prompt, retry=False):
    for sentinel in ("hidden-run", "hidden-cell", "hidden-id"):
        assert sentinel not in prompt
    body = prompt.removeprefix(directive)
    assert directive not in body
    if not retry:
        assert body.lstrip().startswith(RUBRIC)
    body = body.replace(RUBRIC, "", 1)
    match = re.search(r'\{\s*"items"\s*:', body)
    assert match
    start = match.start()
    batch, end = json.JSONDecoder().raw_decode(body, start)
    assert not body[end:].strip()
    extra = body[:start].replace(INSTRUCTION, "").strip()
    if retry:
        assert re.search(
            r"json|format|schema|valid|correct|retry|again|fix|missing|expected|must", extra, re.IGNORECASE
        )
    else:
        assert not extra
    assert batch.keys() == {"items"}
    return batch["items"]


@pytest.fixture
def judge(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("The judge attempted real I/O.")

    config = SimpleNamespace(inject=True)

    def default_run(*args, **kwargs):
        if config.inject:
            forbidden()
        return runner(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", default_run)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setenv("BLABLADOR_API_KEY", "test")
    main = runpy.run_path(str(ROOT / "scripts/eval_blind_judge.py"))["main"]
    namespace = main.__globals__
    original = namespace["run_blind_judge"]
    source = tmp_path / "hidden-run" / "samples.json"
    source.parent.mkdir()
    row = {"item_id": "hidden-id", "pred": "a cat", "refs": ["cat"]}
    source.write_text(json.dumps({"hidden-cell": {"coco_caption": [row]}}))
    calls, requests, replies = [], [], []

    def transport(url, headers, body, timeout):
        requests.append(json.loads(body))
        return {"choices": [{"message": {"content": VERDICT}}]}

    def runner(args, **kwargs):
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            pytest.fail("The runner requires a list of strings.")
        if kwargs.get("shell") or kwargs["capture_output"] is not True or kwargs["text"] is not True:
            pytest.fail("Expected captured text without a shell.")
        if kwargs["timeout"] != 17.5 or "cwd" not in kwargs:
            pytest.fail("Missing cwd or incorrect timeout.")
        if len(args) != 8 or args[:-1] != expected_argv:
            pytest.fail(f"Unexpected command arguments: {args[:-1]}")
        calls.append((args.copy(), kwargs))
        directive = namespace["DEVIN_NO_TOOL_DIRECTIVE"]
        if not directive.strip() or not args[-1].startswith(directive):
            pytest.fail("Every Devin prompt must start with DEVIN_NO_TOOL_DIRECTIVE.")
        if not replies:
            pytest.fail("Unexpected subprocess invocation.")
        return subprocess.CompletedProcess(args, 0, stdout=replies.pop(0), stderr="")

    expected_argv = []

    def inject(**kwargs):
        if kwargs.get("backend") == "devin" and config.inject:
            kwargs["devin_runner"] = runner
        return original(**kwargs, transport_fn=transport, sleep_fn=lambda _: None)

    namespace["run_blind_judge"] = inject

    def invoke(*flags, model=MODEL):
        binary = flags[flags.index("--devin-bin") + 1] if "--devin-bin" in flags else "devin"
        mode = (
            flags[flags.index("--devin-permission-mode") + 1]
            if "--devin-permission-mode" in flags
            else "normal"
        )
        expected_argv[:] = [binary, "--model", model, "--permission-mode", mode, "-p", "--"]
        main(
            [
                "--inputs",
                str(source),
                "--out-dir",
                str(tmp_path),
                "--n-boot",
                "5",
                "--timeout",
                "17.5",
                "--model",
                model,
                *flags,
            ]
        )

    def run(*flags, model=MODEL):
        invoke(*flags, model=model)
        summary = json.loads((tmp_path / "blind_judge_summary.json").read_text())
        lines = (tmp_path / "blind_judge_items.jsonl").read_text().splitlines()
        return summary, [json.loads(line) for line in lines]

    return SimpleNamespace(
        run=run,
        invoke=invoke,
        config=config,
        original=original,
        parse_prompt=lambda *a, **kw: parse_prompt(namespace["DEVIN_NO_TOOL_DIRECTIVE"], *a, **kw),
        parser=namespace["build_arg_parser"](),
        calls=calls,
        requests=requests,
        replies=replies,
        source=source,
    )


def test_runner_signature(judge):
    params = inspect.signature(judge.original).parameters
    assert [name for name in params if "runner" in name] == ["devin_runner"]
    assert params["devin_runner"].default is None


def test_default_runner(judge):
    judge.config.inject = False
    judge.replies.append(VERDICT)
    judge.run("--backend", "devin")
    assert len(judge.calls) == 1 and not judge.requests


def test_backend_defaults(judge):
    args = judge.parser.parse_args(["--out-dir", "."])
    assert args.backend == "http"
    assert args.devin_bin == "devin"
    assert args.devin_max_turns == 6
    assert args.devin_permission_mode == "normal"
    assert args.devin_cwd is None or Path(args.devin_cwd).resolve() == Path.cwd()


@pytest.mark.parametrize(
    "flags",
    [
        ("--backend", "other"),
        ("--devin-max-turns", "0"),
        ("--devin-max-turns", "-1"),
        ("--devin-max-turns", "1.5"),
    ],
)
def test_bad_backend_options(judge, flags, capsys):
    with pytest.raises(SystemExit) as exc:
        judge.run(*flags)
    assert exc.value.code == 2
    assert "unrecognized arguments" not in capsys.readouterr().err


def test_default_http_transport(judge):
    _, (item,) = judge.run()
    assert judge.requests == [HTTP]
    assert item["score"] == 2 and item["reason"] == "match"
    assert not judge.calls


@pytest.mark.parametrize("flags, turns", [((), 6), (("--devin-max-turns", "3"), 3)])
def test_http_summary(judge, flags, turns):
    summary, _ = judge.run(*flags)
    assert summary["n_api_calls"] == 1
    assert summary["n_devin_calls"] == 0
    assert summary["backend"] == "http"
    assert summary["judge_model"] == MODEL
    assert summary["batch_size"] == 50
    assert summary["devin_max_turns"] == turns


def test_devin_argv_prompt_and_summary(judge, tmp_path):
    judge.run()
    judge.replies.append(VERDICT)
    summary, (item,) = judge.run(
        "--backend",
        "devin",
        "--devin-bin",
        "judge binary",
        "--devin-max-turns",
        "3",
        "--devin-cwd",
        str(tmp_path),
        "--devin-permission-mode",
        "plan",
        "--batch-size",
        "50",
    )
    ((argv, options),) = judge.calls
    assert Path(options["cwd"]) == tmp_path
    assert judge.parse_prompt(argv[-1]) == json.loads(PAYLOAD)["items"]
    assert len(judge.requests) == 1
    assert item["score"] == 2 and item["refusal"] is False and item["reason"] == "match"
    assert summary["backend"] == "devin" and summary["judge_model"] == MODEL
    assert summary["batch_size"] == 50 and summary["devin_max_turns"] == 3


@pytest.mark.parametrize("retry", [False, True])
def test_one_process_per_batch(judge, retry):
    rows = [{"item_id": f"hidden-id-{i}", "pred": str(i), "refs": ["cat"]} for i in range(3)]
    judge.source.write_text(json.dumps({"hidden-cell": {"coco_caption": rows}}))
    verdicts = ['{"items":[{"idx":1,"score":1},{"idx":0,"score":2}]}', VERDICT]
    for verdict in verdicts:
        if retry:
            judge.replies.append("invalid")
        judge.replies.append(verdict)
    summary, items = judge.run("--backend", "devin", "--batch-size", "2", "--devin-max-turns", "2")
    assert summary["n_total_records"] == 3 and summary["batch_size"] == 2
    assert len(judge.calls) == (4 if retry else 2) and not judge.requests
    assert summary["n_api_calls"] == 2
    assert summary["n_devin_calls"] == len(judge.calls)
    expected = {}
    for i, verdict in enumerate(verdicts):
        calls = judge.calls[i * (1 + retry) : (i + 1) * (1 + retry)]
        batch = judge.parse_prompt(calls[0][0][-1])
        if retry:
            assert judge.parse_prompt(calls[1][0][-1], retry=True) == batch
        scores = {v["idx"]: v["score"] for v in json.loads(verdict)["items"]}
        assert {entry["idx"] for entry in batch} == scores.keys()
        for entry in batch:
            pred = entry["prediction"]
            assert entry == dict(json.loads(PAYLOAD)["items"][0], idx=entry["idx"], prediction=pred)
            expected[pred] = scores[entry["idx"]]
    assert set(expected) == {"0", "1", "2"}
    assert {item["pred"]: item["score"] for item in items} == expected
    for argv, options in judge.calls:
        assert options["cwd"] is None or Path(options["cwd"]).resolve() == Path.cwd()


@pytest.mark.parametrize("bad", ["invalid", '{"items":[]}', '{"items":[{"idx":0,"score":3}]}'])
def test_devin_retries_invalid_verdict(judge, bad):
    judge.replies.extend([bad, VERDICT])
    summary, (item,) = judge.run("--backend", "devin", "--devin-max-turns", "2")
    assert len(judge.calls) == 2 and not judge.requests
    assert summary["n_api_calls"] == 1
    assert summary["n_devin_calls"] == 2
    for i, (argv, _) in enumerate(judge.calls):
        assert judge.parse_prompt(argv[-1], retry=i > 0) == json.loads(PAYLOAD)["items"]
    assert item["score"] == 2


@pytest.mark.parametrize("limit", [1, 3])
def test_devin_stops_at_turn_limit(judge, limit):
    judge.replies.extend(["invalid"] * limit)
    with pytest.raises(Exception):  # noqa: B017 - The contract leaves the exception type open.
        judge.invoke("--backend", "devin", "--devin-max-turns", str(limit))
    for i, (argv, _) in enumerate(judge.calls):
        assert judge.parse_prompt(argv[-1], retry=i > 0) == json.loads(PAYLOAD)["items"]
    assert len(judge.calls) == limit and not judge.requests
    judge.replies.append(VERDICT)
    _, (item,) = judge.run("--backend", "devin")
    assert item["score"] == 2 and len(judge.calls) == limit + 1


def test_cache_isolated_by_model_and_backend(judge):
    _, (http,) = judge.run()
    judge.replies.extend([VERDICT, VERDICT])
    _, (first,) = judge.run("--backend", "devin")
    _, (second,) = judge.run("--backend", "devin", model="other-model")
    assert len({row["cache_key"] for row in (http, first, second)}) == 3
    judge.run("--backend", "http")
    judge.run("--backend", "devin")
    assert len(judge.requests) == 1 and len(judge.calls) == 2


def test_environment_key_precedence_and_modalities(monkeypatch):
    module = runpy.run_path(str(ROOT / "scripts/eval_blind_judge.py"))
    assert not {"FALLBACK_MODEL", "_canonical_v2_item_id", "bootstrap_mean_ci"}.intersection(module)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    resolve = module["resolve_api_key"]
    monkeypatch.setenv("BLABLADOR_API_KEY", " primary ")
    monkeypatch.setenv("OPENAI_API_KEY", "secondary")
    assert resolve("explicit") == "explicit"
    assert resolve() == "primary"
    url = "https://api.openai.com/v1/chat/completions"
    assert resolve(api_url=url) == "secondary"
    monkeypatch.delenv("BLABLADOR_API_KEY")
    with pytest.raises(RuntimeError, match="BLABLADOR_API_KEY"):
        resolve()
    assert resolve(api_url=url) == "secondary"
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("BLABLADOR_API_KEY", "fallback")
    assert resolve(api_url=url) == "fallback"
    monkeypatch.delenv("BLABLADOR_API_KEY")
    with pytest.raises(RuntimeError):
        resolve()
    for task, expected in [("POPE", "vision"), ("Clotho", "audio"), ("MVBench", "video"),
                           ("NSD", "fmri"), ("M4_daily", "timeseries")]:
        assert module["infer_modality"](task) == expected
