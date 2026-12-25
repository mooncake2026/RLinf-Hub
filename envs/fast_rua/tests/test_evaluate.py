# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline checks against the pinned Fast-RUA LIBERO record format."""

import json
from pathlib import Path

import pytest
from fast_rua import evaluate
from fast_rua.inputs import states


def _record(root: Path, seed: int = 35, **updates) -> Path:
    episode = root / f"libero_goal_t0_s{seed}-20261201T000000"
    episode.mkdir()
    result = {
        "bench": "libero",
        "task": "libero_goal_t0",
        "seed": seed,
        "init_state": seed,
        "success": False,
        "verdict": {"success": False},
        "turns": 2,
        "end": "turn_limit",
        "errors": [],
    }
    result.update(updates)
    (episode / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return episode


def test_fixed_split() -> None:
    train = {json.loads(row)["answer"] for row in states().splitlines()}
    pairs = evaluate.held_out()
    assert pairs == evaluate.held_out()
    assert len(set(pairs)) == len(pairs) == 600
    assert {seed for _, seed in pairs} == set(range(35, 50))
    assert {task for task, _ in pairs} == {state.split(":")[0] for state in train}
    assert train.isdisjoint(f"{task}:{seed}" for task, seed in pairs)


def test_training_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    extra = b'{"prompt":"libero_goal_t0:35","answer":"libero_goal_t0:35"}\n'
    monkeypatch.setattr(evaluate, "states", lambda: states() + extra)
    with pytest.raises(ValueError, match="training state"):
        evaluate.held_out()


def test_summary(tmp_path: Path) -> None:
    _record(tmp_path, 35, success=True, verdict={"success": True})
    _record(tmp_path, 36)
    _record(tmp_path, 37, verdict={})
    _record(tmp_path, 38, end="error", errors=["setup"], init_state=None, verdict={})
    assert evaluate.summarize(tmp_path) == {
        "recorded": 4,
        "unrecorded": 596,
        "valid": 2,
        "success": 1,
        "task_failure": 1,
        "missing_verdict": 1,
        "harness_error": 1,
        "success_rate_valid": 0.5,
    }
    assert not list(tmp_path.rglob("requests.jsonl"))


def test_no_valid_results(tmp_path: Path) -> None:
    _record(tmp_path, 35, verdict={"success": False, "failure": "simulator"})
    _record(tmp_path, 36, infrastructure_valid=False)
    _record(tmp_path, 37, end="gateway_error")
    _record(tmp_path, 38, verdict=None)
    summary = evaluate.summarize(tmp_path)
    assert summary["harness_error"] == 3
    assert summary["missing_verdict"] == 1
    assert summary["valid"] == 0
    assert summary["success_rate_valid"] is None


@pytest.mark.parametrize(
    "updates",
    [
        {"seed": 34},
        {"seed": 50},
        {"seed": 35.0},
        {"task": "libero_goal_swap_t0"},
        {"bench": "other"},
        {"init_state": 0},
        {"verdict": {"success": "false"}},
        {"success": True},
    ],
)
def test_invalid_result(tmp_path: Path, updates: dict) -> None:
    _record(tmp_path, **updates)
    with pytest.raises(ValueError):
        evaluate.summarize(tmp_path)


def test_duplicate_result(tmp_path: Path) -> None:
    _record(tmp_path).rename(tmp_path / "retry")
    _record(tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate.summarize(tmp_path)


def test_empty_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="result.json"):
        evaluate.summarize(tmp_path)


def _trace(root: Path) -> Path:
    episode = _record(root)
    requests = episode / "requests.jsonl"
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,AAAA"},
                }
            ],
        }
    ]
    calls = [
        {
            "id": key,
            "type": "function",
            "function": {
                "name": "python",
                "arguments": json.dumps({"code": "robot.look()"}),
            },
        }
        for key in ("one", "two")
    ]
    tools = [{"type": "function", "function": {"name": "python"}}]

    class Gateway:
        lost_s = 0.0

        def body(self, messages, tools):
            return {"model": "fast-rua", "messages": messages, "tools": tools}

        def ask(self, messages, tools, **kwargs):
            return "reply"

    with requests.open("x") as output:
        recorder = evaluate._Recorder(Gateway(), output, "libero_goal_t0", 35)
        assert recorder.ask(messages, tools, deadline=0) == "reply"
        messages[0]["content"] = "[picture removed]"
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call in calls:
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": "seen"}
            )
        messages.append({"role": "user", "content": "next"})
        recorder.ask(messages, tools)
    messages.extend(
        [
            {
                "role": "assistant",
                "content": "done",
                "tool_calls": [
                    {"id": "done", "function": {"name": "finish", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "done", "content": "ok"},
        ]
    )
    (episode / "transcript.json").write_text(json.dumps(messages))
    return episode


def test_replay_preserves_trimmed_history_and_terminal_response(tmp_path):
    folder = _trace(tmp_path)
    first, last = list(evaluate.replay(folder))
    assert first["request"]["messages"][0]["content"][0]["type"] == "image_url"
    assert first["request"]["tools"][0]["function"]["name"] == "python"
    assert [x["tool_call_id"] for x in first["tool_responses"]] == ["one", "two"]
    assert (
        first["assistant"]["tool_calls"][0]["function"]["arguments"]
        == '{"code": "robot.look()"}'
    )
    assert "terminal" not in first
    assert last["request"]["messages"][0]["content"] == "[picture removed]"
    assert last["tool_responses"][0]["content"] == "ok"
    assert last["terminal"] == {
        "end": "turn_limit",
        "outcome": "task_failure",
        "verdict": {"success": False},
    }
    assert list(evaluate.replay(folder, 2)) == [last]


@pytest.mark.parametrize("start", [0, -1, 3])
def test_replay_range(tmp_path, start):
    with pytest.raises(ValueError, match="turn in"):
        list(evaluate.replay(_trace(tmp_path), start))


@pytest.mark.parametrize(
    "case",
    ["gap", "wrong_id", "duplicate", "partial", "history", "task", "missing", "turns"],
)
def test_inconsistent_trace(tmp_path, case):
    folder = _trace(tmp_path)
    path = folder / "requests.jsonl"
    requests = [json.loads(line) for line in path.read_text().splitlines()]
    messages = json.loads((folder / "transcript.json").read_text())
    if case == "gap":
        requests[1]["turn"] = 4
    if case == "wrong_id":
        messages[-1]["tool_call_id"] = "wrong"
    if case == "duplicate":
        messages[1]["tool_calls"][1]["id"] = "one"
    if case == "partial":
        messages.pop()
    if case == "history":
        requests[1]["request"]["messages"][2]["content"] = "wrong"
    if case == "task":
        requests[0]["seed"] = 36
    if case == "missing":
        requests.pop()
    if case == "turns":
        del messages[-2:]
    path.write_text("".join(json.dumps(req) + "\n" for req in requests))
    (folder / "transcript.json").write_text(json.dumps(messages))
    with pytest.raises(ValueError):
        next(evaluate.replay(folder))


def test_unanswered_gateway_request(tmp_path):
    folder = _record(tmp_path, turns=0, end="gateway_error", verdict={})
    (folder / "transcript.json").write_text("[]")
    req = {
        "turn": 1,
        "task": "libero_goal_t0",
        "seed": 35,
        "request": {"messages": [{"role": "user", "content": "go"}]},
    }
    (folder / "requests.jsonl").write_text(json.dumps(req) + "\n")
    [row] = evaluate.replay(folder)
    assert row["assistant"] is None and row["terminal"]["outcome"] == "harness_error"


def test_no_live_training_seed(tmp_path):
    with pytest.raises(ValueError, match="held-out"):
        evaluate.record("libero_goal_t0", 34, tmp_path, [])


@pytest.mark.parametrize(
    ("updates", "error"),
    [
        ({"success": True, "verdict": {"success": True}}, None),
        ({}, None),
        ({"end": "error", "errors": ["setup"]}, "harness_error"),
        ({"verdict": {}}, "missing_verdict"),
    ],
)
def test_record_exit_status(tmp_path, monkeypatch, capsys, updates, error):
    episode = _record(tmp_path, **updates)
    monkeypatch.setattr(evaluate, "record", lambda *args: episode)
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            "record",
            "--task",
            "libero_goal_t0",
            "--seed",
            "35",
            "--out",
            str(tmp_path),
        ],
    )
    if error is None:
        evaluate.main()
    else:
        with pytest.raises(SystemExit) as exc:
            evaluate.main()
        assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out.strip() == str(episode)
    if error:
        assert error in captured.err and str(episode / "result.json") in captured.err
    else:
        assert not captured.err


def test_failed_reply_normalization(tmp_path):
    folder = _trace(tmp_path)
    path = folder / "result.json"
    result = json.loads(path.read_text())
    result.update(end="error", errors=["invalid tool call"])
    path.write_text(json.dumps(result))
    transcript = folder / "transcript.json"
    transcript.write_text(json.dumps(json.loads(transcript.read_text())[:-2]))
    with pytest.raises(ValueError, match="expected 2 replies"):
        list(evaluate.replay(folder))
    log = folder / "events.jsonl"
    log.write_text(
        '{"kind":"reply","turn":1}\n{"kind":"request","status":200}\n{"kind":"error"}\n'
    )
    first, last = list(evaluate.replay(folder))
    assert len(first["tool_responses"]) == 2
    assert last["assistant"] is None
    assert last["terminal"]["outcome"] == "harness_error"
    assert list(evaluate.replay(folder, 2)) == [last]
    # A recorded reply lost from the transcript must still fail.
    log.write_text(
        log.read_text().replace(
            '{"kind":"error"}', '{"kind":"reply","turn":2}\n{"kind":"error"}'
        )
    )
    with pytest.raises(ValueError, match="expected 2 replies"):
        list(evaluate.replay(folder))


@pytest.mark.parametrize(
    "events",
    [
        [],
        [{"kind": "request", "status": 200}, {"kind": "error"}],
        [
            {"kind": "reply", "turn": 1},
            {"kind": "request", "status": 400},
            {"kind": "error"},
        ],
        [{"kind": "reply", "turn": 1}, {"kind": "request", "status": 200}],
    ],
)
def test_incomplete_events_cannot_hide_a_missing_reply(tmp_path, events):
    folder = _trace(tmp_path)
    result = folder / "result.json"
    data = json.loads(result.read_text())
    data.update(end="error", errors=["interrupted"])
    result.write_text(json.dumps(data))
    transcript = folder / "transcript.json"
    transcript.write_text(json.dumps(json.loads(transcript.read_text())[:-2]))
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="expected 2 replies"):
        list(evaluate.replay(folder))
