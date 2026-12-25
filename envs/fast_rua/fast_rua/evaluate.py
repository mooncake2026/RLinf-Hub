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

"""Prepare a held-out LIBERO split and audit saved Fast-RUA harness records."""

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from .inputs import states


def held_out() -> list[tuple[str, int]]:
    """Check the recipe's training manifest before reserving trials 35–49."""
    tasks = [
        f"{suite}_t{index}"
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
        for index in range(10)
    ]
    expected = {f"{task}:{seed}" for task in tasks for seed in range(35)}
    for line in states().splitlines():
        row = json.loads(line)
        state = row["answer"]
        if state != row["prompt"] or state not in expected:
            raise ValueError(f"unexpected or duplicate training state {row!r}")
        expected.remove(state)
    if expected:
        raise ValueError(f"missing {len(expected)} training states")
    return [(task, seed) for task in tasks for seed in range(35, 50)]


def _outcome(result: dict) -> str:
    verdict = result.get("verdict")
    if verdict is None:
        verdict = {}
    if not isinstance(verdict, dict):
        raise ValueError("expected an object for verdict")
    if (
        result.get("infrastructure_valid", True) is not True
        or result.get("errors")
        or result.get("end") in ("error", "gateway_error")
        or verdict.get("failure")
    ):
        return "harness_error"
    # The harness writes top-level success=false even when conclude() returned None.
    success = verdict.get("success")
    if success is None:
        return "missing_verdict"
    if type(success) is not bool or result.get("success") is not success:
        raise ValueError("expected matching boolean success in result and verdict")
    if (
        type(result.get("init_state")) is not int
        or result["init_state"] != result["seed"]
    ):
        raise ValueError("expected init_state to match the held-out seed")
    return "success" if success else "task_failure"


def summarize(run: Path) -> dict:
    """Count one result per held-out state in a single harness output directory."""
    remaining = set(held_out())
    counts = Counter()
    for path in sorted(run.glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        task, seed = result["task"], result["seed"]
        if (
            result.get("bench") != "libero"
            or type(seed) is not int
            or (task, seed) not in remaining
        ):
            raise ValueError(f"{path}: unexpected or duplicate state {task}:{seed}")
        remaining.remove((task, seed))
        try:
            outcome = _outcome(result)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        counts[outcome] += 1
    if not counts:
        raise ValueError(f"{run}: expected episode folders containing result.json")
    valid = counts["success"] + counts["task_failure"]
    return {
        "recorded": sum(counts.values()),
        "unrecorded": len(remaining),
        "valid": valid,
        "success": counts["success"],
        "task_failure": counts["task_failure"],
        "missing_verdict": counts["missing_verdict"],
        "harness_error": counts["harness_error"],
        "success_rate_valid": counts["success"] / valid if valid else None,
    }


class _Recorder:
    """Save each logical Chat Completions request before the picture window moves."""

    def __init__(self, gateway, output, task: str, seed: int) -> None:
        self.task, self.seed = task, seed
        self.gateway = gateway
        self.output = output
        self.turn = 0

    @property
    def lost_s(self) -> float:
        return self.gateway.lost_s

    def ask(self, messages: list, tools: list, **kwargs):
        body = self.gateway.body(messages, tools)
        self.turn += 1
        json.dump(
            {"turn": self.turn, "task": self.task, "seed": self.seed, "request": body},
            self.output,
        )
        self.output.write("\n")
        self.output.flush()
        return self.gateway.ask(messages, tools, **kwargs)


def record(task: str, seed: int, out: Path, settings: list[str]) -> Path:
    """Run one held-out episode in the Fast-RUA harness environment."""
    if type(seed) is not int or (task, seed) not in held_out():
        raise ValueError(f"expected a held-out task and seed, got {task}:{seed}")
    from rua_harness.benches.run import ROOT, make_session, settings_for
    from rua_harness.runtime.episode import Episode

    class RecordedEpisode(Episode):
        def _loop(self) -> None:
            gateway = self.gateway
            path = self.rec.dir / "requests.jsonl"
            with path.open("x", encoding="utf-8") as output:
                self.gateway = _Recorder(gateway, output, task, seed)
                try:
                    super()._loop()
                finally:
                    self.gateway = gateway

    config = settings_for("libero", task, str(ROOT / "config/benches.yml"), settings)
    if config.api != "openai" or config.responses or config.script:
        raise ValueError("record requires the OpenAI Chat Completions gateway")
    session = make_session(
        "libero",
        task,
        seed,
        profile="libero",
        python=os.environ["RUA_HARNESS_LIBERO_PYTHON"],
        egl=os.environ.get("RUA_HARNESS_EGL_DEVICE"),
        env_file=os.environ.get("RUA_HARNESS_LIBERO_ENV") or None,
    )
    episode = RecordedEpisode(session, config, out)
    episode.run()
    return episode.rec.dir


def _turns(transcript: list) -> Iterator[tuple[dict, list]]:
    """Associate responses with the normalized assistant calls, including the last turn."""
    assistant = None
    responses = []
    for message in transcript:
        if message["role"] == "assistant":
            if assistant is not None:
                yield assistant, responses
            assistant, responses = message, []
        elif message["role"] == "tool":
            if assistant is None:
                raise ValueError("unexpected tool response before first reply")
            responses.append(message)
    if assistant is not None:
        yield assistant, responses


def _interrupted_reply(path: Path, turns: int) -> bool:
    """Confirm a failure after the last HTTP response but before its reply event."""
    # Episode increments turns before it normalizes tool calls. A malformed
    # final call can leave the last request without a transcript entry.
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    return (
        len(events) >= 2
        and events[-1]["kind"] == "error"
        and events[-2]["kind"] == "request"
        and events[-2]["status"] == 200
        and [e["turn"] for e in events if e["kind"] == "reply"] == list(range(1, turns))
    )


def replay(episode: Path, start: int = 1) -> Iterator[dict]:
    """Yield complete recorded requests from a one-based turn, without running tools."""
    result = json.loads((episode / "result.json").read_text(encoding="utf-8"))
    task, seed = result["task"], result["seed"]
    if (
        result.get("bench") != "libero"
        or type(seed) is not int
        or (task, seed) not in held_out()
    ):
        raise ValueError(f"expected held-out LIBERO episode, got {task}:{seed}")
    outcome = _outcome(result)
    turns = result["turns"]
    transcript = json.loads((episode / "transcript.json").read_text(encoding="utf-8"))
    replies = list(_turns(transcript))
    if type(turns) is not int or turns < 0:
        raise ValueError(f"invalid turn count {turns!r}")
    interrupted = len(replies) != turns
    if interrupted and not (
        turns == len(replies) + 1
        and result["end"] == "error"
        and result.get("errors")
        and _interrupted_reply(episode / "events.jsonl", turns)
    ):
        raise ValueError(f"expected {turns} replies, found {len(replies)}")
    # A failed gateway call is recorded before ask() and has no assistant reply.
    with (episode / "requests.jsonl").open(encoding="utf-8") as stream:
        offsets = []
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            item = json.loads(line)
            index = len(offsets)
            if type(item["turn"]) is not int or item["turn"] != index + 1:
                raise ValueError(f"expected request {index + 1}, got {item['turn']}")
            if (
                item["task"] != task
                or type(item["seed"]) is not int
                or item["seed"] != seed
            ):
                raise ValueError("trace belongs to a different episode")
            messages = item["request"]["messages"]
            history = list(_turns(messages))
            if not messages or history != replies[:index]:
                raise ValueError(f"inconsistent history at turn {index + 1}")
            offsets.append(offset)
        total = len(offsets)
        if total != turns and not (
            not interrupted
            and total == turns + 1
            and result["end"]
            in ("error", "gateway_error", "episode_over", "time_limit")
        ):
            raise ValueError(f"expected {turns} requests, found {total}")
        if not 1 <= start <= total:
            raise ValueError(f"expected a turn in 1..{total}, got {start}")
        for index, (assistant, responses) in enumerate(replies):
            calls = [call["id"] for call in assistant.get("tool_calls", [])]
            ids = [msg["tool_call_id"] for msg in responses]
            if len(set(calls)) != len(calls) or ids != calls[: len(ids)]:
                raise ValueError(f"unmatched tool response at turn {index + 1}")
            if ids != calls and (
                index + 1 < total or result["end"] not in ("error", "episode_over")
            ):
                raise ValueError(f"missing tool response at turn {index + 1}")
        stream.seek(offsets[start - 1])
        for line in stream:
            item = json.loads(line)
            turn = item["turn"]
            assistant, responses = (
                replies[turn - 1] if turn <= len(replies) else (None, [])
            )
            item.update(
                init_state=result.get("init_state"),
                assistant=assistant,
                tool_responses=responses,
            )
            if turn == total:
                item["terminal"] = {
                    "end": result["end"],
                    "verdict": result.get("verdict"),
                    "outcome": outcome,
                }
            yield item


def main() -> None:
    """Print the held-out manifest, record a run, replay turns or summarize outcomes."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("split", help="write task and seed pairs to stdout")
    audit = commands.add_parser("summarize", help="audit one harness --out directory")
    audit.add_argument("run", type=Path)
    run = commands.add_parser("record", help="trace one held-out LIBERO episode")
    run.add_argument("--task", required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    play = commands.add_parser("replay", help="read recorded turns as JSONL")
    play.add_argument("episode", type=Path)
    play.add_argument("--from-turn", type=int, default=1)
    args = parser.parse_args()
    try:
        if args.command == "split":
            for task, seed in held_out():
                sys.stdout.write(json.dumps({"task": task, "seed": seed}) + "\n")
        elif args.command == "record":
            episode = record(args.task, args.seed, args.out, args.set)
            sys.stdout.write(f"{episode}\n")
            # Episode.run() stores setup and gateway exceptions in result.json.
            path = episode / "result.json"
            outcome = _outcome(json.loads(path.read_text(encoding="utf-8")))
            if outcome in ("harness_error", "missing_verdict"):
                parser.exit(1, f"{outcome}: see {path}\n")
        elif args.command == "replay":
            for row in replay(args.episode, args.from_turn):
                sys.stdout.write(json.dumps(row) + "\n")
        else:
            sys.stdout.write(json.dumps(summarize(args.run)) + "\n")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
