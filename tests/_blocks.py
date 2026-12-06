"""Test blocks and test declarations, shared by `test_blocks.py`, `test_runner.py` and `test_cli.py`.

These stand in for real blocks, each passed as a registry, so the runner's tests do not move with a block's.
Each block records the calls to its `run` in its class's `calls`, which `reset()` clears.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from wl_xeval.blocks import BlockResult, Figure, Metric, Skip
from wl_xeval.table import Table


class _Spy:
    calls: list

    def run(self, task, settings, past):
        type(self).calls.append((task, settings, past))
        return self.result(task, settings, past)


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Summary(_Spy):
    name = "test_summary"
    version = 2
    needs = frozenset({"trials"})
    calls: list = []

    class Settings(_Settings):
        last_n: int = 50
        correct: tuple[str, ...] = ("correct",)

    metrics = {"n_trials": Metric("trials", "every trial of the task", flaggable=False),
               "percent_correct": Metric("fraction", "correct over every trial", count="n_trials")}

    def result(self, task, settings, past):
        outcomes = task.trials["outcome"]
        correct = np.isin(outcomes, settings.correct)
        return BlockResult(metrics={"n_trials": np.int64(len(outcomes)),
                                    "percent_correct": np.float32(correct.mean()) if len(outcomes) else float("nan")},
                           tables={"by_outcome": Table.from_rows(
                               [{"outcome": key[0], "n": len(rows)} for key, rows in task.trials.groups("outcome")])},
                           notes=("a test block",))


class EyeNeeder(_Spy):
    name = "test_eye"
    version = 1
    needs = frozenset({"trials", "eye_events"})
    calls: list = []
    Settings = _Settings
    metrics = {"n_saccades": Metric("saccades", "offline saccades")}

    def result(self, task, settings, past):
        (detections,) = task.session.eye.detections.values()
        return BlockResult(metrics={"n_saccades": float(len(detections))})


class Crasher(_Spy):
    name = "test_crash"
    version = 1
    needs = frozenset({"trials"})
    calls: list = []
    Settings = _Settings
    metrics = {"ratio": Metric("ratio", "a ratio that cannot be")}

    def result(self, task, settings, past):
        return BlockResult(metrics={"ratio": 1 / 0})


class Skipper(_Spy):
    name = "test_skip"
    version = 1
    needs = frozenset({"trials"})
    calls: list = []
    Settings = _Settings
    metrics = {"value": Metric("count", "a value")}

    def result(self, task, settings, past):
        raise Skip("no staircased trials in this session")


class Extra(_Spy):
    name = "test_extra"
    version = 1
    needs = frozenset({"trials"})
    calls: list = []
    Settings = _Settings
    metrics = {"value": Metric("count", "a value")}

    def result(self, task, settings, past):
        return BlockResult(metrics={"value": 1.0, "surplus": 2.0})


class Missing(_Spy):
    name = "test_missing"
    version = 1
    needs = frozenset({"trials"})
    calls: list = []
    Settings = _Settings
    metrics = {"value": Metric("count", "a value"), "other": Metric("count", "another value")}

    def result(self, task, settings, past):
        return BlockResult(metrics={"value": 1.0})


class Drawer(_Spy):
    name = "test_draw"
    version = 1
    needs = frozenset({"trials"})
    calls: list = []
    Settings = _Settings
    metrics = {"value": Metric("count", "a value")}

    def result(self, task, settings, past):
        return BlockResult(metrics={"value": None},
                           figures=(Figure("outcomes", "Outcomes", "A bar per outcome.", figure="a figure"),))


REGISTRY = {block.name: block for block in (Summary, EyeNeeder, Crasher, Skipper, Extra, Missing, Drawer)}

#: A PNG's bytes, as an injected `render` gives them.
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 64


def render(figure) -> bytes:
    return PNG


def reset() -> None:
    for block in REGISTRY.values():
        block.calls = []


def declare(xtasks_root: Path, task: str, *blocks: str, extra: str = "") -> Path:
    """`tasks/<task>/analysis.toml` under `xtasks_root`, using `blocks` (each `name` or
    `name:when`), with `extra` TOML appended."""
    text = f'format = 1\ntask = "{task}"\ntitle = "A test"\ndesigned_by = ["a builder"]\n'
    if not blocks:
        text += "blocks = []\n"
    for block in blocks:
        name, _, when_ = block.partition(":")
        text += f'\n[[blocks]]\nname = "{name}"\n' + (f'when = "{when_}"\n' if when_ else "")
    text += extra
    path = xtasks_root / "tasks" / task / "analysis.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
