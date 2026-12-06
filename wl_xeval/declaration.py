"""A task's analysis declaration: `tasks/<task name>/analysis.toml` in wl-xtasks, beside its configs.

The format is the plan's "The declaration" (format 1). A declaration names the blocks a task's
sessions are analyzed with, each block's settings and when it runs, the expectations a session is
held to with the basis of each, and the flag settings. It is TOML, read with `tomllib`, validated by
the pydantic models below (`extra="forbid"`: a key the format does not have is refused, never
ignored), then held to `check`. `load` raises `DeclarationError` with one line per problem, each
starting with the field it is about, and every problem is reported at once.

**When a block runs** (wl-xonline's ask XE1). `BlockUse.when` is `"offline"` (the default: after
wl-preproc, by wl-xeval's runner), `"online"` (live, by wl-xonline, during the session) or `"both"`.
A live line carries the trial's record and nothing else, so a block run `online` or `both` may need
`"trials"` only; `check` refuses one that needs more. `when` is content, so it moves the version.

**No library, no citation check** (XE6). `library_keys=None` skips the one check that a basis's
citation keys are in wl-xcon's library, and runs every other, the basis's form included: a live PC
holds no `library.bib`, and wl-xtasks' CI runs the full check. The argument has no default, so the
skip is written by whoever asks for it.

**The registry** is `blocks.BLOCKS`, read when `check` runs with `registry` None. Only these fields of a block
class are read: `needs`, `Settings` (a pydantic model) and `metrics` (each with `unit` and
`flaggable`), and `use_problems` when a block has it: the lines a use of the block is refused for,
given its settings, the declaration and the blocks it uses (`history`'s series name metrics of
those blocks), each written under `blocks[i].settings.`.

**The version** is `"sha256:"` and the hex digest of the canonical JSON (sorted keys, no
whitespace) of the declaration's content: `format`, `task`, `flags`, `blocks` and `expectations`,
each expectation's `note` left out. Identity and authorship out, content in, as wl-xcon versions a
config (its paradigms design, section 5.3): a threshold, a setting, a basis or a `when` moves it; the
title, `designed_by`, a note or a comment does not. Defaults are written out before hashing, so a
value written as its default hashes as the default left unwritten.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from wl_xeval.session import NAME_MAX, NAME_MIN, NAME_RULE, is_name

__all__ = ["DECLARATION_FILE", "FORMAT", "NAME_RULE", "NAME_MIN", "NAME_MAX", "WHEN", "LIVE_NEEDS", "NEURAL_NEEDS",
           "FlagSettings", "BlockUse", "Expectation", "Declaration", "Loaded", "Basis", "DeclarationError",
           "declaration_path", "load", "check", "version_of", "parse_basis"]

#: The file's name, in the task's own folder of wl-xtasks' `tasks/`.
DECLARATION_FILE = "analysis.toml"
#: The format this module reads.
FORMAT = 1
#: When a block may run: live during the session, after wl-preproc, or both.
WHEN = ("online", "offline", "both")
#: What a live source carries (XE1): the trial's record line, and nothing else yet.
LIVE_NEEDS = frozenset({"trials"})
#: A block needing any of these gives neural metrics, which the PI's rule (2026-12-06) compares only
#: with the same animal in the same brain area, per insertion (wl-preproc's P5 answer, its `d0c19d1`).
#: The past reports carry no area until the neural blocks exist (the plan's phase 2, Task N1, waiting
#: on wl-preproc's P4), so `check` refuses watching such a metric: the refusal is the task's alone.
NEURAL_NEEDS = frozenset({"units", "rf"})

_RULE_WORDS = f"lowercase words joined by single underscores, {NAME_MIN} to {NAME_MAX} characters"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FlagSettings(_Model):
    """How a session is compared with the animal's recent ones. The defaults are the builder's
    engineering defaults, and a declaration may change any. Which fields a block's own `flags` set
    is its `model_fields_set`, for the flags (T6) to lay over the declaration's."""

    window: int = Field(10, ge=1)          # past sessions compared
    threshold: float = Field(3.0, gt=0)    # robust z
    min_sessions: int = Field(5, ge=1)     # fewer, and nothing is flagged
    watch: tuple[str, ...] = ()            # `<block>.<metric>`, each flaggable


class BlockUse(_Model):
    """One block the task's sessions are analyzed with: its settings over its defaults, its own
    flag settings if any, and when it runs."""

    name: str
    settings: dict[str, Any] = Field(default_factory=dict)
    flags: FlagSettings | None = None
    when: Literal["online", "offline", "both"] = "offline"


class Expectation(_Model):
    """A bound a session's metric is held to, and the basis of the bound."""

    id: str
    metric: str                            # `<block>.<metric>`
    at_least: float | None = None
    at_most: float | None = None
    min_n: int | None = Field(None, ge=1)  # fewer, and the expectation is not evaluable
    basis: str
    note: str = ""


class Declaration(_Model):
    format: Literal[1]
    task: str
    title: str
    designed_by: tuple[str, ...]
    flags: FlagSettings = Field(default_factory=FlagSettings)
    blocks: list[BlockUse]
    expectations: list[Expectation] = Field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class Loaded:
    """A declaration that passed every check, the file it came from, and its version."""

    declaration: Declaration
    path: Path
    version: str


@dataclasses.dataclass(frozen=True)
class Basis:
    """What an expectation rests on: papers by key, the PI's own rule on a date, or an engineering
    default that is not science."""

    kind: Literal["citation", "pi_rule", "engineering"]
    keys: tuple[str, ...] = ()
    date: dt.date | None = None
    text: str = ""


class DeclarationError(Exception):
    """A declaration refused, with one line per problem."""

    def __init__(self, lines: list[str], path: Path | None = None):
        self.lines = list(lines)
        self.path = path
        head = f"{path} is refused:" if path is not None else "the declaration is refused:"
        super().__init__("\n".join([head, *(f"  {line}" for line in self.lines)]))


def declaration_path(xtasks_root: Path, task: str) -> Path:
    """Where `task`'s declaration lives in the wl-xtasks checkout at `xtasks_root`. A name breaking
    the rule raises `ValueError` before any path is built from it."""
    if not is_name(task):
        raise ValueError(f"{task!r} breaks the name rule: {_RULE_WORDS}")
    return Path(xtasks_root) / "tasks" / task / DECLARATION_FILE


def load(path: Path, *, library_keys: frozenset[str] | None,
         registry: Mapping[str, type] | None = None) -> Loaded:
    """The declaration at `path`, read, validated and checked, or `DeclarationError`. Its task must
    be its folder's name. `library_keys=None` skips the citation check and nothing else."""
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise DeclarationError([f"not TOML: {error}"], path) from None
    try:
        declaration = Declaration.model_validate(raw)
    except ValidationError as error:
        raise DeclarationError(_validation_lines(error), path) from None
    lines = check(declaration, library_keys=library_keys, registry=registry)
    if is_name(declaration.task) and declaration.task != path.parent.name:
        lines.insert(0, f"task: {declaration.task!r} is not its folder's name, {path.parent.name!r}")
    if lines:
        raise DeclarationError(lines, path)
    return Loaded(declaration, path, version_of(declaration))


def check(declaration: Declaration, *, library_keys: frozenset[str] | None,
          registry: Mapping[str, type] | None = None) -> list[str]:
    """One line per problem with `declaration`, none when it may be used. Each check refuses only
    what cannot be (the plan's "Checks")."""
    if registry is None:
        from wl_xeval.blocks import BLOCKS

        registry = BLOCKS
    lines = [] if is_name(declaration.task) else [f"task: {declaration.task!r} breaks the name rule: {_RULE_WORDS}"]
    used: dict[str, type] = {}
    for index, use in enumerate(declaration.blocks):
        lines += _block_lines(f"blocks[{index}]", use, used, registry)
    lines += _use_lines(declaration, used)
    lines += _watch_lines("flags", declaration.flags, used)
    for index, use in enumerate(declaration.blocks):
        if use.flags is not None:
            lines += _watch_lines(f"blocks[{index}].flags", use.flags, used)
    ids: set[str] = set()
    for index, expectation in enumerate(declaration.expectations):
        lines += _expectation_lines(f"expectations[{index}]", expectation, used, library_keys)
        if expectation.id in ids:
            lines.append(f"expectations[{index}].id: {expectation.id!r} is used twice")
        ids.add(expectation.id)
    return lines


def version_of(declaration: Declaration) -> str:
    """`"sha256:"` and the digest of the declaration's content, as the module's docstring says."""
    content = declaration.model_dump(mode="json", include={"format", "task", "flags", "blocks", "expectations"},
                                     exclude={"expectations": {"__all__": {"note"}}})
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_CITATION_KEY = re.compile(r"@([^\s;@\[\]]+)")
_PI_RULE = re.compile(r"pi (\d{4}-\d{2}-\d{2}): (\S.*)", re.DOTALL)
_ENGINEERING = re.compile(r"engineering: (\S.*)", re.DOTALL)


def parse_basis(text: str) -> Basis:
    """`text` as one of the three forms of a basis: `"[@key]"` (or `"[@a; @b]"`), `"pi YYYY-MM-DD:
    <his words>"` or `"engineering: <why>"`. Any other raises `ValueError`."""
    if text.startswith("[") and text.endswith("]"):
        parts = [_CITATION_KEY.fullmatch(part.strip()) for part in text[1:-1].split(";")]
        if all(parts):
            return Basis("citation", keys=tuple(part[1] for part in parts))
    elif rule := _PI_RULE.fullmatch(text):
        try:
            return Basis("pi_rule", date=dt.date.fromisoformat(rule[1]), text=rule[2])
        except ValueError:
            pass
    elif reason := _ENGINEERING.fullmatch(text):
        return Basis("engineering", text=reason[1])
    raise ValueError(f"{text!r} is in none of the basis forms: '[@key]', 'pi YYYY-MM-DD: <his words>', "
                     "'engineering: <why>'")


def _validation_lines(error: ValidationError) -> list[str]:
    """One line per pydantic error, starting with its field."""
    return [f"{_field(problem['loc'])}: {problem['msg']}" for problem in error.errors()]


def _field(loc: tuple) -> str:
    """A pydantic location as the declaration's reader would write it: `blocks[0].when`."""
    text = ""
    for part in loc:
        text += f"[{part}]" if isinstance(part, int) else f".{part}"
    return text.lstrip(".")


def _block_lines(field: str, use: BlockUse, used: dict[str, type], registry: Mapping[str, type]) -> list[str]:
    """A block's name, settings and `when`; records it in `used` when it is known."""
    if use.name in used:
        return [f"{field}.name: {use.name!r} is used twice"]
    block = registry.get(use.name)
    if block is None:
        return [f"{field}.name: no block is named {use.name!r} (known: {', '.join(sorted(registry)) or 'none'})"]
    used[use.name] = block
    lines = []
    try:
        block.Settings.model_validate(use.settings)
    except ValidationError as error:
        lines += [f"{field}.settings.{line}" for line in _validation_lines(error)]
    if use.when != "offline":
        lines += [f"{field}.when: no live source carries {need} (wl-xonline phase 2)"
                  for need in sorted(block.needs - LIVE_NEEDS)]
    return lines


def _use_lines(declaration: Declaration, used: Mapping[str, type]) -> list[str]:
    """What each block's own `use_problems` says of its use, once the declaration's blocks are
    known; a block whose settings are refused, or that is used twice, is not asked again."""
    lines, asked = [], set()
    for index, use in enumerate(declaration.blocks):
        block = used.get(use.name)
        hook = getattr(block, "use_problems", None)
        if hook is None or use.name in asked:
            continue
        asked.add(use.name)
        try:
            settings = block.Settings.model_validate(use.settings)
        except ValidationError:
            continue
        lines += [f"blocks[{index}].settings.{line}" for line in hook(settings, declaration, used)]
    return lines


def _metric(qualified: str, used: Mapping[str, type]) -> tuple[Any, str | None]:
    """The metric `<block>.<metric>` names among the used blocks, or why it names none."""
    block, dot, name = qualified.partition(".")
    if not dot or not block or not name:
        return None, f"{qualified!r} is not <block>.<metric>"
    if block not in used:
        return None, f"{qualified!r} names {block!r}, a block this declaration does not use"
    metric = used[block].metrics.get(name)
    if metric is None:
        return None, f"{qualified!r}: {block!r} has no metric {name!r}"
    return metric, None


def _watch_lines(field: str, flags: FlagSettings, used: Mapping[str, type]) -> list[str]:
    lines = []
    for index, qualified in enumerate(flags.watch):
        metric, problem = _metric(qualified, used)
        if problem is None and not metric.flaggable:
            problem = f"{qualified!r} is not flaggable"
        elif problem is None and used[qualified.partition(".")[0]].needs & NEURAL_NEEDS:
            problem = (f"{qualified!r} is a neural metric, compared only within one brain area, which the past "
                       "reports do not carry until phase 2")
        if problem is not None:
            lines.append(f"{field}.watch[{index}]: {problem}")
    return lines


def _expectation_lines(field: str, expectation: Expectation, used: Mapping[str, type],
                       library_keys: frozenset[str] | None) -> list[str]:
    lines = []
    metric, problem = _metric(expectation.metric, used)
    if problem is not None:
        lines.append(f"{field}.metric: {problem}")
    bounds = {"at_least": expectation.at_least, "at_most": expectation.at_most}
    if all(value is None for value in bounds.values()):
        lines.append(f"{field}: neither at_least nor at_most is set")
    if metric is not None and metric.unit == "fraction":
        lines += [f"{field}.{name}: {value} is outside a fraction's range, 0 to 1"
                  for name, value in bounds.items() if value is not None and not 0 <= value <= 1]
    try:
        basis = parse_basis(expectation.basis)
    except ValueError as error:
        return [*lines, f"{field}.basis: {error}"]
    if library_keys is not None:
        lines += [f"{field}.basis: no entry {key!r} in the library" for key in basis.keys if key not in library_keys]
    return lines
