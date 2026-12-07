"""The block `behavior_summary`: how a task's trials ended, overall, by group and over the session.

**Every trial ends in one of wl-xcon's outcomes**, each in one of six families (`FAMILIES`, written
out from `_FAMILY` in wl-xcon's `wl_xcon/task.py` at `origin/main` `7b70ab8e`; the `paradigms`
branch at `f52868d9` holds the same). An outcome wl-xcon does not name (an older record's
`"error"`) is kept under its own word, in the family `"other"`.

**What counts, as defaults from those families** (the plan's Task 7, the builder's, but for the
PI's rules on `abort`, `no_response` and `catch_break` below; each a setting a declaration may
change):
- a trial is *answered* when the go came and the animal's answer was scored: every outcome of the
  target, distractor and withhold families, with `abort` (it went somewhere that was neither
  target nor distractor), `no_response` (no saccade before the window closed), `target_break` and
  `catch_break` (`ANSWERED`);
- an answered trial is *correct* when it ended `correct` or `correct_reject` (`CORRECT`). An
  outcome named correct that is not answered is not counted, since `percent_correct` is over the
  answered trials.

**Scored as the rig's bar scores it** (wl-xcon `paradigms` at `62edee3b`: `task.staircase_verdict`,
which `scheduler._bar` reads; `RIGHT` and `STAIRCASE_FAILURES` in `wl_xcon/task.py`): its right
answers are `CORRECT`, its failures every other answer of the target, distractor and withhold
families with `no_response`, `target_break` and `abort` (TSK-33, the PI's "wrong target and no
response are failures"). `ANSWERED` is those, with `catch_break`, which the PI rules a failure
where the rig does not yet count it (below). Each rule, in the form of wl-xcon's
`docs/references/decisions.md`:

**An abort counts as wrong.**
- *Decided:* 2026-12-06, the PI, asked again in plain terms after wl-xeval's Task 13 had described
  `abort` wrongly (as looking away before the go): of a saccade after the go that lands on no
  disc, "Count it as wrong". It is an answer, in `answered`, and not correct; its share,
  `share_abort`, is reported too.
- *Where:* `ANSWERED` here, which `outcome_grid` shares, so the two never disagree.
- *Basis:* PI decision. In wl-xcon `abort` is the residual, "the animal went somewhere that was
  neither target nor distractor" (`wl_xcon/task.py`, `Outcome`); in the pop-out it is a look after
  the go that lands on no disc (wl-xtasks' `parts/next_saccade.py`, "astray"). It agrees with the
  rig, whose staircase and bars count it a failure (`STAIRCASE_FAILURES`; TSK-33, TSK-72). Leaving
  the fixation point before the go ends `fixation_break`, which is no answer and is reported as
  `share_fixation_break`.

**No response counts as wrong.**
- *Decided:* 2026-12-07, the PI, answering wl-xeval build 1's final review (I1): the go comes and
  no saccade is made before the window closes; it counts as wrong, as the rig counts it. Until
  then it was left out of the answers here, as "no engagement".
- *Where:* `ANSWERED` here, and so `outcome_grid`; its share, `share_no_response`, is still
  reported beside it.
- *Basis:* PI decision, which is the rig's own rule (`STAIRCASE_FAILURES`, TSK-33).

**A break on a catch trial counts as a failure.**
- *Decided:* 2026-12-07, the PI, answering the same review: on a catch trial (no odd disc, where
  the right answer is to keep fixating) a break is a failure. The rig ignores it today (its
  `staircase_verdict` gives it neither right nor wrong), and the PI says that is the rig's
  mistake: wl-xcon is to be changed to agree, separately. Until it is, this rule and the rig's
  bar differ on `catch_break` alone.
- *Where:* `ANSWERED` here (it was there already), and `n_catch`, whose catches it ends one of.
- *Basis:* PI decision.

**A catch trial is known by its array, or by how it ended** (XE-004, the coordinator's ruling of
2026-12-06): a trial whose array names no target (a `set_size` with a null `target_place`,
`session.ARRAY_COLUMNS`) is a catch however it ended, and so is one that ended `correct_reject`,
`false_alarm` or `catch_break` (`CATCH`, the outcomes only a catch ends in), which is how a catch
without an array, or in a view without the array columns, is known. `n_catch` counts the catches
the animal answered (an outcome in `CATCH` is an answer by its nature), and
`percent_correct_reject` is `correct_reject` over them. Unresolved places (all four array columns
null) are no catch.

**"The last"** are the last `last_n` answered trials by trial number, whatever the table's row
order. The session's bins (`over_session`) are `bin_trials` consecutive trials, answered or not,
by trial number.

**A `by` key is a trial column or a task setting's own name** (the coordinator's ruling,
2026-12-06), resolved by `present_columns`, the key helper every block that groups shares: the
trials' own column, else the setting's `setting_<name>`, else its conditions' constant
(`session.key_column`). **A key found nowhere is left out of the groups, and a note says so**,
rather than failing the block (the PI, 2026-10-11: warn, refuse rarely).

**A group is labeled briefly, never by its whole value** (XE-008; `group_labels`, which every block
that groups shares). A setting whose value is a structure (the pop-out's `odd_color`, a Disc, held as
its JSON text) would otherwise label its group with that whole text. The rule:
- a scalar part of the key is shown as it is (whole numbers without a point, a missing one "none");
- a structure is shown by the fields that tell it apart from the other groups' values at that part
  of the key, and **a color always by a word**: a color-set light by its declared color name
  (`blue`), a gray or a CIE xyY light by its swatch on the sRGB standard, `#rrggbb` (wl-xcon's
  `photometry.srgb_hex`: an 80 cd/m² white, approximate on any panel; a label, not a measurement);
- a label never exceeds `LABEL_BUDGET` characters (cut with "…"), and two groups never share one
  (each of those that would is numbered, "[1]", "[2]").
Each grouped table keeps the key's full value in its key columns and the label beside them, as
`group_label`, so a reader that needs the whole value still has it.

**Importing this module loads no matplotlib** (wl-xonline's ask XE4: `blocks` imports it to
register it): the figures are drawn by functions that import `figures` when they are called.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from wl_xeval.blocks import BlockResult, Figure, Metric
from wl_xeval.session import key_column
from wl_xeval.table import Table, plain

if TYPE_CHECKING:
    from wl_xeval.past import Past
    from wl_xeval.session import TaskSlice

__all__ = ["FAMILIES", "FAMILY_ORDER", "OTHER", "CORRECT", "ANSWERED", "CATCH", "SHARES", "BehaviorSummary",
           "family_of", "outcome_order", "fraction", "counts", "present_columns", "in_trial_order",
           "LABEL_BUDGET", "value_text", "part_labels", "group_labels"]

#: wl-xcon's families, in the order its `Family` enum lists them.
FAMILY_ORDER = ("target", "distractor", "withhold", "no engagement", "breaks", "rig")
#: The family of an outcome wl-xcon does not name.
OTHER = "other"

#: Each of wl-xcon's outcomes and its family, in the order its `Outcome` enum lists them.
FAMILIES: dict[str, str] = {
    "correct": "target", "early_response": "target", "late_response": "target",
    "wrong_target": "distractor", "early_error": "distractor", "late_error": "distractor",
    "correct_reject": "withhold", "false_alarm": "withhold",
    "no_fixation": "no engagement", "no_response": "no engagement", "abort": "no engagement",
    "fixation_break": "breaks", "target_break": "breaks", "catch_break": "breaks", "motion_break": "breaks",
    "blink_break": "breaks",
    "tracker_lost": "rig", "fault": "rig",
}

#: The outcomes that are a right answer (the default of the setting `correct`).
CORRECT: tuple[str, ...] = ("correct", "correct_reject")
#: Every outcome whose answer is scored (the default of the setting `answered`), as the rig's bar
#: scores it: `abort` (the PI's rule of 2026-12-06, "Count it as wrong") and `no_response` (his of
#: 2026-12-07) with them, and `catch_break`, his failure of 2026-12-07 (the module's docstring).
ANSWERED: tuple[str, ...] = (*(outcome for outcome, family in FAMILIES.items()
                               if family in ("target", "distractor", "withhold")),
                             "abort", "no_response", "target_break", "catch_break")
#: The outcomes only a catch trial ends in.
CATCH: tuple[str, ...] = ("correct_reject", "false_alarm", "catch_break")
#: The outcomes whose share of every trial is a metric, `share_<outcome>`.
SHARES: tuple[str, ...] = ("no_fixation", "fixation_break", "wrong_target", "abort", "no_response")

#: The other outcomes' colors in the outcome bars; `correct` takes the lab's one accent, magenta.
_OTHER_COLORS_COUNT = 5
#: The hatches that tell a reused color apart, in turn.
_HATCHES = ("", "////", "....", "xxxx")


def family_of(outcome: object) -> str:
    """`outcome`'s family, `OTHER` when wl-xcon names no such outcome."""
    return FAMILIES.get(outcome, OTHER) if isinstance(outcome, str) else OTHER


def outcome_order(outcomes) -> list[str]:
    """Each distinct outcome once, by family (wl-xcon's order), then as wl-xcon lists them; those it
    does not name last, by their text."""
    known = list(FAMILIES)
    distinct = {str(outcome) for outcome in outcomes}

    def place(outcome: str) -> tuple:
        family = family_of(outcome)
        if family == OTHER:
            return (len(FAMILY_ORDER), 0, outcome)
        return (FAMILY_ORDER.index(family), known.index(outcome), "")

    return sorted(distinct, key=place)


def fraction(numerator: int, denominator: int) -> float | None:
    """`numerator / denominator`, None when there is nothing to divide by."""
    return numerator / denominator if denominator else None


def present_columns(trials: Table, by: Sequence[str], conditions: Mapping[str, Mapping[str, object]]
                    ) -> tuple[Table, tuple[str, ...], tuple[str, ...]]:
    """The shared key helper: `trials` with a column for each `by` key (`session.key_column`: a
    trial column, or a task setting by its own name, held as `setting_<name>`), the keys' column
    names in order, and a note for each key neither the trials nor their conditions hold."""
    found = {name: key_column(trials, name, conditions) for name in by}
    added = {column: values for column, values in (item for item in found.values() if item is not None)
             if not trials.has(column)}
    if added:
        trials = Table({**{name: trials[name] for name in trials.columns}, **added})
    kept = tuple(dict.fromkeys(item[0] for item in found.values() if item is not None))
    notes = tuple(f"by: the trials have no column or setting {name!r}, so it is left out of the groups"
                  for name, item in found.items() if item is None)
    return trials, kept, notes


def in_trial_order(trials: Table) -> Table:
    """The trials sorted by trial number, rows of one number kept in their order."""
    order = np.argsort(np.asarray(trials["trial_id"]), kind="stable")
    return Table({name: trials[name][order] for name in trials.columns})


#: **The most characters a group's label holds** (XE-008), its key's parts together: room for a
#: stage, a count and a color ("Crowd, 6, blue") many times over, and short enough that a figure's
#: tick labels and legend entries stay beside their axes. An engineering default.
LABEL_BUDGET = 32
#: Between a structure's words in its label.
_BETWEEN = " / "
#: What people call a look of a class whose name is not their word (wl-xcon's `task.KIND_WORDS`;
#: the PI, 2026-11-20, "ring" everywhere, not "Annulus").
_KIND_WORDS = {"Annulus": "Ring"}
#: The sRGB standard's primaries (IEC 61966-2-1), its white D65 at `_SRGB_WHITE_CD_M2`, as wl-xcon's
#: `photometry.SRGB` holds them, so a label's swatch is the one the console shows for that light.
_SRGB_PRIMARIES = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))
_D65 = (0.3127, 0.3290)
_SRGB_WHITE_CD_M2 = 80.0


def value_text(value: object) -> str:
    """One value as text: a missing one "none", a whole number without a point, anything else as
    `str` writes it (a structure held as JSON, its whole text)."""
    value = plain(value)
    if value is None:
        return "none"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _structure(value: object) -> dict | list | None:
    """`value` as a structure: a dict or a list, or one held as its JSON text (as a trial column
    holds a setting's object, `session._as_held`); None for any other value."""
    value = plain(value)
    if isinstance(value, str) and value[:1] in ("{", "["):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, (dict, list)) else None


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _srgb_hex(x: float, y: float, luminance: float) -> str | None:
    """**A light of chromaticity (x, y) at `luminance` cd/m² as a swatch on the sRGB standard**,
    `#rrggbb`, computed as wl-xcon's `photometry.srgb_hex` computes it: its weights on the
    standard's primaries, whose full drive is D65 at 80 cd/m², each clipped to [0, 1] and encoded
    by the sRGB curve to 8 bits. None for a chromaticity with no light (y at 0)."""
    if not y > 0.0:
        return None

    def xyz(cx: float, cy: float, big_y: float) -> np.ndarray:
        return np.array([cx * big_y / cy, big_y, (1.0 - cx - cy) * big_y / cy])

    unit = np.column_stack([xyz(px, py, 1.0) for px, py in _SRGB_PRIMARIES])
    primaries = unit * np.linalg.solve(unit, xyz(*_D65, _SRGB_WHITE_CD_M2))
    levels = []
    for weight in np.linalg.solve(primaries, xyz(x, y, luminance)):
        weight = min(max(float(weight), 0.0), 1.0)
        level = 12.92 * weight if weight <= 0.0031308 else 1.055 * weight ** (1.0 / 2.4) - 0.055
        levels.append(min(max(round(level * 255.0), 0), 255))
    return "#" + "".join(f"{level:02x}" for level in levels)


def _color_word(kind: str, fields: Mapping[str, object]) -> str | None:
    """A color's word, as wl-xcon's record writes the color (`{"class": ..., "fields": ...}`): a
    color-set light by its declared color name; a gray, or a CIE xyY light, whose numbers are all
    given, by its sRGB swatch. None for any other color (a cone contrast names no light by itself)
    or one whose numbers are settings. **A gray is known by its one field**, `cd_m2` (wl-xcon's
    `photometry.Gray`, which has no other): its class's name, written here, is a color word that
    matplotlib reads, which `tests/test_skeleton.py` keeps out of this package."""
    if kind == "ColorSetLight" and isinstance(fields.get("color"), str):
        return fields["color"]
    if set(fields) == {"cd_m2"} and _number(fields["cd_m2"]):
        return _srgb_hex(*_D65, float(fields["cd_m2"]))
    if kind == "xyY" and all(_number(fields.get(name)) for name in ("x", "y", "Y")):
        return _srgb_hex(float(fields["x"]), float(fields["y"]), float(fields["Y"]))
    return None


def _leaves(node: object, path: tuple[str, ...], leaves: dict, colors: dict) -> None:
    """Walk a structure as wl-xcon's record writes a declaration: each scalar into `leaves` by its
    path of field names; a class by its kind, at its path with "" added (`_KIND_WORDS`); a setting
    (`P`) as its name; and each color with a word (`_color_word`) into `colors` in its fields'
    place: a color-set light keeps its other fields (fraction, luminance) as leaves, since its
    name alone does not say them; a swatch says all of its light."""
    if isinstance(node, dict):
        kind, fields = node.get("class"), node.get("fields")
        if isinstance(kind, str) and isinstance(fields, dict) and len(node) == 2:
            if kind == "P":
                leaves[path] = fields.get("name")
                return
            word = _color_word(kind, fields)
            if word is None:
                leaves[(*path, "")] = _KIND_WORDS.get(kind, kind)
            else:
                colors[path] = word
                if kind != "ColorSetLight":
                    return
                fields = {name: item for name, item in fields.items() if name != "color"}
            node = fields
        for name, item in node.items():
            _leaves(item, (*path, str(name)), leaves, colors)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _leaves(item, (*path, f"[{index}]"), leaves, colors)
    else:
        leaves[path] = node


def _leaf_text(value: object) -> str:
    """A field's value inside a structure: a number briefly (`g`), anything else as `value_text`."""
    if _number(value) and not float(value).is_integer():
        return f"{value:g}"
    return value_text(value)


def _field_words(paths: Sequence[tuple[str, ...]], leaves: Mapping) -> list[str]:
    """Each field at `paths` as "name value" (a class as its kind alone), named by its last field
    name and its index ("ring[0]"), or by its whole path where two shown fields share that."""
    def short(path: tuple[str, ...]) -> str:
        named = [part for part in path if part]
        last = len(named) - 1
        while last > 0 and named[last].startswith("["):
            last -= 1
        return "".join(named[last:]) if named else ""

    shorts = Counter(short(path) for path in paths)
    words = []
    for path in paths:
        if path[-1:] == ("",):
            words.append(str(leaves[path]))
            continue
        name = short(path) if shorts[short(path)] == 1 else ".".join(part for part in path if part)
        words.append(f"{name} {_leaf_text(leaves[path])}".strip())
    return words


def part_labels(values: Sequence[object]) -> list[str]:
    """**Each of `values`, one part of the groups' keys, as its label among the others**
    (XE-008): a scalar as it is (`value_text`); a structure by its colors' words, then the fields
    whose values differ among the structures here, in their order; one that no field tells apart
    by its kind, else by every field. Not yet cut to `LABEL_BUDGET` (`group_labels` cuts)."""
    walked = []
    for value in values:
        found = _structure(value)
        if found is None:
            walked.append(None)
            continue
        leaves, colors = {}, {}
        _leaves(found, (), leaves, colors)
        walked.append((leaves, colors))
    present = [item[0] for item in walked if item is not None]
    paths = sorted({path for leaves in present for path in leaves})
    # Told apart by type too (1 is not true), and a field one structure lacks differs from any value.
    differ = [path for path in paths
              if len({json.dumps(leaves[path]) if path in leaves else None for leaves in present}) > 1]
    labels = []
    for value, item in zip(values, walked, strict=True):
        if item is None:
            labels.append(value_text(value))
            continue
        leaves, colors = item
        words = [colors[path] for path in sorted(colors)]
        words += _field_words([path for path in differ if path in leaves], leaves)
        if not words:
            kind = [path for path in leaves if path == ("",)]
            words = _field_words(kind or sorted(leaves), leaves) or ["empty"]
        labels.append(_BETWEEN.join(words))
    return labels


def _cut(text: str, budget: int) -> str:
    """`text` within `budget` characters, cut with "…" where it is longer."""
    return text if len(text) <= budget else text[:budget - 1].rstrip() + "…"


#: The fewest characters a part of a key is cut to while another part is longer.
_LEAST_PART = 6


def _joined(parts: Sequence[str], budget: int) -> str:
    """A key's parts joined within `budget`: **the longest part is cut first**, to no fewer than
    `_LEAST_PART` characters, so a long stage name does not push a short color out of its label;
    the whole is cut only where that is not enough. "all trials" for no parts."""
    parts = list(parts)
    while len(", ".join(parts)) > budget:
        longest = max(range(len(parts)), key=lambda place: len(parts[place]))
        if len(parts[longest]) <= _LEAST_PART:
            break
        over = len(", ".join(parts)) - budget
        parts[longest] = _cut(parts[longest], max(len(parts[longest]) - over, _LEAST_PART))
    return _cut(", ".join(parts), budget) if parts else "all trials"


def group_labels(keys: Sequence[tuple]) -> list[str]:
    """**Each group's label, among the groups `keys` names** (XE-008; the module's docstring): its
    key's parts as `part_labels` shows each among the other groups', joined (`_joined`); "all
    trials" for a key of no parts. **Never longer than `LABEL_BUDGET`, and never two alike**: the
    labels that would be alike are numbered in the groups' order ("blue [1]", "blue [2]"), their
    parts cut to keep the number; any still alike then by their places, and failing that every
    label by its place, which no two share."""
    width = max((len(key) for key in keys), default=0)
    columns = [part_labels([key[place] if place < len(key) else None for key in keys]) for place in range(width)]
    parts = [[column[row] for column in columns[:len(key)]] for row, key in enumerate(keys)]
    labels = [_joined(row_parts, LABEL_BUDGET) for row_parts in parts]
    for attempt in range(3):
        repeated = Counter(labels)
        if all(count == 1 for count in repeated.values()):
            break
        numbered: Counter = Counter()
        for row, text in enumerate(list(labels)):
            if repeated[text] > 1 or attempt == 2:
                numbered[text] += 1
                suffix = f" [{numbered[text] if attempt == 0 else row + 1}]"
                labels[row] = _joined(parts[row], LABEL_BUDGET - len(suffix)) + suffix
    return labels


def counts(outcomes: np.ndarray, correct: Sequence[str], answered: Sequence[str]) -> tuple[int, int]:
    """How many of `outcomes` were answered, and how many of those were correct."""
    is_answered = np.isin(outcomes, list(answered))
    return int(is_answered.sum()), int((is_answered & np.isin(outcomes, list(correct))).sum())


def _targetless_arrays(trials: Table) -> np.ndarray:
    """Each trial whose array names no target (a `set_size` and no `target_place`): a catch. False
    throughout where the trials carry no array columns."""
    if not (trials.has("set_size") and trials.has("target_place")):
        return np.zeros(len(trials), dtype=bool)
    return np.array([plain(size) is not None and plain(place) is None
                     for size, place in zip(trials["set_size"], trials["target_place"], strict=True)], dtype=bool)


class BehaviorSummary:
    """How the task's trials ended: percent correct overall and over the last answered trials, the
    share of each way of not answering, correct rejections, and the same by group and over time."""

    name = "behavior_summary"
    #: 2 since `no_response` is an answer, and wrong (the PI, 2026-12-07); 1 left it out.
    version = 2
    needs = frozenset({"trials"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

        #: The answered outcomes that are a right answer.
        correct: tuple[str, ...] = CORRECT
        #: The outcomes whose answer is scored, right or wrong (`ANSWERED`: the rig's bar's, and the PI's).
        answered: tuple[str, ...] = ANSWERED
        #: How many of the last answered trials `percent_correct_last_n` is over.
        last_n: int = Field(default=50, ge=1)
        #: The keys `by_group` and the outcome bars group by: trial columns, or task settings by name.
        by: tuple[str, ...] = ("block_type",)
        #: How many consecutive trials each of `over_session`'s bins holds.
        bin_trials: int = Field(default=50, ge=1)

    metrics = {
        "percent_correct": Metric("fraction", "Correct over the answered trials (settings `correct` and `answered`).",
                                  count="n_answered"),
        "percent_correct_last_n": Metric("fraction", "Correct over the last `last_n` answered trials, by trial "
                                                     "number.", count="n_last"),
        "n_answered": Metric("trials", "The trials whose outcome is one of `answered`.", flaggable=False),
        "n_last": Metric("trials", "The answered trials `percent_correct_last_n` is over: `last_n`, or every "
                                   "answered trial when there are fewer.", flaggable=False),
        "n_trials": Metric("trials", "Every trial of the task's runs that were analyzed."),
        **{f"share_{outcome}": Metric("fraction", f"The trials that ended {outcome}, over every trial.",
                                      count="n_trials") for outcome in SHARES},
        "percent_correct_reject": Metric("fraction", "correct_reject over the answered catch trials (n_catch).",
                                         count="n_catch"),
        "n_catch": Metric("trials", "The answered catch trials: those whose array names no target, answered, and "
                                    "those that ended correct_reject, false_alarm or catch_break.", flaggable=False),
    }

    def run(self, task: TaskSlice, settings: BaseModel, past: Past) -> BlockResult:
        trials = in_trial_order(task.trials)
        outcomes = np.asarray(trials["outcome"], dtype=object)
        n_trials = len(trials)
        n_answered, n_correct = counts(outcomes, settings.correct, settings.answered)
        answered_outcomes = outcomes[np.isin(outcomes, list(settings.answered))]
        last = answered_outcomes[max(0, len(answered_outcomes) - settings.last_n):]
        n_last, last_correct = len(last), int(np.isin(last, list(settings.correct)).sum())
        n_catch = int((np.isin(outcomes, list(CATCH))
                       | (_targetless_arrays(trials) & np.isin(outcomes, list(settings.answered)))).sum())
        rejected = int((outcomes == "correct_reject").sum())
        metrics = {
            "percent_correct": fraction(n_correct, n_answered),
            "percent_correct_last_n": fraction(last_correct, n_last),
            "n_answered": n_answered, "n_last": n_last, "n_trials": n_trials,
            **{f"share_{outcome}": fraction(int((outcomes == outcome).sum()), n_trials) for outcome in SHARES},
            "percent_correct_reject": fraction(rejected, n_catch),
            "n_catch": n_catch,
        }

        order = outcome_order(outcomes)
        by_outcome = Table.from_rows(
            [{"outcome": outcome, "family": family_of(outcome), "n": int((outcomes == outcome).sum()),
              "share": fraction(int((outcomes == outcome).sum()), n_trials)} for outcome in order],
            columns=("outcome", "family", "n", "share"))

        trials, kept, notes = present_columns(trials, settings.by, task.session.conditions)
        groups = trials.groups(kept)
        labels = group_labels([key for key, _ in groups])
        group_rows = []
        for (key, rows), text in zip(groups, labels, strict=True):
            answered, correct = counts(np.asarray(rows["outcome"], dtype=object), settings.correct,
                                        settings.answered)
            group_rows.append({**dict(zip(kept, key, strict=True)), "group_label": text, "n": len(rows),
                               "n_answered": answered, "percent_correct": fraction(correct, answered)})
        by_group = Table.from_rows(group_rows, columns=(*kept, "group_label", "n", "n_answered", "percent_correct"))

        bin_rows = []
        for start in range(0, n_trials, settings.bin_trials):
            chunk = outcomes[start:start + settings.bin_trials]
            answered, correct = counts(chunk, settings.correct, settings.answered)
            bin_rows.append({"bin": len(bin_rows) + 1, "start_trial": int(trials["trial_id"][start]),
                             "n": len(chunk), "n_answered": answered, "percent_correct": fraction(correct, answered)})
        over_session = Table.from_rows(bin_rows, columns=("bin", "start_trial", "n", "n_answered", "percent_correct"))

        numbers = trials["trial_id"]
        first, last = (int(numbers[0]), int(numbers[-1])) if n_trials else (None, None)
        figures = (_outcome_bars(groups, labels, kept, order),
                   _over_session(bin_rows, settings.bin_trials, first, last))
        return BlockResult(metrics=metrics,
                           tables={"by_outcome": by_outcome, "by_group": by_group, "over_session": over_session},
                           figures=figures, notes=notes)


def _style(order: Sequence[str]) -> dict[str, tuple[str, str]]:
    """Each outcome's color and hatch in the bars: `correct` magenta, the rest the lab's other
    series colors in turn, a hatch telling apart each reuse of a color."""
    from wl_xeval.figures import MAGENTA, NAVY, SKY, SLATE, TEAL_ON_PAPER, VIOLET

    others = (NAVY, TEAL_ON_PAPER, VIOLET, SKY, SLATE)
    style, index = {}, 0
    for outcome in order:
        if outcome == "correct":
            style[outcome] = (MAGENTA, "")
            continue
        style[outcome] = (others[index % _OTHER_COLORS_COUNT],
                          _HATCHES[(index // _OTHER_COLORS_COUNT) % len(_HATCHES)])
        index += 1
    return style


def _outcome_bars(groups: list[tuple[tuple, Table]], labels: Sequence[str], kept: tuple[str, ...],
                  order: Sequence[str]) -> Figure:
    """One horizontal bar a group, top to bottom, stacked by outcome, each segment its share of the
    group's trials, the group named by its label (`group_labels`). Horizontal, so a group's label is
    never turned or crowded by its neighbors'."""
    from wl_xeval.figures import PAPER, label, names, new_figure, no_data

    # Tall enough for a bar a group and for the legend's entries, one under the other; with more
    # entries than groups, the bars keep their thickness at the top, beside the legend's first.
    rows_tall = max(len(groups), 0.55 * len(order))
    fig = new_figure(5.2, 1.3 + 0.3 * rows_tall)
    ax = fig.add_subplot()
    by = names(kept) if kept else "the whole task"
    ax.set_title(f"Outcomes by {by}" if kept else "Outcomes")
    if not groups:
        no_data(ax, "no trials")
    else:
        style = _style(order)
        positions = np.arange(len(groups), dtype=float)
        lefts = np.zeros(len(groups))
        for outcome in order:
            shares = np.array([float(np.sum(rows["outcome"] == outcome)) / len(rows) for _, rows in groups])
            color, hatch = style[outcome]
            ax.barh(positions, shares, 0.62, left=lefts, color=color, hatch=hatch or None, edgecolor=PAPER,
                    linewidth=0.4, label=label(outcome))
            lefts += shares
        ax.set_yticks(positions, [f"{text} (n = {len(rows)})" for text, (_, rows) in zip(labels, groups, strict=True)])
        ax.set_ylim(max(len(groups), rows_tall) - 0.4, -0.6)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Share of trials")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.2, borderaxespad=0.0)
    alt = (f"Horizontal stacked bars, one for each group of trials by {by}, each split into the share of its trials "
           f"that ended in each outcome ({', '.join(label(outcome).lower() for outcome in order)}); correct is "
           f"magenta." if groups else
           "No trials, so no bars.")
    return Figure(name="outcomes", title=f"How the trials ended, by {by}" if kept else "How the trials ended",
                  alt=alt, figure=fig)


def _over_session(bins: list[dict], bin_trials: int, first: int | None, last: int | None) -> Figure:
    """Fraction correct in each bin of `bin_trials` trials, at the bin's first trial, across the
    session's trials from `first` to `last`."""
    from matplotlib.ticker import MaxNLocator

    from wl_xeval.figures import NAVY, new_figure, no_data

    fig = new_figure(3.6, 2.6)
    ax = fig.add_subplot()
    ax.set_title(f"Correct, in bins of {bin_trials} trials")
    shown = [row for row in bins if row["percent_correct"] is not None]
    if not shown:
        no_data(ax, "no answered trials" if bins else "no trials")
    else:
        ax.plot([row["start_trial"] for row in shown], [row["percent_correct"] for row in shown], color=NAVY,
                marker="o", clip_on=False)
        pad = max(1.0, 0.03 * (last - first))
        ax.set_xlim(first - pad, last + pad)
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.set_xlabel("Trial (each bin's first)")
        ax.set_ylabel("Fraction correct")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    alt = (f"Fraction correct over the answered trials of each bin of {bin_trials} consecutive trials, plotted at the "
           f"bin's first trial; {len(shown)} of {len(bins)} bins had an answered trial.")
    return Figure(name="over_session", title=f"Fraction correct over the session, in bins of {bin_trials} trials",
                  alt=alt, figure=fig)
