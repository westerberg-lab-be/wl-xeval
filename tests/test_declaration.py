"""A task's analysis declaration: where it lives, what it may say, what refuses it, and its version.

The format is the plan's "The declaration". Every test here but the one reading `blocks.BLOCKS`
passes its own registry of two stub blocks: `stub_summary`, which needs trials only, and `stub_timing`,
which needs events too. A declaration fixture is placed at `tasks/<its task>/analysis.toml` under a
temporary wl-xtasks root before it is loaded, as wl-xtasks holds it.

wl-xonline's asks are built here: XE1, `BlockUse.when` (online, offline or both; a live block needs
trials only), and XE6, `library_keys=None` skipping the citation check and nothing else
(wl-xonline's `docs/pending-wl-xeval-amendments.md`).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import tomllib
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from wl_xeval import declaration as d

FIXTURES = Path(__file__).parent / "fixtures" / "declarations"
LIBRARY = frozenset({"levitt1971transformed", "another2000key"})


@dataclasses.dataclass(frozen=True)
class StubMetric:
    """The fields of T4's `Metric` that the checks read."""

    unit: str
    description: str = ""
    flaggable: bool = True
    count: str | None = None


class StubSummary:
    name = "stub_summary"
    version = 1
    needs = frozenset({"trials"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")
        last_n: int = 50
        by: tuple[str, ...] = ("block_type",)

    metrics = {"percent_correct": StubMetric("fraction"),
               "percent_correct_last_n": StubMetric("fraction", count="n_last"),
               "total_trials": StubMetric("trials"),
               "n_last": StubMetric("trials", flaggable=False)}


class StubTiming:
    name = "stub_timing"
    version = 1
    needs = frozenset({"trials", "events", "eye_events"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")
        go_code: int = 4139

    metrics = {"median_rt_ms": StubMetric("ms"), "n_rts": StubMetric("trials", flaggable=False)}


REGISTRY = {"stub_summary": StubSummary, "stub_timing": StubTiming}


def text_of(fixture: str) -> str:
    return (FIXTURES / f"{fixture}.toml").read_text(encoding="utf-8")


def place(root: Path, text: str, folder: str | None = None) -> Path:
    """`text` written as `tasks/<folder>/analysis.toml` under `root`; the folder is the task's."""
    folder = folder or tomllib.loads(text)["task"]
    path = d.declaration_path(root, folder) if d.NAME_RULE.fullmatch(folder) else root / "tasks" / folder / d.DECLARATION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def load(root: Path, text: str, *, library_keys=LIBRARY, folder: str | None = None) -> d.Loaded:
    return d.load(place(root, text, folder), library_keys=library_keys, registry=REGISTRY)


def refusal(root: Path, text: str, **kwargs) -> list[str]:
    with pytest.raises(d.DeclarationError) as raised:
        load(root, text, **kwargs)
    return raised.value.lines


# ---------------------------------------------------------------------------
# Where it lives, and the name rule
# ---------------------------------------------------------------------------

def test_the_name_rule_is_wl_xcons():
    assert d.NAME_RULE.pattern == r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$"
    assert d.NAME_MIN == 2 and d.NAME_MAX == 48
    assert d.DECLARATION_FILE == "analysis.toml" and d.FORMAT == 1


def test_the_path_is_beside_the_configs(tmp_path):
    assert d.declaration_path(tmp_path, "popout_search") == tmp_path / "tasks" / "popout_search" / "analysis.toml"
    assert d.declaration_path(tmp_path, "ab") == tmp_path / "tasks" / "ab" / "analysis.toml"
    assert d.declaration_path(tmp_path, "a" * 48).parent.name == "a" * 48


@pytest.mark.parametrize("name", ["a", "a" * 49, "Popout", "popout__search", "_popout", "popout_",
                                  "1popout", "../popout", "popout-search", "popout\n", "", None])
def test_a_name_breaking_the_rule_builds_no_path(tmp_path, name):
    with pytest.raises(ValueError, match="name rule"):
        d.declaration_path(tmp_path, name)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def test_minimal_loads(tmp_path):
    loaded = load(tmp_path, text_of("minimal"))
    assert loaded.declaration.flags == d.FlagSettings(window=10, threshold=3.0, min_sessions=5, watch=())
    assert loaded.declaration.expectations == []
    (use,) = loaded.declaration.blocks
    assert (use.name, use.settings, use.flags, use.when) == ("stub_summary", {}, None, "offline")
    assert loaded.path == tmp_path / "tasks" / "stub_minimal" / "analysis.toml"
    assert loaded.version == d.version_of(loaded.declaration)


def test_full_loads(tmp_path):
    loaded = load(tmp_path, text_of("full"))
    declaration = loaded.declaration
    assert declaration.task == "stub_search" and declaration.designed_by == ("builder",)
    assert declaration.flags.watch == ("stub_summary.percent_correct", "stub_summary.total_trials")
    summary, timing = declaration.blocks
    assert (summary.when, summary.settings) == ("both", {"last_n": 50})
    assert (timing.when, timing.settings) == ("offline", {"go_code": 4139})
    assert timing.flags.window == 20 and timing.flags.watch == ("stub_timing.median_rt_ms",)
    assert [e.id for e in declaration.expectations] == ["stage_bar", "staircase_target", "rt_ceiling"]
    bar = declaration.expectations[0]
    assert (bar.at_least, bar.at_most, bar.min_n, bar.note) == (0.80, None, 50, "the stage's bar to move up")


def test_full_cites_a_key_in_the_lab_library(tmp_path, library_path):
    """The fixture's citation is a real key of wl-xcon's library, read as `wlxe check` will."""
    from wl_xeval import library

    loaded = d.load(place(tmp_path, text_of("full")), library_keys=library.library_keys(library_path),
                    registry=REGISTRY)
    assert loaded.declaration.expectations[1].basis == "[@levitt1971transformed]"


def test_toml_that_does_not_parse_is_one_line(tmp_path):
    lines = refusal(tmp_path, 'format = 1\ntask = "stub_minimal"\ntitle = \n', folder="stub_minimal")
    assert len(lines) == 1 and lines[0].startswith("not TOML: ")


def test_the_error_names_the_file(tmp_path):
    path = place(tmp_path, text_of("unknown_block"))
    with pytest.raises(d.DeclarationError) as raised:
        d.load(path, library_keys=LIBRARY, registry=REGISTRY)
    assert str(path) in str(raised.value) and raised.value.lines[0] in str(raised.value)


# ---------------------------------------------------------------------------
# The checks: each refusal is one line naming its field
# ---------------------------------------------------------------------------

FULL = text_of("full")

REFUSALS = {
    "a task differing from its folder": (FULL, {"folder": "stub_other"}, "task"),
    "a task breaking the name rule": (FULL.replace('task = "stub_search"', 'task = "Stub_search"'), {}, "task"),
    "an unknown block": (text_of("unknown_block"), {}, "blocks[0].name"),
    "an unknown setting": (FULL.replace("last_n = 50", "last_n = 50\nlast_m = 3"), {}, "blocks[0].settings.last_m"),
    "a setting of the wrong type": (FULL.replace("last_n = 50", 'last_n = "fifty"'), {},
                                    "blocks[0].settings.last_n"),
    "an expectation on an unused block": (
        text_of("minimal") + '[[expectations]]\nid = "x"\nmetric = "stub_timing.median_rt_ms"\nat_most = 600\n'
                             'basis = "engineering: a default"\n', {}, "expectations[0].metric"),
    "an expectation on no block's metric": (FULL.replace('"stub_timing.median_rt_ms"\nat_most',
                                                         '"stub_timing.mean_rt_ms"\nat_most'), {},
                                            "expectations[2].metric"),
    "an expectation's metric not <block>.<metric>": (FULL.replace('metric = "stub_timing.median_rt_ms"',
                                                                  'metric = "median_rt_ms"'), {},
                                                     "expectations[2].metric"),
    "an expectation with no bound": (FULL.replace("at_most = 600\n", ""), {}, "expectations[2]"),
    "at_least = 1.2 on a fraction metric": (FULL.replace("at_least = 0.80", "at_least = 1.2"), {},
                                            "expectations[0].at_least"),
    "at_most below 0 on a fraction metric": (FULL.replace("at_most = 0.90", "at_most = -0.1"), {},
                                             "expectations[1].at_most"),
    "a basis in no form": (text_of("bad_basis"), {}, "expectations[0].basis"),
    "an unknown citation key": (FULL.replace("[@levitt1971transformed]", "[@levitt1971transformed; @nobody2099none]"),
                                {}, "expectations[1].basis"),
    "a watched metric that is not flaggable": (FULL.replace('"stub_summary.total_trials"]', '"stub_summary.n_last"]'),
                                               {}, "flags.watch[1]"),
    "a block's watched metric that is not flaggable": (FULL.replace('watch = ["stub_timing.median_rt_ms"]',
                                                                    'watch = ["stub_timing.n_rts"]'), {},
                                                       "blocks[1].flags.watch[0]"),
    "a watched metric of an unused block": (text_of("minimal").replace(
        '[[blocks]]', '[flags]\nwatch = ["stub_timing.median_rt_ms"]\n\n[[blocks]]'), {}, "flags.watch[0]"),
    "a duplicate id": (FULL.replace('id = "rt_ceiling"', 'id = "stage_bar"'), {}, "expectations[2].id"),
    "a duplicate block": (text_of("minimal") + '\n[[blocks]]\nname = "stub_summary"\n', {}, "blocks[1].name"),
    "a when that is not online, offline or both": (FULL.replace('when = "both"', 'when = "sometimes"'), {},
                                                   "blocks[0].when"),
    "a bad flag setting": (FULL.replace("window = 20", "window = 0"), {}, "blocks[1].flags.window"),
    "a threshold of zero": (FULL.replace("threshold = 3.0", "threshold = 0"), {}, "flags.threshold"),
    "a min_n of zero": (FULL.replace("min_n = 50", "min_n = 0"), {}, "expectations[0].min_n"),
    "a min_sessions of zero": (FULL.replace("min_sessions = 5 ", "min_sessions = 0 "), {}, "flags.min_sessions"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_each_refusal_is_one_line(tmp_path, case):
    text, kwargs, field = REFUSALS[case]
    lines = refusal(tmp_path, text, **kwargs)
    assert len(lines) == 1, lines
    assert lines[0].startswith(f"{field}: "), lines


class StubNeural:
    name = "stub_neural"
    version = 1
    needs = frozenset({"trials", "units"})

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")

    metrics = {"firing_rate_hz": StubMetric("Hz")}


class StubMapped(StubNeural):
    name = "stub_mapped"
    needs = frozenset({"trials", "rf"})


def test_a_watched_neural_metric_is_refused_until_its_area_is_read():
    """The PI's rule (2026-12-06): a neural metric is compared only within one brain area, which the
    past reports carry from phase 2. Until then a declaration watching one is refused, by the check,
    so only its own task is (never the whole file's run)."""
    registry = REGISTRY | {"stub_neural": StubNeural, "stub_mapped": StubMapped}
    declaration = d.Declaration(
        format=1, task="stub_task", title="t", designed_by=(),
        flags=d.FlagSettings(watch=("stub_summary.percent_correct", "stub_neural.firing_rate_hz")),
        blocks=[d.BlockUse(name="stub_summary"), d.BlockUse(name="stub_neural"),
                d.BlockUse(name="stub_mapped", flags=d.FlagSettings(watch=("stub_mapped.firing_rate_hz",)))])
    lines = d.check(declaration, library_keys=None, registry=registry)
    assert lines == [
        "flags.watch[1]: 'stub_neural.firing_rate_hz' is a neural metric, compared only within one brain area, "
        "which the past reports do not carry until phase 2",
        "blocks[2].flags.watch[0]: 'stub_mapped.firing_rate_hz' is a neural metric, compared only within one brain "
        "area, which the past reports do not carry until phase 2"]
    unwatched = declaration.model_copy(update={"flags": d.FlagSettings(), "blocks": declaration.blocks[:2]})
    assert d.check(unwatched, library_keys=None, registry=registry) == []
    assert d.NEURAL_NEEDS == frozenset({"units", "rf"})


def test_the_full_fixture_is_clean(tmp_path):
    """Each refusal above edits a declaration that loads, so its one line is the edit's."""
    for fixture in ("minimal", "full"):
        assert d.check(load(tmp_path, text_of(fixture)).declaration, library_keys=LIBRARY, registry=REGISTRY) == []


@pytest.mark.parametrize("old, new", [("at_least = 0.80", "at_least = 1.0"), ("at_least = 0.80", "at_least = 0"),
                                      ("at_most = 0.90", "at_most = 1"), ("at_most = 0.90", "at_most = 0.0")])
def test_a_fraction_bound_may_be_0_or_1(tmp_path, old, new):
    assert load(tmp_path, FULL.replace(old, new)).declaration.expectations


def test_unknown_top_level_keys_are_refused(tmp_path):
    lines = refusal(tmp_path, FULL.replace("format = 1", "format = 1\ncolour = 1"))
    assert lines == ["colour: Extra inputs are not permitted"]
    lines = refusal(tmp_path, FULL.replace('id = "stage_bar"', 'id = "stage_bar"\nlevel = 2'))
    assert len(lines) == 1 and lines[0].startswith("expectations[0].level: ")


def test_a_missing_field_and_a_wrong_format_are_refused(tmp_path):
    assert refusal(tmp_path, FULL.replace('title = "Stub search: base analyses"\n', ""))[0].startswith("title: ")
    assert refusal(tmp_path, FULL.replace("format = 1", "format = 2"))[0].startswith("format: ")


def test_the_problem_lines_say_what_is_wrong(tmp_path):
    """The words of the lines a person reads, for the checks `check` itself makes."""
    assert refusal(tmp_path, text_of("unknown_block")) == [
        "blocks[0].name: no block is named 'stub_nonesuch' (known: stub_summary, stub_timing)"]
    assert refusal(tmp_path, FULL, folder="stub_other") == [
        "task: 'stub_search' is not its folder's name, 'stub_other'"]
    assert refusal(tmp_path, FULL.replace("[@levitt1971transformed]", "[@nobody2099none]")) == [
        "expectations[1].basis: no entry 'nobody2099none' in the library"]
    assert refusal(tmp_path, FULL.replace("at_least = 0.80", "at_least = 1.2")) == [
        "expectations[0].at_least: 1.2 is outside a fraction's range, 0 to 1"]
    assert refusal(tmp_path, FULL.replace('"stub_summary.total_trials"]', '"stub_summary.n_last"]')) == [
        "flags.watch[1]: 'stub_summary.n_last' is not flaggable"]
    for metric in ("median_rt_ms", "stub_timing.", ".median_rt_ms"):
        assert refusal(tmp_path, FULL.replace('"stub_timing.median_rt_ms"\nat_most', f'"{metric}"\nat_most')) == [
            f"expectations[2].metric: {metric!r} is not <block>.<metric>"]
    assert refusal(tmp_path, FULL.replace('"stub_timing.median_rt_ms"\nat_most', '"stub_timing.mean_rt_ms"\nat_most')) == [
        "expectations[2].metric: 'stub_timing.mean_rt_ms': 'stub_timing' has no metric 'mean_rt_ms'"]


def test_every_problem_is_reported_at_once(tmp_path):
    text = (FULL.replace("at_least = 0.80", "at_least = 1.2").replace('id = "rt_ceiling"', 'id = "stage_bar"')
            .replace("[@levitt1971transformed]", "because"))
    assert [line.split(":")[0] for line in refusal(tmp_path, text)] == [
        "expectations[0].at_least", "expectations[1].basis", "expectations[2].id"]


# ---------------------------------------------------------------------------
# XE1: when a block runs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("when", ["online", "both"])
def test_a_live_block_needs_trials_only(tmp_path, when):
    text = FULL.replace('[blocks.settings]\ngo_code', f'when = "{when}"\n[blocks.settings]\ngo_code')
    assert refusal(tmp_path, text) == [
        "blocks[1].when: no live source carries events (wl-xonline phase 2)",
        "blocks[1].when: no live source carries eye_events (wl-xonline phase 2)"]


@pytest.mark.parametrize("when", ["online", "offline", "both"])
def test_a_trials_block_may_run_at_any_time(tmp_path, when):
    loaded = load(tmp_path, FULL.replace('when = "both"', f'when = "{when}"'))
    assert loaded.declaration.blocks[0].when == when
    assert d.WHEN == ("online", "offline", "both") and d.LIVE_NEEDS == frozenset({"trials"})


def test_an_offline_block_may_need_anything(tmp_path):
    text = FULL.replace('[blocks.settings]\ngo_code', 'when = "offline"\n[blocks.settings]\ngo_code')
    assert load(tmp_path, text).declaration.blocks[1].when == "offline"


# ---------------------------------------------------------------------------
# XE6: no library, no citation check, every other check
# ---------------------------------------------------------------------------

def test_without_a_library_the_citation_check_alone_is_skipped(tmp_path):
    unknown = FULL.replace("[@levitt1971transformed]", "[@nobody2099none]")
    assert load(tmp_path, unknown, library_keys=None).declaration.expectations[1].basis == "[@nobody2099none]"
    assert refusal(tmp_path, unknown, library_keys=frozenset()) == [
        "expectations[1].basis: no entry 'nobody2099none' in the library"]
    # Every other check still runs: the basis's form, the blocks, the bounds.
    assert refusal(tmp_path, text_of("bad_basis"), library_keys=None)[0].startswith("expectations[0].basis: ")
    assert refusal(tmp_path, text_of("unknown_block"), library_keys=None)[0].startswith("blocks[0].name: ")
    assert refusal(tmp_path, FULL.replace("at_least = 0.80", "at_least = 1.2"), library_keys=None) == [
        "expectations[0].at_least: 1.2 is outside a fraction's range, 0 to 1"]


def test_the_library_argument_is_said_every_time(tmp_path):
    """No default: skipping the citation check is a choice a caller writes down."""
    with pytest.raises(TypeError):
        d.load(place(tmp_path, FULL), registry=REGISTRY)
    with pytest.raises(TypeError):
        d.check(load(tmp_path, FULL).declaration, registry=REGISTRY)


def test_without_a_registry_the_blocks_module_is_read(tmp_path, monkeypatch):
    """`registry=None` means `blocks.BLOCKS`, read when the check runs: the real blocks, so the stubs
    are unknown; with the stubs registered there, the declaration passes."""
    from wl_xeval import blocks

    declaration = load(tmp_path, FULL).declaration
    known = "behavior_summary, eye_dynamics, history, outcome_grid, reaction_times, session_stats, staircase"
    assert known == ", ".join(sorted(blocks.BLOCKS))
    assert d.check(declaration, library_keys=LIBRARY)[:2] == [
        f"blocks[0].name: no block is named 'stub_summary' (known: {known})",
        f"blocks[1].name: no block is named 'stub_timing' (known: {known})"]
    monkeypatch.setattr(blocks, "BLOCKS", REGISTRY)
    assert d.check(declaration, library_keys=LIBRARY) == []


# ---------------------------------------------------------------------------
# The basis
# ---------------------------------------------------------------------------

def test_basis_forms():
    assert d.parse_basis("[@levitt1971transformed]") == d.Basis("citation", keys=("levitt1971transformed",))
    assert d.parse_basis("[@levitt1971transformed; @another2000key]").keys == ("levitt1971transformed",
                                                                               "another2000key")
    pi = d.parse_basis("pi 2026-11-07: 80% correct, last 50 trials")
    assert pi == d.Basis("pi_rule", date=dt.date(2026, 11, 7), text="80% correct, last 50 trials")
    assert d.parse_basis("engineering: a default") == d.Basis("engineering", text="a default")
    # A TOML multi-line string keeps its lines.
    assert d.parse_basis("pi 2026-11-07: 80% correct,\nlast 50 trials").text == "80% correct,\nlast 50 trials"
    assert d.parse_basis("engineering: a default,\nfor now").text == "a default,\nfor now"
    with pytest.raises(ValueError):
        d.parse_basis("because")


@pytest.mark.parametrize("text", ["", "[]", "[@]", "[levitt1971transformed]", "[@a b]", "[@a] and more",
                                  "@levitt1971transformed", "[@a;]", "pi 2026-13-07: a month that is not",
                                  "pi 2026-11-07:", "pi 2026-11-07 no colon", "PI 2026-11-07: shouted",
                                  "engineering:", "engineering: ", "engineering a default", " engineering: x"])
def test_a_basis_in_no_form_raises(text):
    with pytest.raises(ValueError, match="none of the basis forms"):
        d.parse_basis(text)


# ---------------------------------------------------------------------------
# The version
# ---------------------------------------------------------------------------

def version(root: Path, text: str) -> str:
    return load(root, text).version


@pytest.mark.parametrize("old, new", [
    ("threshold = 3.0", "threshold = 2.5"),
    ("window = 20", "window = 30"),
    ("last_n = 50", "last_n = 40"),
    ("go_code = 4139", "go_code = 4140"),
    ("at_least = 0.80", "at_least = 0.75"),
    ("min_n = 50", "min_n = 40"),
    ('basis = "engineering: a default"', 'basis = "engineering: another default"'),
    ('basis = "[@levitt1971transformed]"', 'basis = "[@another2000key]"'),
    ('id = "rt_ceiling"', 'id = "rt_top"'),
    ('when = "both"', 'when = "online"'),
    ('when = "both"\n', ""),
    ('watch = ["stub_timing.median_rt_ms"]', "watch = []"),
])
def test_the_version_moves_with_content(tmp_path, old, new):
    assert old in FULL
    assert version(tmp_path / "a", FULL) != version(tmp_path / "b", FULL.replace(old, new))


@pytest.mark.parametrize("old, new", [
    ('title = "Stub search: base analyses"', 'title = "Another title"'),
    ('designed_by = ["builder"]', 'designed_by = ["builder", "reviewer"]'),
    ('note = "the stage\'s bar to move up"', 'note = "another note"'),
    ('note = "the stage\'s bar to move up"\n', ""),
    ("# robust z", "# a robust z score"),
    ("threshold = 3.0", "threshold = 3"),
    ("at_most = 600", "at_most = 600.0"),
    ('[blocks.settings]\ngo_code', 'when = "offline"\n[blocks.settings]\ngo_code'),
])
def test_the_version_stays_with_identity_notes_and_comments(tmp_path, old, new):
    assert old in FULL
    assert version(tmp_path / "a", FULL) == version(tmp_path / "b", FULL.replace(old, new))


def test_every_version_is_sha256(tmp_path):
    for fixture in ("minimal", "full"):
        value = version(tmp_path / fixture, text_of(fixture))
        assert value.startswith("sha256:") and len(value) == len("sha256:") + 64
        int(value.removeprefix("sha256:"), 16)
    assert version(tmp_path / "m", text_of("minimal")) != version(tmp_path / "f", FULL)


def test_the_version_is_of_canonical_json(tmp_path):
    """Pinned, so a change to what is hashed, or how, is a decision someone makes: the canonical JSON
    of format, task, flags, blocks and expectations, sorted keys, no whitespace, notes left out."""
    import hashlib
    import json

    declaration = load(tmp_path, text_of("minimal")).declaration
    content = {"format": 1, "task": "stub_minimal",
               "flags": {"window": 10, "threshold": 3.0, "min_sessions": 5, "watch": []},
               "blocks": [{"name": "stub_summary", "settings": {}, "flags": None, "when": "offline"}],
               "expectations": []}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert d.version_of(declaration) == "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class StubDrawer:
    """A block that, as `history` does, names other blocks' metrics in its settings and says
    which it cannot use (`use_problems`)."""

    name = "stub_drawer"
    version = 1
    needs = frozenset({"trials"})
    asked: list = []

    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid")
        series: tuple[str, ...] = ()

    metrics = {"n": StubMetric("sessions", flaggable=False)}

    @classmethod
    def use_problems(cls, settings, declaration, used):
        cls.asked.append((settings, sorted(used)))
        return [f"series[{index}]: {key!r} is no metric here" for index, key in enumerate(settings.series)
                if key.partition(".")[0] not in used]


def _with_drawer(*blocks_text: str) -> d.Declaration:
    text = 'format = 1\ntask = "a_task"\ntitle = "t"\ndesigned_by = ["b"]\n' + "".join(blocks_text)
    return d.Declaration.model_validate(tomllib.loads(text))


def test_a_blocks_own_use_check_is_asked_once_the_blocks_are_known():
    """`use_problems` is asked with every block the declaration uses, those declared after it
    too; its lines are written under the block's settings; a use whose settings are refused, or a
    second use, is not asked."""
    registry = {**REGISTRY, "stub_drawer": StubDrawer}
    StubDrawer.asked = []
    drawer = '\n[[blocks]]\nname = "stub_drawer"\n[blocks.settings]\nseries = ["stub_summary.x", "stub_timing.y"]\n'
    summary = '\n[[blocks]]\nname = "stub_summary"\n'
    assert d.check(_with_drawer(drawer, summary), library_keys=None, registry=registry) == [
        "blocks[0].settings.series[1]: 'stub_timing.y' is no metric here"]
    assert [used for _, used in StubDrawer.asked] == [["stub_drawer", "stub_summary"]]
    StubDrawer.asked = []
    refused = '\n[[blocks]]\nname = "stub_drawer"\n[blocks.settings]\nseries = 3\n'
    assert d.check(_with_drawer(refused, summary), library_keys=None, registry=registry)[0].startswith(
        "blocks[0].settings.series: ")
    assert StubDrawer.asked == []
    lines = d.check(_with_drawer(drawer, drawer, summary), library_keys=None, registry=registry)
    assert lines == ["blocks[1].name: 'stub_drawer' is used twice",
                     "blocks[0].settings.series[1]: 'stub_timing.y' is no metric here"]
    assert len(StubDrawer.asked) == 1
    assert d.check(_with_drawer(summary), library_keys=None, registry=registry) == []
