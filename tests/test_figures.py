"""The lab's figure style and the polish check every block's figures are held to.

The hex values are pinned here because wl-style (BRAND.md §2), their source, is private and CI
cannot read it. `tests/test_skeleton.py` holds every module to them: no color word, no other hex.
"""

from __future__ import annotations

import io
import logging
import struct
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.image
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator

from wl_xeval import figures
from wl_xeval.figures import (HAIRLINE, INK, MAGENTA, NAVY, PAPER, QUIET, SERIES, SERIES_ON_PAPER, TEAL,
                              TEAL_ON_PAPER, ecdf, new_figure, no_data, polish_problems, render_png)


def _hex(color) -> str:
    return mcolors.to_hex(color, keep_alpha=False).upper()


def _axes(width=3.5, height=2.6):
    fig = new_figure(width, height)
    return fig, fig.add_subplot()


def _panels():
    """Two panels side by side, each with a line: one panel's edge is well inside the canvas."""
    fig = new_figure(5.0, 2.6)
    axes = fig.subplots(1, 2)
    for ax in axes:
        ax.plot([0, 1], [0, 1])
    return fig, axes


def _clean():
    fig, ax = _axes()
    x = np.linspace(0, 10, 50)
    ax.plot(x, np.sin(x), label="correct")
    ax.plot(x, np.cos(x), label="error")
    ax.set_title("Outcomes over the session")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("fraction")
    ax.legend()
    return fig, ax


def test_the_font_is_the_labs_serif_with_a_bundled_fallback():
    assert figures.FONTS == ("Newsreader", "DejaVu Serif")
    bundled = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSerif.ttf"
    assert bundled.is_file()


def _face(name, weight, style="normal"):
    return SimpleNamespace(name=name, weight=weight, style=style)


def test_newsreader_is_used_only_with_a_regular_and_a_bold_face():
    serif = [_face("DejaVu Serif", 400), _face("DejaVu Serif", 700)]
    assert figures._usable_fonts(serif) == ["DejaVu Serif"]
    variable_only = [_face("Newsreader", 400), _face("Newsreader", 400, "italic")]
    assert figures._usable_fonts(serif + variable_only) == ["DejaVu Serif"]
    italic_bold = [_face("Newsreader", 400), _face("Newsreader", 700, "italic")]
    assert figures._usable_fonts(serif + italic_bold) == ["DejaVu Serif"]
    assert figures._usable_fonts(serif + [_face("Newsreader", 700)]) == ["DejaVu Serif"]
    assert figures._usable_fonts(serif + [_face("Newsreader", "normal"), _face("Newsreader", "bold")]) == [
        "Newsreader", "DejaVu Serif"]
    assert figures._usable_fonts([_face("Newsreader", 300), _face("Newsreader", 600)]) == [
        "Newsreader", "DejaVu Serif"]


def test_drawing_logs_no_font_warning(caplog):
    fig, _ = _clean()
    with caplog.at_level(logging.WARNING, logger="matplotlib.font_manager"):
        render_png(fig)
        polish_problems(fig)
    assert caplog.records == []


def test_the_colors_are_the_labs():
    assert (NAVY, MAGENTA, TEAL, TEAL_ON_PAPER) == ("#030711", "#C9187B", "#12A5A1", "#0A6E6B")
    assert (PAPER, INK, QUIET, HAIRLINE) == ("#FAF8F3", "#16202E", "#55606F", "#8894A6")
    assert SERIES == ("#030711", "#C9187B", "#12A5A1", "#452D81", "#67B2EA", "#6F809A")
    assert SERIES_ON_PAPER == ("#030711", "#C9187B", "#0A6E6B", "#452D81", "#67B2EA", "#6F809A")


def test_a_new_figure_is_on_paper_in_ink():
    fig, ax = _axes()
    ax.plot([0, 1], [0, 1])
    fig.canvas.draw()
    assert isinstance(fig.canvas, FigureCanvasAgg)
    assert _hex(fig.get_facecolor()) == PAPER and _hex(ax.get_facecolor()) == PAPER
    labels = ax.get_xticklabels() + ax.get_yticklabels()
    assert labels and {_hex(label.get_color()) for label in labels} == {INK}
    assert {_hex(ax.spines[side].get_edgecolor()) for side in ("left", "bottom")} == {HAIRLINE}
    assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
    assert {ax.spines[side].get_position() for side in ("left", "bottom")} == {("outward", 4.0)}
    ticks = ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks()
    assert {_hex(tick.tick1line.get_color()) for tick in ticks} == {HAIRLINE}


def test_series_follow_the_lab_order_on_paper():
    fig, ax = _axes()
    lines = [ax.plot([0, 1], [i, i + 1])[0] for i in range(6)]
    assert tuple(_hex(line.get_color()) for line in lines) == SERIES_ON_PAPER


def test_the_style_holds_whatever_the_global_settings_say():
    """Text and series added by a block take the lab's colors and font even when the process's
    own matplotlib settings say otherwise: the style lives in the figure, not in global state."""
    with matplotlib.rc_context({"text.color": "#FF0000", "axes.prop_cycle": matplotlib.cycler(color=["#00FF00"]),
                                "font.family": "monospace", "axes.edgecolor": "#0000FF", "legend.frameon": True,
                                "axes.facecolor": "#FFFF00", "xtick.labelcolor": "#FF00FF", "lines.linestyle": ":"}):
        fig = new_figure(3.5, 2.6)
        ax = fig.add_subplot()
        (line,) = ax.plot([0, 1], [0, 1], label="a")
        note = ax.text(0.5, 0.5, "note")
        title = fig.suptitle("whole")
        legend = ax.legend()
        twin = ax.twinx()
        fig.canvas.draw()
    assert _hex(line.get_color()) == NAVY and line.get_linestyle() == "-"
    assert {_hex(note.get_color()), _hex(title.get_color()), _hex(legend.get_texts()[0].get_color())} == {INK}
    assert note.get_fontfamily() == figures._RC["font.family"] and not legend.get_frame_on()
    assert figures._RC["font.family"][-1] == "DejaVu Serif"
    assert _hex(ax.get_facecolor()) == PAPER and _hex(ax.spines["left"].get_edgecolor()) == HAIRLINE
    assert {_hex(label.get_color()) for label in twin.get_yticklabels()} == {INK}


def test_new_figure_refuses_a_size_that_is_not_one():
    for width, height in ((0, 2), (3, -1), (float("nan"), 2), (3, float("inf"))):
        with pytest.raises(ValueError, match="positive number of inches"):
            new_figure(width, height)


def test_render_png_is_a_png():
    fig, _ = _clean()
    data = render_png(fig)
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (round(3.5 * figures.DPI), round(2.6 * figures.DPI))
    assert render_png(fig) == data
    assert b"matplotlib" not in data.lower()


def _laid_out_twice():
    """A figure whose first layout, made before its tick labels exist, differs from its second:
    wl-xonline's XO-008 case, whose second rendering differed from its first."""
    fig, ax = _axes(4.0, 2.6)
    ax.plot([0, 1000, 100000], [0.001, 1, 2])
    ax.set_ylabel("Long y label")
    ax.set_title("T")
    return fig


def test_a_figure_renders_to_the_same_bytes_every_time():
    """XO-008: the same figure renders the same bytes however often, and after the polish check
    or another drawing has drawn it, as a fresh copy of it does."""
    first = _laid_out_twice()
    data = render_png(first)
    assert [render_png(first) for _ in range(3)] == [data] * 3
    checked = _laid_out_twice()
    assert polish_problems(checked) == []
    assert render_png(checked) == data
    drawn = _laid_out_twice()
    drawn.canvas.draw()
    assert render_png(drawn) == data


def test_settling_keeps_the_layout_it_reached():
    """The layout `settle` keeps is the one the figure's axes stopped moving at, to a thousandth of
    a pixel, and a later drawing moves nothing, nor does settling again."""
    fig = _laid_out_twice()
    ax = fig.get_axes()[0]
    once = _laid_out_twice()
    once.canvas.draw()
    figures.settle(fig)
    settled = ax.get_position().bounds
    assert once.get_axes()[0].get_position().bounds != pytest.approx(settled, abs=1e-4)
    for _ in range(3):
        fig.canvas.draw()
        figures.settle(fig)
        assert ax.get_position().bounds == settled
    again = _laid_out_twice()
    for _ in range(figures.SETTLE_PASSES):
        again.canvas.draw()
    width = fig.canvas.get_width_height(physical=True)[0]
    assert again.get_axes()[0].get_position().bounds == pytest.approx(settled, abs=0.01 / width)
    assert [value * width for value in settled[::2]] == [round(value * width, 3) for value in settled[::2]]


def test_polish_finds_overlapping_text():
    fig, ax = _axes()
    ax.plot([0, 1], [0, 1])
    ax.text(0.5, 0.5, "first label")
    ax.text(0.5, 0.5, "second label")
    problems = polish_problems(fig)
    assert len(problems) == 1
    assert "'first label'" in problems[0] and "'second label'" in problems[0] and "overlap" in problems[0]


def test_polish_finds_crowded_tick_labels():
    fig, ax = _axes(2.0, 2.0)
    ax.plot(range(12), range(12))
    ax.set_xticks(range(12), [f"condition {i}" for i in range(12)])
    problems = polish_problems(fig)
    assert problems and all("overlap" in problem for problem in problems)
    assert any("'condition 0'" in problem and "'condition 1'" in problem for problem in problems)


def test_polish_finds_tick_labels_made_only_when_drawn():
    """A locator's ticks are made when the figure is drawn, not when it is set."""
    fig, ax = _axes(2.0, 2.0)
    ax.plot([1000000, 1000005], [0, 1])
    ax.ticklabel_format(useOffset=False)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    assert len(ax.xaxis.majorTicks) == 1
    problems = polish_problems(fig)
    assert "text '1.000002' and text '1.000003' overlap" in problems


def test_polish_finds_text_off_the_canvas():
    fig, ax = _axes()
    ax.plot([0, 1], [0, 1])
    fig.text(0.98, 0.5, "a long note running off the right edge")
    fig.text(0.5, -0.2, "below")
    fig.text(0.5, 1.1, "above")
    fig.text(-0.1, 0.5, "left")
    assert polish_problems(fig) == [f"text {text!r} runs off the canvas"
                                    for text in ("a long note running off the right edge", "below", "above", "left")]


def test_polish_finds_text_cut_by_its_axes():
    fig, (ax, _) = _panels()
    ax.text(0.95, 0.5, "cut at the axes edge", clip_on=True)
    ax.text(0.95, 0.2, "free past the edge")
    assert polish_problems(fig) == ["text 'cut at the axes edge' is cut by its axes"]


def test_polish_finds_an_empty_axes_without_a_note():
    fig = new_figure(5.0, 2.6)
    ax, other = fig.subplots(1, 2)
    ax.set_title("Reaction times")
    other.set_title("Saccades", loc="left")
    assert polish_problems(fig) == [
        "axes 1 ('Reaction times') shows no data and does not say so: call no_data(ax)",
        "axes 2 ('Saccades') shows no data and does not say so: call no_data(ax)"]
    no_data(ax)
    no_data(other)
    assert polish_problems(fig) == []
    assert not ax.axison
    other.texts[0].set_visible(False)
    assert len(polish_problems(fig)) == 1
    note = [text for text in ax.texts if text.get_text() == "no data"]
    assert len(note) == 1 and _hex(note[0].get_color()) == QUIET


def test_a_line_of_no_numbers_is_no_data():
    fig = new_figure(5.0, 2.6)
    ax, other = fig.subplots(1, 2)
    ax.plot([], [])
    ax.plot([np.nan, np.nan], [1.0, 2.0])
    ax.scatter([], [])
    ax.plot([0, 1], [0, 1])[0].set_visible(False)
    ax.fill_between([], [], [])
    other.scatter([1.0], [np.nan])
    assert polish_problems(fig) == ["axes 1 (untitled) shows no data and does not say so: call no_data(ax)",
                                    "axes 2 (untitled) shows no data and does not say so: call no_data(ax)"]


def test_each_kind_of_mark_is_data():
    for draw in (lambda ax: ax.bar([0], [1]), lambda ax: ax.scatter([0], [1]), lambda ax: ax.imshow([[0, 1]]),
                 lambda ax: ax.fill_between([0, 1], [0, 0], [1, 1]), lambda ax: ax.plot([0], [1], "o")):
        fig, ax = _axes()
        draw(ax)
        assert polish_problems(fig) == []


def test_no_data_says_what_it_is_given():
    fig, ax = _axes()
    no_data(ax, "no saccades in this file")
    assert [text.get_text() for text in ax.texts] == ["no saccades in this file"]
    assert polish_problems(fig) == []


def test_hidden_and_blank_text_is_not_checked():
    fig, ax = _axes()
    ax.plot([0, 1], [0, 1])
    ax.text(0.5, 0.5, "shown")
    ax.text(0.5, 0.5, "hidden").set_visible(False)
    ax.text(0.5, 0.5, "hidden and clipped", clip_on=True).set_visible(False)
    ax.text(0.5, 0.5, "   ")
    hidden_axes = fig.add_axes((0.6, 0.6, 0.2, 0.2))
    hidden_axes.set_visible(False)
    assert polish_problems(fig) == []


def test_a_clean_figure_has_no_problems():
    """A figure is settled when it is first checked, so each case is drawn whole first."""
    fig, ax = _clean()
    assert polish_problems(fig) == []
    fig, ax = _clean()
    ax.set_title("Outcomes over the session\nruns 1 to 3")
    assert polish_problems(fig) == []
    fig, ax = _clean()
    ax.text(0.5, 0.5, "first line\nsecond line")
    ax.text(0.5, 0.5, "over it")
    assert polish_problems(fig) == ["text 'first line\\nsecond line' and text 'over it' overlap"]
    assert not any("draw" in vars(text) for text in fig.findobj(Text))


def test_a_grid_of_panels_is_clean():
    fig = new_figure(7.0, 4.0)
    axes = fig.subplots(2, 3, sharex=True)
    for index, ax in enumerate(axes.flat):
        ax.plot(np.arange(100), np.cumsum(np.ones(100)) * (index + 1), label=f"series {index}")
        ax.set_title(f"Panel {index + 1}")
        ax.set_ylabel("trials")
        ax.legend()
    for ax in axes[1]:
        ax.set_xlabel("trial")
    assert polish_problems(fig) == []


def test_ecdf_steps_from_zero_to_one_over_the_finite_values():
    fig, ax = _axes()
    ecdf(ax, [0.3, np.nan, 0.1, 0.2, np.inf], color=MAGENTA, label="rt")
    (line,) = ax.lines
    x, y = line.get_data()
    assert list(x) == [0.1, 0.1, 0.2, 0.3] and list(y) == pytest.approx([0, 1 / 3, 2 / 3, 1])
    assert line.get_drawstyle() == "steps-post"
    assert (_hex(line.get_color()), line.get_label()) == (MAGENTA, "rt")
    assert ax.get_ylim() == (0.0, 1.0)
    assert polish_problems(fig) == []


def test_ecdf_of_nothing_draws_nothing():
    fig, ax = _axes()
    ecdf(ax, [np.nan], color=NAVY, label="rt")
    ecdf(ax, [], color=NAVY, label="rt")
    assert len(ax.lines) == 0


def test_render_png_draws_what_the_style_says():
    """The ground of the rendered file is paper, pixel for pixel at the corner."""
    fig, _ = _clean()
    image = matplotlib.image.imread(io.BytesIO(render_png(fig)), format="png")
    assert _hex(image[0, 0, :3]) == PAPER


def test_a_column_is_shown_by_its_plain_label():
    """The coordinator's ruling (2026-12-06): no figure shows a column or setting name."""
    assert figures.label("target_place") == "Target position"
    assert figures.label("set_size") == "Set size"
    assert figures.label("trial_number") == "Trial"
    assert figures.label("condition") == "Condition"
    assert figures.label("block_type") == "Block type"
    assert figures.label("setting_ring_radius") == "Ring radius"
    assert figures.label("no_fixation") == "No fixation"
    assert figures.label("correct") == "Correct"
    assert figures.phrase("target_place") == "target position"
    assert figures.names(()) == ""
    assert figures.names(("condition",)) == "condition"
    assert figures.names(("condition", "target_place")) == "condition and target position"
    assert figures.names(("block_type", "condition", "set_size")) == "block type, condition and set size"


def test_settling_stops_when_the_layout_does_and_happens_once():
    """`settle` lays out only until the axes stop moving, freezes the layout engine, and a second
    `settle` (every render, every polish check) draws nothing more."""
    fig = _laid_out_twice()
    real, drawn = fig.draw, []

    def draw(renderer):
        drawn.append(1)
        real(renderer)

    fig.draw = draw
    assert isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine)
    figures.settle(fig)
    passes = len(drawn)
    assert 2 <= passes < figures.SETTLE_PASSES
    assert not isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine)
    figures.settle(fig)
    assert len(drawn) == passes


def test_the_polish_check_measures_the_layout_that_is_written():
    fig = _laid_out_twice()
    assert polish_problems(fig) == []
    checked = [ax.get_position().bounds for ax in fig.get_axes()]
    render_png(fig)
    assert [ax.get_position().bounds for ax in fig.get_axes()] == checked


def _days(first: str, count: int, step: int = 1) -> list[float]:
    start = mdates.datestr2num(first)
    return [start + step * k for k in range(count)]


def test_day_ticks_read_as_plain_dates_with_the_year_once():
    ticks = figures.DayTicks()
    assert ticks.format_ticks(_days("2027-01-01", 3, 7)) == ["Jan 1, 2027", "Jan 8", "Jan 15"]
    assert ticks.format_ticks([*_days("2026-12-25", 2, 7), mdates.datestr2num("2027-01-08")]) == [
        "Dec 25, 2026", "Jan 1, 2027", "Jan 8"]
    months = [mdates.datestr2num(day) for day in ("2025-07-01", "2026-01-01", "2026-07-01", "2027-01-01")]
    assert ticks.format_ticks(months) == ["Jul 2025", "Jan 2026", "Jul", "Jan 2027"]
    assert ticks.format_ticks([mdates.datestr2num(f"{year}-01-01") for year in (2025, 2026)]) == ["2025", "2026"]


def _dated(concise: bool):
    fig, ax = _axes(5.0, 2.6)
    ax.plot(_days("2027-01-01", 30), range(30))
    if concise:
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    else:
        figures.day_axis(ax.xaxis)
    return fig


def test_a_date_axis_writing_an_offset_is_not_polished():
    assert any("beside its dates" in problem for problem in polish_problems(_dated(concise=True)))
    assert polish_problems(_dated(concise=False)) == []


def test_an_axis_writing_an_offset_or_a_multiplier_is_not_polished():
    """A number axis that writes "1e−16" or "+3e3" beside its ticks asks the reader to do sums: the
    sample trees' flat pupil once drew float noise under "1e−16". The lab's figures write each tick
    in full (no offset), so only a multiplier for numbers too small or large to write is left."""
    fig, ax = _axes(5.0, 2.6)
    ax.plot([0.0, 1.0], [1e-16, 2e-16])
    assert any("beside its ticks" in problem for problem in polish_problems(fig))
    fig, ax = _axes(5.0, 2.6)
    ax.plot([0.0, 1.0], [3000.1, 3000.2])
    assert polish_problems(fig) == []
    assert [tick.get_text() for tick in ax.get_yticklabels()][:1] != [""]


def _strip(rotation: float):
    """A panel under a strip of change labels as tall as the labels upright, as the history figure
    drew it before T12's fix."""
    fig = new_figure(6.4, 3.4)
    strip, ax = fig.subplots(2, 1, height_ratios=[0.75, 2.0])
    strip.set_axis_off()
    for k, text in enumerate(("Stage", "Config", "Analysis version")):
        strip.plot([0.2 + 0.3 * k] * 2, [0.0, 0.05])
        strip.text(0.2 + 0.3 * k, 0.0, text, rotation=rotation, ha="center", va="bottom", fontsize=7.0)
    ax.plot([0, 1], [0, 1])
    return fig


def _empty(fig) -> list[str]:
    return [problem for problem in polish_problems(fig) if "stands empty above its axes" in problem]


def test_a_figure_standing_empty_above_its_axes_is_not_polished():
    """Upright labels fill none of the rows they stand in (a column of text leaves each row empty
    across the figure), so the strip they stand in is empty: about a quarter of the figure."""
    (upright,) = _empty(_strip(90))
    assert 0.2 <= int(upright.split("%")[0]) / 100 <= 0.35
    fig, ax = _axes()
    ax.set_title("A title above the axes")
    ax.plot([0, 1], [0, 1])
    assert polish_problems(fig) == []


def test_no_metric_is_labeled_with_its_name_s_unit_or_abbreviation():
    """A metric named with its unit (`median_rt_s`) is shown by its words alone: the history's
    panels add the unit from the numbers, and "Median rt s" is a name as written, which a figure
    never shows (the coordinator's ruling of 2026-12-06)."""
    from wl_xeval import blocks

    written = {"s", "hz", "deg", "ml", "ms", "rt", "min"}
    shown = {f"{block.name}.{metric}": figures.label(metric) for block in blocks.BLOCKS.values()
             for metric in block.metrics}
    assert len(shown) > 40
    assert {key: text for key, text in shown.items() if written & set(text.lower().replace(",", "").split())} == {}
    assert figures.label("median_rt_s") == "Median reaction time"
