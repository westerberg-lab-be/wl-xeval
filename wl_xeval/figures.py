"""The lab's figure style, PNG rendering, and the polish check.

**The colors are the lab's, by hex** (wl-style's BRAND.md §2, pinned by `tests/test_figures.py`
because wl-style is private): figures are drawn on paper in ink, with hairline rules, and their
series take the lab's order with teal's on-paper step. The sizes follow wl-style's
`07-figures/westerberg-lab.mplstyle` (7 pt ticks, 8 pt labels, 1.5 pt lines, top and right
spines off, left and bottom offset outward by 4 pt). The font is the lab's figure serif,
Newsreader, falling back to DejaVu Serif, which matplotlib bundles, where Newsreader is not
installed with the regular and bold faces matplotlib can use (as on CI, and where only its
variable file is installed, from which matplotlib reads one weight): no font is fetched, and no
"font not found" warning is logged at every glyph lookup. Text is ink `#16202E`, the lab's body ink (the mplstyle's
`161F2E` is wl-style's own discrepancy; docs/pitfalls.md P8).

**The style lives in the figure, not in matplotlib's global settings.** matplotlib reads its
settings when an artist is made, which is when a block calls `ax.plot` or `ax.legend`, long after
`new_figure` returns. So the figure `new_figure` makes, and every axes added to it, runs each of
its public methods under the lab's complete settings (`_RC`: matplotlib's own defaults with the
lab's over them). Nothing a process sets globally, and nothing this module sets, leaks either way.

**PNG, never SVG** (the plan's "Figures"): wl.works treats a host's strings as untrusted, and a
PNG carries no script. No `pyplot`: it keeps figures in a global registry and picks a display
backend; these are drawn headless on Agg and freed with their last reference.

**`polish_problems` is what a test holds every block's figures to** (the PI, 2026-11-20: no
overlapping or clipped text). It draws the figure and reports text that overlaps other text, runs
off the canvas, or is cut by its axes, and an axes that shows no data without saying so.
"""

from __future__ import annotations

import functools
import inspect
import io
import math
import threading
from collections.abc import Iterable
from itertools import combinations

import matplotlib
import matplotlib.dates as mdates
import numpy as np
from matplotlib import font_manager
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.collections import Collection
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import Formatter
from matplotlib.transforms import Bbox

from wl_xeval import session

__all__ = ["NAVY", "MAGENTA", "TEAL", "TEAL_ON_PAPER", "PAPER", "INK", "QUIET", "HAIRLINE", "VIOLET", "SKY", "SLATE",
           "SERIES", "SERIES_ON_PAPER", "FONTS", "DPI", "LABELS", "SETTING_PREFIX", "label", "phrase", "names",
           "new_figure", "SETTLE_PASSES", "settle", "render_png", "EMPTY_ABOVE_MAX", "polish_problems", "no_data",
           "ecdf", "DayTicks", "day_axis"]

NAVY = "#030711"
MAGENTA = "#C9187B"
TEAL = "#12A5A1"
#: Teal's step on paper, where the series teal is too light for marks that must read.
TEAL_ON_PAPER = "#0A6E6B"
VIOLET = "#452D81"
SKY = "#67B2EA"
SLATE = "#6F809A"
PAPER = "#FAF8F3"
#: Body ink: all text on paper.
INK = "#16202E"
#: Quiet gray: captions and notes, such as "no data".
QUIET = "#55606F"
#: Hairline gray: rules only (spines, ticks), never text.
HAIRLINE = "#8894A6"

#: The figure series, in the lab's order: navy is the primary series, and magenta marks the
#: condition a figure exists to show.
SERIES = (NAVY, MAGENTA, TEAL, VIOLET, SKY, SLATE)
#: The series as drawn here: figures are on paper, so teal takes its on-paper step.
SERIES_ON_PAPER = (NAVY, MAGENTA, TEAL_ON_PAPER, VIOLET, SKY, SLATE)

#: The lab's figure font (wl-style's `07-figures/westerberg-lab.mplstyle`), then the serif matplotlib
#: bundles, for hosts without Newsreader.
FONTS = ("Newsreader", "DejaVu Serif")

def _usable_fonts(faces) -> list[str]:
    """`FONTS` that `faces` (matplotlib's `fontManager.ttflist`) hold in an upright regular and
    an upright bold weight, in order, ending with DejaVu Serif, which matplotlib always bundles."""
    weights: dict[str, set[int]] = {}
    for face in faces:
        if face.style == "normal":
            weight = font_manager.weight_dict.get(face.weight, face.weight)
            weights.setdefault(face.name, set()).add(int(weight))
    usable = [name for name in FONTS[:-1] if any(300 <= weight <= 500 for weight in weights.get(name, ()))
              and any(weight >= 600 for weight in weights.get(name, ()))]
    return usable + [FONTS[-1]]


#: **A figure never shows a column or setting name as written** (the coordinator's ruling,
#: 2026-12-06): each is shown by its plain label, here, or else tidied (`label`).
LABELS: dict[str, str] = {
    "target_place": "Target position",
    "target_direction_deg": "Target direction (deg)",
    "target_eccentricity_deg": "Target eccentricity (deg)",
    "set_size": "Set size",
    "trial_number": "Trial",
    "trial_id": "Trial",
    "condition": "Condition",
    "block_type": "Block type",
    "run_number": "Run",
    "outcome": "Outcome",
    # The correct-share metrics are fractions, 0 to 1, as `behavior_summary` draws them.
    "percent_correct": "Fraction correct",
    "percent_correct_last_n": "Fraction correct, last n",
    "percent_correct_stepped": "Fraction correct, stepped trials",
    "percent_correct_reject": "Fraction correctly rejected",
    # A metric named with its unit is shown by its words; the history's panels add the unit from
    # the numbers' `units`, as each metric carries it.
    "median_rt_s": "Median reaction time",
    "n_rt": "Trials with a reaction time",
    "slope_s_per_item": "Reaction-time slope",
    "microsaccade_rate_hz": "Microsaccade rate",
    "microsaccade_amplitude_deg": "Microsaccade size",
    "blink_rate_hz": "Blink rate",
    "run_time_s": "Run time",
    "span_s": "Span",
    "fluid_commanded_ml": "Fluid commanded",
    "fluid_trials_ml": "Fluid commanded on trials",
    "fluid_manual_ml": "Fluid commanded by hand",
    "trials_per_min": "Trial rate",
}
#: A trial column holding a setting that varied: `setting_<name>`, shown by its setting's name.
SETTING_PREFIX = session.SETTING_PREFIX


def label(name: str) -> str:
    """`name` (a column, a setting or an outcome word) as a figure shows it: its plain label, else
    its words, a setting's prefix dropped, underscores as spaces and the first letter capital."""
    if name in LABELS:
        return LABELS[name]
    words = (name[len(SETTING_PREFIX):] if name.startswith(SETTING_PREFIX) else name).replace("_", " ").strip()
    return words[:1].upper() + words[1:]


def phrase(name: str) -> str:
    """`label(name)` inside a sentence: its first letter small."""
    shown = label(name)
    return shown[:1].lower() + shown[1:]


def names(columns) -> str:
    """Columns inside a sentence: "condition", "condition and target position", "block type,
    condition and set size"; "" for none."""
    shown = [phrase(column) for column in columns]
    return " and ".join(shown) if len(shown) < 3 else f"{', '.join(shown[:-1])} and {shown[-1]}"


#: Pixels per inch of the figure and its PNG. The report bound on a figure (2 MiB) was measured
#: at this resolution (`docs/measurements/2026-12-06-report-sizes/`).
DPI = 300

#: The outward offset of the left and bottom spines, in points (wl-style §4 "Spines").
SPINE_OFFSET_PT = 4.0

#: matplotlib's settings that are not appearance, and are left to the process.
_NOT_STYLE = ("backend", "backend_fallback", "interactive", "toolbar", "timezone", "webagg.", "tk.", "macosx.",
              "keymap.", "savefig.directory", "figure.max_open_warning", "figure.hooks", "animation.")

#: The lab's settings over matplotlib's own defaults, so a process's global settings cannot reach
#: a figure drawn here.
_RC = {key: value for key, value in matplotlib.rcParamsDefault.items() if not key.startswith(_NOT_STYLE)} | {
    # Named, not "serif": a generic family is resolved from the settings when a glyph is looked
    # up, and the lab's figures name their families whatever the process's settings say.
    "font.family": _usable_fonts(font_manager.fontManager.ttflist),
    "font.serif": _usable_fonts(font_manager.fontManager.ttflist),
    "mathtext.fontset": "dejavuserif",
    "font.size": 7.0,
    # Each tick written in full, never as an offset beside the axis ("+3e3"): a reader should not
    # have to add. A multiplier ("1e−16") is still written for numbers too small or large to write,
    # and `polish_problems` refuses it.
    "axes.formatter.useoffset": False,
    "text.color": INK,
    "text.usetex": False,
    "figure.facecolor": PAPER,
    "figure.edgecolor": PAPER,
    "figure.dpi": DPI,
    "figure.titlesize": 9.0,
    "figure.titleweight": "bold",
    "figure.labelsize": 8.0,
    "figure.constrained_layout.use": True,
    "savefig.facecolor": PAPER,
    "savefig.edgecolor": PAPER,
    "savefig.transparent": False,
    "savefig.dpi": "figure",
    "savefig.bbox": None,
    "axes.facecolor": PAPER,
    "axes.edgecolor": HAIRLINE,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "axes.labelsize": 8.0,
    "axes.labelpad": 3.2,
    "axes.titlecolor": INK,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.prop_cycle": cycler(color=list(SERIES_ON_PAPER)),
    "grid.color": HAIRLINE,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.5,
    "lines.markersize": 3.4,
    "patch.edgecolor": PAPER,
    "patch.force_edgecolor": False,
    "legend.frameon": False,
    "legend.fontsize": 7.0,
    "legend.labelcolor": INK,
    "legend.title_fontsize": 7.0,
}
for _axis in ("xtick", "ytick"):
    _RC |= {f"{_axis}.color": HAIRLINE, f"{_axis}.labelcolor": INK, f"{_axis}.labelsize": 7.0,
            f"{_axis}.direction": "out", f"{_axis}.major.size": 3.0, f"{_axis}.major.width": 0.8,
            f"{_axis}.minor.size": 1.8, f"{_axis}.minor.width": 0.6, f"{_axis}.major.pad": 2.1,
            f"{_axis}.minor.pad": 2.1}

#: The gid `no_data` gives its note, which is how `polish_problems` knows an axes said it.
_NO_DATA = "wl_xeval.no_data"

#: Overlap and edge tolerance, in pixels: extents touching within this are not a problem.
_TOLERANCE_PX = 1.0

#: Public methods left as matplotlib wrote them: `cla` is an alias matplotlib forbids overriding,
#: and `get_data_ratio` is compared by identity before an axes may adjust its data limits.
_UNWRAPPED = frozenset({"cla", "get_data_ratio"})

_inside = threading.local()


def _in_lab_rc(method):
    """`method`, run under the lab's settings; its result's new axes adopt them too."""

    @functools.wraps(method)
    def styled(*args, **kwargs):
        if getattr(_inside, "depth", 0):
            return _adopt(method(*args, **kwargs))
        _inside.depth = 1
        try:
            with matplotlib.rc_context(_RC):
                return _adopt(method(*args, **kwargs))
        finally:
            _inside.depth = 0

    return styled


@functools.cache
def _lab_class(base: type) -> type:
    """`base` with every public method run under the lab's settings."""
    names = {name for klass in base.__mro__ for name in vars(klass) if not name.startswith("_")} - _UNWRAPPED
    namespace = {"_wl_lab": True, "__module__": base.__module__, "__qualname__": base.__qualname__}
    for name in names:
        member = next(vars(klass)[name] for klass in base.__mro__ if name in vars(klass))
        if inspect.isfunction(member):
            namespace[name] = _in_lab_rc(member)
    return type(base.__name__, (base,), namespace)


def _adopt(result):
    """Give `result` the lab's style if it is a new axes. Every way of adding axes
    (`subplots`, `subplot_mosaic`, `twinx`, `inset_axes`) ends in a call that returns one."""
    if isinstance(result, Axes) and not getattr(type(result), "_wl_lab", False):
        result.__class__ = _lab_class(type(result))
        if result.name == "rectilinear":
            for side in ("left", "bottom"):
                result.spines[side].set_position(("outward", SPINE_OFFSET_PT))
    return result


def new_figure(width_in: float, height_in: float) -> Figure:
    """A figure `width_in` by `height_in` inches on paper, in ink, laid out so text stays on it.

    Axes are added to it the usual way (`fig.add_subplot()`, `fig.subplots(2, 3)`); each takes
    the lab's style, and so does everything later drawn on it.
    """
    for value in (width_in, height_in):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"a figure's size is a positive number of inches; got {width_in!r} by {height_in!r}")
    with matplotlib.rc_context(_RC):
        fig = _lab_class(Figure)(figsize=(width_in, height_in), dpi=DPI, facecolor=PAPER, edgecolor=PAPER,
                                 layout="constrained")
    FigureCanvasAgg(fig)
    return fig


#: The most layouts `settle` draws: an engineering default. A figure's first layout is made before
#: its tick labels exist, and the next, with them, can move its axes; each later one moves them less.
SETTLE_PASSES = 6


def _placed(fig: Figure) -> list[tuple[float, ...]]:
    """Where the layout puts each axes, in pixels to a thousandth: its room, before a fixed aspect
    shrinks it inside that room (which drawing does again, the same way, every time)."""
    width, height = fig.canvas.get_width_height(physical=True)
    return [tuple(round(float(value) * scale, 3) for value, scale in zip(ax.get_position(original=True).bounds,
                                                                         (width, height, width, height), strict=True))
            for ax in fig.get_axes()]


def settle(fig: Figure) -> None:
    """Lay `fig` out until its axes stop moving by a thousandth of a pixel (at most
    `SETTLE_PASSES` layouts), put each axes exactly there, and keep that layout: a later drawing
    moves nothing, so every rendering, and the polish check, sees the same figure, however often
    and after whatever drawing (wl-xonline's XO-008: a figure's first rendering, laid out before its
    tick labels existed, differed from its second; and a layout that only nears its fixed point
    moves its marks by a fraction of a pixel at each drawing, which their edges show). A figure is
    settled once, so it is finished before it is first rendered or checked."""
    if getattr(fig, "_wl_settled", False):
        return
    renderer = fig.canvas.get_renderer()
    with matplotlib.rc_context(_RC):
        before = None
        for _ in range(SETTLE_PASSES):
            fig.draw(renderer)
            after = _placed(fig)
            if after == before:
                break
            before = after
    width, height = fig.canvas.get_width_height(physical=True)
    fig.set_layout_engine("none")
    for ax, (x0, y0, dx, dy) in zip(fig.get_axes(), after, strict=True):
        ax.set_position((x0 / width, y0 / height, dx / width, dy / height))
    fig._wl_settled = True


def render_png(fig: Figure) -> bytes:
    """The figure as PNG bytes, at its own size and resolution, carrying no software stamp. It is
    settled first (`settle`), so one figure renders to the same bytes each time, before or after
    any other drawing of it."""
    settle(fig)
    buffer = io.BytesIO()
    with matplotlib.rc_context(_RC):
        fig.savefig(buffer, format="png", dpi=fig.dpi, facecolor=fig.get_facecolor(),
                    edgecolor=fig.get_edgecolor(), metadata={"Software": None})
    return buffer.getvalue()


def no_data(ax: Axes, text: str = "no data") -> None:
    """Say, in the middle of `ax`, that it has nothing to show, and hide its empty frame."""
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=QUIET, fontsize=8.0,
            gid=_NO_DATA)


def ecdf(ax: Axes, values, *, color: str, label: str) -> None:
    """The empirical cumulative distribution of `values`' finite numbers, as a step from 0 to 1.

    Missing and infinite values are left out (a block counts them in its numbers, never here).
    With none left, nothing is drawn, so an axes holding only empty ECDFs needs `no_data`.
    """
    finite = np.asarray(values, dtype=float).ravel()
    finite = np.sort(finite[np.isfinite(finite)])
    if finite.size == 0:
        return
    x = np.concatenate([finite[:1], finite])
    y = np.arange(finite.size + 1) / finite.size
    ax.plot(x, y, drawstyle="steps-post", color=color, label=label)
    ax.set_ylim(0.0, 1.0)


def _drawn_texts(fig: Figure) -> tuple[list[Text], RendererAgg]:
    """Each text artist that drawing `fig` draws, with something to show, and the renderer.

    The figure is drawn once to lay it out and make the ticks its view needs, then again with each
    text artist's `draw` watched. Watching the artist, not the renderer, is what sees multi-line
    text: matplotlib hands the renderer such text line by line, without its artist. Tick labels
    outside the view are never drawn, so never measured.
    """
    renderer = fig.canvas.get_renderer()
    with matplotlib.rc_context(_RC):
        fig.draw(renderer)
        texts = fig.findobj(lambda artist: isinstance(artist, Text))
        drawn: list[Text] = []

        def watched(text: Text):
            draw = text.draw

            def draw_and_record(renderer_):
                if text.get_visible() and text.get_text().strip():
                    drawn.append(text)
                return draw(renderer_)

            return draw_and_record

        for text in texts:
            text.draw = watched(text)
        try:
            fig.draw(renderer)
        finally:
            for text in texts:
                del text.draw
    return drawn, renderer


def _inside_box(inner: Bbox, outer: Bbox) -> bool:
    return (inner.x0 >= outer.x0 - _TOLERANCE_PX and inner.y0 >= outer.y0 - _TOLERANCE_PX
            and inner.x1 <= outer.x1 + _TOLERANCE_PX and inner.y1 <= outer.y1 + _TOLERANCE_PX)


def _overlap(a: Bbox, b: Bbox) -> bool:
    width = min(a.x1, b.x1) - max(a.x0, b.x0)
    height = min(a.y1, b.y1) - max(a.y0, b.y0)
    return width > _TOLERANCE_PX and height > _TOLERANCE_PX


def _clip_region(text: Text) -> Bbox | None:
    """Where a text that clips is cut (its clip box, in pixels), or `None` if it is not."""
    return text.get_clip_box() if text.get_clip_on() else None


def _shows_data(artist) -> bool:
    """Whether a mark draws anything: a line or collection with at least one finite point."""
    if not artist.get_visible():
        return False
    if isinstance(artist, Line2D):
        xy = np.asarray(artist.get_xydata(), dtype=float)
        return bool(xy.size) and bool(np.isfinite(xy).all(axis=1).any())
    if isinstance(artist, Collection):
        if not any(len(path.vertices) for path in artist.get_paths()):
            return False
        offsets = np.asarray(artist.get_offsets(), dtype=float)
        return bool(offsets.size) and bool(np.isfinite(offsets).all(axis=1).any())
    if isinstance(artist, AxesImage):
        return artist.get_array() is not None and np.size(artist.get_array()) > 0
    return True


def _marks(ax: Axes) -> Iterable:
    return [*ax.lines, *ax.collections, *ax.patches, *ax.images, *ax.tables, *ax.artists]


def _says_no_data(ax: Axes) -> bool:
    return any(text.get_gid() == _NO_DATA and text.get_visible() for text in ax.texts)


def _name(ax: Axes, index: int) -> str:
    title = next((ax.get_title(loc) for loc in ("center", "left", "right") if ax.get_title(loc)), "")
    return f"axes {index + 1} ({title!r})" if title else f"axes {index + 1} (untitled)"


#: The most of a figure's height that may stand empty above its highest axes that plots.
EMPTY_ABOVE_MAX = 0.15
#: Formatters that put dates on an axis.
_DATE_FORMATTERS = (mdates.DateFormatter, mdates.AutoDateFormatter, mdates.ConciseDateFormatter)


class DayTicks(Formatter):
    """Days on an axis as plain dates: "Jan 8", "Jan 15", "Feb 1", the year written once, at the
    first tick and at the first tick of each new year ("Jan 1, 2027"); month ticks as "Jul",
    "Jan 2027"; year ticks as "2026". Each tick is read as the calendar day it falls on, with no
    time zone: the axis holds lab days (`day_axis`), never converted."""

    def __call__(self, x, pos=None) -> str:
        return self.format_ticks([x])[0]

    def format_ticks(self, values) -> list[str]:
        days = [mdates.num2date(value).date() for value in values]
        if days and all(day.month == 1 and day.day == 1 for day in days):
            return [str(day.year) for day in days]
        monthly = all(day.day == 1 for day in days)
        out, year = [], None
        for day in days:
            text = f"{day:%b}" if monthly else f"{day:%b} {day.day}"
            if day.year != year:
                text += f" {day.year}" if monthly else f", {day.year}"
                year = day.year
            out.append(text)
        return out


def day_axis(axis) -> None:
    """Put days on `axis` (an `Axis` whose values are `matplotlib.dates.date2num` of lab days):
    ticks at whole days or coarser, labeled by `DayTicks`, with no offset text."""
    locator = mdates.AutoDateLocator(minticks=3, maxticks=6, interval_multiples=True)
    locator.intervald[mdates.HOURLY] = []
    locator.intervald[mdates.MINUTELY] = []
    locator.intervald[mdates.SECONDLY] = []
    locator.intervald[mdates.MICROSECONDLY] = []
    axis.set_major_locator(locator)
    axis.set_major_formatter(DayTicks())


def _date_axis(axis) -> bool:
    return isinstance(axis.get_major_formatter(), (*_DATE_FORMATTERS, DayTicks))


def _empty_above(fig: Figure, placed, height: float) -> float | None:
    """The part of `fig`'s height above its highest axes that plots, less what level text fills
    there (a title, a legend, a row of labels); None without such axes. Upright text does not count
    as filling: a column of it leaves its rows empty across the figure."""
    plots = [ax for ax in fig.get_axes() if ax.get_visible() and ax.axison]
    if not plots:
        return None
    # The room the layout gave each axes, not the box a fixed aspect shrinks it to inside that room.
    top = max(ax.get_position(original=True).y1 for ax in plots) * height
    spans = sorted((max(box.y0, top), min(box.y1, height)) for text, box in placed
                   if box.y1 > top and round(text.get_rotation()) % 180 == 0)
    filled, reach = 0.0, top
    for low, high in spans:
        if high > reach:
            filled += high - max(low, reach)
            reach = high
    return (height - top - filled) / height


def polish_problems(fig: Figure) -> list[str]:
    """What keeps `fig` from being shown: text drawn over other text, text that runs off the
    canvas or is cut by its axes, an axes showing no data that does not say so (`no_data`), an axis
    writing an offset or a multiplier beside its ticks (a date axis, beside its dates), and more
    than `EMPTY_ABOVE_MAX` of the figure's height standing empty above its axes.

    The figure is settled (`settle`), so what is measured is what `render_png` writes, then drawn,
    and every text artist actually drawn (titles, labels, tick labels, legend entries, notes) is
    measured where it landed. `[]` means polished.
    """
    settle(fig)
    texts, renderer = _drawn_texts(fig)
    width, height = fig.canvas.get_width_height(physical=True)
    canvas = Bbox.from_bounds(0, 0, width, height)
    placed = [(text, text.get_window_extent(renderer)) for text in texts]
    problems = []
    for text, box in placed:
        if not _inside_box(box, canvas):
            problems.append(f"text {text.get_text()!r} runs off the canvas")
        elif _clip_region(text) is not None and not _inside_box(box, _clip_region(text)):
            problems.append(f"text {text.get_text()!r} is cut by its axes")
    for (first, first_box), (second, second_box) in combinations(placed, 2):
        if _overlap(first_box, second_box):
            problems.append(f"text {first.get_text()!r} and text {second.get_text()!r} overlap")
    for index, ax in enumerate(fig.get_axes()):
        for axis in (ax.xaxis, ax.yaxis):
            offset = axis.get_offset_text()
            if not (axis.get_visible() and offset.get_visible() and offset.get_text().strip()):
                continue
            if _date_axis(axis):
                problems.append(f"{_name(ax, index)} writes {offset.get_text()!r} beside its dates: label each date "
                                "in full (day_axis)")
            else:
                problems.append(f"{_name(ax, index)} writes {offset.get_text()!r} beside its ticks: write each tick "
                                "in full, in a unit that needs no multiplier")
    empty = _empty_above(fig, placed, height)
    if empty is not None and empty > EMPTY_ABOVE_MAX:
        problems.append(f"{empty:.0%} of the figure's height stands empty above its axes (at most "
                        f"{EMPTY_ABOVE_MAX:.0%})")
    for index, ax in enumerate(fig.get_axes()):
        if ax.get_visible() and not _says_no_data(ax) and not any(_shows_data(mark) for mark in _marks(ax)):
            problems.append(f"{_name(ax, index)} shows no data and does not say so: call no_data(ax)")
    return problems
