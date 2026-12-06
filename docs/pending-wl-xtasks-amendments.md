# Asks of wl-xtasks

wl-xeval's asks of wl-xtasks, written here in the requesting repository for wl-xtasks to accept, amend or refuse,
following the lab's `pending-wl-*-amendments.md` convention. They come from wl-xeval's design
([`superpowers/specs/2026-12-06-base-analyses-design.md`](superpowers/specs/2026-12-06-base-analyses-design.md),
approved by the PI 2026-12-06) and its plan
([`superpowers/plans/2026-12-06-wl-xeval.md`](superpowers/plans/2026-12-06-wl-xeval.md), "The asks of other
repositories" and "The declaration"). **They are asks, not builds:** wl-xtasks makes its own edits, with the PI, as
every change to the library is made.

**Read against** wl-xtasks' `main` at `3de82c2` and its `paradigms` branch at `3fb594e` (2026-12-06), and wl-xcon's
paradigms design on its `paradigms` branch at `f52868d9` (`docs/superpowers/specs/2026-12-02-paradigms-design.md`).
On `main`, `tasks/` holds `popout_search.py` alone, and `.github/workflows/` holds `manifest.yml` alone. The
paradigms build, awaiting its review and the PI, adds the config folder `tasks/popout_search/` (with `standard.py`),
the `Index` workflow that runs `wlx describe . --check`, and the config folders' line in `CLAUDE.md`'s "Where things
go".

---

## X1. A task's analysis declaration, beside its configs

**Status:** sent 2026-12-06

**What is asked.**
- **The file:** `tasks/<task name>/analysis.toml`, in the task's config folder, named by its declared name. wl-xeval
  defines its format (format 1; its plan, "The declaration"), exported as `docs/schemas/declaration.json` with the
  plan's T3.
- **`CLAUDE.md`'s "Where things go"** gains a line for it.
- **A CI step** that checks every declaration against the lab's library:
  `wlxe check tasks/*/analysis.toml --library <wl-xcon>/docs/references/library.bib`. It could sit in its own
  workflow, as the manifest and index checks each do; that is wl-xtasks' call.

**Why:** the declaration lives with its task, as configs do (design, call 5), and four things make that place safe.
- **It is outside the task's hash by construction.** wl-xcon's `describe` and its checks read only `paradigms/*.py`,
  `tasks/*.py` and `tasks/*/*.py` (`wl_xcon/library.py:1586`, `_library_files`), and a config folder's `*.py`
  (`:1257`, `_config_entries`). A task's version hashes the built `Task` (paradigms design §5.3). So a threshold
  change is not a new task version, as the design asks (call 5), and a `.toml` is never read as a config.
- **It is data:** the server reads it with Python's `tomllib` and runs no task-repository code.
- **A folder in `tasks/` is invisible to the rig** (paradigms design §5.1), so the file costs the rig nothing.
- **A check in CI keeps a bad declaration out of `main`:** an unknown block, a setting its block refuses, or a
  basis citing a key absent from the library (the plan's "Checks").

**Until it arrives:** wl-xeval's tests read declarations from their own fixtures. `wlxe check` exists from wl-xeval's
T4, so the CI step can only be added once that is on wl-xeval's `main`. Until a task has a declaration, `wlxe run`
reports that task's status as `no_declaration` and runs no block for it (the plan's "The run").

## X2. The pop-out's declaration

**Status:** sent 2026-12-06

**What is asked.** Add `tasks/popout_search/analysis.toml`, the pop-out's declaration, once the PI approves it.
wl-xeval's plan proposes it in T13: its six blocks, their settings, and its expectations, each with its basis (a paper
from the library, his own dated rule, or an engineering default).

**Why:** the pop-out is the lab's first training task, and its base analyses are the first the PI asked for (design,
Goals 3). Its expectations are his to set: he gave "80% of the last 50 trials" as the stage bar, and the rest are
proposed to him (design, call 6; "Open for the PI").

**Until it arrives:** this is a notice, not yet a request. wl-xeval writes the declaration in its own tests and sample
reports, and sends it here only after the PI approves it. Not before X1's folder and CI step exist.
