# Dependencies

One line per dependency: what it is for, its license, and where and when the license was read.
A new dependency needs a one-line reason in `pyproject.toml`, a `third_party` (or `requires`) entry
in `wl.yaml`, and a line here, in the same commit (CLAUDE.md, "Dependency policy"). A license not
read from the project's own files is marked UNVERIFIED.

## Runtime

- **Python** (`>=3.11`) — `tomllib` reads a task's declaration. License: the Python Software Foundation License Version 2, the `LICENSE.txt` shipped with Python 3.13.9, read 2026-12-06.
- **numpy** (`>=1.26`) — the arrays every block computes on. License: `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`, the `License-Expression` of numpy 2.5.5's wheel, with its `LICENSE.txt`, read 2026-12-06.
- **pydantic** (`>=2`) — the session model, the declaration, the report and their JSON Schemas. License: MIT, the `LICENSE` in pydantic 2.14.4's wheel, read 2026-12-06.
- **matplotlib** (`>=3.8`) — each block's figures, drawn headless to PNG. License: the Matplotlib License, a PSF-based permissive license ("License agreement for matplotlib versions 1.3.0 and later"), the `LICENSE` in matplotlib 3.11.2's wheel, read 2026-12-06.

## Development and tests

- **pytest** (`>=8`, extra `dev`) — the suite. License: MIT, the `LICENSE` in pytest 9.2.0's wheel, read 2026-12-06.
- **coverage** (`>=7.10`, extra `dev`) — what the suite covers. License: Apache-2.0, the `LICENSE.txt` and `NOTICE.txt` in coverage 7.18.0's wheel, read 2026-12-06.
- **pyyaml** (`>=6`, extra `test`) — what wl-preproc's readers need in order to import, and how `tests/test_skeleton.py` reads `wl.yaml`. License: MIT, the `LICENSE` in PyYAML 6.0.4's wheel, read 2026-12-06.

## Lab packages (checkouts, not installed by `pip install -e .`)

- **wl-xpreproc** (wl-preproc until 2026-12-06) — its readers of the rig record and the canonical NWB, pinned at `6f39f2e4f46e6a9cbd8447ad3924d9afb9626d88` (`wl.yaml`). License: Apache-2.0, as GitHub reports for westerberg-lab-be/wl-xpreproc, read 2026-12-07.
- **wl-sync** — imported by wl-xpreproc's readers; CI installs it alone at the commit wl-xpreproc's `pyproject.toml` pins. License: Apache-2.0, as GitHub reports for westerberg-lab-be/wl-sync, read 2026-12-06.
- **wl-xtasks** — each task's analysis declaration. License: Apache-2.0, as GitHub reports, read 2026-12-06.
- **wl-xcon** — `docs/references/library.bib`, the citation library. License: Apache-2.0; this repository's `LICENSE` is a byte copy of its file (`tests/test_skeleton.py`).
