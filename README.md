# The Welch Labs Illustrated Guide to AI, Volume 2

Code and notebooks for Volume 2, organized by chapter so you can read a topic and then play with the experiments behind it.

## Getting started

```
pip install -r requirements.txt
```

Then open a chapter's `notebooks/` folder and run the notebooks there.

## Chapters

| Chapter | Topic | Folder |
| --- | --- | --- |
| 1 | The Bitter Lesson | N/A |
| 2 | Reinforcement Learning | `chapters/02-reinforcement-learning` |
| 3 | ResNets | `chapters/03-resnets` |
| 4 | VLA | `chapters/04-vla` |
| 5 | JEPA | `chapters/05-jepa` |
| 6 | Double Descent | `chapters/06-double-descent` |
| 7 | Grokking | `chapters/07-grokking` |
| 8 | Subliminal Learning | `chapters/08-subliminal-learning` |

## Chapter layout

Every chapter folder has the same shape:

```
chapters/<NN>-<topic>/
  README.md      chapter notes and notebook map
  notebooks/     the runnable notebooks
  data/          chapter data, loaded as ../data/ from a notebook
```

Downloaded and generated data is gitignored, so `data/` stays in the repo but large artifacts are not committed.

## Browser notebooks (JupyterLite)

The GitHub Pages workflow builds a browser-based JupyterLab site from `chapters/`, so any notebook can be opened without a local install.

The PyTorch notebooks (ResNets, Grokking) will not run there — PyTorch is not available in the Pyodide kernel. Run those locally with the `requirements.txt` environment, or connect the site to a separately hosted Python kernel.

## Rendered output

On every push to `main`, CI re-renders **every** notebook with
`tools/converter.py` and uploads the result to Dropbox — not just the notebooks
that changed, so a renderer tweak lands everywhere at once. Rendering only
discovers notebooks at `chapters/*/notebooks/*.ipynb` — a notebook placed
anywhere else is silently skipped.

Each notebook becomes one folder:

```
build/<chapter>/<notebook>/
  <notebook>_00_<section>.svg   one SVG per `#`/`##` heading
  images/                       every output image, in its original bytes
  index.json                    the sections and images that were written
```

The SVGs are self-contained (fonts declared as stacks, images embedded), sized to
a fixed 900pt page, and colored from the Volume II palette, so they drop straight
into the book layout.

LaTeX in markdown cells — `$inline$` and `$$display$$` — is typeset for real, by
matplotlib's mathtext, and embedded as outlines rather than text, so equations do
not depend on a math font wherever the page is opened. Rendering therefore wants
matplotlib installed; without it, equations fall back to a unicode approximation
and everything else renders the same.

Render locally with:

```
python tools/converter.py --out-dir build             # every chapter
python tools/converter.py --notebook chapters/03-resnets/notebooks/03_resnets.ipynb --out-dir build
```

Useful flags: `--width` (page width), `--font-size`, `--section-level 0` (one SVG
per notebook instead of one per section), `--max-output-lines` (0 keeps long
output whole), `--keep-reprs` (keep `<Figure size ...>` text next to figures),
`--no-images`.

### Dropbox sync

`tools/dropbox_upload.py` compares every rendered file against Dropbox using
Dropbox's own content hash and uploads only what is new or genuinely different.
Renders are deterministic, so a push that does not change a notebook uploads
nothing at all.

```
python tools/dropbox_upload.py --build-dir build            # sync changed files
python tools/dropbox_upload.py --build-dir build --check    # report, upload nothing
python tools/dropbox_upload.py --build-dir build --prune    # also delete remote leftovers
```

Files that exist in Dropbox but are no longer produced by the render (a renamed
section, say) are reported as `[stale]` and left alone; `--prune` deletes them.
Credentials come from `DROPBOX_APP_KEY`, `DROPBOX_APP_SECRET`,
`DROPBOX_REFRESH_TOKEN`, and optionally `DROPBOX_BASE_PATH`.

`python tools/test_converter.py` and `python tools/test_dropbox_upload.py` run
the self-tests for both tools; CI runs them before rendering.
