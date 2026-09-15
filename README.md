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

On every push to `main` that touches a notebook, CI renders each notebook to per-section SVGs plus extracted PNGs and uploads them to Dropbox. Rendering only discovers notebooks at `chapters/*/notebooks/*.ipynb` — a notebook placed anywhere else is silently skipped.
