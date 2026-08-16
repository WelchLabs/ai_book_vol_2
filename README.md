# The Welch Labs Illustrated Guide to AI, Volume 2

Code and notebooks for Volume 2, organized by chapter so you can read a topic and then play with the experiments behind it.

## Getting started

```
pip install -r requirements.txt
```

Then open any chapter folder and run its notebooks.

## Browser notebooks (JupyterLite)

The GitHub Pages workflow builds a browser-based JupyterLab site from the
`chapters/` directory. Its Pyodide kernel preloads NumPy, Matplotlib, and
scikit-learn; use the included JupyterLite smoke-test notebook to confirm that
the browser runtime has started correctly.

The Grokking notebooks are PyTorch notebooks and require a normal Python
environment. PyTorch is not available in the browser-based Pyodide kernel, so
run those notebooks locally with the main `requirements.txt` environment (or
connect the site to a separately hosted Python kernel).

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

Each chapter folder contains:

- `notebooks/` — the runnable notebooks for that chapter.
- `data/` — chapter data, loaded with relative paths (e.g. `data/...`). Downloaded or generated files are gitignored, so the folder stays in the repo but large data is not committed.
