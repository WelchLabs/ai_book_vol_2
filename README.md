# The Welch Labs Illustrated Guide to AI, Volume 2

Code and notebooks for Volume 2, organized by chapter so you can read a topic and then play with the experiments behind it.

## Getting started

```
pip install -r requirements.txt
```

Then open a chapter folder and run the notebooks there.

## Chapters

| Chapter | Topic | Folder |
| --- | --- | --- |
| 1 | ResNets | `chapters/01-resnets` |
| 2 | Grokking | `chapters/02-grokking` |
| 3 | Double Descent | `chapters/03-double-descent` |
| 4 | Subliminal Learning | `chapters/04-subliminal-learning` |
| 5 | VLA | `chapters/05-vla` |
| 6 | JEPA | `chapters/06-jepa` |
| 7 | The Bitter Lesson | `chapters/07-the-bitter-lesson` |
| 8 | Reinforcement Learning | `chapters/08-reinforcement-learning` |

## Chapter layout

Every chapter folder has the same shape:

```
chapters/<NN>-<topic>/
  README.md      chapter notes and notebook map
  *.ipynb        the runnable notebooks, at the chapter root
  data/          chapter data, loaded as data/ from a notebook
```

Downloaded and generated data is gitignored, so `data/` stays in the repo but large artifacts are not committed.

## Browser notebooks (JupyterLite)

The GitHub Pages workflow builds a browser-based JupyterLab site from `chapters/`, so any notebook can be opened without a local install.

The PyTorch notebooks (ResNets, Grokking) will not run there as PyTorch is not available in the Pyodide kernel. Run those locally with the `requirements.txt` environment, or connect the site to a separately hosted Python kernel.

