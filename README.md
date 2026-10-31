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
| 3 | VLA | `chapters/03-vla` |
| 4 | JEPA | `chapters/04-jepa` |
| 5 | Double Descent | `chapters/05-double-descent` |
| 6 | The Bitter Lesson | `chapters/06-the-bitter-lesson` |
| 7 | Reinforcement Learning | `chapters/07-reinforcement-learning` |
| 8 | Subliminal Learning | `chapters/08-subliminal-learning` |

## Chapter layout

Every chapter folder has the same shape:

```
chapters/<NN>-<topic>/
  README.md      chapter notes and notebook map
  *.ipynb        the runnable notebooks, at the chapter root
  data/          chapter data, loaded as data/ from a notebook
```

Small reference data that the notebooks load by default is committed (for example in ResNets, Grokking, and Reinforcement Learning). Anything larger is downloaded or generated locally, and gitignored, so `data/` stays in the repo but large artifacts are not committed.

## Browser notebooks (JupyterLite)

The GitHub Pages workflow builds a browser-based JupyterLab site from `chapters/`, so any notebook can be opened without a local install.

The PyTorch notebooks (ResNets, Grokking, Reinforcement Learning) will not run there as PyTorch is not available in the Pyodide kernel. Run those locally with the `requirements.txt` environment, or connect the site to a separately hosted Python kernel.

