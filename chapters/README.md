# Chapters

One folder per chapter, numbered to follow book order. Every chapter has the same shape:

- `README.md` – chapter notes and notebook map
- `*.ipynb` – the runnable notebooks, at the chapter root (CI renders every one it finds, skipping `deprecated/`)
- `data/` – chapter data, loaded as `data/` from a notebook; small reference files the notebooks load by default are committed, larger downloaded and generated files are gitignored
