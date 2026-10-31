# Chapter 2: Grokking

Watch the connected video: https://www.youtube.com/watch?v=D8GOeCFFby4

## Notebook Map

- `02_grokking.ipynb`
  - Setup – imports, model, support methods
  - Discovering grokking – modular addition, the world according to the model
  - Some clues – training a single layer transformer, it groks!, waves and loops
  - Linear probes – sparse probes for sines and cosines
  - Clocks perform modular addition – circles in the probe outputs
  - Deeper into the model – 2D Fourier components, a neuron that adds, the trig identity, the final pieces
  - Putting the pieces together – excluded loss, grokking under the hood

The notebook loads our trained model (`data/grokked_model.pt`), its training
metrics (`data/metrics.npz`), and its excluded loss over training
(`data/excluded_loss.npz`).

To retrain from scratch, set `RUN_TRAINING = True` in section 2.2 (a few
minutes on a GPU). This overwrites these files and also writes
`data/checkpoints.pt`, which the notebook uses to replay training in
Figures 2.10 and 2.19, and to recompute excluded loss in section 2.6. Without
it, the replay plots are skipped.
