# Chapter 7: Reinforcement Learning

## Notebook Map

- `07_reinforcement_learning.ipynb`
  - Setup – imports, support methods, policy and environment, plotting helpers
  - A supervised cart pole agent
  - The champion has arrived
  - Reinforcement learning – the average return landscape
  - A tale of two policies
  - Learning needs randomness
  - The policy gradient – game trees, the gradient of the probability of a trajectory, training with the policy gradient
  - Sucking supervision through a straw
  - GRPO

The average return landscapes in `data/` take hours to compute. To recompute
them yourself, run `return_landscape_sweep.ipynb` (deterministic policy) or
`return_landscape_sweep_stochastic.ipynb` (stochastic policy). Both save their
progress after every row of the grid and resume where they left off.

Also in this folder:

- `exercise_supporting_code.ipynb` – code behind the chapter exercises
- `play_cartpole.html` – play cart pole in the browser and record your own games, downloadable as JSON or CSV
- `data/champion_cartpole_game.json`, `data/sw_cartpole_game.json` – the recorded human games (Stephen's and the Champion's) that the supervised agents learn from
