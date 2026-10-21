# Chapter 7: Reinforcement Learning

Connected video coming soon.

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
