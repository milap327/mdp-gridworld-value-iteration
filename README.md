# MDP Grid-World Navigation with Value Iteration

A from-scratch implementation of **Value Iteration** on a 10×10 grid-world Markov Decision Process, using only NumPy, Pandas and Matplotlib (no reinforcement-learning library).

## Problem
An agent moves on a 10×10 grid and must reach a goal cell while avoiding penalty cells. The task is to compute the optimal value of every cell and the best action to take in each one.

## Approach
| Item | Setting |
| --- | --- |
| States | 100 (one per grid cell) |
| Actions | 4 (Up, Down, Left, Right); moving off the grid keeps the agent in place |
| Rewards | Random small rewards from -2 to 1 per cell, goal cell = +20 at (9, 9), five obstacle cells = -10 |
| Discount factor (gamma) | 0.9 |
| Convergence threshold | 0.0001 |
| Algorithm | Value Iteration using the Bellman optimality update, then a greedy policy extracted from the converged values |

## Results
- Converged in **89 iterations**.
- The value function rises towards the goal and dips around the obstacle cells at (3,3), (3,4), (4,3), (6,7) and (7,7).
- The goal cell is terminal, so its value stays 0 and shows as the dark cell in the heatmap.
- Following the greedy policy from each start cell, **32 of the 99 non-goal cells reach the goal**. The other cells settle into loops over neighbouring +1 reward cells, because looping on +1 rewards (worth about 1 / (1 - 0.9) = 10 in total) beats walking a long way to a one-time +20 goal reward. This is a reward-design effect, not a bug in the algorithm.

| Reward map | Value heatmap |
| --- | --- |
| ![Reward map](images/reward_map.png) | ![Value heatmap](images/value_heatmap.png) |

| Optimal policy | Convergence |
| --- | --- |
| ![Policy map](images/policy_map.png) | ![Convergence curve](images/convergence_curve.png) |

## How to run
```
pip install -r requirements.txt
python value_iteration.py
```
The script prints the iteration count, final values and policy, and saves the four plots to `images/`. The random seed is fixed, so results are reproducible.

## Limitations and next steps
- Reward design: making the goal reward larger, or giving every step a small cost, would make the agent head for the goal from every cell.
- Deterministic moves only; the environment is a fixed random grid.
- Stochastic transitions (the agent sometimes slips)
- Larger grids and comparison with Policy Iteration or Q-learning

## Tech
Python, NumPy, Pandas, Matplotlib
