"""Value Iteration on a 10x10 grid-world MDP.

Run:  python value_iteration.py
Saves four plots to the images/ folder.
"""

import os
import numpy as np
import sys
import matplotlib
if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

# --------------
# 10x10 GRID
# --------------
rows, cols = 10, 10

np.random.seed(1)

rewards = np.random.randint(-2, 2, size=(rows, cols))

# Goal state
goal = (9, 9)
rewards[goal] = 20

# Obstacles (penalty states)
obstacles = [(3,3),(3,4),(4,3),(6,7),(7,7)]
for obs in obstacles:
    rewards[obs] = -10

gamma = 0.9
theta = 0.0001

V = np.zeros((rows, cols))

actions = {
    "Up": (-1, 0),
    "Down": (1, 0),
    "Left": (0, -1),
    "Right": (0, 1)
}

def valid(r, c):
    return 0 <= r < rows and 0 <= c < cols


# ----------------------------------
# VALUE ITERATION
# ----------------------------------
def value_iteration(max_iterations=200):
    global V
    history = []
    iteration_table = []

    for iteration in range(max_iterations):
        delta = 0
        new_V = np.copy(V)

        for r in range(rows):
            for c in range(cols):

                if (r, c) == goal:
                    continue

                values = []

                for a in actions.values():
                    nr, nc = r + a[0], c + a[1]

                    if valid(nr, nc):
                        val = rewards[nr, nc] + gamma * V[nr, nc]
                    else:
                        val = rewards[r, c] + gamma * V[r, c]

                    values.append(val)

                best_value = max(values)
                new_V[r, c] = best_value

                delta = max(delta, abs(best_value - V[r, c]))

        V = new_V
        history.append(np.sum(V))
        iteration_table.append(V.flatten())

        if delta < theta:
            break

    return history, iteration_table


# ----------------------------------
# POLICY EXTRACTION
# ----------------------------------
def get_policy():
    policy = np.empty((rows, cols), dtype='<U5') # Changed dtype to ensure full action names are stored

    for r in range(rows):
        for c in range(cols):

            if (r, c) == goal:
                policy[r, c] = "G"
                continue

            best = -1e9
            best_action = None

            for name, a in actions.items():
                nr, nc = r + a[0], c + a[1]

                if valid(nr, nc):
                    val = rewards[nr, nc] + gamma * V[nr, nc]
                else:
                    val = rewards[r, c] + gamma * V[r, c]

                if val > best:
                    best = val
                    best_action = name

            policy[r, c] = best_action

    return policy


os.makedirs('images', exist_ok=True)

# RUN
history, table = value_iteration()
policy = get_policy()

print(f"Converged in {len(history)} iterations")
print("Final Value Function")
print(V)

print("\nOptimal Policy")
print(policy)


# SAVE ITERATION TABLE
df = pd.DataFrame(table)
print("\nIteration Table")
print(df)


# -----------------------------
# PLOT 1 : REWARD MAP
# -----------------------------
plt.figure(figsize=(6,6))
plt.imshow(rewards)
plt.title("Reward Structure (10x10 Dataset)")
plt.colorbar()
plt.savefig('images/reward_map.png', dpi=150, bbox_inches='tight')
plt.show()


# -----------------------------
# PLOT 2 : VALUE HEATMAP
# -----------------------------
plt.figure(figsize=(6,6))
plt.imshow(V)
plt.title("Value Function Heatmap")
plt.colorbar()
plt.savefig('images/value_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()


# -----------------------------
# PLOT 3 : POLICY MAP
# -----------------------------
arrow = {
    "Up": (0,-0.3),
    "Down": (0,0.3),
    "Left": (-0.3,0),
    "Right": (0.3,0)
}

plt.figure(figsize=(6,6))
plt.imshow(V)

for r in range(rows):
    for c in range(cols):
        if policy[r,c] != "G":
            dx,dy = arrow[policy[r,c]]
            plt.arrow(c,r,dx,dy,head_width=0.15)

plt.title("Optimal Policy Map")
plt.savefig('images/policy_map.png', dpi=150, bbox_inches='tight')
plt.show()


# -----------------------------
# PLOT 4 : CONVERGENCE
# -----------------------------
plt.figure()
plt.plot(history)
plt.title("Value Iteration Convergence")
plt.xlabel("Iterations")
plt.ylabel("Total Value")
plt.savefig('images/convergence_curve.png', dpi=150, bbox_inches='tight')
plt.show()

print("Total value after convergence:", np.sum(V))
