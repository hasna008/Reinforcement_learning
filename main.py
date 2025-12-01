import matplotlib.pyplot as plt
import numpy as np
from env import GridEnv
from agents_rand import RandomAgent
from value_state import ValueIterationAgent
import time
import random
# ---------------------------
# CRÉATION ENVIRONNEMENT
# ---------------------------
env = GridEnv(
    width=6,
    height=6,
    start=(0, 0),
    goal=(5, 5),
    obstacles=[(2,2), (3,3)]
)

agent = ValueIterationAgent(env)
agent.run_value_iteration()

# ---------------------------
# AFFICHAGE GRID + VALUES
# ---------------------------
def draw_grid(env, V, agent_pos):
    fig, ax = plt.subplots(figsize=(5,5))
    ax.set_xticks(np.arange(env.width+1))
    ax.set_yticks(np.arange(env.height+1))
    ax.grid()

    # STATE VALUES
    for (x, y), v in V.items():
        ax.text(x + 0.5, y + 0.5, f"{v:.1f}", ha="center", va="center")

    # OBSTACLES
    for (x, y) in env.obstacles:
        ax.add_patch(plt.Rectangle((x, y), 1, 1, color="black"))

    # GOAL
    gx, gy = env.goal
    ax.add_patch(plt.Rectangle((gx, gy), 1, 1, color="green"))

    # AGENT
    ax.add_patch(plt.Rectangle(agent_pos, 1, 1, color="blue", alpha=0.5))

    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.invert_yaxis()
    plt.pause(0.3)
    plt.show(block=False)

# ---------------------------
# ANIMATION
# ---------------------------
state = env.reset()

for _ in range(30):
    draw_grid(env, agent.V, state)

    action = agent.act(state)
    state, _, done = env.step(action)

    if done:
        draw_grid(env, agent.V, state)
        print("Goal reached!")
        break
