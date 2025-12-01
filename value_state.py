import numpy as np
import time
from env import GridWorldEnv

GAMMA = 0.9
THETA = 1e-3

def value_iteration(env):
    V = np.zeros(env.grid_size)
    policy = np.full(env.grid_size, 'up', dtype='<U5')
    while True:
        delta = 0
        for x in range(env.grid_size[0]):
            for y in range(env.grid_size[1]):
                state = (x, y)
                if state in env.obstacles:
                    continue
                if state in env.goals:
                    V[state] = 0  # Value at goal
                    continue
                v = V[state]
                values = []
                for a in env.action_space:
                    env.agent_pos = state
                    next_state, reward, _ = env.step(a)
                    values.append(reward + GAMMA * V[next_state])
                best = np.max(values)
                best_act = env.action_space[np.argmax(values)]
                V[state] = best
                policy[state] = best_act
                delta = max(delta, abs(v - V[state]))
        if delta < THETA:
            break
    return V, policy

def demo_value_iteration_agent():
    env = GridWorldEnv(grid_size=(6,6), start=(0,0), goals=[(5,5)], obstacles=[(2, 2), (2,3)])
    V, policy = value_iteration(env)
    env.agent_pos = env.start
    env.initialize_render(values=V, policy=policy)  # Ouvre la grille avec les valeurs/policy

    # Now run following optimal policy
    state = env.start
    done = False
    while not done:
        env.agent_pos = state
        env.render(values=V, policy=policy, pause=0.2)
        action = policy[state]
        state, _, done = env.step(action)
    env.close_render()

if __name__ == "__main__":
    demo_value_iteration_agent()