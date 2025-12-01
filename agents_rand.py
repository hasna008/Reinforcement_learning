import time
import numpy as np
from env import GridWorldEnv

def run_random_agent():
    env = GridWorldEnv(grid_size=(6,6), start=(0,0), goals=[(5,5)], obstacles=[(2, 2), (2, 3)])
    obs = env.reset()
    done = False
    env.initialize_render()  # Ouvre une seule fenêtre
    while not done:
        action = np.random.choice(env.action_space)
        obs, reward, done = env.step(action)
        env.render()
        time.sleep(0.1)
    env.close_render()  # Ferme la fenêtre à la fin

if __name__ == "__main__":
    run_random_agent()