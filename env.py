import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class GridWorldEnv:
    def __init__(self, grid_size=(5, 5), start=(0, 0), goals=[(4, 4)], obstacles=[(1, 1), (2, 2)]):
        self.grid_size = grid_size
        self.start = start
        self.goals = goals
        self.obstacles = obstacles
        self.action_space = ['up', 'down', 'left', 'right']
        self.agent_pos = self.start

        # Variables for animation
        self.fig = None
        self.ax = None
        self.agent_patch = None
        self.texts = []
        self.arrow_patches = []

    def reset(self):
        self.agent_pos = self.start
        return self.agent_pos

    def step(self, action):
        x, y = self.agent_pos
        if action == 'up':
            x = max(0, x - 1)
        elif action == 'down':
            x = min(self.grid_size[0] - 1, x + 1)
        elif action == 'left':
            y = max(0, y - 1)
        elif action == 'right':
            y = min(self.grid_size[1] - 1, y + 1)
        next_pos = (x, y)
        reward, done = 0, False
        if next_pos in self.obstacles:
            next_pos = self.agent_pos  # Can't move into obstacle
            reward = -1
        elif next_pos in self.goals:
            reward = 10
            done = True
        self.agent_pos = next_pos
        return next_pos, reward, done

    def initialize_render(self, values=None, policy=None):
        # Prepare static grid for animation
        if self.fig is None or self.ax is None:
            self.fig, self.ax = plt.subplots(figsize=(self.grid_size[1], self.grid_size[0]))
        self.ax.clear()
        self.texts = []
        self.arrow_patches = []

        self.ax.set_xlim(-0.5, self.grid_size[1] - 0.5)
        self.ax.set_ylim(-0.5, self.grid_size[0] - 0.5)
        self.ax.set_xticks(np.arange(-.5, self.grid_size[1], 1), minor=True)
        self.ax.set_yticks(np.arange(-.5, self.grid_size[0], 1), minor=True)
        self.ax.grid(which='minor', color='k', linestyle='-', linewidth=2)
        # Draw obstacles
        for (i, j) in self.obstacles:
            self.ax.add_patch(patches.Rectangle((j - 0.5, i - 0.5), 1, 1, color='black'))
        # Draw goals
        for (i, j) in self.goals:
            self.ax.add_patch(patches.Rectangle((j - 0.5, i - 0.5), 1, 1, color='green'))

        # Draw state values if provided
        if values is not None:
            for x in range(self.grid_size[0]):
                for y in range(self.grid_size[1]):
                    if (x, y) not in self.obstacles:
                        v = values[x, y]
                        self.texts.append(self.ax.text(y, x, f"{v:.1f}", va='center', ha='center', color='red', fontsize=12))
        # Draw policy if provided
        if policy is not None:
            arrow_dict = {'up': (0, -0.3, 0, 0.5), 'down': (0, 0.3, 0, -0.5), 'left': (-0.3, 0, 0.5, 0), 'right': (0.3, 0, -0.5, 0)}
            for x in range(self.grid_size[0]):
                for y in range(self.grid_size[1]):
                    if (x, y) not in self.obstacles and (x, y) not in self.goals:
                        act = policy[x, y]
                        dx, dy, axlen, aylen = arrow_dict.get(act, (0, 0, 0, 0))
                        self.arrow_patches.append(
                            self.ax.arrow(y + dx, x + dy, axlen, aylen, head_width=0.2, head_length=0.2, fc='purple', ec='purple')
                        )
        self.ax.invert_yaxis()
        self.fig.canvas.draw()
        plt.show(block=False)
        plt.pause(0.001)

    def render(self, values=None, policy=None, pause=0.1):
        # Dynamic: Move agent only
        if self.fig is None or self.ax is None:
            self.initialize_render(values, policy)
        if self.agent_patch:
            self.agent_patch.remove()
        i, j = self.agent_pos
        self.agent_patch = self.ax.add_patch(patches.Circle((j, i), 0.3, color='blue'))
        self.fig.canvas.draw_idle()
        plt.pause(pause)  # Pause for animation

    def close_render(self):
        if self.fig:
            plt.close(self.fig)
        self.fig = None
        self.ax = None
        self.agent_patch = None