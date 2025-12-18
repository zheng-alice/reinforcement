import numpy as np
import tkinter as tk
import threading
import sys
import os

# GUI constants
GRID = 72
PAD = 25
AGT = 15
BRD = 7

class Gridworld:
    """Grid-like 2D navigatable environment."""

    class GUI(threading.Thread):
        """Display world with optional policy values."""

        # Queue for keypresses on window
        cv = threading.Condition(threading.Lock())
        queue = []
        def push(self, event):
            """Add keypress to queue."""
            with self.cv:
                self.queue.append(event)
                self.cv.notify()

        def __init__(self, world, delay=25):
            """
            Render the gridworld.

            world : The environment to render.
            delay : Time (ms) between frames.
            """
            self.world = world
            self.delay = delay
            self.agent = None
            self.policy = None
            self.moved = True
            threading.Thread.__init__(self)
            self.start()

        def close(self):
            """Close the window."""
            self.root.quit()

        def callback(self):
            """Shut down driver and self."""
            os._exit(0)

        def run(self):
            """Create window and start update cycle."""
            self.root = tk.Tk()
            self.root.title("Gridworld")
            self.root.protocol("WM_DELETE_WINDOW", self.callback)

            N, M = self.world.reward.shape
            self.canvas = tk.Canvas(self.root,
                width = M*GRID + 2*PAD,
                height = N*GRID + 2*PAD)
            self.canvas.pack()

            # Impassables
            for i, j in np.argwhere(self.world.travel == False):
                x = PAD + j*GRID
                y = PAD + i*GRID
                self.canvas.create_rectangle(x, y, x+GRID, y+GRID, fill="gray", outline="")

            # Rewards
            for i, j in np.argwhere(~np.isclose(self.world.reward, 0)):
                x = PAD + j*GRID
                y = PAD + i*GRID
                color = "red" if self.world.reward[i, j] < 0 else "lime"
                self.canvas.create_rectangle(x, y, x+BRD, y+GRID, fill=color, outline="")
                self.canvas.create_rectangle(x+BRD, y, x+GRID, y+BRD, fill=color, outline="")
                self.canvas.create_rectangle(x+GRID-BRD, y+BRD, x+GRID, y+GRID, fill=color, outline="")
                self.canvas.create_rectangle(x+BRD, y+GRID-BRD, x+GRID-BRD, y+GRID, fill=color, outline="")
                self.canvas.create_rectangle(x+BRD, y+BRD, x+GRID-BRD, y+GRID-BRD, fill="")

            # Gridlines
            for i in range(N+1):
                y = PAD + i*GRID
                self.canvas.create_line(PAD, y, PAD + M*GRID, y)
            for j in range(M+1):
                x = PAD + j*GRID
                self.canvas.create_line(x, PAD, x, PAD + N*GRID)

            self.canvas.bind_all('<Key>', self.push)
            self.root.after(self.delay, self.update)
            self.root.mainloop()

        def update(self):
            """Update cycle: render if changed."""
            self.root.after(self.delay, self.update)
            
            if not self.moved:
                return
            self.moved = False
            
            if self.agent is not None:
                self.canvas.delete(self.agent)
            if self.policy is not None:
                for obj in self.policy:
                    self.canvas.delete(obj)

            # Quality policy
            if hasattr(self.world.agent, 'Q'):
                self.policy = []
                lo, hi = min(np.min(self.world.reward, -1)), max(np.max(self.world.reward, 1))
                for i, j in np.argwhere(self.world.travel):
                    x = PAD + j*GRID
                    y = PAD + i*GRID
                    brd = 0 if np.isclose(self.world.reward[i, j], 0) else BRD
                    xx, yy = [x+brd, x+GRID-brd], [y+brd, y+GRID-brd]
                    corners = [(xx[0], yy[0]), (xx[1], yy[0]), (xx[1], yy[1]), (xx[0], yy[1])]
                    for k, a in enumerate((0, 2, 1, 3)):
                        value = self.world.agent.Q[(j, i)][a]
                        clip = lambda x: min(max(int(255*x), 0), 255)
                        r, g = clip(1-value/hi), clip(1-value/lo)
                        color = f"#{r:02x}{g:02x}{min(r, g):02x}"
                        self.policy.append(self.canvas.create_polygon(
                            [x+GRID/2, y+GRID/2, *corners[k], *corners[k-1]],
                            fill=color, outline="black", stipple="gray50"))

            # Moving agent
            x = PAD + self.world.x*GRID
            y = PAD + self.world.y*GRID
            self.agent = self.canvas.create_oval(
                x+AGT, y+AGT, x+GRID-AGT, y+GRID-AGT, fill="yellow")
            

    def reset(self):
        """Move agent to beginning position."""
        self.x, self.y = 0, 0
        if self.gui:
            self.gui.moved = True

    def __init__(self, reward, travel, render=False):
        """
        Define new environment by the given matrices.
        Agent starts at coordinate (0, 0).
        Goal is any cell with the highest reward.

        reward : Points given for reaching this cell.
        travel : Whether this cell is traversable.
        epsilon : Probability of action corruption.
        render : Whether to display a GUI.
        """
        self.reward = reward
        self.travel = travel
        self.goals = np.argwhere(
            self.reward == np.max(self.reward)
        ).tolist()
        self.gui = self.GUI(self) if render else None
        self.reset()

    def state(self):
        """Current state of the environment."""
        return self.x, self.y

    def actions(self):
        """Number of possible actions."""
        return 4

    def step(self, action):
        """Perform action and receive a reward."""
        assert action < self.actions()
        dx = [-1, 1, 0, 0]
        dy = [0, 0, -1, 1]
        x_new = self.x + dx[action]
        y_new = self.y + dy[action]
        N, M = self.reward.shape
        if 0 <= x_new < M and 0 <= y_new < N \
            and self.travel[y_new, x_new]:
            self.x = x_new
            self.y = y_new
        if (self.gui is not None):
            self.gui.moved = True
        return self.reward[self.y, self.x]

    def done(self):
        """Whether a goal state is reached."""
        return [self.y, self.x] in self.goals

    def converged(self):
        """Starting state has a guaranteed reward."""
        return (hasattr(self.agent, 'Q') and
                (0, 0) in self.agent.Q and
                max(self.agent.Q[(0, 0)]) >
                sys.float_info.epsilon)

    def save(self, file):
        """Save environment definition to the specified file."""
        np.savez(file,
            reward = self.reward,
            travel = self.travel)

    @staticmethod
    def load(file, epsilon=0.05, render=False):
        """Load new environment from the specified file."""
        npz = np.load(file)
        return Gridworld(npz['reward'], npz['travel'], render)
