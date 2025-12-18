from agents import Random

# Keys corresponding to actions
keys = ('Escape', 'Left', 'Right', 'Up', 'Down', 'space')

class Human:
    """Actions wait for keyboard input."""

    def __init__(self, env):
        """Define by number of possible actions."""
        self.n = env.actions()
        self.gui = env.gui
        if self.gui is None:
            self.__class__ = Random

    def act(self, state):
        """Wait for key press."""
        assert self.gui is not None
        while True:
            with self.gui.cv:
                while len(self.gui.queue) == 0:
                    self.gui.cv.wait()
                event = self.gui.queue.pop()
            try:
                action = keys.index(event.keysym) - 1
            except ValueError:
                continue
            if action == -1:
                raise KeyboardInterrupt()
            if action < self.n:
                break
        return action

    def update(self, reward):
        """No policy; do nothing."""
        pass
