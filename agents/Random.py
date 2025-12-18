from random import randint, uniform

class Random:
    """Perform actions with equal probability."""

    def __init__(self, env):
        """Define by number of possible actions."""
        self.n = env.actions()

    def act(self, state):
        """Random action."""
        return (randint(0, self.n-1)
                if isinstance(self.n, int) else
                uniform(-1, 1))

    def update(self, reward):
        """No policy; do nothing."""
        pass
