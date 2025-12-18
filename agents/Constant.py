class Constant:
    """Take the first action every time."""

    def __init__(self, env):
        """Continuous or discrete."""
        self.cont = isinstance(env.actions(), float)

    def act(self, state):
        """Middle action."""
        return 0.0 if self.cont else 0

    def update(self, reward):
        """No policy; do nothing."""
        pass
