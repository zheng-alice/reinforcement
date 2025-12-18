import numpy as np
from collections import defaultdict

def quant(state):
    """Quantize a potentially continuous state."""
    return tuple(x if isinstance(x, int) else int(2*x) for x in state)

class Qtable:
    """
    Tabular Q-learning with epsilon-greedy selection.

    Sources:
    IEOR 8100: Lecture 2, page 5
    """

    def __init__(self, env, alpha=0.1, epsilon=0.05, gamma=0.9, risk=False):
        """
        Goal states are initialized to their rewards.
        All other Q-values start at exactly zero.

        alpha : Global learning rate.
        epsilon : Probability of random action.
        gamma : Discount factor.
        risk : Disregard randomness in policy update.
        """
        self.env = env
        self.alp = alpha
        self.eps = epsilon
        self.gam = gamma
        self.risk = risk
        self.Q = defaultdict(lambda: [0] * int(env.actions()))
        if hasattr(env, 'goals'):
            for g in env.goals:
                s = quant(reversed(g))
                g = quant(g)
                self.Q[s] = [env.reward[g]] * int(env.actions())

    def prob(self, acts):
        """Probability of selecting each action."""
        n = len(acts)
        hot = np.isclose(acts, np.max(acts))
        return np.average((
            hot/np.sum(hot), np.ones(n)/n),
            axis=0, weights=[1-self.eps, self.eps])

    def act(self, state):
        """Epsilon-greedy choice."""
        self.s = quant(state)
        self.a = np.random.choice(
            range(int(self.env.actions())),
            p=self.prob(self.Q[self.s]))
        return self.a

    def update(self, reward):
        """
        Uses state-action-reward-state (SARS).
        self.risk : Do not avoid tiles with negative Q-values.
        """
        acts = self.Q[quant(self.env.state())]
        val = (np.max(acts) if self.risk else           # Deterministic policy
            np.average(acts, weights=self.prob(acts)))  # Randomized policy
        self.Q[self.s][self.a] += self.alp * \
            (reward + self.gam * val - self.Q[self.s][self.a])
