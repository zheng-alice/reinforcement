from envs import *
from agents import *
from time import sleep

"""
Driver for training RL agents.

Things to play around with:
    delay - time between steps
    envs/basic.npz - a smaller envronment
    alpha - learning rate
    epsilon - exploration
    risk - approaching pits is okay
    agt - agent (Random, Human, Qtable)
    env - environment (Gridworld, Cartpole[WIP])
"""

env = Gridworld.load("envs/karpathy.npz", render=True)
agt = Qtable(env, alpha=0.25, epsilon=0.1, risk=True)
    # Human(env)    # Manual controller
    # Random(env)   # Random action
env.agent = agt

delay = 0.00      # 0.01 to see the learning process

converged = False
totals, steps = [], []
try:
    # Train the agent
    for episode in range(100):
        total = step = 0
        while not env.done():
            sleep(delay)
            reward = env.step(agt.act(env.state()))
            total += reward
            step += 1
            agt.update(reward)
        print(f"Reward: {total:.1f}\tSteps: {step}")
        totals.append(total)
        steps.append(step)
        if not converged and env.converged():
            converged = (episode, sum(steps))
        sleep(delay)
        env.reset()
    # Demo trained agent
    while not env.done():
        sleep(0.2)
        env.step(agt.act(env.state()))
except KeyboardInterrupt:
    print("Terminated")
finally:
    if converged:
        print(f"Converged after {converged[0]} episodes, {converged[1]} steps")
    else:
        print(f"Failed to converge in {episode+1} episodes, {sum(steps)} steps")
            

# Plot of rewards and episode lengths
import matplotlib.pyplot as plt
import numpy as np
from importlib import reload
import tkinter
reload(tkinter)

c1, c2 = 'g', 'b'   # Colors (reward, steps)
alpha = 0.15        # Transparency
w = 9               # Smoothing window
sigma = 2           # Smoothing coefficient

kern = np.arange(-(w//2), (w+1)//2) / sigma
kern = np.exp(-kern**2 / 2)
kern /= np.sum(kern)    # Gaussian kernel
smooth = lambda x: np.convolve(
    np.concatenate(
        (x[:w//2:][::-1], x, x[::-1][:w//2:])),
    kern, mode='valid')

fig, ax = plt.subplots(num="Reinforcement Learning")
ax.title.set_text("Performance of "
    f"{type(agt).__name__} on {type(env).__name__}")
ax.plot(totals, color=c1, alpha=alpha)
ax.plot(smooth(totals), color=c1)
ax.set_xlabel('Episode')
ax.set_ylabel('Cumulative Reward')
ax.tick_params(axis='y', labelcolor=c1)
ax.yaxis.label.set_color(c1)

if not isinstance(env, Cartpole):
    ax2 = ax.twinx()
    ax2.plot(steps, color=c2, alpha=alpha)
    ax2.plot(smooth(steps), color=c2)
    ax2.set_ylabel('Total Steps')
    ax2.tick_params(axis='y', labelcolor=c2)
    ax2.yaxis.label.set_color(c2)
    ax2.set_yscale('log')

if converged:
    plt.axvline(x=converged[0], color='red', linestyle='--')

plt.show()
if env.gui is not None:
    env.gui.close()
