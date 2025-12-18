# Reinforcement Learning

## File structure:

Agents (`agents`):
* `Constant`: always take default action
* `Random`: equal probability of all actions.
* `Human`: manual input with arrow keys.
* `Qtable`: tabular Q-learning.
* ...

Environments (`envs`):
* `Gridworld`: navigate a 2D grid.
* `Cartpole`: balance a pole [WIP].

## Installation:

Depends on `numpy` and `matplotlib`.
Install these with:
```
pip install -r requirements.txt
```

Then invoke the driver:
```
python3 driver.py
```