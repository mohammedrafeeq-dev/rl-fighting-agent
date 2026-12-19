# RL Fighting Agent

Tabular reinforcement learning on a small turn-based fighting game. Two agents, Q-learning and Double Q-learning, learn which of three attacks to throw against a scripted opponent, and the project compares their learning curves, Q-values, learned policies and stability across repeated trials.

Everything here is tabular and deliberately small: the state space is a 101 x 101 grid and the Q-table fits in memory. There is no neural network and no deep RL.

## The environment as an MDP

`environment.py` defines `FightingEnv`, a Markov decision process:

| Element | Definition |
| --- | --- |
| State | `(agent_hp // 10, opponent_hp // 10)`, each clipped to `[0, 100]`, so 10,201 discrete states |
| Actions | `0` HAND (10 damage), `1` FOOT (15), `2` WEAPON (25) |
| Transition | Agent attacks; the opponent blocks with probability `block_prob` (default 0.2). If the opponent survives, it counter-attacks with a uniformly random action. Episode ends on a knockout or after `max_steps` (default 200). |
| Episode start | Both fighters at `max_hp` (default 1000) |

Reward shaping, from the module constants:

| Event | Reward |
| --- | --- |
| Damage dealt | `+5` per point |
| Attack blocked | `-20` |
| Damage taken | `-3` per point |
| Win | `+1000` |
| Loss | `-1000` |
| Timeout | `-500` |
| Every step | `-1` |

`env.step(action)` returns `(next_state, reward, done, info)`, and `info` carries both fighters' HP, damage dealt and taken, whether the attack was blocked, both actions, the step count, and a `result` of `win`, `loss`, `timeout` or `ongoing`.

## The agents

Both live in `agents.py` and share the same interface: `act(state)`, `update(state, action, reward, next_state, done)`, `get_q_values(state)`.

- `QLearningAgent` - one table of shape `(101, 101, 3)`, updated with the standard max-Bellman target. Defaults: `alpha=0.1`, `gamma=0.95`, `epsilon=0.2`, decaying by `0.995` per update down to `0.01`.
- `DoubleQLearningAgent` - two tables, one of which is updated with the other's estimate, chosen at random each update. Same defaults. This is the standard fix for Q-learning's overestimation bias, and the comparison is the point of the project.

## Training

`training.py` holds the two loops:

- `train_agent(env, agent, episodes, verbose)` - one agent, returns the reward per episode.
- `run_multiple_trials(env_class, agent_class, n_trials, episodes, agent_kwargs)` - independent runs for a stability comparison, returned as a padded `(n_trials, episodes)` array.

## Running it

Requires Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

`main.py` runs the full experiment:

1. Trains Q-learning for 1000 episodes.
2. Trains Double Q-learning for 1000 episodes.
3. Runs 5 independent trials of 300 episodes per algorithm for the stability plot.
4. Draws one combined analysis figure.
5. Opens the fight animation for the trained Q-learning agent and writes `fight_video.mp4`.
6. Prints a measured comparison of the two agents (see below).

This takes several minutes and ends with an interactive matplotlib window, so it needs a desktop session; there is no headless switch in the code. For a quick check, lower `EPISODES`, `TRIALS` and `TRIAL_EPISODES` at the top of `main.py`, or drive the pieces directly:

```python
from environment import FightingEnv
from agents import QLearningAgent
from training import train_agent

env = FightingEnv()
agent = QLearningAgent()
rewards = train_agent(env, agent, episodes=200, verbose=True)
```

### Is one run enough?

No. Tabular Q-learning is noisy: the final reward depends on the exploration draws, so a single run is a weak claim. `seeds.py` repeats the same comparison over three seeds and prints the mean and standard deviation across them:

```bash
python seeds.py
```

It uses the same parameters as `main.py`, draws no figure and runs no animation, so it finishes in about twenty seconds.

## The analysis figure

`visualization.py` draws one figure with six panels: the two smoothed learning curves, the Q-value heatmap for a fixed agent HP, the learned policy as a grid of actions over the state space, the stability curves for both algorithms across trials, and a smoothed comparison of the two. It is drawn with `plt.show()` and not saved to disk; add a `savefig` call if you want a file.

## The animation

`animation.py` is a pygame scene: two fighters, particle effects, screen shake, smooth HP bars, and an optional mp4 written through `imageio`. `show_fight(env, agent, delay, save_video, video_filename)` runs one episode with the trained agent's greedy policy. `delay` is the seconds between steps, so `delay=0` runs as fast as the display allows.

The saved video's frame rate is derived from `delay` as `1 / delay`, so `delay=0.1` gives a 10 fps clip and `delay=1` gives a one-frame-per-second slideshow; `main.py` uses 0.1.

A display is required. On a headless machine, set `SDL_VIDEODRIVER=dummy` before importing pygame, and expect the mp4 rather than a window.

## Project layout

```
environment.py   FightingEnv: the MDP, reward shaping, opponent policy
agents.py        QLearningAgent, DoubleQLearningAgent
training.py      train_agent, run_multiple_trials
visualization.py the six-panel analysis figure and individual plots
animation.py     the pygame fight scene and mp4 export
main.py          the full experiment, end to end
seeds.py         the same comparison over three seeds, with the spread across them
RL_Fighting_Project_Documentation.pdf   written report on the design and results
```

## What this is and is not

- It is a small, complete tabular RL project: a hand-built MDP, two standard algorithms, a stability comparison, and a visual demonstration.
- It is not deep reinforcement learning, and the opponent is a fixed random policy, not a learned adversary.
- The state is a coarse discretisation of HP only; position, timing and combos do not exist.
- `main.py` ends with a measured comparison, computed from the arrays the run already holds: the mean reward over the last 100 episodes for each agent, and the mean and standard deviation of that same figure across the stability trials. It makes no claim about hyperparameter tuning; the numbers are whatever that training run produced, printed as they are.

## Report

`RL_Fighting_Project_Documentation.pdf` describes the design, the modules and the results. Where it and the code disagree, the code is what runs.
