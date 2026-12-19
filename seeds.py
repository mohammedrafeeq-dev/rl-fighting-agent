"""Repeat the training comparison over several seeds and report the spread.

main.py reports one run. Tabular Q-learning is noisy: the final reward depends
on the exploration draws, so a single number is a weak claim. This script runs
the same comparison for three seeds and prints the mean and standard deviation
across them.

    python seeds.py

It uses the same parameters as main.py and does not draw the figure or run the
animation, so it finishes in seconds.
"""

import random

import numpy as np

from agents import DoubleQLearningAgent, QLearningAgent
from environment import FightingEnv
from training import run_multiple_trials, train_agent

EPISODES = 1000
TRIALS = 5
TRIAL_EPISODES = 300
SEEDS = (0, 1, 2)
WINDOW = min(100, EPISODES, TRIAL_EPISODES)

AGENT_KWARGS = {
    "alpha": 0.1,
    "gamma": 0.95,
    "epsilon": 0.2,
    "epsilon_min": 0.01,
    "epsilon_decay": 0.995,
}


def tail_mean(values, n=WINDOW):
    """Mean reward over the last n episodes of one run."""
    return float(np.mean(values[-n:]))


def run_seed(seed):
    """Train both agents and both stability sets for one seed."""
    random.seed(seed)
    np.random.seed(seed)
    q_agent = QLearningAgent(**AGENT_KWARGS)
    q_rewards = train_agent(FightingEnv(), q_agent, episodes=EPISODES, verbose=False)

    random.seed(seed + 500)
    np.random.seed(seed + 500)
    dq_agent = DoubleQLearningAgent(**AGENT_KWARGS)
    dq_rewards = train_agent(FightingEnv(), dq_agent, episodes=EPISODES, verbose=False)

    random.seed(seed + 1000)
    np.random.seed(seed + 1000)
    q_stability = run_multiple_trials(
        FightingEnv, QLearningAgent, n_trials=TRIALS, episodes=TRIAL_EPISODES,
        agent_kwargs=AGENT_KWARGS,
    )
    dq_stability = run_multiple_trials(
        FightingEnv, DoubleQLearningAgent, n_trials=TRIALS, episodes=TRIAL_EPISODES,
        agent_kwargs=AGENT_KWARGS,
    )

    return {
        "q_final": tail_mean(q_rewards),
        "dq_final": tail_mean(dq_rewards),
        "q_trials": [tail_mean(trial) for trial in q_stability],
        "dq_trials": [tail_mean(trial) for trial in dq_stability],
    }


def main():
    print("=" * 68)
    print(f"Seed sweep: {len(SEEDS)} seeds, {EPISODES} episodes per agent, "
          f"{TRIALS} trials of {TRIAL_EPISODES}")
    print("=" * 68)

    results = []
    for seed in SEEDS:
        result = run_seed(seed)
        results.append(result)
        print(f"seed {seed}: Q final {result['q_final']:8.1f} "
              f"(trials {np.mean(result['q_trials']):8.1f} +/- {np.std(result['q_trials']):5.1f}) | "
              f"Double Q final {result['dq_final']:8.1f} "
              f"(trials {np.mean(result['dq_trials']):8.1f} +/- {np.std(result['dq_trials']):5.1f})")

    q_finals = np.array([r["q_final"] for r in results])
    dq_finals = np.array([r["dq_final"] for r in results])
    q_trial_means = np.array([np.mean(r["q_trials"]) for r in results])
    dq_trial_means = np.array([np.mean(r["dq_trials"]) for r in results])

    print("-" * 68)
    print(f"Final mean reward, last {WINDOW} episodes, across {len(SEEDS)} seeds:")
    print(f"  Q-learning        {q_finals.mean():9.1f} +/- {q_finals.std():7.1f}")
    print(f"  Double Q-learning {dq_finals.mean():9.1f} +/- {dq_finals.std():7.1f}")
    print(f"  Difference (Double Q - Q): {(dq_finals - q_finals).mean():+.1f} "
          f"+/- {(dq_finals - q_finals).std():.1f}")
    print(f"Trial means (cold agent, {TRIAL_EPISODES} episodes), across {len(SEEDS)} seeds:")
    print(f"  Q-learning        {q_trial_means.mean():9.1f} +/- {q_trial_means.std():7.1f}")
    print(f"  Double Q-learning {dq_trial_means.mean():9.1f} +/- {dq_trial_means.std():7.1f}")
    print("-" * 68)
    print("Spread is across seeds; +/- is the standard deviation of the per-seed values.")


if __name__ == "__main__":
    main()
