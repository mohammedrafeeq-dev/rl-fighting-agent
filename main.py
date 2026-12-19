import numpy as np
from environment import FightingEnv
from agents import QLearningAgent,DoubleQLearningAgent
from training import train_agent, run_multiple_trials
from visualization import plot_all_in_one
from animation import show_fight

def main():
    print("=" * 60)
    print("RL Fighting Project - Training and Evaluation")
    print("=" * 60)

    # ------------------------- Hyperparameters -------------------------
    EPISODES = 1000
    TRIALS = 5
    TRIAL_EPISODES = 300

    # ------------------------- 1. Train Q-learning ---------------------
    print("\n[1] Training Q-learning agent...")
    env_q = FightingEnv()
    q_agent = QLearningAgent(alpha=0.1, gamma=0.95, epsilon=0.2,
                             epsilon_min=0.01, epsilon_decay=0.995)
    q_rewards = train_agent(env_q, q_agent, episodes=EPISODES, verbose=True)

    # ------------------------- 2. Train Double Q-learning -------------
    print("\n[2] Training Double Q-learning agent...")
    env_dq = FightingEnv()
    dq_agent = DoubleQLearningAgent(alpha=0.1, gamma=0.95, epsilon=0.2,
                                    epsilon_min=0.01, epsilon_decay=0.995)
    dq_rewards = train_agent(env_dq, dq_agent, episodes=EPISODES, verbose=True)

    # ------------------------- 3. Prepare data for combined plot ------
    q_table = q_agent.q_table
    policy_grid = np.argmax(q_table, axis=2)

    print("\n[3] Running stability trials (3 runs each, 200 episodes)...")
    q_stability = run_multiple_trials(FightingEnv, QLearningAgent,
                                      n_trials=TRIALS, episodes=TRIAL_EPISODES,
                                      agent_kwargs={'alpha':0.1, 'gamma':0.95, 'epsilon':0.2})
    dq_stability = run_multiple_trials(FightingEnv, DoubleQLearningAgent,
                                       n_trials=TRIALS, episodes=TRIAL_EPISODES,
                                       agent_kwargs={'alpha':0.1, 'gamma':0.95, 'epsilon':0.2})

    # ------------------------- 4. Generate single figure with all plots
    print("\n[4] Generating complete analysis plot...")
    plot_all_in_one(q_rewards, dq_rewards, q_table, policy_grid,
                   q_stability, dq_stability,
                   title="RL Fighting Project - Complete Analysis")

    # ------------------------- 5. Show fight animation and save video (SLOWER)
    print("\n[5] Starting fight animation (video will be saved, delay=0.6s per step)...")
    fight_env = FightingEnv()
    show_fight(fight_env, q_agent, delay=1, save_video=True,
               video_filename="fight_video.mp4")

    # ------------------------- 6. Measured comparison ------------------
    # Everything printed here is computed from the arrays above.
    window = min(100, EPISODES, TRIAL_EPISODES)

    def tail_mean(values, n):
        """Mean reward over the last n episodes of one run."""
        return float(np.mean(values[-n:]))

    q_final = tail_mean(q_rewards, window)
    dq_final = tail_mean(dq_rewards, window)
    q_trials = [tail_mean(trial, window) for trial in q_stability]
    dq_trials = [tail_mean(trial, window) for trial in dq_stability]

    print("\n[6] Measured comparison")
    print("-" * 40)
    print(f"Window: last {window} episodes of each run")
    print(f"Q-learning        final mean reward {q_final:9.1f}"
          f" | across {len(q_trials)} trials: mean {np.mean(q_trials):9.1f}, std {np.std(q_trials):8.1f}")
    print(f"Double Q-learning  final mean reward {dq_final:9.1f}"
          f" | across {len(dq_trials)} trials: mean {np.mean(dq_trials):9.1f}, std {np.std(dq_trials):8.1f}")
    print(f"Difference in final mean reward (Double Q - Q): {dq_final - q_final:+.1f}")
    print("-" * 40)
    print("\nProject completed successfully!")

if __name__ == "__main__":
    main()