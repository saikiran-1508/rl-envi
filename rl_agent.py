"""Run python rl_agent.py after reading rl_environment.py. No packages needed.

This tiny agent uses tabular Q-learning. Each entry in the table estimates
the total reward from taking one action and choosing well from then on.
The table survives reset(). The environment supplies the feedback.
"""

import random
from collections import defaultdict

from rl_environment import ClipSearch


def train(episodes=10_000):
    env = ClipSearch(seed=7)
    explorer = random.Random(8)
    values = defaultdict(float)  # Untried choices start at zero.
    visits = defaultdict(int)

    for _ in range(episodes):
        clips = env.reset()
        done = False
        while not done:
            # Explore both choices, even if the first one looked good.
            action = explorer.choice(env.actions())
            next_clips, reward, done = env.step(action)

            # A citation is final. A search also unlocks a future choice.
            target = reward
            if not done:
                target += max(values[next_clips, a] for a in env.actions())

            # Move the estimate toward the new sample using a running mean.
            key = (clips, action)
            visits[key] += 1
            values[key] += (target - values[key]) / visits[key]
            clips = next_clips

    return values


def choose(values, clips, actions):
    """Use the learned table to pick the best available action."""
    return max(actions, key=lambda action: values[clips, action])


def evaluate(policy, episodes=5_000):
    # Fresh random draws. The table stays fixed during evaluation.
    env = ClipSearch(seed=9)
    total = 0
    examples = 0
    for _ in range(episodes):
        clips = env.reset()
        done = False
        while not done:
            action = policy(clips, env.actions())
            clips, reward, done = env.step(action)
            total += reward
        if action == "B":
            examples += 1
    return total / episodes, examples / episodes


if __name__ == "__main__":
    table = train()
    print("Estimated total reward from each choice")
    for clips in ["A", "AB", "AC"]:
        actions = [a for state, a in table if state == clips]
        for action in sorted(actions):
            print(f"  Seeing {clips:2}  |  {action:6}  |  {table[clips, action]:+.2f}")
        print("  Learned choice:", choose(table, clips, actions))

    def always_cite_a(clips, actions):
        return "A"

    def learned_policy(clips, actions):
        return choose(table, clips, actions)

    for name, policy in [("Always cite A", always_cite_a), ("Learned policy", learned_policy)]:
        average, rate = evaluate(policy)
        print(f"{name}: {average:+.2f} points, {rate:.1%} with a loop example")
    # Experiment: change SEARCH_COST to 3 in rl_environment.py and run again.
    # Predict which action will win and what will happen to the example rate.
