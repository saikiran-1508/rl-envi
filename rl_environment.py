"""LectureLens side lesson. Run with python rl_environment.py.

The student asks, "Show me a loop example."
  A  00:12  A loop repeats instructions. A loop can run forever.
  B  02:10  For example, a loop can print 7 three times.
  C  04:30  An apple is one example of a fruit. A pear is another example.

The agent sees clip IDs. A teacher has graded the clips for this question.
These invented grades are separate from the word counts in lesson_01.py.
"""

import random


SEARCH_COST = 1
GRADES = {"A": 1, "B": 5, "C": 0}  # Partial answer, example, unrelated.


class ClipSearch:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.done = True

    def reset(self):
        """Start one attempt. The first clip is always A."""
        self.visible = "A"
        self.done = False
        return self.visible

    def actions(self):
        """A clip letter means 'cite this clip'. Only one search is allowed."""
        if self.done:
            return []
        if self.visible == "A":
            return ["A", "search"]
        return list(self.visible)  # "AB" gives ["A", "B"].

    def step(self, action):
        """Return the new observation, immediate reward and end flag."""
        if self.done:
            raise RuntimeError("Call reset() to start an episode.")
        if action not in self.actions():
            raise ValueError(f"Choose from {self.actions()}.")

        if action == "search":
            self.visible += self.rng.choice(["B", "C"])  # Equal chances.
            return self.visible, -SEARCH_COST, False

        self.done = True
        return self.visible, GRADES[action], True


if __name__ == "__main__":
    # A fixed seed makes the first two searches return B, then C.
    env = ClipSearch(seed=4)
    # Here a person picked each move in advance. There is no learning yet.
    for plan in [["A"], ["search", "B"], ["search", "A"]]:
        print("Starting clips:", env.reset())
        total = 0
        for action in plan:
            clips, reward, done = env.step(action)
            total += reward
            print(f"  {action:6}  visible={clips:2}  reward={reward:+}  done={done}")
        print(f"Episode total: {total:+}")
