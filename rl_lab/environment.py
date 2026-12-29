"""A two-decision environment. This file needs only the Python standard library."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    question: str
    first: str
    second: str
    # Private answer key. These two fields never appear in an observation.
    first_grade: int
    second_grade: int


@dataclass(frozen=True)
class Observation:
    question: str
    clips: tuple[str, ...]

    @property
    def actions(self):
        if len(self.clips) == 1:
            return ("cite first", "search")
        return ("cite first", "cite second")


class LectureSearch:
    def __init__(self, search_cost=1):
        self.search_cost = search_cost
        self.done = True

    def reset(self, task):
        self._task = task
        self.done = False
        self.view = Observation(task.question, (task.first,))
        return self.view

    def step(self, action):
        """A finished episode has no next observation."""
        if self.done:
            raise RuntimeError("Call reset(task) before taking another action.")
        if action not in self.view.actions:
            raise ValueError(f"Choose one of {self.view.actions}.")

        if action == "search":
            self.view = Observation(self._task.question, (self._task.first, self._task.second))
            return self.view, -self.search_cost, False

        reward = self._task.first_grade if action == "cite first" else self._task.second_grade
        self.done = True
        return None, reward, True


if __name__ == "__main__":
    demo = Task("Show me a loop example.", "A loop repeats instructions.",
                "For example, a loop can print 7 three times.", 1, 5)
    env = LectureSearch()
    view = env.reset(demo)
    total = 0
    while not env.done:
        print(view.question)
        for index, clip in enumerate(view.clips, 1):
            print(index, clip)
        action = input("Choose " + " or ".join(view.actions) + " > ").strip().lower()
        if action not in view.actions:
            continue
        view, reward, done = env.step(action)
        total += reward
        print(f"Reward {reward:+}, total {total:+}")
