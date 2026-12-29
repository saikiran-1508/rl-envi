"""Run python -m unittest discover -s rl_lab from the mentor directory."""

import unittest
from collections import defaultdict

from environment import LectureSearch, Task
from topics import SPLITS, make_tasks


class LabTests(unittest.TestCase):
    def setUp(self):
        self.task = Task("Show a loop example.", "A loop repeats code.", "Print 7 twice.", 1, 5)
        self.env = LectureSearch()

    def test_terminal_state(self):
        with self.assertRaises(RuntimeError):
            self.env.step("search")
        view = self.env.reset(self.task)
        self.assertEqual(view.clips, (self.task.first,))
        with self.assertRaises(ValueError):
            self.env.step("cite second")
        self.assertEqual(self.env.step("cite first"), (None, 1, True))
        with self.assertRaises(RuntimeError):
            self.env.step("search")

    def test_search_and_reset(self):
        initial = self.env.reset(self.task)
        view, reward, done = self.env.step("search")
        self.assertEqual((view.clips, reward, done), ((self.task.first, self.task.second), -1, False))
        with self.assertRaises(ValueError):
            self.env.step("search")
        self.assertEqual(self.env.step("cite second"), (None, 5, True))
        self.assertEqual(self.env.reset(self.task), initial)

    def test_unhelpful_result(self):
        env = LectureSearch(search_cost=3)
        env.reset(self.task)
        self.assertEqual(env.step("search")[1], -3)
        self.assertEqual(env.step("cite first")[1], 1)

    def test_splits_are_disjoint(self):
        seen = set()
        for split, (rows, templates) in SPLITS.items():
            strings = {text for row in rows for text in row}
            strings.update(text for pair in templates for text in pair)
            self.assertFalse(seen & strings, split)
            seen.update(strings)

    def test_no_leakage_and_balanced_outcomes(self):
        for split in SPLITS:
            tasks = make_tasks(split)
            pairs = defaultdict(list)
            for task in tasks:
                pairs[self.env.reset(task)].append(task)
            for group in pairs.values():
                self.assertEqual(len(group), 2)
                self.assertEqual({t.second_grade for t in group}, {0, 6-group[0].first_grade})
            self.assertEqual(sum(t.first_grade for t in tasks), 3 * len(tasks))
            self.assertEqual(sum(max(t.first_grade, t.second_grade) == 5 for t in tasks),
                             0.75 * len(tasks))


if __name__ == "__main__":
    unittest.main()
