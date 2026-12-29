"""Compare all three policies on a default example or your own question and clips."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from environment import Observation
from experiment import decide
from minilm import MiniLM


@torch.no_grad()
def compare_text(question, first, second):
    model = MiniLM()
    texts = list(dict.fromkeys([question, first, second]))
    ids = {text: i for i, text in enumerate(texts)}
    features = model.freeze_features(texts)
    here = Path(__file__).parent
    for name, folder in [("Pretrained", None), ("RL", "results"), ("Practice first", "practice")]:
        run = here / (folder or "results")
        config = json.loads((run / "run.json").read_text(encoding="utf-8"))
        if folder:
            model.projection.load_state_dict(load_file(str(run / "projection.safetensors")))
        vectors = model.embeddings(features)
        # Computing all text vectors independently is safe. Only the first clip
        # is passed to the decision function until the model chooses to search.
        view = Observation(question, (first,))
        decisions = []
        while True:
            actions, _ = decide(vectors, ids, [view], config["threshold"], explore=False)
            action = actions[0]
            decisions.append(action)
            if action != "search":
                break
            view = Observation(question, (first, second))
        print(f"{name:14}  {' -> '.join(decisions)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", action="store_true", help="Type your own question and clips")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.ask:
        question = input("Student question: ").strip()
        first = input("Initial clip: ").strip()
        second = input("Clip returned by search: ").strip()
        if not all((question, first, second)):
            parser.error("The question and both clips must contain text.")
    else:
        question = "Give the meaning of tuples in one sentence."
        first = "For example, the pair (3, 8) is a tuple of two coordinates."
        second = "A tuple is an ordered sequence whose entries cannot be reassigned."
        print(question)
        print("1.", first)
        print("2.", second)
    compare_text(question, first, second)
