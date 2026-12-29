"""Run from the mentor directory with python rl_lab/experiment.py."""

import argparse
import csv
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from environment import LectureSearch
from minilm import MiniLM, MODEL, REVISION
from topics import make_tasks


class TextBank:
    """Cache the frozen part of MiniLM independently for each sentence."""
    def __init__(self, model, split):
        self.tasks = make_tasks(split)
        texts = sorted({s for t in self.tasks for s in (t.question, t.first, t.second)})
        self.ids = {text: i for i, text in enumerate(texts)}
        self.features = model.freeze_features(texts)

    def encode(self, model):
        return model.embeddings(self.features)


def similarity(embeddings, ids, views, clip):
    questions = embeddings[[ids[v.question] for v in views]]
    passages = embeddings[[ids[v.clips[clip]] for v in views]]
    return (questions * passages).sum(dim=1)  # Cosine similarity of unit-length vectors.


def decide(embeddings, ids, views, threshold, explore):
    """Only observations enter this function. A view contains one or two clips."""
    first = similarity(embeddings, ids, views, 0)
    if len(views[0].clips) == 1:
        alternative = torch.full_like(first, threshold)  # Search if unsure.
    else:
        alternative = similarity(embeddings, ids, views, 1)
    logits = torch.stack((first, alternative), dim=1) / 0.10
    log_probs = logits.log_softmax(dim=1)
    if explore:
        choices = torch.multinomial(log_probs.exp(), 1).squeeze(1)
    else:
        choices = logits.argmax(dim=1)
    actions = [v.actions[i] for v, i in zip(views, choices.tolist())]
    return actions, log_probs.gather(1, choices[:, None]).squeeze(1)


def rollout(model, bank, threshold, cost, explore=False, practice=False):
    """Run one episode per task. Each batch contains only decisions at the same stage."""
    vectors = bank.encode(model)
    envs = [LectureSearch(cost) for _ in bank.tasks]
    views = [env.reset(task) for env, task in zip(envs, bank.tasks)]
    if practice:
        # During practice the tutor opens both clips. Only the citation is learned.
        actions = ["search"] * len(envs)
    else:
        actions, logp = decide(vectors, bank.ids, views, threshold, explore)
    results = [env.step(action) for env, action in zip(envs, actions)]
    returns = torch.tensor([reward for _, reward, _ in results], dtype=torch.float32)
    citations = actions.copy()

    # Only agents that paid to search can see the second clip.
    pending = [i for i, (_, _, done) in enumerate(results) if not done]
    second_loss = 0.0
    if pending:
        next_views = [results[i][0] for i in pending]
        next_actions, next_logp = decide(vectors, bank.ids, next_views, threshold, explore)
        rewards = []
        for i, action in zip(pending, next_actions):
            _, reward, _ = envs[i].step(action)
            citations[i] = action
            rewards.append(reward)
        final_rewards = torch.tensor(rewards, dtype=torch.float32)
        returns[pending] += final_rewards
        # The search cost is already paid when making the second decision.
        second_loss = -(next_logp * (final_rewards - 3.0)).sum()

    # REINFORCE. A fixed baseline of 3 centers the feedback. The first
    # decision gets credit for the entire episode, including any later reward.
    first_loss = 0.0 if practice else -(logp * (returns - 3.0)).sum()
    loss = (first_loss + second_loss) / len(envs)
    return loss, returns, actions, citations


@torch.no_grad()
def evaluate(model, bank, threshold, cost):
    _, returns, actions, citations = rollout(model, bank, threshold, cost)
    rows = []
    for task, total, action, citation in zip(bank.tasks, returns.tolist(), actions, citations):
        searched = action == "search"
        grade = task.first_grade if citation == "cite first" else task.second_grade
        rows.append(dict(question=task.question, first=task.first,
                         second=task.second if searched else "", first_action=action,
                         citation=citation, grade=grade, total=total))
    return summarize(bank.tasks, rows), rows


def summarize(tasks, rows):
    n = len(rows)
    return dict(episodes=n, mean_return=sum(r["total"] for r in rows) / n,
                full_answers=sum(r["grade"] == 5 for r in rows) / n,
                unrelated=sum(r["grade"] == 0 for r in rows),
                searches=sum(r["first_action"] == "search" for r in rows) / n,
                unnecessary_searches=sum(t.first_grade == 5 and r["first_action"] == "search"
                                         for t, r in zip(tasks, rows)),
                missed_searches=sum(t.first_grade == 1 and r["first_action"] != "search"
                                    for t, r in zip(tasks, rows)))


def train(model, output, steps, cost, seed, practice_steps):
    train_bank = TextBank(model, "train")
    validation = TextBank(model, "validation")
    with torch.no_grad():
        views = [LectureSearch().reset(task) for task in train_bank.tasks]
        base_scores = similarity(train_bank.encode(model), train_bank.ids, views, 0)
        # Use the same threshold before and after. No test data or grades here.
        threshold = base_scores.quantile(0.5).item()
    optimizer = torch.optim.AdamW(model.projection.parameters(), lr=0.0007, weight_decay=0.0)
    best = -float("inf")
    history = []
    print(f"Training on {len(train_bank.tasks)} episodes per update. Search threshold {threshold:.3f}")
    for step in range(1, steps + 1):
        loss, returns, _, _ = rollout(model, train_bank, threshold, cost, explore=True,
                                      practice=step <= practice_steps)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.projection.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == steps:
            scores, _ = evaluate(model, validation, threshold, cost)
            value = scores["mean_return"]
            history.append(dict(step=step, sampled_train_return=returns.mean().item(),
                                validation_return=value))
            print(f"Step {step:3} | sampled train {returns.mean():.3f} | greedy validation {value:.3f}",
                  flush=True)
            if step > practice_steps and value > best:
                best = value
                best_step = step
                save_file(model.projection.state_dict(), str(output / "projection.safetensors"))
    config = dict(model=MODEL, revision=REVISION, steps=steps, selected_step=best_step,
                  practice_steps=practice_steps,
                  search_cost=cost, seed=seed, threshold=threshold, history=history)
    (output / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def compare(model, output, config, split="test"):
    """Evaluate the original and the selected weights on exactly the same tasks."""
    cost, threshold = config["search_cost"], config["threshold"]
    test = TextBank(model, split)
    prefix = "" if split == "test" else split + "_"
    simple = [dict(grade=t.first_grade, total=t.first_grade, first_action="cite first")
              for t in test.tasks]
    rule = summarize(test.tasks, simple)
    scores = {"always_cite_first": rule}
    print(f"always first | return {rule['mean_return']:.3f} | full answers "
          f"{rule['full_answers']:.1%} | searches 0.0%")
    for label in ("pretrained", "fine_tuned"):
        if label == "pretrained":
            model.restore_original()
        else:
            model.projection.load_state_dict(load_file(str(output / "projection.safetensors")))
        metrics, rows = evaluate(model, test, threshold, cost)
        scores[label] = metrics
        print(f"{label:12} | return {metrics['mean_return']:.3f} | full answers "
              f"{metrics['full_answers']:.1%} | searches {metrics['searches']:.1%}")
        with (output / f"{prefix}{label}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / f"{prefix}metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Reload an existing run without training")
    parser.add_argument("--cost", type=int, default=1, help="Cost of one search during a new run")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--practice", type=int, default=0, help="Initial updates with mandatory search")
    parser.add_argument("--split", choices=["test", "audit"], default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    if args.steps < 1 or args.cost < 0:
        parser.error("Use a positive step count and a non-negative search cost.")
    if not 0 <= args.practice < args.steps:
        parser.error("Leave at least one update for the full decision problem.")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = MiniLM()
    output = args.output
    if args.evaluate:
        config = json.loads((output / "run.json").read_text(encoding="utf-8"))
        if (config["model"], config["revision"]) != (MODEL, REVISION):
            raise ValueError("This projection belongs to a different base model.")
    else:
        output.mkdir(exist_ok=True, parents=True)
        config = train(model, output, args.steps, args.cost, args.seed, args.practice)
    print(f"Using update {config['selected_step']} with search cost {config['search_cost']}")
    compare(model, output, config, args.split)


if __name__ == "__main__":
    main()
