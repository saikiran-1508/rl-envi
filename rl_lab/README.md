# LectureLens lab · When is another search worth it?

Start in the **mentor** folder in PowerShell. The saved checkpoints let you try the
models before doing any training. The experiment runs locally on a CPU.

## 1. Make the decision yourself

```powershell
python rl_lab/environment.py
```

Read the first clip and type `cite first` or `search`. After a search, type
`cite first` or `cite second`. A citation ends the episode.

The student asks for a definition or an example. The environment gives 5 points for
the right kind of clip on the right topic, 1 for the other kind on the right topic,
and 0 for a different topic. A search costs 1 point. For every first observation,
we include two equally weighted possibilities. The second clip either supplies the
other kind of clip on the same topic or discusses a different topic.

**Predict the best decision.** Suppose the first clip is a definition and the
student wants an example. Citing earns 1. If you search and choose well, you
earn 4 when a useful result appears and 0 when you fall back to the definition.
Their average is 2. If the first clip already answers the question, citing earns
5 and even a perfect choice after searching can earn only 4.

## 2. Watch three policies decide

```powershell
python rl_lab/try_model.py
python rl_lab/try_model.py --ask
```

The first command runs a saved example. The second accepts your own question
and two clips. You supply the possible search result in advance. The first
decision can only use the question and the initial clip. There is no automatic
answer key for your own text, so judge those choices yourself.

Try asking for the meaning of tuples and giving these clips.

1. For example, the pair (3, 8) is a tuple of two coordinates.
2. A tuple is an ordered sequence whose entries cannot be reassigned.

Now replace clip 2 with “String concatenation joins pieces of text into one string.”
The practice-first model chose clip 2 both times in the saved run. Its return
changed from +4 to −1. A model can learn that a definition is desirable and
still fail to check the topic.

## 3. What did we train?

[MiniLM](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2)
turns each text into 384 numbers. We compare two normalized vectors by multiplying
matching entries and summing them. A higher score means greater similarity.

1. **Before search**, compare the first clip's score with a fixed search threshold.
   We use the median initial similarity on training observations, about 0.450.
   This stays fixed for all three models.
2. **After search**, compare the two clip scores.
3. **While learning**, randomly sample an action, giving higher-scoring actions
   more probability. During evaluation always choose the higher score.
4. **After the episode**, REINFORCE nudges the probability of the sampled choices
   using the rewards. We subtract a fixed reference value of 3 to center the
   feedback. A first decision that earns a total of 4 has a positive signal of
   1. The same decision with a total of −1 has a signal of −4. The later citation
   gets credit only for the grade because the search cost is already paid.

We update the final feed-forward projection in the sixth transformer block.
That is 590,208 existing parameters including the bias. We freeze everything else
and cache the frozen calculations separately per sentence. There is no new
classifier, text generation or supervised training on the correct actions.
Only the environment sees the grades. Each saved projection needs the original
base model. The original checkpoint is unchanged.

## 4. Evaluate or train

Reproduce the final comparison from saved weights without training.

```powershell
python rl_lab/experiment.py --evaluate --split audit
python rl_lab/experiment.py --evaluate --split audit --output rl_lab/practice
python -m unittest discover -s rl_lab -v
```

Train new copies without overwriting the saved runs.

```powershell
python rl_lab/experiment.py --output rl_lab/my_run
python rl_lab/experiment.py --practice 40 --output rl_lab/my_practice
```

Both runs use seed 42, 80 updates, 512 training episodes per update and AdamW
with a learning rate of 0.0007. The practice run requires a search during the
first 40 updates and trains only the citation decision in that phase. Both
decisions are learned in the remaining 40 updates. Each output directory
contains a projection, run settings, validation history, metrics and per-episode
CSV files. A new training call reuses the specified directory, so use a fresh
`--output` for each experiment. Evaluation loads its search cost from the saved run.

## 5. Read the evidence

All clips and questions are synthetic. The 16 training topics, four validation
topics, eight original test topics and eight final audit topics have distinct
topic names and question templates. Similar concepts can still overlap.
The 64 validation episodes selected update 10 for direct RL and update 70 for
practice first. We added practice after seeing how rarely the first run searched
on the original test. We then evaluated both policies on the fresh audit split.

| Policy | Original test return | Audit return | Audit full answers | Audit unrelated citations | Audit searches |
|---|---:|---:|---:|---:|---:|
| Always cite first | 3.000 | 3.000 | 96 | 0 | 0 |
| Pretrained | 2.443 | 2.474 | 93 | 9 | 80 |
| Direct RL | 3.016 | 2.859 | 96 | 9 | 18 |
| Practice first | 2.484 | 2.609 | 102 | 15 | 84 |

Each evaluation split has 192 episodes formed from 48 questions, two first
clip types and two search outcomes. These are paired scenarios, not 192 independent
student questions. At most 144 episodes in each split contain a full answer
somewhere. A policy that recognizes clip quality perfectly can average 3.5 points
at cost 1. Both learned policies still fall short of the simple rule on audit return.
One seed and a small synthetic task cannot establish performance on real lectures.

## 6. Change one thing

Before running this, predict whether paying three points to search is worthwhile.

```powershell
python rl_lab/experiment.py --cost 3 --output rl_lab/cost3
```

Compare the search rate, full answers and unrelated citations with the original
test run. Raw return changes when the cost changes, even for identical behavior.
For a future improvement, add more varied examples and a fresh evaluation set
before choosing another training strategy.

## Files and setup

- [environment.py](environment.py) defines the game rules and manual loop.
- [topics.py](topics.py) creates questions and the hidden grades.
- [experiment.py](experiment.py) contains the action choices, learning and evaluation.
- [minilm.py](minilm.py) runs the frozen layers and the trainable projection.
- [Direct RL metrics](results/audit_metrics.json) and [practice metrics](practice/audit_metrics.json)
  summarize the same final evaluation set.

This machine already has the dependencies. The tested versions were Python 3.13.1,
PyTorch 2.10.0 CPU, tokenizers 0.21.4 and safetensors 0.5.3. The lab reads the
local Hugging Face cache without needing Transformers or a network connection.
On a new machine use an isolated Python environment and install
`torch==2.10.0 tokenizers==0.21.4 safetensors==0.5.3`. Put `tokenizer.json` and
`model.safetensors` from [the pinned MiniLM revision](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2/tree/c9a2bfebc254878aee8c3aca9e6844d5bbb102d1)
in a folder and set `$env:MINILM_DIR` to that folder if the standard cache is unavailable.
