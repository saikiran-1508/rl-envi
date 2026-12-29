# rl-envi

**When should a lecture assistant spend a point to search for a better answer?**

LectureLens is a small reinforcement learning lab. Play the agent yourself,
train a Q-learning agent, then compare a pretrained MiniLM text encoder with
two versions fine-tuned using REINFORCE. The models select lecture clips.
All questions, clips and grades are synthetic.

## Try one episode

Run these commands from the repository root. The first two demos need only Python.

```sh
git clone https://github.com/saikiran-1508/rl-envi.git
cd rl-envi
python rl_lab/environment.py
```

The student asks for a loop example. The first clip explains what a loop does.
Type `cite first` to finish immediately, or type `search` and then `cite second`
to see how the reward changes.

| Event | Points |
| --- | ---: |
| Cite the requested kind of clip on the right topic | +5 |
| Cite the right topic but the wrong kind of clip | +1 |
| Cite an unrelated clip | 0 |
| Search once | −1 |

In the demo, the second clip gives an example. Searching and citing it earns
**4 points**. In the training environment, half of the searches return an
unrelated clip, so a good policy also needs to know when to keep the first one.

## Learn in stages

| Step | Run from the root | What to look for |
| --- | --- | --- |
| 1 | `python lesson_01.py` | [Score two clips](lesson_01.py) by counting words. |
| 2 | `python rl_environment.py` | Trace [actions and rewards](rl_environment.py) with fixed choices. |
| 3 | `python rl_agent.py` | Watch [Q-learning](rl_agent.py) estimate the value of each choice. |
| 4 | `python rl_lab/try_model.py` | Compare the three text policies after the setup below. |

The [lab walkthrough](rl_lab/README.md) explains how training works. The
[learning roadmap](ROADMAP.md) connects the exercise to retrieval and language models.

## Set up MiniLM

The experiment was tested on Python 3.13 with CPU PyTorch. A GPU is optional.
Create a virtual environment, activate it and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` instead.
The repository includes the fine-tuned projections. To run them, download
the matching base weights and tokenizer once. Skip this command if this
revision is already in your Hugging Face cache.

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-MiniLM-L6-v2', revision='c9a2bfebc254878aee8c3aca9e6844d5bbb102d1', allow_patterns=['model.safetensors', 'tokenizer.json'])"
```

For an existing local copy, set `MINILM_DIR` to the directory containing both files.
See the [model attribution and license](rl_lab/MODEL_NOTICE.md).

## Compare, train and evaluate

```sh
python rl_lab/try_model.py
python rl_lab/try_model.py --ask
python rl_lab/experiment.py --evaluate --split audit
python rl_lab/experiment.py --evaluate --split audit --output rl_lab/practice
```

With `--ask`, enter a question, the initial clip and a possible search result.
The model only sees the extra clip after choosing to search.

To train from the base model, use fresh output directories to keep the saved
runs intact. Each run makes 80 updates with 512 episodes per update.

```sh
python rl_lab/experiment.py --output rl_lab/new_run
python rl_lab/experiment.py --practice 40 --output rl_lab/new_practice
python rl_lab/experiment.py --evaluate --split audit --output rl_lab/new_run
```

The direct run trains both decisions from the beginning. The practice run
requires a search for the first 40 updates so the model can practice choosing
between two clips. Both update 590,208 parameters in MiniLM's last transformer
block. Validation reward determines which checkpoint to save.

## Results on the final evaluation

Each policy saw the same 192 scenarios from 48 questions about eight held-out
topics. Each question appears with two initial clips and two search outcomes.

| Policy | Full answers | Unrelated citations | Searches | Mean reward |
| --- | ---: | ---: | ---: | ---: |
| Always cite first | 96 | 0 | 0 | **3.000** |
| Pretrained MiniLM | 93 | 9 | 80 | 2.474 |
| [Direct RL](rl_lab/results/audit_metrics.json) | 96 | 9 | 18 | 2.859 |
| [Practice first](rl_lab/practice/audit_metrics.json) | **102** | 15 | 84 | 2.609 |

Direct RL reduced the number of searches. Practice first found more full
answers but also cited more unrelated clips. The simple rule earned the highest
mean reward. This small, single-seed experiment illustrates why answer quality
and search costs are worth measuring separately.

The [repeat run](rl_lab/my_run/metrics.json) used the original test split, which
is separate from the final evaluation above. Inspect its [training history](rl_lab/my_run/run.json)
or [episode log](rl_lab/my_run/fine_tuned.csv) to trace individual decisions.

## Tests

```sh
python -m unittest discover -s rl_lab -v
```

The tests cover legal actions, reset behavior, rewards, balanced search outcomes
and separation of the data splits.
