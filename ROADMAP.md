# LectureLens · From a word count to a cited answer

**Goal** — A student asks a question about a lecture. LectureLens finds the relevant moments, explains them in plain language, and links back to the timestamps. If the lecture lacks evidence, the assistant says so.

**Start here** — [Lesson 1, scoring two clips](lesson_01.py). Run `python lesson_01.py` from this folder. The excerpts are invented for practice. The first exercise is open.

We will keep a small set of questions, relevant timestamps, and questions the lecture cannot answer. That lets us compare every new version with the simplest one. We will use local tools, start on CPU, and check the RTX 4050's available memory before choosing a model or a training configuration.

## 1–3 · Turn text into numbers and learn from mistakes

| Stage | LectureLens experiment | Evidence of understanding |
| --- | --- | --- |
| 1. Python and PyTorch | Score clips by hand. Move from variables to lists, loops and functions, then use tensors, which are arrays of numbers. | Trace a score to its inputs. Label the rows and columns of a batch and reproduce the Python scores in PyTorch. |
| 2. Neural networks and backpropagation | Learn weights from examples of relevant and irrelevant clips. Build a neuron, then a small network. Calculate an error, trace its derivatives backward and update the weights. | Predict the direction of an update. Compare a manual derivative with PyTorch and diagnose a learning rate that overshoots. |
| 3. Tokenization and embeddings | Replace two handpicked words with a vocabulary. Split text into units, assign IDs and learn a vector for each ID. | Trace a sentence through the lookup table. Explain why nearby IDs need not have similar meanings and where word order enters. |

Our second implementation of the scoring rule will use [PyTorch's tensor tutorial](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) to check shapes and operations.

## 4–7 · Build a language model we can inspect

| Stage | LectureLens experiment | Evidence of understanding |
| --- | --- | --- |
| 4. Self-attention and multiple heads | Compare reading a sequence one step at a time with letting tokens look directly at earlier tokens. Compute one attention head by hand, then combine several. | Trace the scores and the weighted average. Verify that changing a future token cannot change an earlier output under a causal mask. |
| 5. Transformer architecture | Combine attention with a per-token network, skip connections and normalization. Compare the original encoder–decoder with a decoder-only block. | Draw the path of a token and identify the shape at every addition. |
| 6. Miniature GPT from scratch | Stack decoder blocks and produce one score for each possible next token at each position. | Trace an input ID to its next-token scores and check that training targets are shifted by one position. |
| 7. Training and generation | Turn scores into probabilities, train on a tiny transcript, save a checkpoint and generate one token at a time. | Make the model memorize a tiny batch as a debugging test. Then compare training and unseen text, and explain how sampling changes output. |

We will compare our block with [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and read [minGPT](https://github.com/karpathy/minGPT) alongside our own model. Our tiny GPT is for experiments. The assistant will use a separately pretrained model.

## 8–10 · Choose what to adapt and what to retrieve

| Stage | LectureLens experiment | Evidence of understanding |
| --- | --- | --- |
| 8. Hugging Face and pretrained models | Run a small model locally. Compare our generation loop with library output and measure time and memory. | Reconcile token IDs, next-token scores and decoding settings. Identify a failure that persists with a better prompt. |
| 9. Fine-tuning and quantization | Compare full training with small trainable updates. Try adapting the format of a quiz. Measure the effect of reducing numerical precision. | Name which weights change, estimate memory, and test whether the adaptation helps on unseen examples. |
| 10. Embeddings for semantic search | Represent whole passages and questions as vectors. Compare keyword counts with a similarity search on paraphrases and exact terms. | Trace a retrieved clip to a similarity score. Show a case each method misses. |

We will use the [LoRA](https://arxiv.org/abs/2106.09685) and [QLoRA](https://arxiv.org/abs/2305.14314) papers to separate two decisions, which parameters to train and how to store the base model. Search works with an unmodified model too.

## 11–15 · Build, test and ship the assistant

| Stage | LectureLens experiment | Evidence of understanding |
| --- | --- | --- |
| 11. Retrieval-augmented generation (RAG) | Split transcripts into timestamped passages, retrieve evidence and give it to the local model. Assemble this pipeline without a framework. | Follow a claim back to its source. Distinguish a missing passage from a model ignoring a passage. |
| 12. Vector databases and reranking | Persist the search index. Combine keyword and vector search, then rescore a short list of candidates. | Measure how often the right clip appears in the first few results and how long retrieval takes. |
| 13. Evaluation and hallucination detection | Test paraphrases, near misses, unsupported claims and unanswerable questions. Check citations against the source text. | Separate retrieval errors from generation errors and check automated judgments against human labels. |
| 14. Agents and LangGraph | Write a Python workflow that can search again, answer, make a quiz or stop. Then represent its decisions with LangGraph. | Trace a failed request, bound retries and compare the workflow with the simpler pipeline. |
| 15. FastAPI, Docker and deployment | Serve transcript ingestion and question answering. Package the service with tests, logs and resource measurements. | Start from a clean environment, reproduce a cited answer, and demonstrate how the service handles missing evidence. |

At stage 11 we will compare our pipeline with the architecture in the [original RAG paper](https://arxiv.org/abs/2005.11401). At stage 15 we will rerun the first search exercise and explain exactly what changed.

## How each topic ends

We will use one prediction at a time, review your reasoning, and revisit an older idea in a new setting. Each major topic closes with a short recap, vocabulary, a diagram, equations, common mistakes, one coding task, three interview questions and a link to earlier work.
