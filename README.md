# Ouroboros: a language model that prints its own weights

Ouroboros is a character-level transformer that can print every one of its own
weights. Ask it for row *r*, column *c* of its weight table and it answers with the
exact integer stored there. Print all of them, load the printout into an empty copy
of the architecture, and you get the same model back, bit for bit. The copy prints
itself again.

| model | weights | prints itself exactly | copies bit-identical | LM loss (nats/char) | same model, no self-printing |
|---|---|---|---|---|---|
| 4 layers × 128, Shakespeare (mean of 3 seeds) | 1,123,328 | all, every seed | 3 generations | 1.573 | 1.525 |
| 4 layers × 128, TinyStories | 1,125,248 | all | 3 generations | 0.97 | 0.89 |
| 2 layers × 64, Shakespeare (trains in 3 min on a laptop) | 156,160 | all | 3 generations | 2.08 | 1.86 |

To our knowledge this is the first transformer, and the first language model, that
reproduces its own parameters exactly. The closest prior work is the neural network
quine of Chang & Lipson (2018), a feed-forward network with about 20,000 weights that
approximates its own weights by regression and does not reproduce them exactly.

Every number in this README is printed by a script in this repo. The files the
numbers come from are in [`results/`](results/), and [`PAPER.md`](PAPER.md) is the
write-up.

## Quickstart (about 5 minutes on a laptop CPU)

```bash
git clone https://github.com/ShubhamGarje99/ouroboros && cd ouroboros
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python numpy matplotlib
mkdir -p data.noindex
curl -sL -o data.noindex/shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

**1. Verify the trained 1.1M-weight model (about 1 minute).** The file in `models/` is
the whole model: its ternary codes, its two scale indices and its config. The
verifier asks the model for every weight, builds a child from the answers, checks
that the child is bit-identical, and repeats with the child.

```bash
.venv/bin/python -m ouroboros.verify_tm models/shakespeare_4x128.npz --generations 3
```

Expected output, one line per generation:

```
gen 1: exact 1,123,328/1,123,328 rows_exact 1.0000 scale_ok True bit-identical=True child lm_val 1.57...
```

**2. Build a self-printer by hand, with no training (seconds).** This writes the copy
circuit into a fresh model and checks every one of its weights.

```bash
.venv/bin/python -m ouroboros.construct --d 64 --n_layer 2 --n_head 4 --block 128 --scales 1.0 \
    --n_scale 2 --free_scale 0.15 --out runs.noindex/constructed
```

**3. Train a small one and verify it (about 3 minutes).**

```bash
.venv/bin/python -m ouroboros.train_tm --init_circuit --protect 0.0 --n_scale 2 --scale 1.0 --free_scale 0.15 \
    --lr 3e-3 --steps 8000 --eval_every 1000 --out runs.noindex/small
.venv/bin/python -m ouroboros.verify_tm runs.noindex/small/ckpt.pt --generations 3
```

The 1.1M-weight models were trained on a Kaggle T4 GPU (about 23 minutes per run).
The kernel is in `kaggle/kernels/ouroboros-v2/`. To run it yourself, see
[Reproducing the GPU runs](#reproducing-the-gpu-runs).

## How it works

**The weights are the vocabulary.** All parameters live in one ternary table `T`
(entries −1, 0, +1, times a scale). Row *r* of the table is two things at once: the
embedding of token *r*, and one row of some weight matrix. The first rows embed the
text characters, the three value tokens, the control tokens and the coordinate
tokens. Then come the position embeddings, and then, layer by layer, the rows of
W_q, W_k, W_v, W_o, W_1, the gate G and W_2ᵀ. The output head is tied to the same
table.

**Printing is copying.** Because every weight row is also a token, the prompt
`<Q> <row r> <col c>` puts row *r* itself into the model's residual stream. Answering
with `T[r][c]` is then a copy: attend to the row token, read coordinate *c*, emit the
matching value token. One copy circuit works for every row.

**Why it has to be copying.** A model cannot memorise its own weights. Its weights
hold at most as many bits as it takes to describe them, so a memorised self-description
would use up the whole model and leave nothing for the language task. A program quine
escapes the same trap because its interpreter supplies a quote operation (a string
literal). Here the embedding lookup is the quote. The first version of this project
tried memorisation anyway and never got past chance (see [History](#history)).

**The circuit is installed by hand.** `ouroboros/circuit.py` writes the copy circuit
into layer 0: identity value and output maps, marker coordinates that make the answer
position attend to the row token, and hidden units that turn the copied coordinate
into one of three value logits. Seven of the d coordinates are reserved for it.
Attention is strictly causal (a position never attends to itself), which the
construction needs. With no training, the circuit prints every weight of the model it
is installed in.

**Two scales.** The circuit only works with large weights, because attention has to
be sharp. A language model with ternary weights trains badly at that scale. So the
table has two scales, one for the circuit's rows and one for everything else. The
model prints both (`<Q> <SCALE_0>` and `<Q> <SCALE_1>`), and both answers are read
from reserved coordinates, so they are exact by construction. At the small size the
self-printer reaches 2.08 nats/char with two scales, against 2.81 with one scale of 1.0.

**Training.** The language model trains on all rows the circuit does not use: the
character and position embeddings, the free hidden units of layer 0, and every later
layer. The circuit's own entries, and the reserved coordinates of every row, are held
fixed (`--protect 0.0`). Later layers cannot write the readout coordinates, so
nothing the language model learns can change a printed answer.

## Results

Losses are on the same 64 validation batches for every model in a table, measured by
`python -m ouroboros.table`. Every self-printing model was checked by printing all of
its weights, building the child, and repeating for three generations.

### The weight scale, not the circuit, limited the first version

2 layers, d = 64, context 128, tiny-shakespeare (1.1 MB, 90/10 split), laptop CPU.

| model | weights | scales | prints itself exactly | child bit-identical | LM val loss |
|---|---|---|---|---|---|
| v1: circuit, one scale 1.5 (tm19) | 152,000 | 1.5 | 152,000 / 152,000 | yes (3 generations) | 2.88 |
| circuit, one scale 1.0 | 152,000 | 0.978 | 152,000 / 152,000 | yes (3 generations) | 2.81 |
| no circuit, self-print loss, scale 1.0 | 152,000 | 0.978 | 106,073 / 152,000 | no | 2.76 |
| **v2: circuit, two scales** | 156,160 | 0.978 / 0.152 | 156,160 / 156,160 | yes (3 generations) | **2.08** |
| plain LM, no self-printing, scale 0.15 | 152,000 | 0.152 | – | – | 1.86 |

- At one scale of 1.0 the circuit model (2.81) is within 0.05 of a model with no
  circuit at that scale (2.76), and that model cannot print itself.
- The plain model at scale 0.15 reaches 1.86, so the scale was the problem.
- Two scales bring the self-printer to 2.08. The remaining 0.22 is plausibly the room
  the circuit takes: all of layer 0's attention, out of two layers. One seed.

### 1.1M weights

4 layers, d = 128, 8 heads, context 256, 10,000 steps at learning rate 3e-3 on a
Kaggle T4. Each checkpoint was downloaded and verified again on a laptop CPU.

| model | seed | prints itself exactly | child bit-identical | LM val loss |
|---|---|---|---|---|
| circuit, two scales | 0 | 1,123,328 / 1,123,328 | yes (3 generations) | 1.577 |
| circuit, two scales | 1 | 1,123,328 / 1,123,328 | yes (3 generations) | 1.556 |
| circuit, two scales | 2 | 1,123,328 / 1,123,328 | yes (3 generations) | 1.586 |
| plain LM (1,115,008 weights) | 0 | – | – | 1.530 |
| plain LM | 1 | – | – | 1.520 |
| plain LM | 2 | – | – | 1.524 |

The self-printer averages 1.573 (1.556 to 1.586) and the plain model 1.525 (1.520 to
1.530). Exactness costs 0.048 nats/char here, against 0.22 at the small size. The
circuit takes one layer's attention whatever the depth, so its share shrinks as the
model grows; but see the 6 × 192 runs below, where the cost went up instead. Two other settings were also exact and did worse: learning rate 1e-3
(1.69) and free-row scale 0.23 (1.86), one seed each (`figures/training_d128.png`).

### TinyStories

The first 50 MB of the TinyStories V2 training file (Eldan & Li, 2023), kept to
printable ASCII (80 characters, `ouroboros/prep_tinystories.py`), split 90/10 into
46.4M training and 5.2M validation characters. Same model and recipe, one seed.

| model | weights | prints itself exactly | child bit-identical | LM val loss |
|---|---|---|---|---|
| circuit, two scales | 1,125,248 | 1,125,248 / 1,125,248 | yes (3 generations) | 0.97 |
| plain LM | 1,116,928 | – | – | 0.89 |

The gap is wider here (0.08). The circuit model's loss is still falling at 10,000
steps while the plain model's has nearly levelled off
(`figures/training_tinystories.png`).

### Longer training and a 3.7M-weight model

Same TinyStories data, 20,000 steps instead of 10,000, one seed each, on a Kaggle T4.
The 6 layers × 192 model is the same design with 8 heads.

| model | weights | prints itself exactly | child bit-identical | LM val loss |
|---|---|---|---|---|
| 4 × 128 circuit, lr 3e-3 | 1,125,248 | 1,125,248 / 1,125,248 | yes (3 generations) | 0.95 |
| 4 × 128 plain LM, lr 3e-3 | 1,116,928 | – | – | 0.85 |
| 6 × 192 circuit, lr 1e-3 | 3,666,240 | 3,666,240 / 3,666,240 | yes (3 generations) | 1.04 |
| 6 × 192 circuit, lr 2e-3 | 3,666,240 | 3,666,240 / 3,666,240 | yes (3 generations) | 1.09 |
| 6 × 192 circuit, lr 3e-3 | 3,666,240 | 3,666,240 / 3,666,240 | yes (3 generations) | 2.14 |
| 6 × 192 plain LM, lr 3e-3 | 3,653,760 | – | – | 0.66 |

Twice the training does not close the gap at 4 × 128: it grows from 0.08 to 0.10.

At 6 × 192 every self-printing run is still exact, but training goes badly. At
learning rate 3e-3 the loss jumps to 4.63 at step 5,000 and never gets below 2.1.
At 1e-3 and 2e-3 the loss stays above 2 until step 11,500 and 12,500, then drops
quickly to 1.04 and 1.09 (`figures/training_d192.png`). The best 3.7M-weight
self-printer is worse than the 1.1M-weight one (0.95) and far behind the plain model
of its own size (0.66). So the cost of exactness does not shrink with size under
this recipe; at this size the problem is getting training started, and the recipe
used for the smaller models does not transfer. One thing we noticed but did not
test: in the two runs that recover, the share of weights that are exactly zero rises
by 5 to 6 points around the time the loss drops.

### Training without the hand-built circuit

Trained from random weights with the self-printing loss, the same architecture finds
only a partial copy circuit: it prints 77.7 % of its weights with ternary codes
(tm2) and 79.8 % with codes restricted to ±1 (tm13), never a whole row. Split by the
true value of the weight, the ternary model gets 88.3 % of −1s and 91.4 % of +1s
right but only 26.6 % of zeros, below the 33 % of a guess. A sign is a linear readout of the copied
row; telling zero apart needs a clean copy and a constant offset, which is the part
of the hand-built circuit that took the most care.

## Limits

- **The circuit is installed by hand, not learned.** Training keeps the model exact
  because it is not allowed to change the circuit's entries; exactness is guaranteed
  by construction and then checked, not discovered by training.
- **The printer chooses among the three value tokens.** For each prompt the answer is
  the most likely of `-1`, `0`, `+1`. Over the whole vocabulary, the most likely token
  is often something else (`bad_tokens` in `verify.json`). The smallest gap between
  the right value token and the best wrong one, relative to the largest of the three
  logits, is 0.134 for every model here.
- **Printing is one weight per prompt**, not one unbroken sequence, and the
  architecture and tokenizer (the "interpreter") are not printed.
- **Small models and corpora.** The largest model has 3.7M weights, and with the
  circuit it trains badly: it ends worse (1.04) than the 1.1M-weight self-printer
  (0.95). The corpora are 1.1 MB of Shakespeare and 46 MB of TinyStories. The main
  Shakespeare comparison has three seeds; everything else has one.

## Reproducing the GPU runs

```bash
kaggle/stage.sh kaggle/dataset.noindex          # code + corpora into a dataset folder
kaggle datasets create -p kaggle/dataset.noindex --dir-mode zip   # first time; later: datasets version
kaggle kernels push -p kaggle/kernels/ouroboros-v2 --accelerator NvidiaTeslaT4
kaggle kernels output <your-user>/ouroboros-v2 -p runs.noindex/kaggle
```

`run.py` holds the last batch of runs (the 6 × 192 learning-rate runs); the earlier
batches are in the git history of that file, and each run's exact arguments are in
the `args` of its `runs.noindex/<name>/ckpt.pt`. Change the `id` fields in
`kaggle/dataset-metadata.json` and
`kaggle/kernels/ouroboros-v2/kernel-metadata.json` to your own Kaggle user first. The
TinyStories corpus is built with:

```bash
mkdir -p data.noindex/tinystories_raw
curl -sL -r 0-57671679 -o data.noindex/tinystories_raw/train_head.txt \
    https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
.venv/bin/python -m ouroboros.prep_tinystories data.noindex/tinystories_raw/train_head.txt data.noindex/tinystories.txt
```

## Repository map

| path | what it is |
|---|---|
| `ouroboros/tm.py` | the model (TableGPT): one table, every row a token, two scale groups |
| `ouroboros/circuit.py` | the hand-installed copy circuit and the mask that protects it |
| `ouroboros/train_tm.py` | training: next-character loss plus self-printing loss |
| `ouroboros/verify_tm.py` | print every weight, build the child, check bit-identity, repeat |
| `ouroboros/construct.py` | install the circuit and check every weight, at several scales |
| `ouroboros/table.py` | the results tables |
| `ouroboros/export.py` | save a model as its codes (`models/*.npz`) |
| `ouroboros/evolve_tm.py` | printing with sampling noise (mutation) |
| `ouroboros/model.py`, `train.py`, `verify.py` | the first, memorising version, kept for the record |
| `results/` | the JSON files and tables every number above comes from |
| `kaggle/` | dataset staging and the GPU kernel |

## History

**v0: memorisation (does not work).** The first version used separate weight
matrices and two-digit row addresses, so the model had to memorise its own rows.
Across ternary and 7-level weights, with or without 80 % sparsity, soft targets,
frozen targets and regeneration, self-print accuracy never left the fraction of
zeros. Memorising a frozen snapshot of the weights was no faster (31.6 % after 2,000
steps). Printing, loading and printing again from an imperfect printout collapsed to
a degenerate network that prints itself exactly but has loss 5.2.

**v1: the copy circuit, one scale.** Weights as vocabulary, the hand-built circuit,
and a language model trained around it. Exact for three generations, but the
language model only reached 2.88 nats/char.

**Mutation.** `ouroboros/evolve_tm.py` prints with sampling noise instead of the most
likely value. At temperature 0.3 it changes 1,599 of 152,000 weights (1 %); at 1.5,
23,986 (16 %). Both are lethal: the child's loss rises from 2.95 to 6.08 at 1 %, and
the child can no longer print itself, so the lineage collapses in one generation. The
copier is part of what it copies. A demo, not a result.

## Related work

- Chang & Lipson, *Neural Network Quine*, 2018 ([arXiv:1803.05859](https://arxiv.org/abs/1803.05859)).
  A feed-forward network of 20,100 weights (21,100 with an MNIST side task) that
  regresses its own weights; approximate, not exact.
- Randazzo, Versari & Mordvintsev, *Recursively Fertile Self-replicating Neural
  Agents*, ALIFE 2021. Networks that produce fertile offspring over many generations,
  with and without variation.
- Schmidgall, *Self-Replicating Neural Programs*, 2021
  ([arXiv:2109.12786](https://arxiv.org/abs/2109.12786)). A network trained to
  reproduce the code that trains it.
- Irie, Schlag, Csordás & Schmidhuber, *A Modern Self-Referential Weight Matrix That
  Learns to Modify Itself*, ICML 2022 ([arXiv:2202.05780](https://arxiv.org/abs/2202.05780)),
  and Kirsch & Schmidhuber, *Eliminating Meta Optimization Through Self-Referential
  Meta Learning*, 2022 ([arXiv:2212.14392](https://arxiv.org/abs/2212.14392)).
  Networks that read and rewrite their own weights.
- Morris et al., *How much do language models memorize?*, 2025
  ([arXiv:2505.24832](https://arxiv.org/abs/2505.24832)), and Allen-Zhu & Li,
  *Physics of Language Models: Part 3.3*, 2024 ([arXiv:2404.05405](https://arxiv.org/abs/2404.05405)).
  Measured storage capacity of language models, a few bits per parameter.
- Ma et al., *The Era of 1-bit LLMs* (BitNet b1.58), 2024 ([arXiv:2402.17764](https://arxiv.org/abs/2402.17764)).
  Ternary-weight language models.
- Eldan & Li, *TinyStories*, 2023 ([arXiv:2305.07759](https://arxiv.org/abs/2305.07759)).
