# Ouroboros: a language model that prints its own weights

Ouroboros is a character-level transformer that can print every one of its own
weights. Ask it for row *r*, column *c* of its weight table and its answer, read as
the most likely of the three value tokens −1, 0 and +1, is the exact integer stored
there. Print all of them, load the printout into an empty copy
of the architecture, and you get the same model back, bit for bit. The copy prints
itself again.

| model | weights | prints itself exactly | copies bit-identical | LM loss (nats/char) | same model, no self-printing |
|---|---|---|---|---|---|
| 4 layers × 128, Shakespeare (mean of 3 seeds) | 1,123,328 | all, every seed | 3 generations | 1.573 | 1.525 |
| 4 layers × 128, TinyStories (one seed) | 1,125,248 | all | 3 generations | 0.97 | 0.89 |
| 6 layers × 192, TinyStories (one seed, 20,000 steps, trained without the self-print loss) | 3,666,240 | all | 3 generations | 0.68 | 0.63 (at the nearest weight scale trained) |
| 2 layers × 64, Shakespeare (one seed; trains in 3 min on a laptop) | 156,160 | all | 3 generations | 2.08 | 1.86 |

To our knowledge this is the first trained language model whose parameters can be
read back exactly from its own outputs: each weight is the model's answer to a
prompt, and the copy is rebuilt from those answers with no access to the weight file. The closest prior work on trained networks is the
neural network quine of Chang & Lipson (2018), a feed-forward network with about
20,000 weights that approximates its own weights by regression and does not
reproduce them exactly. [Related work](#related-work) lists the rest, including a
hand-constructed (untrained) threshold network that emits its own weights exactly.

Every number in this README is printed by a script in this repo. The files the
numbers come from are in [`results/`](results/), and [`PAPER.md`](PAPER.md) is the
write-up. The loss columns of the tables are computed from training checkpoints that
are too large for the repository; the four exported models in `models/` can be
re-measured by anyone with the first command below.

## Quickstart (about 6 minutes on an idle laptop CPU)

```bash
git clone https://github.com/ShubhamGarje99/ouroboros && cd ouroboros
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python numpy matplotlib
mkdir -p data.noindex
curl -sL -o data.noindex/shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

**1. Verify the trained 1.1M-weight model (2 to 3 minutes).** A file in `models/` is
a whole model: its ternary codes, its two scale indices and its config. The verifier
asks the model for every weight, builds a child from the answers, checks that the
child has the same codes and scales, and repeats with the child.

```bash
.venv/bin/python -m ouroboros.verify_tm models/shakespeare_4x128.npz --generations 3
```

Expected output, one line per generation:

```
gen 1: exact 1,123,328/1,123,328 rows_exact 1.0000 scale_ok True bit-identical=True child lm_val 1.57...
```

`models/` holds four models: `shakespeare_4x128.npz` (seed 0 of the 1.1M-weight
table below), `shakespeare_2x64.npz` (the 156k-weight model), and
`tinystories_4x128.npz` and `tinystories_6x192.npz` (the 3.7M-weight model; about 25
minutes to verify). The last two need the TinyStories corpus
(`--data data.noindex/tinystories.txt`, built as described under
[Reproducing the GPU runs](#reproducing-the-gpu-runs)).

To check the guarantee itself on a small model, with no corpus and no training
(about a minute, longer on a busy machine):

```bash
.venv/bin/python tests/test_guarantee.py
```

**2. Build a self-printer by hand, with no training (seconds).** This writes the copy
circuit into a fresh model and checks every one of its weights.

```bash
.venv/bin/python -m ouroboros.construct --d 64 --n_layer 2 --n_head 4 --block 128 --scales 1.0 \
    --n_scale 2 --free_scale 0.15 --out runs.noindex/constructed
```

**3. Train a small one and verify it (3 minutes on an idle laptop, up to 9 on a busy one).**

```bash
.venv/bin/python -m ouroboros.train_tm --init_circuit --protect 0.0 --n_scale 2 --scale 1.0 --free_scale 0.15 \
    --lr 3e-3 --steps 8000 --eval_every 1000 --out runs.noindex/small
.venv/bin/python -m ouroboros.verify_tm runs.noindex/small/ckpt.pt --generations 3
```

The 1.1M-weight models were trained on a Kaggle T4 GPU (about 22 minutes per run).
The kernel is in `kaggle/kernels/ouroboros-v2/`. To run it yourself, see
[Reproducing the GPU runs](#reproducing-the-gpu-runs).

## How it works

**The weights are the vocabulary.** All parameters live in one ternary table `T`
(entries −1, 0, +1, times a scale). Row *r* of the table is two things at once: the
embedding of token *r*, and one row of some weight matrix. The first rows embed the
text characters, the three value tokens, the control tokens, the scale tokens (64
per scale) and the coordinate tokens. Then come the position embeddings, and then,
layer by layer, the rows of W_q, W_k, W_v, W_o, W_1, the gate G and W_2ᵀ. The output
head is tied to the same table. The block differs from a standard transformer block
in two ways: the MLP runs in parallel with attention and is gated by the attention
output, h = GELU(W_1 n(x)) · (1 + G a), and a position attends only to earlier
positions, not to itself (position 0, which has none, attends to itself).

**Printing is copying.** Because every weight row is also a token, the prompt
`<Q> <row r> <col c>` puts row *r* itself into the model's residual stream. Answering
with `T[r][c]` is then a copy: attend to the row token, read coordinate *c*, emit the
matching value token. One copy circuit works for every row.

**Why it has to be copying.** A model cannot memorise its own weights and still have
capacity left for language. Its weights hold at most as many bits as it takes to
describe them, so a memorised self-description would use up the whole model and leave
nothing for the language task. A program quine
escapes the same trap because its interpreter supplies a quote operation (a string
literal). Here the embedding lookup is the quote. The first version of this project
tried memorisation anyway and never did much better than guessing the most common
weight value (see [History](#history)).

**The circuit is installed by hand.** `ouroboros/circuit.py` writes the copy circuit
into layer 0: identity value and output maps, marker coordinates that make the answer
position attend to the row token, and hidden units that turn the copied coordinate
into one of three value logits. Seven of the d coordinates are reserved for it.
Attention is strictly causal (a position attends only to earlier positions), which the
construction needs. With no training, the circuit prints every weight of the model it
is installed in.

**Two scales.** The circuit only works with large weights: the size of a copied ±1,
relative to the level that prints as 0, falls with the cube of the circuit's weight
scale, and at small scales the ±1 entries of dense rows print as 0. A language model
with ternary weights trains badly at the scale the circuit needs. So the table has
two scales, one for the circuit's rows and one for everything else. The model prints
both (`<Q> <SCALE_0>` and `<Q> <SCALE_1>`), and both answers are read from reserved
coordinates and decoded among that scale's 64 scale tokens, so they are exact by
construction. At the small size the
self-printer reaches 2.08 nats/char with two scales, against 2.69 with one scale of 1.0.

**Training.** The language model trains on all rows the circuit does not use: the
character embeddings, the position embeddings from position 3 on, the free hidden
units of layer 0, and every later layer. The circuit's own entries, and the reserved coordinates of every row, are held
fixed (`--protect 0.0`). Later layers cannot write the readout coordinates, and the
circuit's scale is large enough that even a row with every entry non-zero prints
correctly, so nothing the language model learns can change a printed answer.
`tests/test_guarantee.py` checks this directly: it overwrites every trainable entry
of a model with zeros, with +1 and with random ±1, and every weight still prints.

## Results

Losses are next-character losses over the character tokens, on the same 64
validation batches for every model in a table, measured by
`python -m ouroboros.table`. Every self-printing model was checked by printing all of
its weights, building the child, and repeating for three generations.

### The weight scale, not the circuit, limited the first version

2 layers, d = 64, context 128, tiny-shakespeare (1.1 MB, 90/10 split), laptop CPU.

| model | weights | scales | prints itself exactly | child bit-identical | LM val loss |
|---|---|---|---|---|---|
| v1: circuit, one scale 1.5 (tm19) | 152,000 | 1.5 | 152,000 / 152,000 | yes (3 generations) | 2.88 |
| circuit, one scale 1.0 (lr 1e-2) | 152,000 | 0.978 | 152,000 / 152,000 | yes (3 generations) | 2.81 |
| no circuit, self-print loss, scale 1.0 (lr 1e-2) | 152,000 | 0.978 | 106,073 / 152,000 | no | 2.76 |
| circuit, one scale 1.0 | 152,000 | 0.978 | 152,000 / 152,000 | yes (3 generations) | 2.69 |
| plain LM, no self-printing, scale 1.0 | 152,000 | 0.978 | – | – | 2.64 |
| **v2: circuit, two scales** | 156,160 | 0.978 / 0.152 | 156,160 / 156,160 | yes (3 generations) | **2.08** |
| plain LM, no self-printing, scale 0.15 | 152,000 | 0.152 | – | – | 1.86 |

The last four rows share one setup (8,000 steps, learning rate 3e-3). The two rows
marked 1e-2 ran 6,000 steps at that rate, and v1 is a 4,000-step fine-tune of a
6,000-step run. One seed for each row.

- At one scale of 1.0 the circuit model (2.69) is within 0.05 of a plain language
  model at that scale (2.64), which has no circuit and does not print itself.
- Lowering the plain model's scale to 0.15 takes it from 2.64 to 1.86, so most of
  the first version's loss came from the scale.
- Two scales bring the self-printer to 2.08. The remaining 0.22 is plausibly the room
  the circuit takes: all of layer 0's attention, out of two layers.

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
model grows; the 6 × 192 runs below are a more mixed picture. Two
other settings were also exact and did worse: learning rate 1e-3 (1.69) and free-row
scale 0.23 (1.86), one seed each, measured on 16 batches by the verifier
(`figures/training_d128.png`).

### TinyStories

The first 52.4M characters of the TinyStories V2 training file (Eldan & Li, 2023),
kept to printable ASCII (51.6M characters, 80 distinct,
`ouroboros/prep_tinystories.py`), split 90/10 into
46.4M training and 5.2M validation characters. Same model and recipe, one seed.

| model | weights | prints itself exactly | child bit-identical | LM val loss |
|---|---|---|---|---|
| circuit, two scales | 1,125,248 | 1,125,248 / 1,125,248 | yes (3 generations) | 0.97 |
| plain LM | 1,116,928 | – | – | 0.89 |

The gap is wider here (0.08), and training twice as long does not close it (next
section). The training curves are in `figures/training_tinystories.png`.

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

At 6 × 192 every self-printing run is still exact, but with this recipe training
goes badly. At learning rate 3e-3 the loss jumps to 4.63 at step 5,000 and never
gets below 2.1. At 1e-3 and 2e-3 the loss is still above 2 at step 11,500 and
12,500, then drops quickly to 1.04 and 1.09 (`figures/training_d192.png`). In the
two runs that recover, the share of weights that are exactly zero rises by 5 to 6
points around the time the loss drops.

### The stall at 3.7M weights goes away without the self-print loss

The circuit is frozen, so the model stays exact whether or not it is also trained to
print itself. The self-print loss is an extra term that the guarantee does not need.
Switching it off is the only change in the arguments between the first two rows
below (same seed, same learning rate 3e-3, 20,000 steps). Those two runs come from
different batches, whose training code differs only in what it logs; the two rows
at free scale 0.10 ran in one batch.

| model | free scale | self-print loss | prints itself exactly | child bit-identical | LM val loss |
|---|---|---|---|---|---|
| 6 × 192 circuit (from the table above) | 0.15 | on | 3,666,240 / 3,666,240 | yes (3 generations) | 2.14 |
| 6 × 192 circuit | 0.15 | off | 3,666,240 / 3,666,240 | yes (3 generations) | 0.76 |
| 6 × 192 circuit | 0.10 | on | 3,666,240 / 3,666,240 | yes (3 generations) | 0.82 |
| 6 × 192 circuit | 0.10 | off | 3,666,240 / 3,666,240 | yes (3 generations) | 0.73 |
| **6 × 192 circuit** | 0.086 | off | 3,666,240 / 3,666,240 | yes (3 generations) | **0.68** |
| 6 × 192 plain LM (from the table above) | 0.15 | – | – | – | 0.66 |
| 6 × 192 plain LM | 0.10 | – | – | – | 0.63 |
| 4 × 128 circuit (from the table above) | 0.15 | on | 1,125,248 / 1,125,248 | yes (3 generations) | 0.95 |
| 4 × 128 circuit | 0.15 | off | 1,125,248 / 1,125,248 | yes (3 generations) | 0.90 |

- Without the loss there is no stall (`figures/training_d192_loss.png`). All four
  6 × 192 runs with the loss show the problem (three learning rates at free scale
  0.15, and at 0.10 a climb to 3.89 at step 1,000 before the run recovers). None of
  the three without it stalls or climbs early; one has a single bump of 0.18 at step
  9,000 that is gone at the next evaluation.
- The free scale matters as well: with the loss on, lowering it from 0.15 to 0.10
  takes the final loss from 2.14 to 0.82. And the loss does no such harm at 4 × 128.
- Without the loss, exactness costs 0.10 at both free scales that have a plain
  counterpart (0.76 against 0.66 at 0.15, 0.73 against 0.63 at 0.10). The best
  self-printer (0.68) is 0.05 behind the best plain model; no plain model was
  trained at 0.086. At 1.1M weights the cost is 0.05 without the loss (0.90 against
  0.85) and 0.10 with it. So at a matched free scale the cost of exactness at 3.7M
  weights is 0.10, the same as or twice what it is at 1.1M, and not 0.38 as in the
  table above.
- We did not establish how the loss does the damage, but two measurements narrow it
  down. The loss removes weights: it cannot change which value token wins, only by
  how much, and sparser rows win by more. At free scale 0.10 the share of zero
  weights rises from 42.5 % to 55.2 % between steps 500 and 2,500 with the loss and
  falls from 48.5 % to 42.8 % without it. And each of these TinyStories circuit
  runs starts with a very large residual stream that shrinks over the first few
  thousand steps; with the loss this start-up phase is larger and lasts longer
  (PAPER.md Section 4.6 has the numbers and the caveats).
- On smaller proxies (6 layers × 64, 2,500 steps on Shakespeare) nothing stalls and
  the loss has no consistent effect; those runs are in
  [`results/tables.md`](results/tables.md) and PAPER.md Section 4.6.
- The price of dropping the loss: for 92 % to 99.9 % of weight prompts some token
  outside the three value tokens is then more likely than all of them (22 % to 42 %
  with the loss at this size), so these models print themselves only under the
  three-token decoder (see [Limits](#limits)). One seed for every row.

### Training without the hand-built circuit

Trained from random weights with the self-printing loss, the same table architecture
(here with ordinary causal attention) finds only a partial copy circuit: it prints 77.7 % of its weights with ternary codes
(tm2) and 79.8 % with codes restricted to ±1 (tm13), never a whole row. Split by the
true value of the weight, the ternary model gets 88.3 % of −1s and 91.4 % of +1s
right but only 26.6 % of zeros, below the 33 % of a guess. A sign is a linear readout of the copied
row; telling zero apart needs a clean copy and a constant offset, which is the part
of the hand-built circuit that took the most care.

## Limits

- **The circuit is installed by hand, not learned.** Training keeps the model exact
  because it is not allowed to change the circuit's entries; exactness is guaranteed
  by construction and then checked, not discovered by training.
- **Every output is decoded over part of the vocabulary.** A weight is the most
  likely of the three value tokens `-1`, `0`, `+1`; a scale is the most likely of
  that scale's 64 scale tokens; text is scored over the character tokens. The model
  is exact under this decoder and not without it. Over the whole vocabulary the right
  value token is never the single most likely token: its row is identical to other
  rows of the table, which get exactly the same logit (the verifier's `unique_top`
  is 0; `results/runs/cpu_reverify/`), and for 21 % to 81 % of prompts, depending on
  the model, some other token is strictly more likely when the model was trained
  with the self-print loss (`bad_tokens`; 45 % to 54 % for the three Shakespeare
  4 × 128 seeds), and for up to 99.9 % when it was trained without it. Under the decoder, the smallest gap between the right value token and the
  best wrong one, relative to the largest of the three logits, is 0.134 for every
  model here.
- **Printing is one weight per prompt**, not one unbroken sequence, and the
  architecture and tokenizer (the "interpreter") are not printed.
- **Small models and corpora.** The largest model has 3.7M weights, and everything
  at that size, including the effect of the self-print loss, is one seed. The
  corpora are 1.1 MB of Shakespeare and 52 MB of TinyStories, of which
  90 % is training text. The main
  Shakespeare comparison has three seeds; everything else has one unless stated.

## Reproducing the GPU runs

First build the TinyStories corpus (the staging script copies both corpora):

```bash
mkdir -p data.noindex/tinystories_raw
curl -sL -r 0-57671679 -o data.noindex/tinystories_raw/train_head.txt \
    https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
.venv/bin/python -m ouroboros.prep_tinystories data.noindex/tinystories_raw/train_head.txt data.noindex/tinystories.txt
```

Then change three things to your own Kaggle user: the `id` field in
`kaggle/dataset-metadata.json`, and the `id` field and the `dataset_sources` entry
in `kaggle/kernels/ouroboros-v2/kernel-metadata.json`. Then:

```bash
sh kaggle/stage.sh kaggle/dataset.noindex       # code + corpora into a dataset folder
kaggle datasets create -p kaggle/dataset.noindex --dir-mode zip   # first time; later: datasets version
kaggle kernels push -p kaggle/kernels/ouroboros-v2 --accelerator NvidiaTeslaT4
kaggle kernels output <your-user>/ouroboros-v2 -p runs.noindex/kaggle
```

The last command puts each run in `runs.noindex/kaggle/runs/<name>/`. `run.py` holds
the last batch of runs (the six 20,000-step TinyStories runs with the self-print
loss and the free scale varied). Earlier batches are earlier versions of that
file: `729188c` (4 × 128 settings), `5ead2af` (seeds and TinyStories), `55a5c32`
(20,000 steps and 6 × 192) and `a76c32e` (6 × 192 at learning rates 1e-3 and 2e-3);
see one with `git show <commit>:kaggle/kernels/ouroboros-v2/run.py`. Every reported
run's exact arguments are in `results/runs/<run>/args.json`.

## Repository map

| path | what it is |
|---|---|
| `ouroboros/tm.py` | the model (TableGPT): one table, every row a token, two scale groups |
| `ouroboros/circuit.py` | the hand-installed copy circuit and the mask that protects it |
| `ouroboros/train_tm.py` | training: next-character loss plus self-printing loss |
| `ouroboros/verify_tm.py` | print every weight, build the child, check bit-identity, repeat |
| `ouroboros/construct.py` | install the circuit and check every weight, at several scales |
| `ouroboros/table.py` | the results tables |
| `ouroboros/stream_stats.py` | per-layer statistics of the residual stream on text |
| `ouroboros/error_classes.py` | self-print accuracy split by the true weight value |
| `ouroboros/export.py` | save a model as its codes (`models/*.npz`) |
| `ouroboros/evolve_tm.py` | printing with sampling noise (mutation) |
| `ouroboros/data.py`, `prep_tinystories.py` | corpus loading with the 90/10 split; building the TinyStories corpus |
| `ouroboros/plots.py` | the figures |
| `ouroboros/model.py`, `train.py`, `verify.py`, `evolve.py`, `vocab.py` | the first, memorising version, kept for the record |
| `tests/test_guarantee.py` | checks that no trainable entry can change a printed answer |
| `scripts/` | `make_tables.sh` and `make_figures.sh` regenerate `results/tables.md` and `figures/`; `v0_summary.py` summarises the first-version runs |
| `models/` | four exported trained models |
| `results/` | the JSON files and tables every number above comes from |
| `figures/` | training curves |
| `kaggle/` | dataset staging and the GPU kernel |

## History

**v0: memorisation (does not work).** The first version used separate weight
matrices and two-digit row addresses, so the model had to memorise its own rows.
Eleven runs covered ternary and 7-level weights, with or without 80 % sparsity, soft
targets, frozen targets and regeneration. In the eight whose checkpoints still load,
self-print accuracy never ended more than 6.3 points above the share of the most
common weight value (`results/runs/v0_summary.json`; the other three were stopped
early with accuracy below 30 %), and the only whole rows printed were in the sparse runs,
where up to 21 % of the rows are all zeros. Memorising a frozen snapshot of
the weights reached 31.6 % after 2,000 steps, with 25.3 % of the weights zero.
Printing, loading and printing again from an imperfect printout collapsed to
a degenerate network that prints itself exactly but has loss 5.2.

**v1: the copy circuit, one scale.** Weights as vocabulary, the hand-built circuit,
and a language model trained around it. Exact for three generations, but the
language model only reached 2.88 nats/char.

**Mutation.** `ouroboros/evolve_tm.py` prints with sampling noise instead of the most
likely value. At temperature 0.3 it changes 1,599 of 152,000 weights (1 %); at 1.5,
23,986 (16 %). Both are lethal: at 1 % the best of three children has loss 6.08
against the parent's 2.95, and its own printout changes 81 % of its weights, so the
lineage collapses in one generation. The copier is part of what it copies. A demo,
not a result.

## Related work

- Chang & Lipson, *Neural Network Quine*, 2018 ([arXiv:1803.05859](https://arxiv.org/abs/1803.05859)).
  A feed-forward network of 20,100 weights (21,100 with an MNIST side task) that
  regresses its own weights; approximate, not exact.
- Gabor et al., *Self-Replication in Neural Networks*, ALIFE 2019 and Artificial Life
  28(2), 2022. Small networks trained towards fixpoints where the network's output
  for each of its weights is that weight; close (within about 1e-7 per weight), not
  exact.
- Randazzo, Versari & Mordvintsev, *Recursively Fertile Self-replicating Neural
  Agents*, ALIFE 2021. Networks that produce fertile offspring over many generations,
  with and without variation.
- Schmidgall, *Self-Replicating Neural Programs*, 2021
  ([arXiv:2109.12786](https://arxiv.org/abs/2109.12786)). A character-level LSTM
  trained to emit an exact copy of the code that trains it (not its weights).
- Norton, *Universal Construction and Exact Self-Reproduction in Ternary
  McCulloch-Pitts Networks*, 2026 ([arXiv:2610.12251](https://arxiv.org/abs/2610.12251)).
  A hand-constructed threshold network with weights in {−1, 0, +1} that, run
  directly, emits its own weights exactly. So this repo is not the first network to
  output its own weights. That network is built as a computer and is not trained on a
  task; here the copier sits inside a trained language model.
- Pan et al., 2024 ([arXiv:2412.12140](https://arxiv.org/abs/2412.12140)), Black et
  al., *RepliBench*, 2025 ([arXiv:2504.18565](https://arxiv.org/abs/2504.18565)), and
  Hintze, *Self-Replicating Language Models*, 2026
  ([arXiv:2611.25839](https://arxiv.org/abs/2611.25839)). Language-model agents that
  copy their weight files with shell tools, and language models that replicate by
  emitting a program which retrains an offspring or copies the parent's weight file
  (exactly, in some lineages). In all of them a program outside the model moves the
  weights; the model's output never contains a weight value.
- Weiss, Goldberg & Yahav, *Thinking Like Transformers* (RASP), ICML 2021, and Lindner
  et al., *Tracr*, NeurIPS 2023. Transformer weights written by hand or compiled from
  programs, which is how the copy circuit here was made.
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
