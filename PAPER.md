# Ouroboros: A Language Model That Prints Its Own Weights

*Shubham Garje, COEP Technological University, Pune. Draft, November 2026.*

## Abstract

We build a transformer language model that prints every one of its own weights
exactly. Its parameters are ternary and live in one table whose rows are also the
model's vocabulary, so asking for a weight puts that weight's row into the residual
stream, and printing becomes copying. Printing every weight and loading the result
into an empty copy of the architecture gives back the same model, bit for bit, and
the copy prints itself again. A model cannot memorise its own weights, so the
architecture has to supply this "quote" operation; we install the copy circuit by
hand and train a language model around it. In a first version all weights shared
one scale, and the language model was poor (2.88 nats/char on tiny-shakespeare).
Controls show the weight scale the circuit needs, not the circuit, was the cause.
Giving the circuit and the rest of the network separate printed scales brings a
156k-weight model to 2.08 nats/char (the same model without self-printing: 1.86),
and a 1.1M-weight model to 1.573 (plain: 1.525, means of three seeds) on Shakespeare
and 0.97 (plain: 0.89) on TinyStories. The recipe does not carry over to a 3.7M-weight
model: it is still exact, but training stalls for half the run and ends at 1.04
against 0.66 without self-printing. Every self-printing model
reported here reproduces itself exactly for three generations. To our knowledge this
is the first language model that reproduces its own parameters exactly; the only
earlier neural-network quine (Chang & Lipson, 2018) approximated its weights by
regression.

## 1. Introduction

A quine is a program that prints its own source code. Neural networks have been made
to approximate their own weights (Chang & Lipson, 2018), to reproduce the code that
trains them (Schmidgall, 2021), and to produce offspring that can reproduce in turn
(Randazzo et al., 2021). None of these reproduces a network's parameters exactly,
and none is a language model.

We ask for the strict version: a language model that, prompted with the address of
any of its weights, outputs that weight exactly, so that its printout rebuilds it
bit for bit. The contributions are:

1. **An argument that memorisation cannot work** (Section 2), and an architecture
   that avoids it: the weights are the vocabulary, so printing is copying.
2. **A hand-built copy circuit** that makes a model of any width and depth print
   itself exactly, checked on every weight of models from 156k to 3.7M weights
   (Section 3).
3. **A diagnosis and fix** for the weak language model of the first version: the
   circuit needs large weights, the language model needs small ones, and two printed
   scales give each what it needs (Sections 4.2 to 4.5).

## 2. Why a model cannot memorise itself

Suppose a network has N ternary weights, and its address tokens are ordinary
learned embeddings that carry no information about the weights they address. Then
the network's answers to the N address prompts form a table of N trits, and that
table has to be stored somewhere in the weights. Storing an arbitrary table of N
trits takes N log2 3 bits, which is all the information N ternary weights can hold.
So a memorising self-printer spends its entire description on describing itself,
and has nothing left for any other task. The only cheap self-printers are
degenerate ones whose weights have little information to describe, such as networks
that are mostly zeros, and those cannot model language. Measured capacities of
real models, about 2 bits per parameter for knowledge (Allen-Zhu & Li, 2024) and
3.6 bits per parameter for raw memorisation in half precision (Morris et al., 2025),
do not change this, because the table to be stored grows with the model.

A program quine escapes the same trap because its interpreter supplies a *quote*
operation: a string literal is printed without being described twice. Our
architecture supplies one too. When weight row *r* is also the embedding of token
*r*, the prompt for row *r* carries row *r* into the network, and the network only
has to copy it. The cost of printing is then the copy circuit, whose size does not
depend on what the other weights are.

The first version of this project tested the memorising design directly (Section
4.7). It never got past chance.

## 3. Method

### 3.1 One table, every row a token

All parameters live in one table T of shape R × d with entries in {−1, 0, +1}, times
a scale. Row *r* of T is the embedding of token *r* and, at the same time, one row of
a weight matrix. The rows are, in order: the text characters; three value tokens
(−1, 0, +1); control tokens (`<Q>`, `<END>`, and one `<SCALE_g>` per scale group);
64 scale tokens per scale group; d coordinate tokens; the position embeddings; and,
for each layer, the rows of W_q, W_k, W_v, W_o (d each) and W_1, the gate G and W_2ᵀ
(4d each). The output head is tied to T. Each scale is snapped to a 64-level
logarithmic grid, and its index is part of the model.

### 3.2 Block

Pre-norm attention with the MLP in parallel, gated by the attention output:
a = W_o · Attn(n(x)),  h = GELU(W_1 n(x)) ⊙ (1 + G a),  x ← x + a + W_2 h.
With G = 0 this is an ordinary parallel transformer block. The gate makes "coordinate
c of the copied row" a nearly linear function of the attention output. Attention is
strictly causal: a position never attends to itself (position 0 is the exception).

### 3.3 Printing

The prompt `<Q> <row r> <col c>` is answered at the last position. The printer takes
the most likely of the three value tokens; it does not consider the rest of the
vocabulary (Section 5 discusses this). `<Q> <SCALE_g>` is answered with the most
likely scale token of group g. A full printout is R × d prompts plus one per scale.
The printout is loaded into an empty model, which is compared with the printer
entry by entry, and the process repeats with the child.

### 3.4 The copy circuit

`circuit.py` writes the circuit into layer 0 of a fresh table. Seven of the d
coordinates are reserved for it.

- `<Q>` = e_Q0, and in every head four key dimensions read −x[Q0], so at the answer
  position the row token (key ≈ 0) beats `<Q>` (large negative key).
- Position 2 carries e_J + e_J2, and the queries read x[J], so the answer position
  attends back to the row token. Strict causality stops it from attending to itself.
- Every text position carries e_Y + e_Y2, and every circuit unit subtracts
  x[Y] + x[Y2], so the circuit is silent on ordinary text.
- The value tokens embed as −e_A, +e_Z and +e_A for −1, 0 and +1.
- W_v = W_o = I copies the attended row. Three hidden units per coordinate compute
  GELU(x[c] − x[Y] − x[Y2]) · (1 + a[c]), which is non-zero only for the asked
  coordinate *c*, and write it to the readout coordinate A. Detector units print the
  marker coordinates themselves. Offset units shift the readout so that, after the
  final RMSNorm, a weight of 0 lands on the "0" token and ±1 on the ±1 tokens.

The unit counts were chosen so that the offset equals the "0" level exactly for every
kind of prompt, and every coordinate, the markers included, is printable. That is
what makes a copy of a copy identical. Each of these rules was forced by a measured
failure of an earlier version. The circuit uses 3d + 7 of the 4d hidden units of
layer 0. It scales with width, but it always occupies one layer's attention.

### 3.5 Two scales

The circuit is exact only when its weights are large. Attention has to be sharp,
and attention scores grow with the square of the weight scale (Section 4.1). A
ternary language model trains poorly at that scale. So the rows are split into two
groups, each with its own scale. Group 0 holds the circuit's rows: control, value,
coordinate and scale tokens, the first three positions, layer 0's attention and the
circuit's hidden units. Group 1 holds every other row. `<SCALE_0>` embeds as e_Z and
the correct group-0 scale token as e_Z; `<SCALE_1>` and the correct group-1 token
embed as e_A; all other scale tokens are zero. Both scale answers are therefore exact
by construction.

### 3.6 Training

The loss is next-character cross-entropy on text plus a self-printing cross-entropy
over the three value tokens, whose target is the model's current ternary table. The
shadow weights are trained with AdamW and a straight-through estimator for the
rounding. The circuit's own entries and the reserved coordinates of every row are
held fixed, and no layer after the first may write the readout coordinates. The
language model therefore cannot change a printed answer: the model stays exact by
construction, and training checks this at every evaluation.

## 4. Experiments

Losses are in nats per character on a held-out 10 % of the corpus, averaged over the
same 64 batches for every model in a table (`ouroboros/table.py`). "Exact" means
every weight printed correctly; "bit-identical" means the child built from the
printout equals the printer, scales included, checked for three generations. The
JSON files behind every number are in `results/`.

### 4.1 The circuit, with no training

Installed into fresh models, the circuit prints every weight and both scales:

| model | weights | weights printed exactly |
|---|---|---|
| 2 layers × 64, context 128, two scales | 156,160 | 156,160 |
| 4 layers × 128, context 256, two scales | 1,123,328 | 1,123,328 |
| 6 layers × 192, context 256, two scales (TinyStories characters) | 3,666,240 | 3,666,240 |

The smallest relative gap between the right value token and the best wrong one is
0.134 in every case. With one shared scale, the 4 × 128 circuit is exact at scales
0.98, 1.5 and 2.0, and wrong on 57,560 of 1,115,008 weights at 0.74.

### 4.2 The weight scale, not the circuit, limited the first version

2 layers × 64, context 128, tiny-shakespeare (1.1 MB), laptop CPU.

| model | weights | scales | exact | bit-identical | LM loss |
|---|---|---|---|---|---|
| v1: circuit, one scale 1.5 | 152,000 | 1.5 | 152,000 / 152,000 | yes | 2.88 |
| circuit, one scale 1.0 | 152,000 | 0.978 | 152,000 / 152,000 | yes | 2.81 |
| no circuit, self-print loss, scale 1.0 | 152,000 | 0.978 | 106,073 / 152,000 | no | 2.76 |
| **v2: circuit, two scales** | 156,160 | 0.978 / 0.152 | 156,160 / 156,160 | yes | **2.08** |
| plain LM, no self-printing, scale 0.15 | 152,000 | 0.152 | – | – | 1.86 |

At one shared scale of 1.0 the circuit model is within 0.05 nats of a model with no
circuit at that scale, and that model cannot print itself. Lowering the scale to
0.15 takes the plain model to 1.86. With two scales (8,000 steps, learning rate
3e-3, three minutes on a laptop CPU) the self-printer reaches 2.08. The remaining
0.22 nats is plausibly the room the circuit takes: one of two layers' attention.
One seed.

### 4.3 1.1M weights

4 layers × 128, 8 heads, context 256, 10,000 steps at learning rate 3e-3, one T4 GPU
(about 23 minutes per run); every checkpoint verified again on a laptop CPU.

| model | seed | exact | bit-identical | LM loss |
|---|---|---|---|---|
| circuit, two scales | 0 | 1,123,328 / 1,123,328 | yes | 1.577 |
| circuit, two scales | 1 | 1,123,328 / 1,123,328 | yes | 1.556 |
| circuit, two scales | 2 | 1,123,328 / 1,123,328 | yes | 1.586 |
| plain LM (1,115,008 weights) | 0 | – | – | 1.530 |
| plain LM | 1 | – | – | 1.520 |
| plain LM | 2 | – | – | 1.524 |

The self-printer averages 1.573 (range 1.556 to 1.586) and the plain model 1.525
(1.520 to 1.530), so exactness costs 0.048 nats per character, against 0.22 at the
small size. This fits the reading of Section 4.2: the circuit takes one layer's
attention whatever the depth. Section 4.5 shows that the trend does not continue to
6 layers × 192. Two other settings were also exact and did worse:
learning rate 1e-3 (1.69) and a free-row scale of 0.23 (1.86), one seed each.
Printing all 1.1M weights takes about 25 seconds on a laptop CPU.

### 4.4 TinyStories

The first 50 MB of the TinyStories V2 training file (Eldan & Li, 2023), restricted to
printable ASCII (80 characters), split 90/10 into 46.4M training and 5.2M validation
characters. Same model and recipe, one seed.

| model | weights | exact | bit-identical | LM loss |
|---|---|---|---|---|
| circuit, two scales | 1,125,248 | 1,125,248 / 1,125,248 | yes | 0.97 |
| plain LM | 1,116,928 | – | – | 0.89 |

The gap is 0.08 nats. The circuit model's loss is still falling at 10,000 steps while
the plain model's has nearly levelled off; Section 4.5 trains for twice as long.

### 4.5 Longer training and a 3.7M-weight model

Same data, 20,000 steps, one seed each. The larger model has 6 layers, d = 192 and 8
heads: 19,095 table rows and 3,666,240 weights, of which the circuit uses 583 of the
768 hidden units in layer 0. Before training, the installed circuit at this size
prints all 3,666,240 weights exactly (Section 4.1).

| model | weights | exact | bit-identical | LM loss |
|---|---|---|---|---|
| 4 × 128 circuit, lr 3e-3 | 1,125,248 | 1,125,248 / 1,125,248 | yes | 0.95 |
| 4 × 128 plain LM, lr 3e-3 | 1,116,928 | – | – | 0.85 |
| 6 × 192 circuit, lr 1e-3 | 3,666,240 | 3,666,240 / 3,666,240 | yes | 1.04 |
| 6 × 192 circuit, lr 2e-3 | 3,666,240 | 3,666,240 / 3,666,240 | yes | 1.09 |
| 6 × 192 circuit, lr 3e-3 | 3,666,240 | 3,666,240 / 3,666,240 | yes | 2.14 |
| 6 × 192 plain LM, lr 3e-3 | 3,653,760 | – | – | 0.66 |

At 4 × 128 the longer run widens the gap slightly, from 0.08 to 0.10. At 6 × 192 the
circuit stays exact in every run, as it must, since its entries are frozen; what
fails is the language model. At the learning rate used for the smaller models
(3e-3) the validation loss jumps to 4.63 at step 5,000 and never falls below 2.1.
At 1e-3 and 2e-3 it stays above 2 until step 11,500 and 12,500 respectively, then
falls quickly, ending at 1.04 and 1.09 (`figures/training_d192.png`). The plain model of the same size has no such
stall (0.66). In both runs that recover, the fraction of weights that are exactly
zero rises by 5 to 6 points around the drop (45.4 % at step 500, 50.5 % at 10,000,
56.3 % at 12,500 for lr 1e-3); we did not test whether this is a cause or a side
effect.

So the trend of Section 4.3 does not continue: the cost of exactness at 3.7M weights
(0.38 nats with the best learning rate) is larger than at 1.1M. We read this as an
optimisation problem specific to this recipe, perhaps from the two very different
weight scales in a deeper network, rather than a limit on what can be printed, since
the untrained circuit is exact at this size; but these runs do not show which.

### 4.6 Training without the hand-built circuit

Trained from random weights with the self-printing loss, the same architecture finds
a partial copy circuit: teacher-forced accuracy jumps between steps 1,500 and 2,000.
Printed in full, the ternary model gets 118,140 of 152,000 weights right (77.7 %,
language-model loss 2.50) and the model with codes restricted to ±1 gets 79.8 %
(2.18). Neither gets a whole row right. Split by the true value, the ternary model
prints 88.3 % of −1 weights and 91.4 % of +1 weights correctly, but only 26.6 % of
zeros, below the 33 % of a guess. A sign is a linear readout of the copied row.
Telling zero apart needs a clean copy and a constant offset, which is the part of the
hand-built circuit that took the most care.

### 4.7 Memorising oneself does not work

The first version used separate weight matrices and two-digit row addresses, so the
model had to memorise its rows. Across ternary and 7-level weights, with or without
80 % sparsity, soft targets, frozen targets and regeneration of weights from the
model's own predictions, self-print accuracy never left the fraction of zeros.
Memorising a frozen snapshot of the weights was no faster (31.6 % after 2,000
steps). Loading an imperfect printout and printing again collapsed to a degenerate
network that prints itself bit-identically but has language-model loss 5.2.

### 4.8 Reproduction with mutation

Printing with sampling noise turns the printer into a reproduction operator. At
temperature 0.3 it changes 1,599 of 152,000 weights; at 1.5, 23,986. Both are lethal:
at 0.3 the child's loss rises from 2.95 to 6.08, and the child can no longer print
itself, so the lineage collapses in one generation. The copier is part of what it
copies, and random mutation hits it in proportion to its size. A demo, not a result.

## 5. Limitations

- **Exactness comes from construction.** The circuit is installed by hand and kept
  fixed during training. The model stays exact because training is not allowed to
  break it; learning the circuit from scratch reaches about 78 to 80 % (Section 4.6).
- **Restricted decoding.** The printer picks among the three value tokens only. If it
  took the most likely token over the whole vocabulary, it would often pick something
  else: 500,572 of the 1,123,328 prompts for the Shakespeare 4 × 128 model. The
  answers are exact under the stated decoder, which is part of the "interpreter".
- **What is not printed.** Each weight is printed by its own prompt, not as one
  unbroken sequence. The architecture, the tokenizer and the decoder are not
  printed, just as a program quine does not print its interpreter.
- **Scale of the evidence.** The largest trained model has 3.7M weights, and at that
  size our recipe trains poorly with the circuit (Section 4.5); the corpora are small
  character-level ones. The main Shakespeare
  comparison has three seeds; every other number has one.

## 6. Related work

**Neural quines and self-replication.** Chang & Lipson (2018) trained a feed-forward
network of 20,100 weights to output its own weights by regression, with an MNIST side
task in a 21,100-weight variant; the reproduction is approximate. Randazzo, Versari &
Mordvintsev (2021) trained networks whose offspring stay fertile over many
generations, with and without variation. Schmidgall (2021) trained a network to
reproduce the code that trains it. Our model differs in being exact, in being a
language model, and in obtaining exactness from a quote operation rather than from
training.

**Self-referential weights.** Irie et al. (2022) and Kirsch & Schmidhuber (2022)
build networks that read and modify their own weight matrices, for meta-learning.
Our model reads its weights only to print them.

**Capacity and low-bit models.** Allen-Zhu & Li (2024) and Morris et al. (2025)
measure how much information language models store per parameter, which bounds what
a memorising self-printer could do. BitNet b1.58 (Ma et al., 2024) shows that
ternary weights are viable for language models.

**Self-reproduction.** Von Neumann's self-reproducing automaton separates a
description from a constructor that copies it. Here one table is both: the weights
are the description, and the circuit that copies them is written in those same
weights.

## References

- Allen-Zhu, Z. & Li, Y. (2024). Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws. arXiv:2404.05405.
- Chang, O. & Lipson, H. (2018). Neural Network Quine. arXiv:1803.05859.
- Eldan, R. & Li, Y. (2023). TinyStories: How Small Can Language Models Be and Still Speak Coherent English? arXiv:2305.07759.
- Irie, K., Schlag, I., Csordás, R. & Schmidhuber, J. (2022). A Modern Self-Referential Weight Matrix That Learns to Modify Itself. ICML 2022. arXiv:2202.05780.
- Kirsch, L. & Schmidhuber, J. (2022). Eliminating Meta Optimization Through Self-Referential Meta Learning. arXiv:2212.14392.
- Ma, S. et al. (2024). The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits. arXiv:2402.17764.
- Morris, J. X. et al. (2025). How much do language models memorize? arXiv:2505.24832.
- Randazzo, E., Versari, L. & Mordvintsev, A. (2021). Recursively Fertile Self-replicating Neural Agents. ALIFE 2021, MIT Press.
- Schmidgall, S. (2021). Self-Replicating Neural Programs. arXiv:2109.12786.
- von Neumann, J. (1966). Theory of Self-Reproducing Automata. Ed. A. W. Burks. University of Illinois Press.
