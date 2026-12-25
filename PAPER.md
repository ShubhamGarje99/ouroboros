# Ouroboros: A Language Model That Prints Its Own Weights

*Shubham Garje, COEP Technological University, Pune. Draft, December 2026.*

## Abstract

We build a transformer language model that prints every one of its own weights
exactly, when each answer is read as the most likely of three value tokens. Its
parameters are ternary and live in one table whose rows are also the
model's vocabulary, so asking for a weight puts that weight's row into the residual
stream, and printing becomes copying. Printing every weight and loading the result
into an empty copy of the architecture gives back the same model, bit for bit, and
the copy prints itself again. A model cannot memorise its own weights and still have
capacity left for language, so the architecture has to supply this "quote" operation; we install the copy circuit by
hand and train a language model around it. In a first version all weights shared
one scale, and the language model was poor (2.88 nats/char on tiny-shakespeare).
Controls point to the weight scale the circuit needs, not the circuit, as the cause.
Giving the circuit and the rest of the network separate printed scales brings a
156k-weight model to 2.08 nats/char (the same model without self-printing: 1.86; one
seed), and a 1.1M-weight model to 1.573 (plain: 1.525, means of three seeds) on
Shakespeare and 0.97 (plain: 0.89; one seed) on TinyStories. With the same recipe a
3.7M-weight model is still exact but trains badly: it ends at 2.14 at the same
learning rate, and at 1.04 at a lower one after stalling for more than half the run
(plain: 0.66). Switching off the auxiliary self-print loss, which a frozen circuit
does not need, removes the problem at the original learning rate (0.76; one seed),
and a smaller scale for the free rows brings the model to 0.68 (plain, at the
nearest scale we trained: 0.63). Every model with the installed circuit
reported here reproduces itself exactly for three generations. To our knowledge this
is the first trained language model whose parameters can be read back exactly from
its own outputs, with no access to the weight file; the closest earlier work on
trained networks, the neural network quine of Chang & Lipson (2018), approximated
its weights by regression.

## 1. Introduction

A quine is a program that prints its own source code. Neural networks have been
trained to approximate their own weights (Chang & Lipson, 2018; Gabor et al., 2019),
to emit the code that trains them (Schmidgall, 2021), and to produce offspring that
can reproduce in turn (Randazzo et al., 2021). Schmidgall's network is a
character-level LSTM that emits an exact copy of its training code, not of its
weights. None of these trained networks reproduces its weights exactly, and none is
trained as a language model on a text corpus. Section 6 covers two further lines of
work: threshold networks constructed by hand to reproduce themselves exactly, and
language-model agents that copy their own weight files.

We ask for the strict version: a language model that, prompted with the address of
any of its weights, outputs that weight exactly, so that its printout rebuilds it
bit for bit. The contributions are:

1. **An argument that a memorising self-printer has no capacity left for any other
   task** (Section 2), and an architecture that avoids it: the weights are the
   vocabulary, so printing is copying.
2. **A hand-built copy circuit** that printed every weight exactly at every size we
   tried, from 2 layers × 16 (14k weights) to 6 layers × 192 (3.7M weights), given a
   large enough weight scale for the circuit (Sections 3.4, 3.5 and 4.1).
3. **A diagnosis and fix** for the weak language model of the first version: the
   circuit needs large weights, the language model needs small ones, and two printed
   scales give each what it needs (Sections 4.2 to 4.4).
4. **A second diagnosis, at 3.7M weights**: there the same recipe stalls, and
   removing the self-print loss, which a frozen circuit does not need, removes the
   stall (one seed). The cost of exactness at that size then falls from 0.38 to
   about 0.10 nats (Sections 4.5 and 4.6).

## 2. Why a useful model cannot memorise itself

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
4.8). It never did much better than always answering the most common weight value.

## 3. Method

### 3.1 One table, every row a token

All parameters live in one table T of shape R × d with entries in {−1, 0, +1}, times
a scale. Row *r* of T is the embedding of token *r* and, at the same time, one row of
a weight matrix. The rows are, in order: the text characters; three value tokens
(−1, 0, +1); control tokens (`<Q>`, `<END>`, and one `<SCALE_g>` per scale group);
64 scale tokens per scale group; d coordinate tokens; the position embeddings; and,
for each layer, the rows of W_q, W_k, W_v, W_o (d each) and W_1, the gate G and W_2ᵀ
(4d each). The output head is tied to T, and each kind of position is decoded over
its own part of the vocabulary: text positions over the character tokens, value
answers over the three value tokens, and scale answers over the 64 scale tokens of
the asked group (Section 5 discusses this restriction). Each scale is snapped to a
64-level logarithmic grid, and its index is part of the model.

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
The printout is loaded into an empty model, whose ternary codes and scale indices
are compared with the printer's entry by entry, and the process repeats with the
child.

### 3.4 The copy circuit

`circuit.py` writes the circuit into layer 0 of a fresh table. Seven of the d
coordinates are reserved for it.

- `<Q>` = e_Q0, and in every head four key dimensions read −x[Q0], so `<Q>` has a
  large negative key. Every trainable row has a fixed zero in column Q0, so its key
  is exactly 0 and it beats `<Q>`; the few circuit rows with a Q0 entry either beat
  `<Q>` or tie with it while carrying the same vector.
- Position 2 carries e_J + e_J2, and the queries read x[J], so the answer position
  attends back to the row token. Strict causality stops it from attending to itself.
- Every position from 3 on carries e_Y + e_Y2, and each of the 3(d − 4) copy units
  below subtracts x[Y] + x[Y2] before its GELU, so from position 3 on those units are
  damped. They are not off: GELU of a negative input is small but not zero, and all
  of them write to the readout coordinate A, where the leaks add up (Section 4.6
  measures this). Positions 0 to 2 carry no text marker (Y, Y2), and a text window uses them too;
  there the copy units are fully on. No trainable weight reads A, so none of this can
  change a printed answer, but every later RMSNorm divides by a norm that includes it.
- The value tokens embed as −e_A, +e_Z and +e_A for −1, 0 and +1.
- W_v = W_o = I copies the attended row. Three hidden units for each coordinate other
  than the four markers compute GELU(s(x[c] − x[Y] − x[Y2])) · (1 + s·a[c]), where s
  is the circuit's scale and a, the attention output, is s² times the normalised row.
  They write to the readout coordinate A. At the answer position a unit is exactly
  zero unless *c* is the asked coordinate. The one exception is a prompt for column Y
  or Y2: there all the copy units leak a little into A, 0.0004 of the "0" level at
  d = 64, and this leak is what breaks d = 16 (Section 4.1). Detector units print the
  marker coordinates themselves. Offset units shift the readout so that, after the
  final RMSNorm, a weight of 0 lands on the "0" token and ±1 on the ±1 tokens.

The unit counts were chosen so that the offset equals the "0" level for every kind
of prompt (exactly for an ordinary coordinate, closely for the reserved ones), and
every coordinate, the markers included, is printable. That is what makes a copy of a
copy identical. Each of these rules was forced by a measured
failure of an earlier version. The circuit uses 3d + 7 of the 4d hidden units of
layer 0. It scales with width, but it always occupies one layer's attention.

### 3.5 Two scales

The circuit is exact only when its weights are large. The asked row is normalised
before it is copied, and a ±1 entry then reaches the readout at about 1.5 s³ √(d/n)
times the "0" level, where s is the circuit's scale and n is the number of non-zeros
in the asked row (4/3 in place of 1.5 for the weakest column). So a ±1 entry prints
as 0 once more than a fraction (1.5 s³)² of its row is non-zero. Fully dense rows
fail below a scale of about 0.9; at 0.73 every row more than about a third non-zero
fails, which is the failure in Section 4.1.
A ternary language model trains poorly at the scale the circuit needs (Section
4.2). So the rows are split into two
groups, each with its own scale. Group 0 holds the circuit's rows: control, value,
coordinate and scale tokens, the first three positions, layer 0's attention and the
circuit's hidden units. Group 1 holds every other row. `<SCALE_0>` embeds as e_Z and
the correct group-0 scale token as e_Z; `<SCALE_1>` and the correct group-1 token
embed as e_A; all other scale tokens are zero. Both scale answers are therefore exact
by construction, each decoded among the 64 scale tokens of its own group. The free
scale must stay well above the norm's epsilon for the copy to be exact; every run
here uses 0.07 or more.

### 3.6 Training

The loss is next-character cross-entropy on text plus a self-printing cross-entropy
over the three value tokens, whose target is the model's current ternary table
(weight 1 unless stated; Section 4.6 also trains without it). Every tenth step adds
the same kind of loss on the scale prompts, over the asked group's 64 scale tokens. Text positions are
scored over the character tokens only, in training and in every reported loss of
these models; the other rows of the tied head are never targets for text. The shadow weights are
trained with AdamW (betas 0.9 and 0.95, no weight decay, gradient norm clipped at 1,
linear warmup and then a cosine schedule down to 5 % of the peak rate) and a
straight-through estimator for the rounding. A step uses 32 text windows and 512
weight prompts on the laptop, 64 and 1,024 on the GPU. Every run's full arguments
are in `results/runs/<run>/args.json`.

The circuit's own entries and the reserved coordinates of every row are held fixed,
and no layer after the first may write the readout coordinates. Two facts then make
a printed answer independent of everything the language model learns. First, before
the final norm, the two readout coordinates at the answer position are a function
of the asked row and the asked column alone: no weight outside the asked row can
change them. The final norm scales both by one positive number, which the trainable
weights do control, so the logits and the self-print loss depend on the language
model but the most likely value token does not. Second, the asked row enters only
through its number of non-zeros (Section 3.5), and at scale 0.98 even a fully dense
row clears the "0" level.

`tests/test_guarantee.py` checks both facts on an installed 2 × 64 model
(`results/runs/guarantee_checks.json`). Overwriting the trainable entries of half of
the weight rows leaves the readout of every prompt on every other row bit-identical,
while the other coordinates of the residual at those prompts do change.
Every weight still prints with all trainable entries set to zero, to +1, to random
±1, and with the trainable rows given densities from empty to full. The
smallest margin overall, 0.134, is set by frozen circuit rows and does not move;
over the trainable rows the smallest margin is 0.42 as installed and 0.23 when they
are fully dense. The +1 and random ±1 overwrites also leave every weight printed
at 4 × 128 and at 6 × 192, with the same smallest margin
(`guarantee_checks_4x128.json`, `guarantee_checks_6x192.json`). One grid step lower, at scale 0.85, the freshly installed
circuit is still exact but the all-+1 overwrite misprints 79,394 of 156,160 weights,
so the training script refuses a circuit scale below the bound. The bound assumes
the installed circuit is itself exact, which fails for very narrow models (Section
4.1), so for d below 32 the script also prints every weight before it trains. The
model therefore stays exact by construction. Training spot-checks 4,096 random weights, 32 whole
rows and the scale prompts at every evaluation, and every weight is checked after
training (Section 4).

## 4. Experiments

Losses are in nats per character on a held-out 10 % of the corpus, scored over the
character tokens (Section 3.6) and averaged over the same 64 batches for every model
in a table (`ouroboros/table.py`). "Exact" means every weight printed correctly
under the decoder of Section 3.3; "bit-identical" means the child built from the
printout has the printer's codes and scale indices, checked for three generations.
The JSON files behind every number are in `results/`. The loss columns are
recomputed from the author's checkpoints, which are too large for the repository;
four exported models are in `models/` and can be re-measured by anyone.

### 4.1 The circuit, with no training

Installed into fresh models, the circuit prints every weight and both scales:

| model | weights | weights printed exactly |
|---|---|---|
| 2 layers × 64, context 128, two scales | 156,160 | 156,160 |
| 4 layers × 128, context 256, two scales | 1,123,328 | 1,123,328 |
| 6 layers × 192, context 256, two scales (TinyStories characters) | 3,666,240 | 3,666,240 |

The smallest relative gap between the right value token and the best wrong one is
0.134 in every case. With one shared scale, the 4 × 128 circuit is exact at scales
0.98, 1.5 and 2.0, and wrong on 57,560 of 1,115,008 weights at 0.73, every one of
them a ±1 printed as 0 (`results/runs/d128_constructed_one_scale/`). The scale the circuit needs grows as
the width shrinks. With two layers and four heads at scale 0.98, the circuit is
exact at d = 20, 24 and 32 with gaps of 0.02, 0.06 and 0.11, and wrong on 8 of 13,696
weights at d = 16, all of them in the marker columns Y and Y2; scale 1.5 restores
exactness there. Each head needs four
dimensions for its marker keys, so d = 16 is the narrowest model four heads allow.

### 4.2 The weight scale, not the circuit, limited the first version

2 layers × 64, context 128, tiny-shakespeare (1.1 MB), laptop CPU.

| model | weights | scales | exact | bit-identical | LM loss |
|---|---|---|---|---|---|
| v1: circuit, one scale 1.5 | 152,000 | 1.5 | 152,000 / 152,000 | yes | 2.88 |
| circuit, one scale 1.0 (lr 1e-2) | 152,000 | 0.978 | 152,000 / 152,000 | yes | 2.81 |
| no circuit, self-print loss, scale 1.0 (lr 1e-2) | 152,000 | 0.978 | 106,073 / 152,000 | no | 2.76 |
| circuit, one scale 1.0 | 152,000 | 0.978 | 152,000 / 152,000 | yes | 2.69 |
| plain LM, no self-printing, scale 1.0 | 152,000 | 0.978 | – | – | 2.64 |
| **v2: circuit, two scales** | 156,160 | 0.978 / 0.152 | 156,160 / 156,160 | yes | **2.08** |
| plain LM, no self-printing, scale 0.15 | 152,000 | 0.152 | – | – | 1.86 |

The last four rows share one training setup (8,000 steps, learning rate 3e-3); the
two rows marked 1e-2 ran for 6,000 steps at that rate, and v1 is a 4,000-step
fine-tune of a 6,000-step run. At one shared scale of 1.0 the circuit model (2.69)
is within 0.05 nats of a plain language model at that scale (2.64), which has no
circuit and does not print itself. Lowering the plain model's scale to 0.15 takes it
from 2.64 to 1.86, so most of the first version's loss came from the scale. With two
scales the self-printer reaches 2.08 in three minutes on a laptop CPU. The remaining
0.22 nats is plausibly the room the circuit takes: one of two layers' attention.
One seed for each row.

### 4.3 1.1M weights

4 layers × 128, 8 heads, context 256, 10,000 steps at learning rate 3e-3, one T4 GPU
(about 22 minutes per run); every checkpoint verified again on a laptop CPU.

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
attention whatever the depth. Sections 4.5 and 4.6 test this at 6 layers × 192:
with this recipe training stalls there, and without the self-print loss the cost is
0.10. Two other settings were also exact and did worse:
learning rate 1e-3 (1.69) and a free-row scale of 0.23 (1.86), one seed each; these
two losses are the verifier's, on 16 batches. Printing all 1.1M weights takes about
24 seconds on a laptop CPU.

### 4.4 TinyStories

The first 52.4M characters of the TinyStories V2 training file (Eldan & Li, 2023),
restricted to printable ASCII (51.6M characters, 80 distinct), split 90/10 into 46.4M training and 5.2M validation
characters. Same model and recipe, one seed.

| model | weights | exact | bit-identical | LM loss |
|---|---|---|---|---|
| circuit, two scales | 1,125,248 | 1,125,248 / 1,125,248 | yes | 0.97 |
| plain LM | 1,116,928 | – | – | 0.89 |

The gap is 0.08 nats. Training twice as long does not close it (Section 4.5): the
plain model gains 0.04 from the extra steps and the self-printer 0.02.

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
fails with this recipe is the language model. At the learning rate used for the smaller models
(3e-3) the validation loss jumps to 4.63 at step 5,000 and never falls below 2.1.
At 1e-3 and 2e-3 it is still above 2 at step 11,500 and 12,500 respectively, then
falls quickly, ending at 1.04 and 1.09 (`figures/training_d192.png`). The plain model of the same size has no such
stall (0.66). In both runs that recover, the fraction of weights that are exactly
zero rises by 5 to 6 points around the drop (45.4 % at step 500, 50.5 % at 10,000,
56.3 % at 12,500 for lr 1e-3); we did not test whether this is a cause or a side
effect.

So with the recipe of Section 4.3 the trend does not continue: the cost of exactness
at 3.7M weights (0.38 nats with the best learning rate) is larger than at 1.1M. The
untrained circuit is exact at this size, so this is a training problem and not a
limit on what can be printed. Section 4.6 finds what removes it.

### 4.6 The stall at 3.7M weights and the self-print loss

We looked in three places.

**The leak into the readout coordinate.** On text, the copy units of a freshly
installed circuit leave a mean of −3.96 in coordinate A after layer 0 at 2 × 64,
−8.79 at 4 × 128 and −11.69 at 6 × 192 (TinyStories windows of 256 characters;
`results/runs/installed_stream/`). The leak grows with width. But the share of the
residual's squared norm that sits in the seven reserved coordinates after layer 0
falls, from 69 % to 59 % to 45 %. The wider model's stream is less dominated by the
circuit, not more, so the leak does not single out 6 × 192. (In the trained
TinyStories runs that logged it, the mean in A is several times larger at both
sizes: −29 to −35 at 4 × 128 and −24 to −45 at 6 × 192.)

**Depth, free-row scale and learning rate, on a small proxy.** 6 layers × 64 on
tiny-shakespeare, 2,500 steps, laptop CPU, learning rate 3e-3 and seed 0 unless
stated. Every circuit model here is exact for three generations.

| model | self-print loss | LM loss |
|---|---|---|
| plain LM, scale 0.15 | – | 1.79 |
| plain LM, scale 0.27 | – | 1.95 |
| plain LM, scale 0.27, lr 5.3e-3 | – | 1.90 |
| circuit, free scale 0.075 | off | 2.32 |
| circuit, free scale 0.10 | off | 2.06 |
| circuit, free scale 0.15 | on | 1.93 |
| circuit, free scale 0.15 | off | 1.94 |
| circuit, free scale 0.27 | on | 2.31 |
| circuit, free scale 0.27 | off | 2.15 |
| circuit, free scale 0.27, seed 1 | on | 2.16 |
| circuit, free scale 0.27, seed 1 | off | 2.04 |
| circuit, free scale 0.27, clipping over trainable entries only | on | 2.00 |
| circuit, free scale 0.27, clipping over trainable entries only | off | 2.11 |
| circuit, free scale 0.27, lr 5.3e-3 | off | 2.03 |

None of these runs stalls: the largest rise in validation loss between two
evaluations, over all of them, is 0.02. Three things can be read off. First, depth
alone does not widen the gap. At free scale 0.15 and with the loss off, the circuit
model is 0.15 behind the plain model here (1.94 against 1.79) and 0.26 behind at
2 layers and the same 2,500 steps (2.19 against 1.93). Second, comparing scales at a fixed learning rate also compares
speeds. AdamW moves a shadow weight by about the learning rate in a step, and a code
changes when its shadow weight has moved by about the row's scale, so a larger scale
at the same learning rate is a slower run. Raising the learning rate in proportion
(5.3e-3 at scale 0.27) recovers 0.05 for the plain model and 0.12 for the circuit
model. Third, the self-print loss has no consistent effect at this size. At free
scale 0.27 it costs 0.16 and 0.12 in the two seeds and gains 0.11 when the frozen
entries are left out of the gradient-clipping norm; at 0.15 it changes nothing.

**The self-print loss, at full size.** Because the circuit is frozen, exactness does
not need the self-print loss (Section 3.6). A 2 × 64 model trained without it for
8,000 steps is exact for three generations and ends at the same loss, 2.08. So we
repeated the 6 × 192 TinyStories run with the loss switched off, at learning rate
3e-3, the rate that failed in Section 4.5 (20,000 steps, one seed each; rows marked
4.5 are repeated from that section).

| model | free scale | self-print loss | exact | bit-identical | LM loss |
|---|---|---|---|---|---|
| 6 × 192 circuit (4.5) | 0.15 | on | 3,666,240 / 3,666,240 | yes | 2.14 |
| 6 × 192 circuit | 0.15 | off | 3,666,240 / 3,666,240 | yes | 0.76 |
| 6 × 192 circuit | 0.10 | on | 3,666,240 / 3,666,240 | yes | 0.82 |
| 6 × 192 circuit | 0.10 | off | 3,666,240 / 3,666,240 | yes | 0.73 |
| **6 × 192 circuit** | 0.086 | off | 3,666,240 / 3,666,240 | yes | **0.68** |
| 6 × 192 plain LM (4.5) | 0.15 | – | – | – | 0.66 |
| 6 × 192 plain LM | 0.10 | – | – | – | 0.63 |
| 4 × 128 circuit (4.5) | 0.15 | on | 1,125,248 / 1,125,248 | yes | 0.95 |
| 4 × 128 circuit | 0.15 | off | 1,125,248 / 1,125,248 | yes | 0.90 |
| 4 × 128 plain LM (4.5) | 0.15 | – | – | – | 0.85 |

With the loss off, at the same learning rate and free scale that ended at 2.14, the
model ends at 0.76 and does not stall. Its validation loss is 2.33 at step 500 and
below 1.5 by step 1,500; it rises once, from 0.87 to 1.05 at step 9,000, and is back
at 0.85 one evaluation later (`figures/training_d192_loss.png`). With the loss on and
the free scale lowered to 0.10 the run recovers without help, but its validation
loss climbs to 3.89 at step 1,000 before it falls, and it ends 0.09 behind the same
run without the loss.

All four 6 × 192 runs with the loss show the problem (three learning rates at free
scale 0.15 in Section 4.5, and the climb to 3.89 at 0.10). None of the three
without it stalls or climbs early; one has the single bump at step 9,000 described
above. So at 6 × 192, removing the self-print loss, a term the frozen circuit does
not need, removes the stall. The free scale matters as well: with the loss on,
lowering it from 0.15 to 0.10 takes the final loss from 2.14 to 0.82. And the loss
does no such harm at 4 × 128, where the run with it has no stall. We did not
establish how the loss does the damage at the larger size, but two measurements
from these runs narrow it down.

First, the loss removes weights. It cannot change which value token wins, only by
how much, and one way to win by more is to make rows sparser, because a ±1 is copied
at a size proportional to 1/√n (Section 3.5). At free scale 0.10 the share of zero
weights rises from 42.5 % at step 500 to 55.2 % at step 2,500 with the loss, over
the steps in which the validation loss peaks and starts to fall, and falls from
48.5 % to 42.8 % over the same steps without it. The two runs end at 47.9 % and
38.4 %, the plain model at scale 0.10 at 29.2 %.

Second, the residual stream. These runs logged statistics of the stream on one
batch of text at every evaluation. Call the size of the stream the largest RMS of
the free coordinates after any layer. In a freshly installed 6 × 192 model it is
5.8, and in the plain model at scale 0.10 it stays between 29 and 64 for the whole
run. Each of the five TinyStories circuit runs that logged it passes through a much
larger stream early on. Without the loss, it is 4,120, 12,144 and 29,941 at step 500
at free scales 0.086, 0.10 and 0.15, and 61, 328 and 1,052 at step 2,500. The
smaller the free scale, the smaller this transient, in the same order as the final
losses. A large stream is not by itself the problem: at 0.15 it levels off and is
still 433 at the end of the run, and the final checkpoint of the plain model at
0.15, whose run was not logged, has 434. With the loss on at 0.10 the transient is
larger and lasts longer: 56,112 at step 500, 35,473 at 1,000, 35,955 at 2,000, 7,123
at 2,500 and 131 at 5,000. At steps 500 and 1,000 the attention of layers 2 to 5 is
still near its installed level (entropy 0.80 to 0.94 of the maximum; 0.87 to 0.90
when installed), against 0.20 to 0.48 in the run without the loss at the same free
scale. From step 2,000 to step 5,000 the stream and the validation loss fall
together (35,955 to 131, and 2.72 to 1.12); before that they do not move together.
This suggests, but does not show, that the stall is a long version of a start-up
transient these circuit models have, and that the self-print loss prolongs it. The
stalled runs of Section 4.5 did not log these statistics, and the small proxies
have no such transient: at 2 × 64 and free scale 0.15 the circuit model's stream
stays between 8 and 13, the plain model's between 8 and 11.

Without the loss, exactness costs 0.10 nats at 3.7M weights at both free scales
that have a plain counterpart (0.76 against 0.66 at 0.15, 0.73 against 0.63 at
0.10). The best self-printer, at free scale 0.086, reaches 0.68, which is 0.05
behind the best plain model; we did not train a plain model at 0.086. At 1.1M
weights the cost is 0.05 without the loss (0.90 against 0.85) and 0.10 with it. So
at a matched free scale the cost of exactness at 3.7M weights is 0.10 nats, the
same as or twice what it is at 1.1M, and not several times larger as it looked in
Section 4.5. A CPU re-check of the best model
from its exported file gives the same result: all 3,666,240 weights for three
generations, loss 0.68 (`results/runs/cpu_reverify/tinystories_6x192.verify.json`).

Dropping the loss has a price. With it, some non-value token is more likely than
every value token for 22 % to 42 % of the weight prompts of a 6 × 192 model; without
it, for 92 % to 99.9 %. These models print themselves only under the three-token
decoder. That decoder was already required with the loss (Section 5).

### 4.7 Training without the hand-built circuit

Trained from random weights with the self-printing loss, the same table
architecture, here with ordinary causal attention, finds a partial copy circuit. In
the ternary run, self-print accuracy on sampled weights jumps from 37 % to 76 %
between steps 1,500 and 2,000. Printed in full, the ternary model gets 118,140 of
152,000 weights right (77.7 %, language-model loss 2.51) and a model with codes
restricted to ±1 gets 79.8 % (loss 2.18). Neither gets a whole row right. Split by the true value, the ternary model
prints 88.3 % of −1 weights and 91.4 % of +1 weights correctly, but only 26.6 % of
zeros, below the 33 % of a guess. A sign is a linear readout of the copied row.
Telling zero apart needs a clean copy and a constant offset, which is the part of the
hand-built circuit that took the most care.

### 4.8 Memorising oneself does not work

The first version used separate weight matrices and two-digit row addresses, so the
model had to memorise its rows. Eleven runs covered ternary and 7-level weights,
with or without 80 % sparsity, soft targets, frozen targets and regeneration of
weights from the model's own predictions (`results/runs/v0_summary.json`; several
were stopped early). In the eight runs whose checkpoints still load, self-print
accuracy never ended more than 6.3 points above the share of the most common weight
value: 41.6 % against 41.3 % for dense ternary weights, 80.5 % against 79.3 % in the
longest sparse run (83.7 % at best), and 31.6 % against 25.3 % after 2,000 steps when
the target was a frozen snapshot of 7-level weights. The other three runs were
stopped within 1,500 steps with accuracy below 30 %. Whole rows were printed only in the
sparse runs, at most 19 % of them, in a run where 21 % of the rows are all zeros. Loading an imperfect printout (79 % of the weights right) and printing again
collapsed: the first child printed none of its own weights correctly, and the second
child is a degenerate network that prints itself bit-identically but predicts text
no better than a uniform guess over that version's 181 tokens (loss 5.2 = ln 181,
scored over its whole vocabulary).

### 4.9 Reproduction with mutation

Printing with sampling noise turns the printer into a reproduction operator. At
temperature 0.3 it changes about 1,600 of 152,000 weights; at 1.5, about 24,000.
Both are lethal: at 0.3 the best of three children has loss 6.08 against 2.95 for
the parent (the v1 circuit model before its fine-tune) (the other two: 6.56 and 10.27), and printing from that child at the same
temperature changes 122,754 of its 152,000 weights, so the lineage collapses in one
generation. The copier is part of what it
copies, and random mutation hits it in proportion to its size. A demo, not a result.

## 5. Limitations

- **Exactness comes from construction.** The circuit is installed by hand and kept
  fixed during training. The model stays exact because training is not allowed to
  break it; learning the circuit from scratch reaches about 78 to 80 % (Section 4.7).
- **Restricted decoding.** Every output is decoded over part of the vocabulary: a
  value answer over the three value tokens, a scale answer over the 64 scale tokens
  of its group, text over the character tokens. The model is exact under that
  decoder, which is part of the "interpreter", and not without it. Over the whole
  vocabulary the right value token is never the single most likely token, because
  its row (one-hot on a readout coordinate) is identical to other rows of the table,
  which get exactly the same logit; and for 500,572 of the 1,123,328 prompts of
  the seed-0 Shakespeare 4 × 128 model (45 %; 21 % to 81 % across the exact models
  trained with the self-print loss, and up to 99.9 % for those trained without it)
  some other token is strictly more likely. The same holds for text: scored over all
  2,440 tokens, the 2 × 64 self-printer's loss is 4.54 against 2.08 over the
  characters (plain model, 2,375 tokens: 4.18 against 1.86).
- **What is not printed.** Each weight is printed by its own prompt, not as one
  unbroken sequence. The architecture, the tokenizer and the decoder are not
  printed, just as a program quine does not print its interpreter.
- **Scale of the evidence.** The largest model has 3.7M weights, and every result at
  that size, including the effect of the self-print loss, rests on one seed. We
  showed that removing the loss removes the stall, not how the loss causes it. The corpora are small
  character-level ones. The main Shakespeare comparison has three seeds; every other
  number has one unless stated.

## 6. Related work

**Neural quines and self-replication.** Chang & Lipson (2018) trained a feed-forward
network of 20,100 weights to output its own weights by regression, with an MNIST side
task in a 21,100-weight variant; the reproduction is approximate. Gabor et al. (2019,
2022) train small networks towards fixpoints of self-application, where the network's
output for each of its weights is that weight; Illium et al. (2022) describe the
result as fixpoints up to a tolerance of at most 1e-7 per weight, not exact ones. Randazzo, Versari &
Mordvintsev (2021) trained networks whose offspring stay fertile over many
generations, with and without variation. Schmidgall (2021) trained a character-level
LSTM to emit an exact copy of the code that trains it, not of its weights. Shvartzman
& Ram (2024) evolve networks trained to copy a genotype that encodes their
architecture and hyperparameters, not their weights, and Pedersen et al. (2025) build
hypernetworks that generate mutated variants of themselves. Our model differs in
reproducing its weights, not its code or a genotype, exactly; in also being a language
model of a text corpus; and in obtaining exactness from a quote operation rather
than from training.

**Exact self-reproduction by construction.** Norton (2026) constructs a fixed
network of threshold units with weights in {−1, 0, +1} that carries out von Neumann's
universal construction and, run directly, emits a serialisation of its own weights
exactly. So ours is not the first network whose outputs reproduce its weights. That
network is designed as a computer and is not trained on any task. Ours shares the
ternary weights and the hand construction of the copier, but the copier sits inside
a trained language model, and the question we study is what exactness costs that
model.

**Self-replicating language models and agents.** Pan et al. (2024) and Black et al.
(2025) study language-model agents that copy their own weight files with shell
tools. Hintze (2026), which appeared while this draft was being written, studies
transformer language models that replicate by emitting a program: one that trains an
offspring from random weights, or one that loads, mutates and saves the parent's
weight file (it reports lineages whose children are weight-identical to their
parents), and
a third mode in which a parent teaches a child from its samples. In all of these the
weights are moved or rebuilt by a program outside the model, and the model's output
never contains a weight value. Here each weight is the model's own answer to a
prompt, and the copy is rebuilt from those answers alone.

**Transformer weights written by hand.** RASP (Weiss et al., 2021) and Tracr
(Lindner et al., 2023) compile programs into attention and MLP weights. Our circuit
is one such program, written directly in ternary weights and then left inside a
model that is trained around it.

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
- Black, S., Cooper Stickland, A., Pencharz, J., Sourbut, O., Schmatz, M., Bailey, J., Matthews, O., Millwood, B., Remedios, A. & Cooney, A. (2025). RepliBench: Evaluating the Autonomous Replication Capabilities of Language Model Agents. arXiv:2504.18565.
- Chang, O. & Lipson, H. (2018). Neural Network Quine. The 2018 Conference on Artificial Life (ALIFE 2018), pp. 234–241, MIT Press. doi:10.1162/isal_a_00049. arXiv:1803.05859.
- Eldan, R. & Li, Y. (2023). TinyStories: How Small Can Language Models Be and Still Speak Coherent English? arXiv:2305.07759.
- Gabor, T., Illium, S., Mattausch, A., Belzner, L. & Linnhoff-Popien, C. (2019). Self-Replication in Neural Networks. The 2019 Conference on Artificial Life (ALIFE 2019), pp. 424–431. doi:10.1162/isal_a_00197.
- Gabor, T., Illium, S., Zorn, M., Lenta, C., Mattausch, A., Belzner, L. & Linnhoff-Popien, C. (2022). Self-Replication in Neural Networks. Artificial Life 28(2):205–223. doi:10.1162/artl_a_00359.
- Hintze, A. (2026). Self-Replicating Language Models. arXiv:2611.25839.
- Illium, S., Zorn, M., Lenta, C., Kölle, M., Linnhoff-Popien, C. & Gabor, T. (2022). Constructing Organism Networks from Collaborative Self-Replicators. IEEE SSCI 2022, pp. 1268–1275. arXiv:2212.10078.
- Irie, K., Schlag, I., Csordás, R. & Schmidhuber, J. (2022). A Modern Self-Referential Weight Matrix That Learns to Modify Itself. ICML 2022, PMLR 162:9660–9677. arXiv:2202.05780.
- Kirsch, L. & Schmidhuber, J. (2022). Eliminating Meta Optimization Through Self-Referential Meta Learning. arXiv:2212.14392.
- Lindner, D., Kramár, J., Farquhar, S., Rahtz, M., McGrath, T. & Mikulik, V. (2023). Tracr: Compiled Transformers as a Laboratory for Interpretability. NeurIPS 2023. arXiv:2301.05062.
- Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J. & Wei, F. (2024). The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits. arXiv:2402.17764.
- Morris, J. X. et al. (2025). How much do language models memorize? arXiv:2505.24832.
- Norton, C. C. (2026). Universal Construction and Exact Self-Reproduction in Ternary McCulloch-Pitts Networks. arXiv:2610.12251.
- Pan, X., Dai, J., Fan, Y. & Yang, M. (2024). Frontier AI systems have surpassed the self-replicating red line. arXiv:2412.12140.
- Pedersen, J. W., Plantec, E., Nisioti, E., Barylli, M., Montero, M., Korte, K. & Risi, S. (2025). Hypernetworks That Evolve Themselves. arXiv:2512.16406.
- Randazzo, E., Versari, L. & Mordvintsev, A. (2021). Recursively Fertile Self-replicating Neural Agents. The 2021 Conference on Artificial Life (ALIFE 2021), MIT Press. doi:10.1162/isal_a_00367.
- Schmidgall, S. (2021). Self-Replicating Neural Programs. arXiv:2109.12786.
- Shvartzman, B. & Ram, Y. (2024). Self-replicating artificial neural networks give rise to universal evolutionary dynamics. PLOS Computational Biology 20(3): e1012004.
- von Neumann, J. (1966). Theory of Self-Reproducing Automata. Ed. A. W. Burks. University of Illinois Press.
- Weiss, G., Goldberg, Y. & Yahav, E. (2021). Thinking Like Transformers. ICML 2021, PMLR 139:11080–11090. arXiv:2106.06981.
