# B0 — Ju et al. (2018) Layered BiLSTM–CRF, PyTorch port

This directory is a source-guided PyTorch translation of the Chainer
implementation in [`dbamman/NAACL2019-literary-entities/layered-bilstm-crf`](https://github.com/dbamman/NAACL2019-literary-entities/tree/403ddf669824be22464e432791e5242d5d049c2f/layered-bilstm-crf)
at commit **`403ddf669824be22464e432791e5242d5d049c2f`**. The paper is
[Ju, Miwa and Ananiadou (2018), NAACL, N18-1131](https://aclanthology.org/N18-1131/).
No Chainer package or source is imported at runtime. The reference checkout
used for review is outside the Pyramid repository.

## Source → PyTorch correspondence

| Component | Chainer source | PyTorch port | Difference |
| --- | --- | --- | --- |
| Character representation | `src/model/layered_model.py:embedding_layer`, `L.EmbedID`, `L.NStepBiLSTM`; last timestep's bidirectional output | `model.py:_first_layer`, `nn.Embedding`, packed `nn.LSTM` | PyTorch gate layout and initializer are framework-specific. The source's last-output choice is retained. |
| Flat NER layer | `hidden_layer`: shared `bi_word`, `l`, `crf` at every depth | `model.py:forward`: shared `word_lstm`, `projection`, `LinearChainCRF` | Variable-length batching uses PyTorch packed sequences. |
| CRF | `L.CRF1d`; trainable `cost[from,to]`, mean negative log-likelihood, Viterbi | `LinearChainCRF`: same score/partition/path conventions | Illegal BIO transition costs start at `-10000` and remain trainable, as in `train.py` + `cost_matrix`; no start/end costs. |
| Gold target at deeper layers | `hidden_layer`: `tags[index[:,0], depth]` | `model.py:forward`: tag at original start of each merged region | Same predicted-region alignment. |
| Entity merging | `construct_merge_index`, `merge_representation`: each B/O begins a region; I joins previous region; average BiLSTM outputs | `model.py:forward`: groups and `states[group].mean(0)` | Per-sentence lists replace Chainer's dense matrix; gradient still flows through the mean. |
| Original-span restoration | `extend_tags`: B over a merged region expands to B then I; other labels repeat | `model.py:forward` expansion and `data.py:decode_bio` | Predicted entities are deduplicated as sentence-local `(start,end,type)` sets. |
| Layer stopping | `start_next`: stop if sum of predicted tag IDs is zero, or after maximum gold columns | `model.py:forward`: stop if every prediction is O, or after `max_layers` | Same batch-wide stopping condition. |
| Optimization | `Updater`: sum layer losses, one backward/update; Adam, gradient clipping, weight decay | `train.py:train`: same order and shared parameters | PyTorch Adam/weight-decay implementation is not numerically identical to Chainer's hooks. |
| Evaluation | `utils.py:collect_entity`, `evaluate`; `test.py:get_entities` | `evaluate.py`: exact-match micro P/R/F1 over sentence-local sets | Uses the locked project's unique-span policy; 33 repeated annotation occurrences count once. |

The paper specifies inside-to-outside detection, averaged context vectors for
detected entities, shared parameters between flat layers, BIO labels and frozen
word embeddings. The port follows these choices. The Chainer repository's
`src/config` specifies word dimension 200, character dimension 25, batch size
10, dropout 0.5, Adam learning rate 0.0001, clipping threshold 5, decay
0.0001, maximum 20 epochs, digit replacement, case preservation and singleton
replacement probability 0.5. Its `tag_embedding_dim=5` field is unused by the
model. The source's early-stop trigger ends after five recent VALID scores are
monotonically non-increasing; checkpoint selection uses maximum VALID F1.

## Locked GENIA V1 and differences that affect reproduction

The Chainer package **does not include a span-to-layer preprocessing script**.
Its loader reads already-layered tabular BIO columns. `data.py:layer_gold`
therefore converts the locked JSON spans with a deterministic inside-first
rule: shorter spans first; entities that overlap occupy different columns;
disjoint entities may share a column; equal-span different-type entities use
lexicographic type order. An all-O stopping column is appended. This preserves
all 57,063 unique `(sentence,start,end,type)` gold spans in
`datasets/protocol_clean_v1/`, including 31 same-span different-type cases.
The 57,096 annotation occurrences contain 33 duplicates; entity-level
evaluation counts each unique span/type once. This conversion follows the
paper's detection-order and non-duplicate rules, but **exact equality to the
unpublished original GENIA preprocessing cannot be established**. No dataset
JSON or original paper split is edited.

An independent audit found 31 same-boundary, different-type gold spans
(TRAIN 22, VALID 4, TEST 5). The paper and available Chainer source do
not specify which type comes first for those spans. The lexicographic choice
above is therefore an unverified gold-layer policy: round-trip preservation
does not establish equivalent layer-wise training targets. The original XML
closing order is retained in the JSON, but differs from lexicographic tier
order in 17/31 cases; no Ju source establishes XML order as its BIO policy.
This port keeps the documented deterministic rule as an adaptation for RQ1,
not an exact reproduction of Ju's unpublished preprocessing.

The reference `src/train.py` adds development words with pretrained vectors
to its word vocabulary and fits character/entity mappings from TRAIN+DEV.
This port fits all three mappings from TRAIN only, as required by the locked
protocol; VALID/TEST encode unknown words/chars without expanding mappings.
The reference code has no explicit word-embedding freeze despite the paper's
statement that word vectors are not updated. This port freezes them as required
for B0. The original GENIA pretrained vectors were Chiu et al.'s MEDLINE
embeddings; B0 uses the mandated PubMed+MeSH extrinsic BioWordVec binary
(200d, SHA-256 `8ccc18c568dd9b754e622af2aaa116b8c200537da38d2119cbc89a15714bf050`).
The loader verifies the hash and aligns each TRAIN word by exact, lowercase,
then lowercase digit-zero lookup. PyTorch and Chainer have different random
initialization and optimizer internals, so equal random seeds do not imply
identical weights or numerical trajectories.

Chainer 3.3 initializes each BiLSTM gate matrix and the Linear projection
with LeCun-normal weights (standard deviation `1/sqrt(fan_in)`), and both
`b1` and `b5` forget-gate bias vectors to 1. The port explicitly applies
these rules to PyTorch input/recurrent LSTM matrices, the Linear projection,
and both PyTorch forget-gate bias halves in each direction. This aligns
initialization rules, not individual random draws across frameworks.

## Files and usage

`data.py` handles GENIA V1, TRAIN-only mappings, BIO columns and BioWordVec;
`model.py` contains the BiLSTMs, CRF and layered forward pass;
`evaluate.py` computes exact-match micro metrics; `train.py` owns VALID-based
checkpointing and final-only TEST evaluation; `tests/test_port.py` contains
small regression tests.

From the Pyramid repository root, CPU tests (no epoch or GPU use):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
python -m unittest baselines.ju2018.tests.test_port -v
```

Training is a separate, future action. The CLI is `python -m
baselines.ju2018.train --data-dir datasets/protocol_clean_v1 --embeddings
<verified BioWordVec binary> --output <run directory>`. It reads TRAIN and
VALID only. The `--final-eval-only --checkpoint <best_valid.pt>` mode is the
only entry point that reads and scores TEST, after verifying its SHA-256 from
the locked manifest. This port has **not** run a full training epoch or a
Chainer-versus-PyTorch numerical comparison; equivalence evidence here comes
from source inspection, CRF brute-force arithmetic, known nested examples,
GENIA representability checks and CPU forward/backward tests.
