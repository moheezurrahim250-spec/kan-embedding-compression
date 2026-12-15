# Pilot Study: Geometry-Aware KAN Embedding Compression

*Quick-mode run, 4 December 2026, Colab T4 GPU. Raw results are in `results_quick/`. This pilot follows the proposal's design rule that any stability intervention must first be justified by pilot evidence.*

## 1. Setup

- **Models.** BERT-mini (`google/bert_uncased_L-4_H-256_A-4`, embedding width d = 256) and BERT-base (d = 768). Both use the same 30,522-token vocabulary. Only the input word-embedding table is compressed.
- **Methods.**
  - Truncated SVD, plus a storage-matched SVD (the rank raised to the KAN's byte budget).
  - Row-wise int8 and int4 quantisation.
  - A parameter-matched MLP decoder, with and without the geometry loss.
  - An RBF-KAN decoder (G = 8), with and without the geometry loss.
  - The proposed geometry-aware KAN with an adaptive gate: a pool of 2r latent coordinates is pruned to the best r.
- **Accounting.** Every compressed model is evaluated after an fp16 round-trip. Sizes are real serialised bytes, with int4 bit-packed.
- **Training.** 3,000 Adam steps on batches of 4,096 rows; the geometry loss uses a 1,024-row sub-batch with λ_geo = 0.5 and τ = 0.05. One learning rate (2e-3) for all decoders. SVD initialisation.
- **Ranks.** r ∈ {16, 32, 64} for BERT-mini and {32, 64, 128} for BERT-base. 3 seeds.
- **Test cases.**
  - AG News (4-class news classification) is the main case.
  - AI_Human (AI vs human text detection) uses a 20k balanced sample of the user's dataset.
  - STS-B measures semantic similarity.
- **Protocols.**
  - P1: a frozen encoder with a logistic-regression probe, trained on 4,000 examples and tested on 2,000.
  - P2: one epoch of fine-tuning at the middle rank with the embedding table frozen, trained on 4,000 examples and tested on 2,000.
- **Stability grid (RQ3).** Run on BERT-mini at r = 32: {KAN-geo, MLP-geo} × init {SVD, random} × schedule {joint, block-coordinate descent} × learning rate {1e-3, 3e-3, 1e-2} × 5 seeds, for 120 runs in total.

Comparisons are summarised with seed-averaged differences across model × rank (× dataset) cells and a two-sided sign test across cells. With three seeds, per-cell tests have little power, so the results below are directional evidence and not final claims.

## 2. Findings

### RQ1: Does KAN reconstruction beat linear and MLP decoders at matched storage?

**For geometry and reconstruction, largely yes.**
- **Reconstruction error.** At equal bytes, the plain KAN had lower relative error than the MLP in 6 of 6 model × rank cells (mean −0.051) and lower than storage-matched SVD in 6 of 6 (mean −0.124).
- **Geometry loss.** Adding it to the KAN raised kNN@10 neighbour overlap in 6 of 6 cells (mean +0.112), at a small cost in reconstruction error (+0.025).
- **KAN-geo vs MLP-geo.** Against the MLP trained with the same geometry loss, KAN-geo had higher kNN@10 in 6 of 6 cells (+0.066) and lower error in 6 of 6 (−0.097). KAN-geo also kept spectral fidelity much higher: 0.70 vs 0.30 for BERT-base at r = 64.

**With a frozen encoder (P1), the advantage is real but small.**
- **KAN-geo vs storage-matched SVD:** KAN-geo won 18 of 18 dataset × model × rank cells (+2.2 points, sign test p < 10⁻⁵).
- **KAN-geo vs MLP-geo:** KAN-geo won 14 of 18 (+1.2 points, p = 0.03).
- **Plain KAN vs plain MLP:** no difference (6 of 18 wins, −0.3 points). Without the geometry objective, the nonlinear decoder family does not matter for frozen-encoder accuracy.

**After fine-tuning (P2), the gap is largest.**
- **Against MLP-geo:** KAN-geo was ahead in all four model × dataset cells, by +1.6 to +4.5 points.
- **Against storage-matched SVD:** KAN-geo was ahead by +2.5 points on average.
- **Example:** on BERT-base AG News at r = 64, KAN-geo reached 86.7%, compared with 82.2% for MLP-geo, 82.6% for storage-matched SVD and 89.5% for the uncompressed model.

### RQ2: Does adaptive latent-coordinate selection help? Not as implemented (a negative result)

The gated KAN was worse than KAN-geo without the gate:
- **kNN@10:** lower in 6 of 6 cells (−0.078).
- **Frozen probe:** won only 4 of 18 cells.
- **Fine-tuning:** won 0 of 4 cells (−1.0 point).

The training curves show why. The gate pruned all at once, from 2r to r at the end of training, and the reconstruction loss jumped by roughly 3–4× at that step. The short refit afterwards, at a reduced learning rate, did not recover it. So the selection mechanism was the problem, not necessarily the idea of adaptive rank. Version 2 replaces it with gradual, importance-based pruning (gate × latent column norm × decoder column norm) between 30% and 70% of training, leaving the last 30% for normal training.

### RQ3: Initialisation sensitivity and convergence

- **Divergence.** No run diverged (0 of 120). Variation across seeds was very small: the standard deviation of the final loss was at most 0.006 and of kNN@10 at most 0.005 in every cell.
- **Initialisation matters.** With SVD initialisation, KAN-geo reached a final loss of 0.370 at its best learning rate. With random initialisation, the best was 0.487, and kNN@10 dropped from 0.575 to 0.504.
- **Optimisation schedule matters.** Joint training beat block-coordinate descent (0.370 vs 0.416).
- **Learning rate matters, differently by decoder.** KAN-geo was best at 3e-3 and got worse at 1e-2 (loss 0.472). MLP-geo was best at 1e-2 (loss 0.486).

So instability in this setting comes from initialisation and learning rate, not from random seeds. Following the proposal's rule, **no stability regulariser is justified**. The useful practice is SVD initialisation with joint training and a learning rate tuned for each decoder type. One caveat: the main pilot runs used 2e-3 for both decoders, which slightly disadvantages the MLP. Version 2 uses learning rates tuned per decoder type on this grid (KAN 3e-3, MLP 1e-2).

### RQ4: Quality–memory–latency trade-off. Quantisation currently dominates

- **int8** was lossless at half the size: P1 and P2 accuracy matched the uncompressed model within 0.1 points.
- **int4** was almost lossless at a quarter of the size: for BERT-base AG News, 85.7% vs 85.9% at 11.2 MB.
- **Same size, BERT-mini:** int4 (3.8 MB) scored 83.7% on AG News, while KAN-geo at r = 64 (4.0 MB) scored 83.9%. That is essentially a tie.
- **BERT-base:** factorisation is clearly worse at any size above about 9 MB. KAN-geo at r = 128 (9.1 MB) reached 81.1%.
- **Smallest sizes:** factorisation only operates below int4's size, under about 12% of the fp16 table. There the pilot had no quantisation baseline to compare against.
- **Latency.** Decoding rows on the fly adds 0.2–0.7 ms per batch of 32 × 128 tokens to the embedding step for BERT-mini and 1.1–3.7 ms for BERT-base. End-to-end, BERT-base slowed by at most 6% at r ≤ 64 but by 25% at r = 128 (60 vs 48 ms). Decoding the table once when the model loads would remove this runtime cost, while still saving storage on disk and in transfer.

## 3. Implications for the paper

The defensible claim from the pilot is this:
- **Geometry-aware KAN decoding is the strongest factorisation-based compressor at matched storage.** This is clearest for neighbourhood and spectral fidelity and after fine-tuning.
- **But row-wise quantisation dominates whenever at least about 25% of the original size is allowed.**
- **The gate as first designed is harmful.**

The full study should therefore test two things. First, does the improved gate help? Second, can KAN extend the quality–size frontier **below** int4? The obvious candidate is a hybrid: store the latent matrix A in int8 or int4 and refit the small decoder. For BERT-base at r = 128 this would be about 5.5 MB (int8) or 3.6 MB (int4), compared with 11.2 MB for int4 alone. It should be compared against int2 and against MLP and SVD given the same latent quantisation.

## 4. Changes made for the full run (notebook v2)

1. Gradual, importance-based pruning for the gated KAN (replacing one-shot pruning at the end of training).
2. New methods: `kan_geo_q8`, `kan_geo_q4`, `mlp_geo_q8` and `svd_q8` (latent matrix quantised, decoder refit with A frozen), plus a full-table `int2` baseline. All are bit-packed so the byte counts are real.
3. Learning rates tuned for each decoder type on the pilot stability grid (KAN 3e-3, MLP 1e-2).
4. Longer latency warm-up (the pilot's 19 ms figure for uncompressed BERT-mini was a warm-up artefact), and a new measurement of the one-time decode-at-load cost.
5. The stability study now also runs on BERT-base. Tests are run separately with KAN-geo, the gated KAN and KAN-geo-q8 each as the target method.
6. Full mode: 5 seeds; ranks {16, 32, 64, 128} for BERT-mini and {32, 64, 128, 192} for BERT-base; 6,000 steps (KAN-geo was still improving by about 3% late in the 3,000-step runs); 20k training / 7.6k test examples; SST-2 added; two fine-tuning epochs.

## 5. Limitations of the pilot

- Only 3 seeds and small data splits.
- One shared learning rate in the main runs.
- No tuning of λ_geo, G or the gate penalty.
- With a frozen encoder, BERT-base is much more sensitive to embedding distortion than BERT-mini (a 7–10 point drop vs 1–2 points), so results may not carry over across model sizes.
- AI_Human results come from a 20k sample of a single dataset.

## 6. Result tables

**Table 1a. Representation fidelity and cost — BERT-mini (L4/H256), rank 32** (mean over seeds)

| Method | Size (MB) | Rel. error ↓ | kNN@10 ↑ | Pair ρ ↑ | Spectral fid. ↑ | Latency (ms/batch) |
|---|---|---|---|---|---|---|
| original | 14.90 | 0.000 | 1.000 | 1.000 | 1.000 | 19.2 |
| int8 | 7.51 | 0.007 | 0.993 | 1.000 | 1.000 | 6.4 |
| int4 | 3.79 | 0.133 | 0.888 | 0.994 | 0.994 | 5.0 |
| svd | 1.88 | 0.742 | 0.384 | 0.849 | 0.355 | 5.2 |
| svd_matched | 2.00 | 0.734 | 0.401 | 0.857 | 0.370 | 5.0 |
| mlp | 2.01 | 0.620 | 0.508 | 0.861 | 0.762 | 5.3 |
| mlp_geo | 2.01 | 0.701 | 0.563 | 0.862 | 0.604 | 5.8 |
| kan | 2.01 | 0.565 | 0.480 | 0.869 | 0.812 | 5.2 |
| kan_geo | 2.01 | 0.597 | 0.592 | 0.894 | 0.782 | 6.0 |
| kan_geo_gate | 2.01 | 0.652 | 0.511 | 0.862 | 0.787 | 6.2 |

**Table 1b. Representation fidelity and cost — BERT-base, rank 64** (mean over seeds)

| Method | Size (MB) | Rel. error ↓ | kNN@10 ↑ | Pair ρ ↑ | Spectral fid. ↑ | Latency (ms/batch) |
|---|---|---|---|---|---|---|
| original | 44.71 | 0.000 | 1.000 | 1.000 | 1.000 | 47.7 |
| int8 | 22.41 | 0.008 | 0.986 | 1.000 | 1.000 | 46.7 |
| int4 | 11.24 | 0.144 | 0.790 | 0.997 | 0.992 | 46.7 |
| svd | 3.82 | 0.641 | 0.171 | 0.807 | 0.281 | 48.6 |
| svd_matched | 4.54 | 0.628 | 0.202 | 0.836 | 0.312 | 48.2 |
| mlp | 4.57 | 0.584 | 0.251 | 0.900 | 0.630 | 49.1 |
| mlp_geo | 4.57 | 0.651 | 0.298 | 0.928 | 0.299 | 49.5 |
| kan | 4.57 | 0.547 | 0.280 | 0.900 | 0.680 | 49.4 |
| kan_geo | 4.57 | 0.564 | 0.415 | 0.966 | 0.699 | 50.4 |
| kan_geo_gate | 4.57 | 0.594 | 0.346 | 0.949 | 0.706 | 49.4 |

**Table 2a. Frozen-encoder probe — BERT-mini (L4/H256), rank 32** (accuracy %, STS-B Spearman ×100; mean ± sd over 3 seeds)

| Method | AG News | AI vs Human | STS-B |
|---|---|---|---|
| original | 83.9 | 96.0 | 68.7 |
| int8 | 83.9 | 96.0 | 68.7 |
| int4 | 83.7 | 95.9 | 68.6 |
| svd | 82.2 | 91.0 | 65.2 |
| svd_matched | 82.8 | 90.8 | 65.4 |
| mlp | 83.5 ± 0.7 | 93.1 ± 0.5 | 67.4 ± 0.8 |
| mlp_geo | 82.5 ± 0.3 | 92.4 ± 0.2 | 64.6 ± 0.6 |
| kan | 82.8 ± 0.2 | 93.3 ± 0.3 | 64.1 ± 0.7 |
| kan_geo | 82.8 ± 0.6 | 93.0 ± 0.2 | 65.7 ± 0.5 |
| kan_geo_gate | 81.8 ± 0.5 | 92.8 ± 0.3 | 66.0 ± 1.1 |

**Table 2b. Frozen-encoder probe — BERT-base, rank 64** (accuracy %, STS-B Spearman ×100; mean ± sd over 3 seeds)

| Method | AG News | AI vs Human | STS-B |
|---|---|---|---|
| original | 85.9 | 98.6 | 59.3 |
| int8 | 85.9 | 98.6 | 59.3 |
| int4 | 85.7 | 98.5 | 59.4 |
| svd | 77.0 | 88.5 | 47.1 |
| svd_matched | 75.5 | 89.5 | 47.8 |
| mlp | 79.5 ± 0.4 | 91.2 ± 0.1 | 47.1 ± 1.6 |
| mlp_geo | 77.1 ± 0.3 | 89.2 ± 0.6 | 50.3 ± 0.4 |
| kan | 77.9 ± 0.3 | 91.5 ± 1.3 | 45.3 ± 5.4 |
| kan_geo | 78.7 ± 0.7 | 92.0 ± 0.5 | 50.2 ± 3.8 |
| kan_geo_gate | 78.5 ± 0.1 | 91.9 ± 0.5 | 49.2 ± 1.3 |

**Table 3. Fixed-budget fine-tuning (embedding table frozen), accuracy % (mean ± sd, 3 seeds)**

| Model / dataset | original | int8 | svd | svd_matched | mlp_geo | kan_geo | kan_geo_gate |
|---|---|---|---|---|---|---|---|
| BERT-base r64 / ag_news | 89.5 ± 0.2 | 89.4 ± 0.2 | 82.5 ± 0.5 | 82.6 ± 1.6 | 82.2 ± 2.3 | 86.7 ± 0.3 | 85.4 ± 0.5 |
| BERT-base r64 / ai_human | 95.4 ± 1.2 | 95.3 ± 1.7 | 88.6 ± 0.7 | 89.3 ± 0.9 | 89.6 ± 0.7 | 91.2 ± 0.3 | 90.3 ± 1.9 |
| BERT-mini (L4/H256) r32 / ag_news | 84.2 ± 0.2 | 84.3 ± 0.2 | 80.2 ± 0.6 | 80.5 ± 0.8 | 81.3 ± 0.7 | 83.1 ± 1.0 | 81.5 ± 0.6 |
| BERT-mini (L4/H256) r32 / ai_human | 90.5 ± 0.9 | 90.6 ± 0.9 | 85.7 ± 1.3 | 85.8 ± 1.2 | 85.5 ± 1.9 | 87.2 ± 1.6 | 87.2 ± 0.6 |

**Table 4. Stability grid (BERT-mini, rank 32, 2,000 steps, 5 seeds per cell)** — final normalised reconstruction loss and kNN@10

| Decoder | Init | Schedule | LR | Diverged | Final loss (mean ± sd) | kNN@10 (mean ± sd) |
|---|---|---|---|---|---|---|
| kan_geo | random | bcd | 0.001 | 0/5 | 0.657 ± 0.005 | 0.343 ± 0.003 |
| kan_geo | random | bcd | 0.003 | 0/5 | 0.561 ± 0.005 | 0.438 ± 0.004 |
| kan_geo | random | bcd | 0.01 | 0/5 | 0.574 ± 0.006 | 0.399 ± 0.003 |
| kan_geo | random | joint | 0.001 | 0/5 | 0.530 ± 0.004 | 0.495 ± 0.001 |
| kan_geo | random | joint | 0.003 | 0/5 | 0.487 ± 0.005 | 0.504 ± 0.002 |
| kan_geo | random | joint | 0.01 | 0/5 | 0.718 ± 0.006 | 0.231 ± 0.004 |
| kan_geo | svd | bcd | 0.001 | 0/5 | 0.465 ± 0.004 | 0.522 ± 0.002 |
| kan_geo | svd | bcd | 0.003 | 0/5 | 0.416 ± 0.004 | 0.544 ± 0.003 |
| kan_geo | svd | bcd | 0.01 | 0/5 | 0.462 ± 0.005 | 0.503 ± 0.002 |
| kan_geo | svd | joint | 0.001 | 0/5 | 0.382 ± 0.003 | 0.574 ± 0.001 |
| kan_geo | svd | joint | 0.003 | 0/5 | 0.370 ± 0.003 | 0.575 ± 0.003 |
| kan_geo | svd | joint | 0.01 | 0/5 | 0.472 ± 0.004 | 0.505 ± 0.003 |
| mlp_geo | random | bcd | 0.001 | 0/5 | 0.804 ± 0.006 | 0.054 ± 0.001 |
| mlp_geo | random | bcd | 0.003 | 0/5 | 0.676 ± 0.005 | 0.367 ± 0.005 |
| mlp_geo | random | bcd | 0.01 | 0/5 | 0.601 ± 0.006 | 0.477 ± 0.003 |
| mlp_geo | random | joint | 0.001 | 0/5 | 0.666 ± 0.005 | 0.394 ± 0.003 |
| mlp_geo | random | joint | 0.003 | 0/5 | 0.533 ± 0.005 | 0.538 ± 0.003 |
| mlp_geo | random | joint | 0.01 | 0/5 | 0.488 ± 0.005 | 0.557 ± 0.003 |
| mlp_geo | svd | bcd | 0.001 | 0/5 | 0.568 ± 0.005 | 0.508 ± 0.000 |
| mlp_geo | svd | bcd | 0.003 | 0/5 | 0.567 ± 0.004 | 0.522 ± 0.002 |
| mlp_geo | svd | bcd | 0.01 | 0/5 | 0.531 ± 0.005 | 0.529 ± 0.002 |
| mlp_geo | svd | joint | 0.001 | 0/5 | 0.549 ± 0.005 | 0.529 ± 0.001 |
| mlp_geo | svd | joint | 0.003 | 0/5 | 0.509 ± 0.004 | 0.549 ± 0.002 |
| mlp_geo | svd | joint | 0.01 | 0/5 | 0.486 ± 0.003 | 0.558 ± 0.002 |