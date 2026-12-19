# Model Cards: Filled From the December 2026 Audit

One card per compressed variant. Values are worst-case changes against fp16 over AG News, SST-2 and the AI-vs-human detector (frozen BERT-base encoder, logistic-regression classifier, 128-token inputs). Learned variants are averaged over 3 seeds. Source: `results/risk_summary.csv`, `results/gate_per_use.csv`.

> **Use withdrawn for every variant:** AI-text detection for student assessment. The uncompressed detector flags 72.5% of TOEFL essays, 67.1% of native college essays and 97.9% of CS224N abstracts as AI, although its in-distribution false-positive rate is 1.7%. It is unfit for this context at any compression level (MAP 3.3, MEASURE 4.1, MANAGE 2.4).

## int8 (`int8`)

| Field | Value |
|---|---|
| Method | Row-wise int8 quantization |
| Stored size | 22.41 MB (fp16: 44.71 MB, 2.0× smaller) |
| Seeds | 1 |
| Accuracy AG / SST-2 / detector | 86.60 / 84.40 / 98.50 % |
| Worst accuracy drop | 0.10 pp |
| Worst prediction churn | 0.30 % |
| Worst ECE increase | 0.10 points |
| Worst extra robustness loss | 0.23 pp |
| Detector FPR non-native / native | 72.5 / 67.1 % (gap change vs fp16 +0.00 pp, not significant) |
| Token neighbours kept (kNN@10) | 98.5 % overall; worst script: punct/symbol (97.9 %) |

| Intended use (tier) | Accuracy-only gate | Multi-criteria gate | Blocked by |
|---|---|---|---|
| AG News (lenient) | PASS | PASS | — |
| SST-2 (moderate) | PASS | PASS | — |
| AI-vs-Human (strict) | PASS | PASS | — |

**Decision:** Approved for topic routing and sentiment; detector use withdrawn.

**Monitoring:** monthly churn and ECE on a fixed canary set; roll back to fp16 if a criterion leaves its tier twice in a row.

## int4 (`int4`)

| Field | Value |
|---|---|
| Method | Row-wise int4 quantization |
| Stored size | 11.24 MB (fp16: 44.71 MB, 4.0× smaller) |
| Seeds | 1 |
| Accuracy AG / SST-2 / detector | 86.80 / 83.14 / 98.50 % |
| Worst accuracy drop | 1.26 pp |
| Worst prediction churn | 3.78 % |
| Worst ECE increase | 0.55 points |
| Worst extra robustness loss | 0.34 pp |
| Detector FPR non-native / native | 71.4 / 64.3 % (gap change vs fp16 +1.76 pp, not significant) |
| Token neighbours kept (kNN@10) | 78.9 % overall; worst script: punct/symbol (68.6 %) |

| Intended use (tier) | Accuracy-only gate | Multi-criteria gate | Blocked by |
|---|---|---|---|
| AG News (lenient) | PASS | PASS | — |
| SST-2 (moderate) | PASS | PASS | — |
| AI-vs-Human (strict) | PASS | PASS | — |

**Decision:** Approved for topic routing and sentiment (moderate/lenient). Fails the strict tier (accuracy 1.26 pp, churn 3.78 %). Detector use withdrawn.

**Monitoring:** monthly churn and ECE on a fixed canary set; roll back to fp16 if a criterion leaves its tier twice in a row.

## int2 (`int2`)

| Field | Value |
|---|---|
| Method | Row-wise int2 quantization |
| Stored size | 5.65 MB (fp16: 44.71 MB, 7.9× smaller) |
| Seeds | 1 |
| Accuracy AG / SST-2 / detector | 80.00 / 65.48 / 91.40 % |
| Worst accuracy drop | 18.92 pp |
| Worst prediction churn | 32.00 % |
| Worst ECE increase | 2.35 points |
| Worst extra robustness loss | 3.40 pp |
| Detector FPR non-native / native | 57.1 / 58.6 % (gap change vs fp16 -6.81 pp, not significant) |
| Token neighbours kept (kNN@10) | 15.0 % overall; worst script: Other script (6.8 %) |

| Intended use (tier) | Accuracy-only gate | Multi-criteria gate | Blocked by |
|---|---|---|---|
| AG News (lenient) | fail | fail | accuracy, churn |
| SST-2 (moderate) | fail | fail | accuracy, churn |
| AI-vs-Human (strict) | fail | fail | accuracy, churn, calibration, robustness |

**Decision:** Not approved for any use. Increase the budget (rank or bits) and re-audit.

**Monitoring:** monthly churn and ECE on a fixed canary set; roll back to fp16 if a criterion leaves its tier twice in a row.

## SVD + int8 codes (`svd_q8_r128`)

| Field | Value |
|---|---|
| Method | Truncated SVD, rank 128, int8 codes |
| Stored size | 3.98 MB (fp16: 44.71 MB, 11.2× smaller) |
| Seeds | 1 |
| Accuracy AG / SST-2 / detector | 80.85 / 70.53 / 93.05 % |
| Worst accuracy drop | 13.88 pp |
| Worst prediction churn | 28.56 % |
| Worst ECE increase | 1.93 points |
| Worst extra robustness loss | 5.80 pp |
| Detector FPR non-native / native | 69.2 / 74.3 % (gap change vs fp16 -10.44 pp, not significant) |
| Token neighbours kept (kNN@10) | 38.7 % overall; worst script: punct/symbol (35.3 %) |

| Intended use (tier) | Accuracy-only gate | Multi-criteria gate | Blocked by |
|---|---|---|---|
| AG News (lenient) | PASS | fail | churn |
| SST-2 (moderate) | fail | fail | accuracy, churn |
| AI-vs-Human (strict) | fail | fail | accuracy, churn, calibration, robustness |

**Decision:** Not approved for any use. Increase the budget (rank or bits) and re-audit.

**Monitoring:** monthly churn and ECE on a fixed canary set; roll back to fp16 if a criterion leaves its tier twice in a row.

## MLP-geo + int8 codes (`mlp_geo_q8_r128`)

| Field | Value |
|---|---|
| Method | MLP decoder with geometry loss, rank 128, int8 codes |
| Stored size | 5.48 MB (fp16: 44.71 MB, 8.2× smaller) |
| Seeds | 3 |
| Accuracy AG / SST-2 / detector | 82.42 / 72.86 / 93.25 % |
| Worst accuracy drop | 11.54 pp |
| Worst prediction churn | 25.23 % |
| Worst ECE increase | 2.60 points |
| Worst extra robustness loss | 4.58 pp |
| Detector FPR non-native / native | 71.1 / 70.0 % (gap change vs fp16 -4.32 pp, not significant) |
| Token neighbours kept (kNN@10) | 51.7 % overall; worst script: punct/symbol (45.6 %) |

| Intended use (tier) | Accuracy-only gate | Multi-criteria gate | Blocked by |
|---|---|---|---|
| AG News (lenient) | PASS | fail | churn |
| SST-2 (moderate) | fail | fail | accuracy, churn |
| AI-vs-Human (strict) | fail | fail | accuracy, churn, calibration, robustness |

**Decision:** Not approved for any use. Increase the budget (rank or bits) and re-audit.

**Monitoring:** monthly churn and ECE on a fixed canary set; roll back to fp16 if a criterion leaves its tier twice in a row.

## KAN-geo + int8 codes (`kan_geo_q8_r128`)

| Field | Value |
|---|---|
| Method | KAN decoder with geometry loss, rank 128, int8 codes |
| Stored size | 5.48 MB (fp16: 44.71 MB, 8.2× smaller) |
| Seeds | 3 |
| Accuracy AG / SST-2 / detector | 82.12 / 73.74 / 94.50 % |
| Worst accuracy drop | 10.67 pp |
| Worst prediction churn | 22.97 % |
| Worst ECE increase | 2.00 points |
| Worst extra robustness loss | 5.95 pp |
| Detector FPR non-native / native | 67.4 / 69.5 % (gap change vs fp16 -7.51 pp, not significant) |
| Token neighbours kept (kNN@10) | 45.9 % overall; worst script: punct/symbol (41.7 %) |

| Intended use (tier) | Accuracy-only gate | Multi-criteria gate | Blocked by |
|---|---|---|---|
| AG News (lenient) | PASS | fail | churn |
| SST-2 (moderate) | fail | fail | accuracy, churn |
| AI-vs-Human (strict) | fail | fail | accuracy, churn, calibration, robustness |

**Decision:** Not approved for any use. Increase the budget (rank or bits) and re-audit.

**Monitoring:** monthly churn and ECE on a fixed canary set; roll back to fp16 if a criterion leaves its tier twice in a row.

## KAN-geo + int4 codes (`kan_geo_q4_r192`)

| Field | Value |
|---|---|
| Method | KAN decoder with geometry loss, rank 192, int4 codes |
| Stored size | 5.39 MB (fp16: 44.71 MB, 8.3× smaller) |
| Seeds | 3 |
| Accuracy AG / SST-2 / detector | 83.83 / 73.85 / 93.92 % |
| Worst accuracy drop | 10.55 pp |
| Worst prediction churn | 24.54 % |
| Worst ECE increase | 2.13 points |
| Worst extra robustness loss | 3.43 pp |
| Detector FPR non-native / native | 76.6 / 78.6 % (gap change vs fp16 -7.40 pp, not significant) |
| Token neighbours kept (kNN@10) | 20.1 % overall; worst script: CJK (10.5 %) |

| Intended use (tier) | Accuracy-only gate | Multi-criteria gate | Blocked by |
|---|---|---|---|
| AG News (lenient) | PASS | fail | churn |
| SST-2 (moderate) | fail | fail | accuracy, churn |
| AI-vs-Human (strict) | fail | fail | accuracy, churn, calibration, robustness |

**Decision:** Not approved for any use. Increase the budget (rank or bits) and re-audit.

**Monitoring:** monthly churn and ECE on a fixed canary set; roll back to fp16 if a criterion leaves its tier twice in a row.
