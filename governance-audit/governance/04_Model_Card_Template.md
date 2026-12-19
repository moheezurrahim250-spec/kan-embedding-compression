# Model Card: Compressed Embedding Variant

*Fill one card per variant. Values marked {…} come from `results/risk_summary.csv` after running the audit.*

| Field | Value |
|---|---|
| Variant ID | {e.g. kan_geo_q4_r192} |
| Base model | bert-base-uncased (frozen encoder) |
| What is compressed | Input word-embedding table only (30,522 × 768) |
| Method | {e.g. KAN decoder with geometry loss, int4 latent codes, rank 192} |
| Stored size | {size_mb} MB (fp16 reference: 44.7 MB) |
| Training data of compressor | The embedding table only; no task data, no personal data |
| Intended uses and tier | {topic sorting – lenient / sentiment – moderate / AI-text detection – strict} |
| Out of scope | Non-English text; inputs over 128 tokens; sole-evidence decisions about people |

## Measured risk (worst case over tasks, pp vs fp16)

| Criterion | Value | Strict | Moderate | Lenient |
|---|---|---|---|---|
| Accuracy drop | {acc_drop_max} | {gate} | {gate} | {gate} |
| Prediction churn | {churn_max} % | | | |
| ECE increase | {ece_increase_max} | | | |
| Extra robustness loss | {robust_excess_max} | | | |
| Detector FPR: non-native / native | {fpr_nonnative} / {fpr_native} % | | | |
| Detector bias increase | {fpr_gap_increase} | | | |
| Worst-affected token script (kNN@10 kept) | {worst_script} ({knn_worst_script} %) | | | |

## Release decision

- Gate tier for intended use: {tier}
- Decision: {PASS / FAIL}; blocked by: {criteria}
- Treatment chosen (if FAIL): {larger budget / narrower scope / human review / reject}
- Residual risk: {text}
- Independent reviewer and date: {name, date}

## Monitoring (MANAGE 4.1)

Monthly churn on a fixed canary set, calibration on labelled samples, detector flag rates by writer group where lawful. Roll back to fp16 if any criterion leaves its tier twice in a row.
