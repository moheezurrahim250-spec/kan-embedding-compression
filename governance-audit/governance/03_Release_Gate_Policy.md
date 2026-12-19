# Release-Gate Policy for Compressed Models

**Applies to:** every compressed variant of a model in the inventory (GOVERN 1.6), before first release and after any change.
**NIST AI RMF:** GOVERN 1.2–1.4, MEASURE 2.3/2.5/2.7/2.11, MANAGE 1.1–1.3, 2.4.

## 1. Principle

A compressed model is a **new system version**. It may be released only if **every** mapped risk stays within the tolerance of its use. Accuracy alone is not sufficient evidence.

## 2. Risk-tolerance tiers

These were fixed before any results were seen (saved in `results/config.json`). All limits are **worst case across tasks**, in percentage points (pp) relative to the uncompressed fp16 model.

| Criterion | Strict | Moderate | Lenient | Risk ID |
|---|---|---|---|---|
| Accuracy drop | ≤ 1.0 | ≤ 3.0 | ≤ 6.0 | R1 |
| Prediction churn vs fp16 | ≤ 3.0 % | ≤ 8.0 % | ≤ 15.0 % | R2 |
| ECE increase | ≤ 1.0 | ≤ 2.5 | ≤ 5.0 | R3 |
| Extra robustness loss (typos, word drops) | ≤ 1.0 | ≤ 2.5 | ≤ 5.0 | R4 |
| Increase in detector false-positive gap (non-native − native) | ≤ 2.0 | ≤ 5.0 | ≤ 10.0 | R5 |

**Tier assignment (GOVERN 1.3, MEASURE 4.1)**
- **Strict:** any use that can affect an individual (AI-text detection of student work).
- **Moderate:** user-facing analytics (sentiment dashboards).
- **Lenient:** internal routing and non-consequential tagging (topic sorting).

## 3. Procedure

1. Register the variant in the inventory and create its model card (doc 04).
2. Run `Risk_Audit_Compressed_BERT.ipynb` (no retraining needed).
3. Read `results/risk_summary.csv`. Each variant gets two decisions per tier:
   - `accuracy_only`: what a conventional gate would decide.
   - `full`: the decision under this policy, with the blocking criteria listed.
4. **Release only on `full = PASS`** for the tier of the intended use.
5. On FAIL, apply one of the treatments: a larger storage budget, a narrower scope, human review of outputs, or rejection. Record the choice and residual risk on the model card (MANAGE 1.3–1.4).
6. Independent sign-off by someone who did not build the variant (MEASURE 1.3).

## 4. Detector-specific rules (strict tier)

- A detector flag is **never sole evidence** of misconduct; a human reviews every flag (MANAGE 2.4).
- The false-positive rate for non-native writers is reported alongside the overall accuracy in any communication about the tool.

## 5. Rollback and decommissioning (GOVERN 1.7, MANAGE 2.4)

The fp16 table is always kept. Rollback means swapping the embedding weights back, with no retraining. A released variant is withdrawn if monitoring (MANAGE 4.1) shows churn, calibration or flag-rate drift beyond its tier for two consecutive checks.
