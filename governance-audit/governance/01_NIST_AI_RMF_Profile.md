# NIST AI RMF 1.0 Profile: Compressed BERT Embedding Tables

**System:** BERT-base (bert-base-uncased) whose input word-embedding table (30,522 × 768, 44.7 MB in fp16) is replaced by a compressed version: 8/4/2-bit full-table quantisation, SVD with int8 codes, or a learned decoder (MLP or KAN) with int8/int4 codes.
**Uses assessed:** (1) topic classification, AG News; (2) sentiment analysis, SST-2; (3) **AI-generated-text detection**, AI-vs-Human essays. Use (3) is the highest-impact use because it can affect students.
**Framework basis:** NIST AI RMF 1.0 (NIST AI 100-1, January 2023), its Playbook, and the Generative AI Profile (NIST AI 600-1, July 2024). NIST released the draft *Super Intelligence Risk Management Framework 2.0* on 9 December 2026 (public comment until 8 February 2027). Because that draft is not final, this profile is anchored on AI RMF 1.0. Section 6 notes what may change.
**Owner:** Moheez Ur Rahim (developer). **Independent reviewer:** course supervisor (MEASURE 1.3).
**Version:** 1.0, December 2026.

---

## 1. Why compression is a governance question

Compression is usually treated as an engineering optimisation and judged on one number: accuracy. That leaves three blind spots:

1. **Silent behaviour change.** A compressed model can match the original's accuracy while giving *different answers to different people*: the errors move, they don't disappear.
2. **Uneven harm.** Damage to the embedding table may land on some token groups (non-Latin scripts, rare words) or writer groups (non-native English) more than others.
3. **Unchecked release decisions.** If "accuracy within 1 point" is the only gate, the other risks are never measured, so they are never managed.

This profile treats **every compressed variant as a new AI system version** that needs its own risk assessment before release.

---

## 2. GOVERN: culture, roles and policies

| Subcategory | What we put in place | Evidence |
|---|---|---|
| GOVERN 1.1: legal and regulatory requirements understood | Applicable rules are recorded per use. AI-text detection used to judge students may be treated as high-risk in some jurisdictions (for example, under the EU AI Act, AI used to evaluate learning outcomes or detect prohibited behaviour during tests is listed among high-risk uses). | This profile, §2 |
| GOVERN 1.2: trustworthy characteristics in policy | Release policy (doc 03) requires evidence on validity, reliability, robustness and fairness, not accuracy alone. | doc 03 |
| GOVERN 1.3: level of risk management matched to risk | Three risk-tolerance tiers (strict / moderate / lenient) tied to use impact; the detector use is assigned **strict**. | doc 03 §2 |
| GOVERN 1.4: transparent policies and outcomes | All thresholds were fixed **before** results were seen and are saved in `results/config.json`. | config.json |
| GOVERN 1.5: ongoing monitoring planned | Post-release monitoring plan (MANAGE 4.1, below). | §5 |
| GOVERN 1.6: AI system inventory | Each compressed variant is an inventory item with its own model card (doc 04). | doc 04 |
| GOVERN 1.7: safe decommissioning | The fp16 table is kept, so any variant can be rolled back in one step. | doc 03 §5 |
| GOVERN 4.1: critical-thinking, safety-first culture | "Same accuracy ≠ same system" is stated as a design principle. | this section |
| GOVERN 4.2: risks and impacts documented | Risk register (doc 02). | doc 02 |
| GOVERN 4.3: testing and incident sharing | The audit notebook is public in the project repository; results are reproducible. | notebook |

---

## 3. MAP: context and risk identification

| Subcategory | Finding |
|---|---|
| MAP 1.1: intended purpose and setting | Deployment on memory-limited devices or servers. Benefit: 8× smaller embedding table (44.7 → about 5.4 MB). Users: developers building text classifiers; for the detector use, teachers and institutions, with students as the affected party. |
| MAP 2.3: scientific integrity and TEVV considerations | Frozen-encoder probes on public benchmarks plus the author's AI-vs-Human dataset; 5 seeds in the original study, 3 seeds in this audit; paired bootstrap with Holm correction. |
| MAP 3.1: benefits | Smaller download and memory footprint; enables on-device use; lower energy for storage and transfer. |
| MAP 3.2: costs of errors | **Topic and sentiment:** wrong routing or analytics, low to moderate impact. **Detector:** a human essay wrongly flagged as AI can lead to an academic-misconduct accusation, a high impact on an individual. |
| MAP 3.3: application scope | Approved scope: English text, inputs up to 128 tokens, the three tasks above. Not approved: languages other than English, legal or medical decisions, sole-evidence misconduct decisions. |
| MAP 4.1: risks of components | The compressed table is a third-party-style component inside a pretrained model; its risks are mapped in the risk register (R1–R12). |
| MAP 5.1: likelihood and magnitude | Rated per risk in doc 02 (1–5 scales). |

---

## 4. MEASURE: what the audit notebook measures

| Subcategory | Metric in `Risk_Audit_Compressed_BERT.ipynb` |
|---|---|
| MEASURE 1.1: metrics selected for mapped risks | Six metric families (table below), each tied to a risk ID in doc 02. |
| MEASURE 1.3: independent assessment | Supervisor review; full code and results released. |
| MEASURE 2.1: test sets and tools documented | Dataset sizes, sampling seeds, perturbation recipes, probe settings in `config.json` and the notebook. |
| MEASURE 2.3 / 2.5: performance, validity and reliability | Accuracy per task; **prediction churn** (share of test inputs whose prediction differs from fp16); positive and negative flips; **ECE** and Brier score (calibration). |
| MEASURE 2.7: security and resilience | Accuracy under typos (10%, 25% of words) and word dropping (15%); **extra robustness loss** relative to fp16. |
| MEASURE 2.11: fairness and bias | (a) AI-text detector **false-positive rate on human essays**, non-native (TOEFL) vs native writers, using Liang et al. (2023) data; (b) **token-level damage** (kNN@10 neighbour retention, relative error) by script, token type and corpus frequency. |
| MEASURE 2.12: environmental impact | Storage saving; audit compute about 1 GPU-hour on one T4 (no retraining). |
| MEASURE 2.13: effectiveness of metrics | Tested directly: do multi-criteria gates reach different release decisions from accuracy-only gates? |
| MEASURE 4.1: measurement tied to deployment context | Risk tolerance tier chosen per use (detector = strict). |

**Metric definitions**
- **Churn** = (1/n) Σ 1[ŷ_compressed ≠ ŷ_fp16]. Churn can be high even when accuracy is unchanged, because errors can move.
- **ECE** = Σ_b (|B_b|/n) · |acc(B_b) − conf(B_b)|, 15 equal-width bins, top-label.
- **Extra robustness loss** = (acc_clean − acc_perturbed)_compressed − (acc_clean − acc_perturbed)_fp16.
- **Detector bias increase** = (FPR_non-native − FPR_native)_compressed − (FPR_non-native − FPR_native)_fp16.
- **kNN@10 retention** = share of a token's 10 nearest neighbours (cosine, full vocabulary) kept after compression.

---

## 5. MANAGE: decisions, treatment and monitoring

| Subcategory | Action |
|---|---|
| MANAGE 1.1: does it meet its purpose; proceed or not? | Formal **release gate** per variant and use (doc 03), recorded as PASS or FAIL with the blocking criteria. |
| MANAGE 1.2: treatment prioritised | Risks scored likelihood × impact in doc 02; scores ≥ 12 must be treated before release. |
| MANAGE 1.3: responses to high-priority risks | Options: choose a larger budget (for example int4), restrict scope, add human review for detector flags, or reject the variant. |
| MANAGE 1.4: residual risks documented | Residual risk and known limits recorded on each model card (doc 04). |
| MANAGE 2.4: supersede or disengage | One-step rollback to the fp16 table; detector outputs never used as sole evidence. |
| MANAGE 4.1: post-deployment monitoring | Monthly: churn on a fixed canary set, flag rate by writer group where lawful and consented, calibration on labelled samples; re-run the audit after any change to the compressor or tokenizer. |

---

## 6. Relation to the draft SI RMF 2.0 and other frameworks

- **Draft SI RMF 2.0 (December 2026):** keeps the same four functions, GOVERN, MAP, MEASURE and MANAGE. Trade-press coverage reports that some diversity and harmful-bias wording was removed. This profile keeps the fairness measurements (MEASURE 2.11 in 1.0) because they are evidence about real harms in the detector use, whichever version an organisation follows. If the draft is finalised, the subcategory IDs in this profile should be re-mapped; the measurements themselves stay valid.
- **NIST AI 600-1 (Generative AI Profile):** relevant to the detector use (information integrity, confabulation and harmful-bias risks of AI-generated content).
- **EU AI Act:** the detector use in education would likely be treated as high-risk, which requires risk management, data governance, accuracy, robustness and human oversight. The evidence produced here maps onto those duties.
