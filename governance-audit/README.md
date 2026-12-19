# Governance Audit: NIST AI RMF–Aligned Risk Audit of Compressed Embeddings

Companion code and evidence for the paper *"Accuracy Is Not Enough: A NIST AI RMF–Aligned Risk Audit and Release Gate for Compressed Language-Model Embeddings"* (M. U. Rahim and N. Arif, National University of Computer and Emerging Sciences, Islamabad).

This folder builds on the KAN embedding-compression study in the rest of this repository. The compressed embedding tables from that study (int8/int4/int2, SVD, MLP and KAN codes) are audited against the uncompressed fp16 table on six risk indicators mapped to NIST AI RMF MEASURE subcategories, and are then passed through a pre-registered, use-dependent release gate.

## Key findings
- **Accuracy hides changed answers.** int4 gained 0.1 pp accuracy on AG News but changed 3.4% of decisions; learned 4–5 MB variants changed 17–20%.
- **Release decisions change.** For topic routing (lenient tier), the accuracy-only gate approves 6 of 7 variants and the multi-criteria gate approves 2, for every churn limit from 3% to 19%.
- **Calibration and attack profile shift.** Detector ECE rises 1.7–2.6 points below 4 bits; compression changes which text edits evade the detector.
- **The detector is unfit for real essays.** Even uncompressed it flags 67–98% of human essays (Liang et al., 2023 data) as AI-written; the use is withdrawn.

## Contents
| Path | What it is |
|---|---|
| `risk_audit.py` | Complete audit: variants, metrics, bootstrap tests, gates, figures, report |
| `notebooks/` | Main audit notebook and fairness supplement |
| `results/` | All result tables (`risk_summary.csv`, `gate_per_use.csv`, `detector_fairness.csv`, …) |
| `figures/` | Paper figures |
| `governance/` | NIST AI RMF profile, risk register (audited), release-gate policy, model cards |
| `paper/` | LaTeX source and PDF |

## Running time
On a single NVIDIA T4 GPU the main audit takes approximately 22 minutes and the fairness audit a few minutes more (under 30 minutes in total). Compressed checkpoints from the main study are required.

## Data
AG News, SST-2 (GLUE), an AI-vs-human essay set, and the human-essay sets of Liang et al. (2023), *Patterns* 4(7):100779 (Hugging Face `WxWx/ChatGPT-Detector-Bias`, MIT licence).
