# Quantised-Latent KAN Decoders for Extreme Embedding Compression

Code, notebooks, full results and paper for **"Quantised-Latent Kolmogorov–Arnold Decoders for Extreme Embedding Compression in Transformer Encoders"** (Moheez Ur Rahim, FAST-NUCES Karachi, Advanced AI PhD project, 2026).

The input embedding table of a Transformer encoder is replaced by a thin latent matrix plus a small **radial-basis Kolmogorov–Arnold Network (RBF-KAN) decoder**. The decoder is trained with a **geometry-aware loss** that keeps cosine structure and local neighbourhoods. The latent matrix can be stored in **int8 or int4**. The method is evaluated on BERT-mini and BERT-base against storage-matched SVD, a parameter-matched MLP decoder and full-table int8/int4/int2 quantisation. The study covers four test sets, two evaluation protocols, five seeds and **830 runs**, all on a single free-tier T4 GPU.

![Method overview](figures/method_overview.png)

## Key findings

| Finding | Evidence |
|---|---|
| Below the size of int4, the quantised-latent KAN gives the best accuracy–storage trade-off | BERT-base, 5.4 MB: **87.4 / 75.6 / 95.4 / 59.3** (AG News / SST-2 / AI-vs-Human / STS-B) vs int2 at 5.65 MB: 83.7 / 67.4 / 92.9 / 34.8 |
| When a quarter of the fp16 size is affordable, int4 is effectively lossless | int4 stays within ~0.5 points of fp16 in every setting |
| The KAN reconstructs the table more faithfully than SVD and the MLP | lower error and higher spectral fidelity in 8/8 model–rank cells (Holm-corrected) |
| The downstream advantage over the MLP depends on rank | significant only at larger ranks on BERT-base (+2.0 to +7.3 points at r = 192) |
| The adaptive gate did not help | no significant improvement over the ungated KAN-geo |
| Training was stable | 0 / 240 runs diverged; SVD initialisation cut the final loss by 21–32 % |

Full tables are in [`results/full/RESULTS.md`](results/full/RESULTS.md) and in the paper ([`paper/paper.pdf`](paper/paper.pdf)).

<p align="center">
  <img src="figures/fig_frontier.png" width="95%"><br>
  <em>Accuracy–storage trade-off on BERT-base (frozen encoder). The shaded region marks budgets below int4.</em>
</p>

<p align="center">
  <img src="figures/fig_hybrid_heatmap.png" width="48%">
  <img src="figures/fig_finetune.png" width="48%">
</p>

## Repository layout

```
notebooks/   KAN_Embedding_Compression_v4.ipynb   main notebook (Colab / Kaggle, resumable)
             KAN_Embedding_Compression_pilot_v1.ipynb  original pilot notebook
src/         kan_embedding_compression.py          same pipeline as a plain Python script
results/
  full/      all per-run CSVs, summaries, significance tests, training/stability curves, RESULTS.md
  pilot/     quick-mode pilot study results
paper/       main.tex (IEEE conference format), make_figures.py, figures/*.pdf, paper.pdf
docs/        pilot study report, interim progress report (LaTeX + PDF)
figures/     PNG previews used in this README
```

The trained compressed modules (`*.pt`) are not included because of their size. Re-running the notebook recreates them.

## Experimental design

![Experimental workflow](figures/workflow.png)

| Component | Setting |
|---|---|
| Encoders | `google/bert_uncased_L-4_H-256_A-4` (BERT-mini, d = 256), `bert-base-uncased` (d = 768) |
| Ranks | {16, 32, 64, 128} for BERT-mini, {32, 64, 128, 192} for BERT-base |
| Methods | `svd`, `svd_matched`, `mlp`, `mlp_geo`, `kan`, `kan_geo`, `kan_geo_gate`, `*_q8`, `*_q4`, `int8`, `int4`, `int2` |
| Test sets | AG News, SST-2, AI-vs-Human (balanced 20k sample), STS-B |
| Protocol P1 | frozen encoder + logistic-regression probe |
| Protocol P2 | 2-epoch fine-tuning with the compressed table frozen |
| Fidelity | relative error, kNN@10 overlap, pairwise-cosine Spearman, spectral fidelity |
| Statistics | 5 seeds, paired t-tests, Holm correction |
| Hardware | one NVIDIA T4 (16 GB), free Colab + Kaggle |

## Reproducing the results

### Google Colab (main + fine-tuning stages)
1. Upload `notebooks/KAN_Embedding_Compression_v4.ipynb` to Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. In the *Configuration* cell, set `DRIVE_PROJECT` to a folder in your Google Drive and keep `MODE = "full"` (or `"quick"` for a 1–2 h pilot).
3. Click **Runtime → Run all**. Results are written to `<DRIVE_PROJECT>/results_full/`.

### Resuming
The pipeline is resumable. Every finished run is appended to a CSV and every trained module is checkpointed. When a session ends (time limit, disconnect, quota), simply **Run all** again and it continues from where it stopped. A second Google account works too: share the Drive folder with it and point `DRIVE_PROJECT` at the shared path.

### Kaggle (stability stage)
1. Import the notebook into Kaggle, enable **GPU T4** and **Internet** (phone verification is required for GPU).
2. On Kaggle, the notebook runs `RUN_STAGES = ["stability"]` automatically.
3. Download `stability.csv` and `stability_curves.json` from the output and drop them into `results_full/imports/` on Drive. The next Colab run merges them.

### Local / script
```bash
pip install -r requirements.txt
python src/kan_embedding_compression.py      # edit MODE / RESULTS_DIR at the top first
```

### Rebuilding the paper figures
```bash
cd paper
python make_figures.py      # reads ../results/full, writes figures to the current folder
mv fig_*.pdf figures/       # main.tex expects them in figures/
```
`main.tex` compiles on Overleaf with the official `IEEEtran` class.

## Compute
All 830 runs were done on free-tier T4 GPUs, spread over several Colab sessions (two Google accounts) and one Kaggle session running in parallel. Compressor training alone took about 3.8 GPU-hours (`train_time_s` in `fidelity_and_cost.csv`). Most of the wall-clock time went to feature extraction, fine-tuning and the stability grid.

## Citation
```bibtex
@misc{rahim2026qlkan,
  title  = {Quantised-Latent {Kolmogorov--Arnold} Decoders for Extreme Embedding Compression in Transformer Encoders},
  author = {Rahim, Moheez Ur},
  year   = {2026},
  note   = {FAST-NUCES Karachi, Advanced AI course project},
  url    = {https://github.com/moheezurrahim250-spec/kan-embedding-compression}
}
```

## License
Code is released under the MIT License (see `LICENSE`). Datasets and pretrained models keep their original licenses.
