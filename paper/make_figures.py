"""Figures for the IEEE paper, drawn from the final results in /home/claude/final."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

D = "../results/full"  # run from inside paper/
g = pd.read_csv(f"{D}/fidelity_and_cost.csv")
d = pd.read_csv(f"{D}/downstream_probe.csv")
s = pd.read_csv(f"{D}/stability.csv")
d["score"] = np.where(d.dataset == "stsb", d["spearman"], d["acc"]) * 100
BASE, MINI = "bert-base-uncased", "google/bert_uncased_L-4_H-256_A-4"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
C = {"kan_geo_q8": "#0B3C8C", "kan_geo_q4": "#4E93E6", "kan_geo": "#2B6FD6", "mlp_geo": "#D9822B",
     "svd_matched": "#8C8C8C", "q": "#222222", "ref": "#5A5A5A", "kan": "#2B6FD6", "mlp": "#D9822B"}
LBL = {"svd_matched": "SVD (storage-matched)", "mlp_geo": "MLP + geometry", "kan_geo": "KAN + geometry",
       "kan_geo_q8": "KAN-geo, int8 latent", "kan_geo_q4": "KAN-geo, int4 latent"}

# ---------------------------------------------------------------- Fig. 2: storage-accuracy frontier
tasks = [("ag_news", "AG News (acc., %)"), ("sst2", "SST-2 (acc., %)"),
         ("ai_human", "AI-vs-Human (acc., %)"), ("stsb", r"STS-B (Spearman $\rho\times$100)")]
fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.05))
for ax, (ds, title) in zip(axes, tasks):
    x = d[(d.model == BASE) & (d.dataset == ds)]
    agg = x.groupby(["method", "rank"]).agg(mb=("bytes", lambda v: v.mean() / 2**20),
                                            m=("score", "mean"), sd=("score", "std")).reset_index()
    ref = agg[agg.method == "original"].m.iloc[0]
    i4mb = agg[agg.method == "int4"].mb.iloc[0]
    ax.axvspan(0.7, i4mb, color="#EEF4FC", zorder=0, lw=0)
    ax.axhline(ref, color=C["ref"], ls=(0, (2, 2)), lw=0.7, zorder=1)
    for meth in ["svd_matched", "mlp_geo", "kan_geo", "kan_geo_q4", "kan_geo_q8"]:
        a = agg[agg.method == meth].sort_values("mb")
        acc = meth.startswith("kan_geo_q")
        ax.errorbar(a.mb, a.m, yerr=a.sd.fillna(0), color=C[meth], lw=1.5 if acc else 1.0,
                    ls="--" if meth == "svd_matched" else "-", marker="o", ms=2.8 if acc else 2.2,
                    capsize=0, elinewidth=0.45, zorder=3 if acc else 2, **{"ecolor": matplotlib.colors.to_rgba(C[meth], 0.35)})
    for qm, mk in [("int2", "v"), ("int4", "s"), ("int8", "D")]:
        a = agg[agg.method == qm]
        ax.scatter(a.mb, a.m, marker=mk, s=16, color="white", edgecolor=C["q"], lw=0.8, zorder=4)
    ax.set_xscale("log"); ax.set_xlim(0.8, 32)
    ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_title(title, pad=3)
    lo = agg[agg.method.isin(["kan_geo_q4", "kan_geo_q8", "mlp_geo", "kan_geo", "svd_matched", "int2"])].m.min()
    ax.set_ylim(lo - (ref - lo) * 0.08, ref + (ref - lo) * 0.1)
    ax.set_xlabel("stored embedding table (MB, log)")
axes[0].set_ylabel("frozen-encoder probe score")
handles = [Line2D([], [], color=C[m], lw=1.5 if m.startswith("kan_geo_q") else 1.0,
                  ls="--" if m == "svd_matched" else "-", marker="o", ms=2.6, label=LBL[m])
           for m in ["svd_matched", "mlp_geo", "kan_geo", "kan_geo_q8", "kan_geo_q4"]]
handles += [Line2D([], [], ls="none", marker=mk, mfc="white", mec=C["q"], ms=4, label=l)
            for mk, l in [("v", "int2 (full table)"), ("s", "int4"), ("D", "int8")]]
handles += [Line2D([], [], color=C["ref"], ls=(0, (2, 2)), lw=0.7, label="uncompressed fp16")]
fig.legend(handles=handles, loc="lower center", ncol=9, frameon=False, bbox_to_anchor=(0.5, -0.1),
           handlelength=1.8, columnspacing=1.0, handletextpad=0.4)
fig.tight_layout(w_pad=0.8)
fig.savefig("fig_frontier.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 3: where the KAN helps (rank)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.75))
for M, ls, lab in [(MINI, "--", "BERT-mini"), (BASE, "-", "BERT-base")]:
    x = g[g.model == M]
    for meth in ["kan_geo", "mlp_geo"]:
        y = x[x.method == meth].groupby("rank").spectral_fidelity.mean()
        a1.plot(y.index, y.values, ls=ls, marker="o", ms=2.4, lw=1.1, color=C[meth[:3]])
a1.set_xscale("log", base=2); a1.set_xticks([16, 32, 64, 128, 192]); a1.set_xticklabels(["16", "32", "64", "128", "192"])
a1.set_xlabel("latent rank $r$"); a1.set_ylabel("spectral fidelity"); a1.set_title("(a) spectrum preserved", pad=3)
a1.legend(handles=[Line2D([], [], color=C["kan"], lw=1.1, label="KAN-geo"), Line2D([], [], color=C["mlp"], lw=1.1, label="MLP-geo"),
                   Line2D([], [], color="k", ls="-", lw=0.8, label="BERT-base"), Line2D([], [], color="k", ls="--", lw=0.8, label="BERT-mini")],
          frameon=False, loc="lower right", handlelength=1.4, fontsize=5.5, ncol=2, columnspacing=0.6, borderaxespad=0.05)
a1.set_ylim(0.3, 1.02)
x = d[d.model == BASE]
piv = x[x.method.isin(["kan_geo", "mlp_geo"])].groupby(["dataset", "rank", "method"]).score.mean().unstack()
gap = (piv["kan_geo"] - piv["mlp_geo"]).reset_index(name="gap")
mk = {"ag_news": ("o", "AG News"), "sst2": ("s", "SST-2"), "ai_human": ("^", "AI-vs-Human"), "stsb": ("D", "STS-B")}
ranks = [32, 64, 128, 192]
for j, (ds, (m, lab)) in enumerate(mk.items()):
    y = gap[gap.dataset == ds].set_index("rank").reindex(ranks).gap
    xs = np.arange(len(ranks)) + (j - 1.5) * 0.12
    a2.vlines(xs, 0, y.values, color=np.where(y.values > 0, C["kan"], C["mlp"]), lw=0.9)
    a2.scatter(xs, y.values, marker=m, s=10, color=np.where(y.values > 0, C["kan"], C["mlp"]), zorder=3, label=lab, edgecolor="none")
a2.axhline(0, color="#555", lw=0.6)
a2.set_xticks(range(len(ranks))); a2.set_xticklabels([str(r) for r in ranks])
a2.set_xlabel("latent rank $r$ (BERT-base)"); a2.set_ylabel("KAN-geo $-$ MLP-geo (points)")
a2.set_title("(b) downstream gain", pad=3)
a2.legend(handles=[Line2D([], [], ls="none", marker=m, color="#444", ms=3, label=l) for m, l in mk.values()],
          frameon=False, loc="upper left", fontsize=5.6, handletextpad=0.2, borderaxespad=0.1)
fig.tight_layout(w_pad=1.0)
fig.savefig("fig_rank.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 4: optimisation landscape (RQ3)
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85), sharey=False)
cfgs = [("svd", "joint", "SVD / joint"), ("svd", "bcd", "SVD / BCD"), ("random", "joint", "rand. / joint"), ("random", "bcd", "rand. / BCD")]
lrs = [1e-3, 3e-3, 1e-2]; lr_alpha = {1e-3: 1.0, 3e-3: 0.65, 1e-2: 0.35}
for ax, (M, title) in zip(axes, [(MINI, "BERT-mini ($r$=32)"), (BASE, "BERT-base ($r$=64)")]):
    x = s[s.model == M]
    for i, (ini, sch, lab) in enumerate(cfgs):
        for k, meth in enumerate(["kan_geo", "mlp_geo"]):
            for j, lr in enumerate(lrs):
                v = x[(x.method == meth) & (x.init == ini) & (x.schedule == sch) & (np.isclose(x.lr, lr))].final_rec.values
                xp = i + (k - 0.5) * 0.36 + (j - 1) * 0.1
                col = C[meth[:3]]
                ax.vlines(xp, v.min(), v.max(), color=col, lw=0.7, alpha=lr_alpha[lr])
                ax.scatter([xp], [v.mean()], s=7, color=col, alpha=lr_alpha[lr], edgecolor="none", zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels([c[2] for c in cfgs], rotation=28, ha="right", fontsize=5.9)
    ax.set_title(title, pad=3)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("final normalised MSE")
axes[1].legend(handles=[Line2D([], [], ls="none", marker="o", color=C["kan"], ms=3, label="KAN-geo"),
                        Line2D([], [], ls="none", marker="o", color=C["mlp"], ms=3, label="MLP-geo")]
               + [Line2D([], [], ls="none", marker="o", color="#444", alpha=a, ms=3, label=f"lr={lr:g}") for lr, a in lr_alpha.items()],
               frameon=False, fontsize=5.4, loc="upper left", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
fig.tight_layout(w_pad=0.8)
fig.savefig("fig_stability.pdf"); plt.close(fig)
print("figures written")

# ======================================================================= extra page figures
f = pd.read_csv(f"{D}/downstream_finetune.csv")
C.update({"svd": "#8C8C8C", "mlp_only": "#F0B27A", "kan_only": "#9DC3F2", "gate": "#7A5BC7"})

# ---------------------------------------------------------------- Fig. 5: fidelity vs rank (BERT-base)
mets = [("rel_error", "relative reconstruction error $\\downarrow$"), ("knn_overlap@10", "kNN@10 overlap $\\uparrow$"),
        ("pair_spearman", "pairwise-cosine Spearman $\\uparrow$"), ("spectral_fidelity", "spectral fidelity $\\uparrow$")]
series = [("svd", "SVD", C["svd"], "--"), ("mlp", "MLP", C["mlp_only"], "-"), ("mlp_geo", "MLP + geometry", C["mlp"], "-"),
          ("kan", "KAN", C["kan_only"], "-"), ("kan_geo", "KAN + geometry", C["kan"], "-"), ("kan_geo_gate", "KAN gated", C["gate"], ":")]
fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.75))
x = g[g.model == BASE]
for ax, (m, t) in zip(axes, mets):
    for meth, lab, col, ls in series:
        y = x[x.method == meth].groupby("rank")[m].agg(["mean", "std"])
        ax.errorbar(y.index, y["mean"], yerr=y["std"].fillna(0), color=col, ls=ls, marker="o", ms=2.3,
                    lw=1.3 if meth == "kan_geo" else 0.9, elinewidth=0.4, capsize=0)
    ax.set_xscale("log", base=2); ax.set_xticks([32, 64, 128, 192]); ax.set_xticklabels(["32", "64", "128", "192"])
    ax.set_title(t, pad=3); ax.set_xlabel("latent rank $r$")
fig.legend(handles=[Line2D([], [], color=c, ls=ls, marker="o", ms=2.5, lw=1.1, label=l) for _, l, c, ls in series],
           loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.12), handlelength=1.8)
fig.tight_layout(w_pad=0.7)
fig.savefig("fig_fidelity.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 6: fine-tuning forest plot
order = [("int8", "int8"), ("int4", "int4"), ("svd_matched", "SVD (matched)"), ("mlp_geo", "MLP-geo"),
         ("kan_geo", "KAN-geo"), ("kan_geo_gate", "KAN gated"), ("kan_geo_q8", "KAN-geo int8-latent")]
tmk = {"ag_news": ("o", "AG News"), "sst2": ("s", "SST-2"), "ai_human": ("^", "AI-vs-Human")}
mcol = {"int8": C["q"], "int4": C["q"], "svd_matched": C["svd"], "mlp_geo": C["mlp"], "kan_geo": C["kan"],
        "kan_geo_gate": C["gate"], "kan_geo_q8": C["kan_geo_q8"]}
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.05), sharey=True)
for ax, (M, title) in zip(axes, [(MINI, "BERT-mini ($r$=32)"), (BASE, "BERT-base ($r$=64)")]):
    x = f[f.model == M]
    for i, (meth, lab) in enumerate(order):
        for j, (ds, (mk_, _)) in enumerate(tmk.items()):
            ref = x[(x.method == "original") & (x.dataset == ds)].acc.mean()
            v = (x[(x.method == meth) & (x.dataset == ds)].acc - ref) * 100
            yy = i + (j - 1) * 0.22
            ax.hlines(yy, v.mean() - v.std(), v.mean() + v.std(), color=mcol[meth], lw=0.8)
            ax.scatter(v.mean(), yy, marker=mk_, s=11, color=mcol[meth], edgecolor="none", zorder=3)
    ax.axvline(0, color="#555", lw=0.6)
    ax.set_title(title, pad=3); ax.set_xlabel("$\\Delta$ accuracy vs. fp16 (points)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([l for _, l in order]); axes[0].invert_yaxis()
axes[1].legend(handles=[Line2D([], [], ls="none", marker=m, color="#444", ms=3, label=l) for m, l in tmk.values()],
               frameon=False, fontsize=5.6, loc="lower left", handletextpad=0.2, borderaxespad=0.1)
fig.tight_layout(w_pad=0.6)
fig.savefig("fig_finetune.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 7: gain over int2 heatmap (BERT-base, frozen)
from matplotlib.colors import TwoSlopeNorm
x = d[d.model == BASE]
i2 = x[x.method == "int2"].groupby("dataset").score.mean()
rows = []
for meth, lab in [("svd_q8", "SVD-q8"), ("mlp_geo_q8", "MLP-geo-q8"), ("kan_geo_q8", "KAN-geo-q8"), ("kan_geo_q4", "KAN-geo-q4")]:
    for r in sorted(x[x.method == meth]["rank"].unique()):
        y = x[(x.method == meth) & (x["rank"] == r)]
        mb = y.bytes.mean() / 2**20
        rows.append((f"{lab}, $r$={r} ({mb:.1f} MB)", [y[y.dataset == t].score.mean() - i2[t] for t in ["ag_news", "sst2", "ai_human", "stsb"]], mb))
rows = [r_ for r_ in rows if r_[2] <= 8.5]
M_ = np.array([r_[1] for r_ in rows])
fig, ax = plt.subplots(figsize=(3.5, 2.2))
norm = TwoSlopeNorm(vmin=-8, vcenter=0, vmax=25)
im = ax.imshow(M_, cmap="RdBu", norm=norm, aspect="auto")
for (ii, jj), v in np.ndenumerate(M_):
    ax.text(jj, ii, f"{v:+.1f}", ha="center", va="center", fontsize=5.6, color="white" if abs(v) > 12 else "#222")
ax.set_xticks(range(4)); ax.set_xticklabels(["AG News", "SST-2", "AI-vs-Human", "STS-B"])
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r_[0] for r_ in rows], fontsize=5.6)
ax.tick_params(length=0); ax.grid(False)
for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=5.5); cb.outline.set_linewidth(0.4)
cb.set_label("gain over int2 (5.65 MB), points", fontsize=5.8)
fig.tight_layout()
fig.savefig("fig_hybrid_heatmap.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 8: deployment cost (BERT-base)
x = g[g.model == BASE]
base_lat = x[x.method == "original"].model_latency_ms.mean()
fams = [("int8", "int8", C["q"], "D"), ("int4", "int4", C["q"], "s"), ("int2", "int2", C["q"], "v"),
        ("svd_matched", "SVD", C["svd"], "o"), ("mlp_geo", "MLP-geo", C["mlp"], "o"), ("kan_geo", "KAN-geo", C["kan"], "o"),
        ("kan_geo_q8", "KAN-geo-q8", C["kan_geo_q8"], "o"), ("kan_geo_q4", "KAN-geo-q4", C["kan_geo_q4"], "o")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.75))
for meth, lab, col, mk_ in fams:
    y = x[x.method == meth].groupby("rank").agg(mb=("bytes", lambda v: v.mean() / 2**20), lat=("model_latency_ms", "mean"),
                                                 mat=("materialize_ms", "mean"), mem=("peak_mem_mb", "mean"))
    over = 100 * (y.lat / base_lat - 1)
    a1.plot(y.mb, over, marker=mk_, ms=3 if mk_ != "o" else 2.6, color=col, lw=0.9, ls="-" if mk_ == "o" else "none",
            mfc="white" if mk_ != "o" else col, label=lab)
    if mk_ == "o":
        a2.plot(y.mb, y.mat, marker="o", ms=2.6, color=col, lw=0.9)
a1.axhline(0, color="#555", lw=0.6)
a1.set_xscale("log"); a1.set_xticks([2, 5, 10, 20]); a1.set_xticklabels(["2", "5", "10", "20"])
a1.set_xlabel("stored table (MB, log)"); a1.set_ylabel("on-the-fly latency overhead (%)"); a1.set_title("(a) decode per batch", pad=3)
a2.set_xscale("log"); a2.set_xticks([2, 5, 10]); a2.set_xticklabels(["2", "5", "10"])
a2.set_xlabel("stored table (MB, log)"); a2.set_ylabel("one-off decode at load (ms)"); a2.set_title("(b) decode once", pad=3)
h_, l_ = a1.get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=5.6, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17),
           handletextpad=0.3, columnspacing=0.9, handlelength=1.6)
fig.tight_layout(w_pad=0.8)
fig.savefig("fig_deploy.pdf"); plt.close(fig)
print("extra figures written")
