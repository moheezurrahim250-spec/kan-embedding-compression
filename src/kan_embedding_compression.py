# %% [markdown]
# # Geometry-Aware, Stability-Constrained Adaptive KAN Embedding Compression
# **v4 = v3 + run on Colab *or* Kaggle, choose stages per platform.** Set `RUN_STAGES` in the
# Configuration cell. Recommended split: Colab (Drive) runs `["finetune"]`, Kaggle runs `["stability"]`
# at the same time. Results from Kaggle are merged by dropping its two output files into
# `results_full/imports/` on Drive (see README). Fine-tuning now tokenises each dataset once (same batches,
# same results, less CPU time).
#
# **v3 = v2 + session-wise resume.** Just press *Runtime → Run all* in every new session (after a
# disconnect, a runtime reset or the 12-hour limit). Finished runs are read from Drive and skipped;
# trained compressors are saved to Drive so they are never retrained; each session stops cleanly
# before `SESSION_HOURS` and tells you to reconnect. The *Progress* cell shows what is done / left.
#
# **v2 (after pilot study).** Changes vs v1: gradual importance-based gate pruning, quantised-latent
# KAN/MLP/SVD variants (`*_q8`, `*_q4`), int2 baseline, per-family learning rates, better latency warm-up,
# decode-at-load time, stability study on both models.
#
# **Full experimental pipeline for the proposal** *"Geometry-Aware and Stability-Constrained KANs
# for Adaptive Embedding Compression in Transformer-Based Language Models"*.
#
# What this notebook does (maps to RQ1–RQ4):
# 1. Compresses the input word-embedding table of two Transformer encoders
#    (compact BERT L-4/H-256 and BERT-base) with: SVD, storage-matched SVD, int8 / int4 quantisation,
#    MLP decoder (± geometry loss), KAN decoder (± geometry loss) and the proposed
#    **geometry-aware adaptive (gated) KAN**.
# 2. Measures representation fidelity (relative error, row cosine, k-NN overlap,
#    pairwise-similarity Spearman, spectral fidelity).
# 3. Text-classification test case **AG News** (news-document topic classification) — plus optional
#    SST-2, STS-B and your own `AI_Human.csv` (AI-vs-human text detection) — with two protocols:
#    P1 frozen-encoder linear probe for every configuration, P2 fixed-budget fine-tuning.
# 4. Deployment cost: real serialized bytes, peak GPU memory, embedding + end-to-end latency.
# 5. Stability study (RQ3): initialisation × optimisation schedule × learning rate × seeds.
# 6. Statistics (mean, std, 95% CI, paired tests with Holm correction) and figures.
#
# Everything is written to `RESULTS_DIR` on your Google Drive, and finished runs are skipped
# on re-run, so a disconnected Colab session can be resumed.
#
# **Runtime:** Colab → Runtime → Change runtime type → **T4 GPU** (or better).
# `MODE="quick"` ≈ 1–2 h on a T4; `MODE="full"` is the paper-grade setting (many hours; use A100/L4 or split runs).

# %% Setup ---------------------------------------------------------------------------------------
import os, sys, subprocess, json, time, io, math, random, glob, warnings
IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = os.path.exists("/kaggle/working")
if IN_COLAB or IN_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets>=2.19"], check=False)
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as sstats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")

# %% Configuration -------------------------------------------------------------------------------
MODE = "full"           # keep "full" (v2+ default). "quick" (≈1–2 h on T4)  |  "full" (paper-grade, many hours)

DRIVE_PROJECT = "/content/drive/MyDrive/Moheez Work/Advanced AI 2026 Phd"
# Which stages THIS notebook runs. Colab (has your Drive results): ["finetune"]; Kaggle: ["stability"].
# After both are done: run Colab once with all three to produce the final statistics and figures.
RUN_STAGES = ["main", "finetune"]          # Colab default while Kaggle runs the stability study.
                                           # If you do NOT use Kaggle, add "stability" here.
if IN_KAGGLE:
    RUN_STAGES = ["stability"]
    RESULTS_DIR = os.path.join("/kaggle/working", "results_" + MODE)
    CACHE_DIR = "/kaggle/working/cache"
else:
    RESULTS_DIR = os.path.join(DRIVE_PROJECT if IN_COLAB else ".", "results_" + MODE)
    CACHE_DIR = "/content/cache" if IN_COLAB else "./cache"
os.makedirs(RESULTS_DIR, exist_ok=True); os.makedirs(CACHE_DIR, exist_ok=True)

CFG = dict(
    models=["google/bert_uncased_L-4_H-256_A-4", "bert-base-uncased"],
    # main test case = AG News (4-class news-document classification).
    # "ai_human" = your Drive file; skipped automatically if not found.
    datasets=["ag_news", "ai_human"],
    ai_human_csv="/content/drive/MyDrive/AI_detector_dataset/AI_Human.csv",
    ai_human_rows=20000,            # rows read from the 1.1 GB csv (balanced sample)
    sts=True,                        # STS-B semantic similarity (Spearman) on frozen encoder
    ranks={256: [16, 32, 64], 768: [32, 64, 128]},   # latent rank r per embedding width d
    seeds=[0, 1, 2],
    # v2 (after pilot): + int2 full-table baseline, + quantised-latent variants "<base>_q8/_q4"
    # (latent matrix A stored in int8/int4, decoder refit with A frozen). Order matters: bases first.
    methods=["svd", "svd_matched", "int8", "int4", "int2",
             "mlp", "mlp_geo", "kan", "kan_geo", "kan_geo_gate",
             "svd_q8", "mlp_geo_q8", "kan_geo_q8", "kan_geo_q4"],
    G=8, grid_range=2.0,             # RBF-KAN basis size / range (on standardised latents)
    steps=3000, batch_rows=4096, geo_rows=1024, clip=None,
    # v2: per-family learning rate chosen on the pilot stability grid (SVD init, joint schedule)
    lr_by_family={"kan": 3e-3, "mlp": 1e-2}, lr=3e-3,
    lambda_rec=1.0, lambda_geo=0.5, lambda_cost=0.02, tau=0.05,
    # v2: gradual importance-based pruning of the gated pool 2r -> r between 30% and 70% of training
    gate_pool_factor=2.0, prune_start=0.3, prune_end=0.7, prune_every=100,
    q_refit_frac=0.15,               # decoder refit steps after latent quantisation (fraction of steps)
    eval_rows=5000, knn_k=10,
    max_len=128, enc_bs=128, probe_train=4000, probe_test=2000,
    finetune=True, ft_rank_index=1, ft_train=4000, ft_test=2000, ft_epochs=1, ft_lr=5e-5, ft_bs=32,
    ft_methods=["original", "svd_matched", "int8", "int4", "mlp_geo", "kan_geo", "kan_geo_gate", "kan_geo_q8"],
    stability=True, stab_models=["google/bert_uncased_L-4_H-256_A-4"], stab_seeds=[0, 1, 2, 3, 4],
    stab_lrs=[1e-3, 3e-3, 1e-2], stab_inits=["svd", "random"], stab_schedules=["joint", "bcd"], stab_steps=2000,
    latency_reps=50,
    test_targets=["kan_geo", "kan_geo_gate", "kan_geo_q8"],
)
if MODE == "full":
    CFG.update(datasets=["ag_news", "sst2", "ai_human"],
               ranks={256: [16, 32, 64, 128], 768: [32, 64, 128, 192]},
               seeds=[0, 1, 2, 3, 4], steps=6000, probe_train=20000, probe_test=7600,
               ft_train=20000, ft_test=7600, ft_epochs=2, stab_steps=4000,
               stab_models=["google/bert_uncased_L-4_H-256_A-4", "bert-base-uncased"])
json.dump(CFG, open(os.path.join(RESULTS_DIR, "config.json"), "w"), indent=2)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# %% Session control: time budget, retries, error log, checkpoints --------------------------------
SESSION_HOURS = 11.5 if IN_KAGGLE else 11.0   # Kaggle and free Colab both stop at ~12 h. Stops cleanly before.
MAX_ATTEMPTS = 2         # a run that crashes twice (e.g. out of memory) is skipped and listed in errors.csv
_T0 = time.time()
ERR_PATH = os.path.join(RESULTS_DIR, "errors.csv")

class SessionTimeUp(BaseException):
    pass

def hours_used(): return (time.time() - _T0) / 3600

def check_time(where=""):
    if hours_used() > SESSION_HOURS:
        raise SessionTimeUp(f"{hours_used():.2f} h used — stopped before: {where}")

def retry(fn, *a, tries=6, wait=20, **k):
    """Retry network calls (model / dataset downloads) so a short internet drop does not kill the session."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except Exception as e:
            if i == tries - 1: raise
            print(f"[retry {i+1}/{tries}] {getattr(fn, '__name__', fn)}: {type(e).__name__}: {str(e)[:120]} — waiting {wait*(i+1)} s")
            time.sleep(wait * (i + 1))

def attempts(key):
    if not os.path.exists(ERR_PATH): return 0
    e = pd.read_csv(ERR_PATH)
    return int((e["key"] == key).sum()) if "key" in e else 0

def safe_run(key, fn):
    """Run one experiment unit; on a crash log it, free GPU memory and continue with the next unit."""
    if attempts(key) >= MAX_ATTEMPTS:
        print(f"[skip] {key} failed {MAX_ATTEMPTS}x before — see errors.csv"); return None
    try:
        return fn()
    except (SessionTimeUp, KeyboardInterrupt):
        raise
    except Exception as e:
        import traceback
        tb = traceback.format_exc().strip().splitlines()[-6:]
        print(f"[error] {key}: {type(e).__name__}: {e}")
        row = pd.DataFrame([dict(key=key, time=time.strftime("%Y-%m-%d %H:%M"), error=f"{type(e).__name__}: {e}",
                                 trace=" | ".join(tb))])
        row.to_csv(ERR_PATH, mode="a", header=not os.path.exists(ERR_PATH), index=False)
        if DEV.type == "cuda": torch.cuda.empty_cache()
        return None

def save_module(emb, log, path):
    """Checkpoint a compressed embedding (fp16 on disk) + its training log; atomic write."""
    import copy
    obj = {"emb": copy.deepcopy(emb).cpu().half(), "log": log}
    tmp = path + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)

def load_module(path):
    obj = torch.load(path, weights_only=False, map_location=DEV)
    emb, log = (obj["emb"], obj.get("log")) if isinstance(obj, dict) else (obj, None)
    emb = emb.float().to(DEV).eval()
    for p_ in emb.parameters(): p_.requires_grad_(False)
    return emb, log

def finish_session(msg):
    try: flush_curves()
    except Exception: pass
    print("\n" + "=" * 90 + f"\nSESSION BUDGET REACHED ({msg}).\nEverything finished so far is saved in {RESULTS_DIR}."
          + ("\n>>> Kaggle: download stability.csv and stability_curves.json from the Output tab and put them in "
             "results_full/imports/ on Drive. A new Kaggle run starts from zero, so set fewer stab_models if it stops early. <<<\n" if IN_KAGGLE else
             "\n>>> Reconnect (or start a new runtime) and press Runtime → Run all to continue where it stopped. <<<\n") + "=" * 90)
    try: show_progress()
    except Exception: pass
    if IN_COLAB:
        try: drive.flush_and_unmount()
        except Exception: pass

def run_stage(fn):
    try:
        fn()
    except SessionTimeUp as e:
        finish_session(str(e))
        raise RuntimeError("Session budget reached — reconnect and Run all to resume (this is expected, not a bug).")

# %% Results store with resume -------------------------------------------------------------------
class Store:
    def __init__(self, path):
        self.path = path
        self.df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    def has(self, key):
        return len(self.df) > 0 and "key" in self.df and (self.df["key"] == key).any()
    def add(self, row):
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.df.to_csv(self.path, index=False)

def merge_imports(results_dir):
    """Merge result files produced elsewhere (e.g. Kaggle) that were dropped into <results_dir>/imports/.
    Rows are added by key, never duplicated; training-curve JSON files are merged by key."""
    imp = os.path.join(results_dir, "imports")
    if not os.path.isdir(imp): return
    for name in ["fidelity_and_cost.csv", "downstream_probe.csv", "downstream_finetune.csv", "stability.csv"]:
        src, dst = os.path.join(imp, name), os.path.join(results_dir, name)
        if not os.path.exists(src): continue
        new = pd.read_csv(src)
        old = pd.read_csv(dst) if os.path.exists(dst) else pd.DataFrame(columns=new.columns)
        add = new[~new["key"].isin(set(old["key"]))] if "key" in old else new
        if len(add):
            pd.concat([old, add], ignore_index=True).to_csv(dst, index=False)
        print(f"[merge] {name}: {len(add)} new rows from imports/ ({len(new) - len(add)} already present)")
    for name in ["stability_curves.json", "training_curves.json"]:
        src, dst = os.path.join(imp, name), os.path.join(results_dir, name)
        if not os.path.exists(src): continue
        old = json.load(open(dst)) if os.path.exists(dst) else {}
        new = json.load(open(src)); n0 = len(old); old.update({k: v for k, v in new.items() if k not in old})
        json.dump(old, open(dst, "w")); print(f"[merge] {name}: {len(old) - n0} new curves")

merge_imports(RESULTS_DIR)

STORE_GEO = Store(os.path.join(RESULTS_DIR, "fidelity_and_cost.csv"))
STORE_DS = Store(os.path.join(RESULTS_DIR, "downstream_probe.csv"))
STORE_FT = Store(os.path.join(RESULTS_DIR, "downstream_finetune.csv"))
STORE_STAB = Store(os.path.join(RESULTS_DIR, "stability.csv"))

# %% Compression modules -------------------------------------------------------------------------
class LinearDecoder(nn.Module):
    """E_hat = A W (+b): plain low-rank factorisation (SVD baseline)."""
    def __init__(self, r, d):
        super().__init__(); self.base = nn.Linear(r, d)
    def forward(self, a): return self.base(a)
    def col_norm(self): return self.base.weight.norm(dim=0)
    def keep(self, idx):
        self.base.weight = nn.Parameter(self.base.weight.data[:, idx].clone())

class KANDecoder(nn.Module):
    """One RBF-KAN layer (FastKAN-style Gaussian basis) with a linear residual path:
       y_j = sum_i w_ji a_i + sum_i sum_k c_ijk exp(-((z_i - mu_k)/h)^2),  z = standardised a.
       Spline coefficients start at zero, so with SVD init the model starts exactly at the SVD solution."""
    def __init__(self, r, d, G, mu, sigma, grid_range=2.0):
        super().__init__()
        self.r, self.d, self.G = r, d, G
        self.register_buffer("mu", mu.clone()); self.register_buffer("sigma", sigma.clone())
        self.register_buffer("centers", torch.linspace(-grid_range, grid_range, G))
        self.h = 2 * grid_range / (G - 1)
        self.base = nn.Linear(r, d)
        self.spline = nn.Parameter(torch.zeros(r * G, d))
    def forward(self, a):
        z = (a - self.mu) / self.sigma
        phi = torch.exp(-((z.unsqueeze(-1) - self.centers) / self.h) ** 2)
        return self.base(a) + phi.flatten(-2) @ self.spline
    def col_norm(self):
        return self.base.weight.norm(dim=0) + self.spline.view(self.r, self.G, self.d).flatten(1).norm(dim=1)
    def keep(self, idx):
        self.mu = self.mu[idx].clone(); self.sigma = self.sigma[idx].clone()
        self.base.weight = nn.Parameter(self.base.weight.data[:, idx].clone())
        sp = self.spline.data.view(self.r, self.G, self.d)[idx]
        self.r = len(idx); self.spline = nn.Parameter(sp.reshape(-1, self.d).clone())

class MLPDecoder(nn.Module):
    """Parameter-matched nonlinear baseline: linear path + 1-hidden-layer GELU MLP (last layer zero-init)."""
    def __init__(self, r, d, hidden):
        super().__init__()
        self.base = nn.Linear(r, d)
        self.net = nn.Sequential(nn.Linear(r, hidden), nn.GELU(), nn.Linear(hidden, d))
        nn.init.zeros_(self.net[2].weight); nn.init.zeros_(self.net[2].bias)
    def forward(self, a): return self.base(a) + self.net(a)
    def col_norm(self): return self.base.weight.norm(dim=0) + self.net[0].weight.norm(dim=0)
    def keep(self, idx):
        self.base.weight = nn.Parameter(self.base.weight.data[:, idx].clone())
        self.net[0].weight = nn.Parameter(self.net[0].weight.data[:, idx].clone())

def mlp_hidden_matched(r, d, G):
    """hidden h so that MLP extra params h(r+1)+hd+d ~= KAN extra params r*G*d."""
    return max(1, int(round((r * G * d - d) / (r + d + 1))))

class CompressedEmbedding(nn.Module):
    """Stores only A (V x r), an optional gate g in [0,1]^r and a small decoder; rows decoded on the fly."""
    def __init__(self, A, decoder, gate=False):
        super().__init__()
        self.A = nn.Parameter(A)
        self.decoder = decoder
        self.gate_logits = nn.Parameter(torch.full((A.shape[1],), 3.0, device=A.device)) if gate else None
    def gate(self):
        return None if self.gate_logits is None else torch.sigmoid(self.gate_logits)
    def decode_rows(self, idx):
        a = self.A[idx]
        if self.gate_logits is not None: a = a * self.gate()
        return self.decoder(a)
    def forward(self, input_ids):
        out = self.decode_rows(input_ids.reshape(-1))
        return out.view(*input_ids.shape, -1)
    @torch.no_grad()
    def materialize(self, chunk=8192):
        V = self.A.shape[0]
        return torch.cat([self.decode_rows(torch.arange(i, min(i + chunk, V), device=self.A.device))
                          for i in range(0, V, chunk)]).float()
    @torch.no_grad()
    def prune_to(self, r, final=True):
        """Adaptive latent-coordinate selection (v2): importance = gate x ||A col|| x decoder column norm.
        Intermediate prunes keep the gate; the final prune folds the gate into A and removes it."""
        g = self.gate() if self.gate_logits is not None else torch.ones(self.A.shape[1], device=self.A.device)
        imp = g * self.A.norm(dim=0) * self.decoder.col_norm()
        keep = torch.topk(imp, r).indices.sort().values
        self.decoder.keep(keep)
        if final:
            self.A = nn.Parameter((self.A[:, keep] * g[keep]).clone()); self.gate_logits = None
        else:
            self.A = nn.Parameter(self.A[:, keep].clone())
            self.gate_logits = nn.Parameter(self.gate_logits[keep].clone())
        return keep

def rowwise_quant(X, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = (X.abs().amax(1, keepdim=True) / qmax).clamp_min(1e-12)
    return torch.round(X / scale).clamp(-qmax - 1, qmax).to(torch.int8), scale.half()

def pack_bits(q, bits):
    """Real bit-packing of signed b-bit integers (b in 2,4,8) into uint8, for honest byte counts."""
    if bits == 8: return q.contiguous()
    per = 8 // bits
    u = (q.to(torch.int16) + 2 ** (bits - 1)).to(torch.uint8).flatten()
    pad = (-u.numel()) % per
    if pad: u = torch.cat([u, u.new_zeros(pad)])
    u = u.view(-1, per); out = torch.zeros(u.shape[0], dtype=torch.uint8, device=u.device)
    for j in range(per): out |= (u[:, j] << (bits * j))
    return out

class QuantEmbedding(nn.Module):
    """Row-wise symmetric int-b quantisation of the full table; dequantises looked-up rows on the fly."""
    def __init__(self, E, bits):
        super().__init__()
        q, scale = rowwise_quant(E, bits)
        self.register_buffer("q", q); self.register_buffer("scale", scale)
        self.bits = bits
    def forward(self, input_ids): return self.q[input_ids].float() * self.scale[input_ids].float()
    def materialize(self): return self.q.float() * self.scale.float()
    def serialized_bytes(self):
        buf = io.BytesIO(); torch.save({"q": pack_bits(self.q, self.bits).cpu(), "scale": self.scale.half().cpu()}, buf)
        return buf.getbuffer().nbytes

class QuantLatentEmbedding(nn.Module):
    """v2 hybrid: latent matrix A stored in int-b (row-wise scales), small decoder kept in fp16."""
    def __init__(self, A, decoder, bits):
        super().__init__()
        q, scale = rowwise_quant(A.detach().float(), bits)
        self.register_buffer("q", q); self.register_buffer("scale", scale)
        self.decoder = decoder; self.bits = bits
    def decode_rows(self, idx): return self.decoder(self.q[idx].float() * self.scale[idx].float())
    def forward(self, input_ids):
        return self.decode_rows(input_ids.reshape(-1)).view(*input_ids.shape, -1)
    @torch.no_grad()
    def materialize(self, chunk=8192):
        V = self.q.shape[0]
        return torch.cat([self.decode_rows(torch.arange(i, min(i + chunk, V), device=self.q.device))
                          for i in range(0, V, chunk)]).float()
    def serialized_bytes(self):
        dec = {k: (v.half() if v.is_floating_point() else v).cpu() for k, v in self.decoder.state_dict().items()}
        buf = io.BytesIO(); torch.save({"q": pack_bits(self.q, self.bits).cpu(), "scale": self.scale.half().cpu(), "dec": dec}, buf)
        return buf.getbuffer().nbytes

def serialized_bytes_fp16(module):
    buf = io.BytesIO()
    torch.save({k: (v.half() if v.is_floating_point() else v).cpu() for k, v in module.state_dict().items()}, buf)
    return buf.getbuffer().nbytes

def roundtrip_fp16_(module):
    """Evaluate exactly what is stored: cast floating params/buffers to fp16 and back."""
    with torch.no_grad():
        for t in list(module.parameters()) + list(module.buffers()):
            if t.is_floating_point(): t.copy_(t.half().float())
    return module

def kan_param_count(V, d, r, G):          # A + base(W,b) + spline + mu/sigma buffers
    return V * r + r * d + d + r * G * d + 2 * r

def svd_rank_matched(V, d, r, G):
    return max(1, (kan_param_count(V, d, r, G) - d) // (V + d))

# %% Training of compressors --------------------------------------------------------------------
_SVD_CACHE = {}
def svd_of(E, key):
    if key not in _SVD_CACHE:
        U, S, Vh = torch.linalg.svd(E.float(), full_matrices=False)
        _SVD_CACHE[key] = (U, S, Vh)
    return _SVD_CACHE[key]

def init_factors(E, r, init, seed, key):
    V, d = E.shape
    if init == "svd":
        U, S, Vh = svd_of(E, key)
        return (U[:, :r] * S[:r]).contiguous(), Vh[:r].T.contiguous()       # A (V,r), W (d,r)
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(V, r, generator=g).to(E.device) * E.std()
    W = torch.randn(d, r, generator=g).to(E.device) / math.sqrt(r)
    return A, W

def geometry_loss(E_true, E_hat, tau):
    """Pairwise-cosine matching + local-neighbourhood (softmax-KL) preservation on a row sample."""
    Et, Eh = F.normalize(E_true, dim=-1), F.normalize(E_hat, dim=-1)
    S, Sh = Et @ Et.T, Eh @ Eh.T
    n = S.shape[0]; eye = torch.eye(n, dtype=torch.bool, device=S.device)
    l_pair = F.mse_loss(Sh[~eye], S[~eye])
    P = F.softmax(S.float().masked_fill(eye, -1e4) / tau, dim=-1)          # target neighbourhood distribution
    logQ = F.log_softmax(Sh.float().masked_fill(eye, -1e4) / tau, dim=-1)
    l_nbr = (P * (torch.log(P + 1e-12) - logQ)).sum(-1).mean()            # KL(P || Q), finite everywhere
    return l_pair + l_nbr

def build_compressor(E, method, r, seed, init, key):
    V, d = E.shape
    gated = method == "kan_geo_gate"
    r0 = min(int(round(CFG["gate_pool_factor"] * r)), d) if gated else r
    A0, W0 = init_factors(E, r0, init, seed, key)
    if method in ("svd", "svd_matched"):
        dec = LinearDecoder(r0, d)
    elif method.startswith("kan"):
        dec = KANDecoder(r0, d, CFG["G"], A0.mean(0), A0.std(0) + 1e-6, CFG["grid_range"])
    else:
        dec = MLPDecoder(r0, d, mlp_hidden_matched(r, d, CFG["G"]))
    with torch.no_grad():
        dec.base.weight.copy_(W0); dec.base.bias.zero_()
    return CompressedEmbedding(A0.clone(), dec.to(E.device), gate=gated).to(E.device)

def family_lr(method):
    return CFG["lr_by_family"].get(method.split("_")[0], CFG["lr"])

def train_compressor(E, method, r, seed, key, init="svd", schedule="joint", lr=None, steps=None, log_every=50):
    """Returns (module, log). Logs loss curve, gradient norms, divergence, prune events, wall time."""
    set_seed(seed)
    lr = lr or family_lr(method); steps = steps or CFG["steps"]
    V, d = E.shape
    m = build_compressor(E, method, r, seed, init, key)
    if method in ("svd", "svd_matched"):                   # closed-form optimum: no training
        return m, dict(step=[], loss=[], rec=[], grad_norm=[], diverged=False, time_s=0.0, prune_steps=[])
    geo = method in ("mlp_geo", "kan_geo", "kan_geo_gate")
    gated = m.gate_logits is not None
    # v2: gradual pruning schedule  pool(2r) -> r, linearly between prune_start and prune_end
    prune_at = {}
    if gated:
        r0 = m.A.shape[1]; p0, p1 = int(CFG["prune_start"] * steps), int(CFG["prune_end"] * steps)
        events = list(range(p0, p1 + 1, CFG["prune_every"]))
        for j, st in enumerate(events):
            k = int(round(r0 - (r0 - r) * (j + 1) / len(events)))
            if k < m.A.shape[1] and (not prune_at or k < min(prune_at.values())): prune_at[st] = max(k, r)
        if prune_at: prune_at[max(prune_at)] = r
    e2 = E.pow(2).mean()
    def make_opts():
        pA = [m.A] + ([m.gate_logits] if m.gate_logits is not None else [])
        pD = list(m.decoder.parameters())
        return pA, pD, torch.optim.Adam(pA, lr=lr), torch.optim.Adam(pD, lr=lr)
    pA, pD, optA, optD = make_opts()
    log = dict(step=[], loss=[], rec=[], grad_norm=[], diverged=False, prune_steps=sorted(prune_at), t0=time.time())
    first_loss = None
    for it in range(steps):
        if gated and it in prune_at:
            k = prune_at[it]; m.prune_to(k, final=(k == r)); gated = m.gate_logits is not None
            pA, pD, optA, optD = make_opts()
        scale = max(0.5 * (1 + math.cos(math.pi * it / steps)), 0.02)
        for o in (optA, optD):
            for gp in o.param_groups: gp["lr"] = lr * scale
        idx = torch.randint(0, V, (CFG["batch_rows"],), device=E.device)
        Eh = m.decode_rows(idx)
        rec = F.mse_loss(Eh, E[idx]) / e2
        loss = CFG["lambda_rec"] * rec
        if geo:
            gi = slice(0, CFG["geo_rows"])
            loss = loss + CFG["lambda_geo"] * geometry_loss(E[idx[gi]], Eh[gi], CFG["tau"])
        if gated:
            loss = loss + CFG["lambda_cost"] * m.gate().mean()
        if not torch.isfinite(loss):
            log["diverged"] = True; break
        if first_loss is None and it >= 20: first_loss = loss.item()
        if first_loss is not None and it > 200 and not prune_at and loss.item() > 10 * first_loss:
            log["diverged"] = True; break
        optA.zero_grad(set_to_none=True); optD.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for p in pA + pD if p.grad is not None]
        gn = torch.norm(torch.stack([p.grad.norm() for p in params])).item()
        if CFG["clip"]: torch.nn.utils.clip_grad_norm_(params, CFG["clip"])
        if schedule == "bcd":                             # block-coordinate descent: alternate blocks every 100 steps
            (optA if (it // 100) % 2 == 0 else optD).step()
        else:
            optA.step(); optD.step()
        if it % log_every == 0:
            log["step"].append(it); log["loss"].append(loss.item()); log["rec"].append(rec.item()); log["grad_norm"].append(gn)
    if m.gate_logits is not None: m.prune_to(r, final=True)   # if training broke early
    log["time_s"] = time.time() - log.pop("t0")
    return m, log

def quantize_latent(base, bits, E, geo, seed, steps=None, lr=None):
    """v2 hybrid: quantise the trained latent matrix A to int-b, then refit only the decoder with A frozen."""
    import copy
    set_seed(seed)
    steps = steps if steps is not None else int(CFG["q_refit_frac"] * CFG["steps"])
    lr = (lr or CFG["lr"]) * 0.3
    dec = copy.deepcopy(base.decoder)
    for p in dec.parameters(): p.requires_grad_(True)
    qm = QuantLatentEmbedding(base.A.detach(), dec, bits).to(E.device)
    opt = torch.optim.Adam(dec.parameters(), lr=lr); V = E.shape[0]; e2 = E.pow(2).mean()
    log = dict(step=[], loss=[], rec=[], grad_norm=[], diverged=False, t0=time.time())
    for it in range(steps):
        for gp in opt.param_groups: gp["lr"] = lr * max(0.5 * (1 + math.cos(math.pi * it / steps)), 0.02)
        idx = torch.randint(0, V, (CFG["batch_rows"],), device=E.device)
        Eh = qm.decode_rows(idx); rec = F.mse_loss(Eh, E[idx]) / e2; loss = CFG["lambda_rec"] * rec
        if geo:
            gi = slice(0, CFG["geo_rows"])
            loss = loss + CFG["lambda_geo"] * geometry_loss(E[idx[gi]], Eh[gi], CFG["tau"])
        if not torch.isfinite(loss): log["diverged"] = True; break
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if it % 50 == 0:
            log["step"].append(it); log["loss"].append(loss.item()); log["rec"].append(rec.item()); log["grad_norm"].append(np.nan)
    log["time_s"] = time.time() - log.pop("t0")
    return qm, log

# %% Fidelity metrics (numpy; tested offline) ---------------------------------------------------
def _row_normalize(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

def geometry_metrics(E, Eh, k=10, n_pairs=20000, seed=0):
    """E, Eh: (n, d) numpy arrays of the SAME evaluation rows."""
    rng = np.random.default_rng(seed)
    En, Ehn = _row_normalize(E), _row_normalize(Eh)
    out = {}
    out["row_cosine"] = float(np.mean(np.sum(En * Ehn, 1)))
    S, Sh = En @ En.T, Ehn @ Ehn.T
    np.fill_diagonal(S, -np.inf); np.fill_diagonal(Sh, -np.inf)
    nn_t = np.argpartition(-S, k, axis=1)[:, :k]; nn_h = np.argpartition(-Sh, k, axis=1)[:, :k]
    out[f"knn_overlap@{k}"] = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(nn_t, nn_h)]))
    n = E.shape[0]
    i, j = rng.integers(0, n, n_pairs), rng.integers(0, n, n_pairs); ok = i != j
    out["pair_spearman"] = float(sstats.spearmanr(S[i[ok], j[ok]], Sh[i[ok], j[ok]]).correlation)
    s = np.linalg.svd(E - E.mean(0), compute_uv=False); sh = np.linalg.svd(Eh - Eh.mean(0), compute_uv=False)
    p, ph = s ** 2 / np.sum(s ** 2), sh ** 2 / np.sum(sh ** 2)
    out["spectral_fidelity"] = float(1 - 0.5 * np.sum(np.abs(p - ph)))      # 1 - total variation
    erank = lambda q: float(np.exp(-np.sum(q[q > 0] * np.log(q[q > 0]))))
    out["eff_rank_ratio"] = erank(ph) / erank(p)
    return out

# %% Data -----------------------------------------------------------------------------------------
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, AutoModel, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

def _sample(texts, labels, n, seed):
    if n is None or n >= len(texts): return list(texts), np.asarray(labels)
    idx, _ = train_test_split(np.arange(len(texts)), train_size=n, stratify=labels, random_state=seed)
    return [texts[i] for i in idx], np.asarray(labels)[idx]

def load_task(name, n_train, n_test, seed=0):
    if name == "ag_news":
        ds = retry(load_dataset, "fancyzhx/ag_news")
        tr, te = ds["train"], ds["test"]
        Xtr, ytr, Xte, yte = list(tr["text"]), list(tr["label"]), list(te["text"]), list(te["label"])
    elif name == "sst2":
        ds = retry(load_dataset, "nyu-mll/glue", "sst2")
        tr, te = ds["train"], ds["validation"]
        Xtr, ytr, Xte, yte = list(tr["sentence"]), list(tr["label"]), list(te["sentence"]), list(te["label"])
    elif name == "ai_human":
        path = CFG["ai_human_csv"]
        if not os.path.exists(path): return None
        df = pd.read_csv(path, nrows=CFG["ai_human_rows"] * 3)
        tcol = "text" if "text" in df else df.columns[0]
        lcol = next(c for c in ["generated", "label", "is_ai", "target"] + list(df.columns) if c in df and c != tcol)
        df = df[[tcol, lcol]].dropna(); df[lcol] = df[lcol].astype(float).round().astype(int)
        per = CFG["ai_human_rows"] // df[lcol].nunique()
        df = pd.concat([g.sample(min(len(g), per), random_state=seed) for _, g in df.groupby(lcol)])
        df[tcol] = df[tcol].astype(str)
        Xtr, Xte, ytr, yte = train_test_split(df[tcol].tolist(), df[lcol].tolist(), test_size=0.3,
                                              stratify=df[lcol], random_state=seed)
    else:
        raise ValueError(name)
    Xtr, ytr = _sample(list(Xtr), ytr, n_train, seed)
    Xte, yte = _sample(list(Xte), yte, n_test, seed)
    return dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, n_labels=int(len(set(ytr))))

def load_stsb():
    ds = retry(load_dataset, "nyu-mll/glue", "stsb")["validation"]
    return list(ds["sentence1"]), list(ds["sentence2"]), np.asarray(list(ds["label"]), dtype=float)

def pretokenize(tok, texts, bs, max_len):
    order = np.argsort([len(t) for t in texts])      # length bucketing for speed
    batches = []
    for i in range(0, len(texts), bs):
        ids = order[i:i + bs]
        enc = tok([texts[j] for j in ids], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        batches.append((ids, enc))
    return batches, len(texts)

@torch.no_grad()
def encode(model, batches_n):
    batches, n = batches_n
    feats = None
    for ids, enc in batches:
        enc = {k: v.to(DEV) for k, v in enc.items()}
        with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            h = model(**enc).last_hidden_state
        msk = enc["attention_mask"].unsqueeze(-1).float()
        f = ((h.float() * msk).sum(1) / msk.sum(1)).cpu().numpy()
        if feats is None: feats = np.zeros((n, f.shape[1]), dtype=np.float32)
        feats[ids] = f
    return feats

def probe(Ftr, ytr, Fte, yte, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, random_state=seed))
    clf.fit(Ftr, ytr); p = clf.predict(Fte)
    return dict(acc=accuracy_score(yte, p), macro_f1=f1_score(yte, p, average="macro"))

def rowwise_cos(A, B):
    return float(np.mean(np.sum(_row_normalize(A) * _row_normalize(B), 1)))

# %% Latency / memory ----------------------------------------------------------------------------
def _sync():
    if DEV.type == "cuda": torch.cuda.synchronize()

@torch.no_grad()
def measure_latency(model, emb, enc, reps):
    enc = {k: v.to(DEV) for k, v in enc.items()}
    ids = enc["input_ids"]
    for _ in range(10): emb(ids); _sync()
    t = []
    for _ in range(reps):
        _sync(); t0 = time.perf_counter(); emb(ids); _sync(); t.append(time.perf_counter() - t0)
    emb_ms = 1000 * float(np.median(t))
    if DEV.type == "cuda": torch.cuda.reset_peak_memory_stats()
    with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
        for _ in range(10): model(**enc)
        _sync(); t = []
        for _ in range(max(10, reps // 2)):
            _sync(); t0 = time.perf_counter(); model(**enc); _sync(); t.append(time.perf_counter() - t0)
    full_ms = 1000 * float(np.median(t))
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if DEV.type == "cuda" else float("nan")
    return dict(emb_latency_ms=emb_ms, model_latency_ms=full_ms,
                throughput_seq_s=ids.shape[0] / (full_ms / 1000), peak_mem_mb=peak)

# %% Main experiment: RQ1 / RQ2 / RQ4 -------------------------------------------------------------
def eval_rows_for(tok, V, n, seed=1234):
    vocab = tok.convert_ids_to_tokens(list(range(V)))
    ok = [i for i, t in enumerate(vocab) if not (t.startswith("[unused") or t in tok.all_special_tokens)]
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(ok, size=min(n, len(ok)), replace=False))

CURVES = {}
COMP_DIR = os.path.join(RESULTS_DIR, "compressed_modules"); os.makedirs(COMP_DIR, exist_ok=True)

def comp_path(model_name, method, r, seed):
    return os.path.join(COMP_DIR, f"{model_name.replace('/', '_')}__{method}__r{r}__s{seed}.pt")

BASE_CACHE = {}
def split_method(method):
    """'kan_geo_q8' -> ('kan_geo', 8); 'kan_geo' -> ('kan_geo', None)."""
    if "_q" in method and method.rsplit("_q", 1)[1].isdigit():
        b, q = method.rsplit("_q", 1); return b, int(q)
    return method, None

Q_BASES = {split_method(m)[0] for m in CFG["methods"] if split_method(m)[1]}

def must_save(method, ri):
    """Checkpoint to Drive: bases of quantised-latent variants and everything the fine-tuning stage needs."""
    return method in Q_BASES or (CFG["finetune"] and ri == CFG["ft_rank_index"] and method in CFG["ft_methods"])

def get_base(E, model_name, method, r, seed, label, ri):
    """Trained compressor: memory cache -> Drive checkpoint -> train (and checkpoint if needed)."""
    k = (model_name, method, r, seed)
    if k in BASE_CACHE: return BASE_CACHE[k]
    path = comp_path(model_name, method, label, seed)
    if os.path.exists(path):
        BASE_CACHE[k] = load_module(path); return BASE_CACHE[k]
    emb, log = train_compressor(E, method, r, seed, key=model_name)
    emb = roundtrip_fp16_(emb).eval()
    for p_ in emb.parameters(): p_.requires_grad_(False)
    if must_save(method, ri): save_module(emb, log, path)
    BASE_CACHE[k] = (emb, log)
    return BASE_CACHE[k]

def flush_curves():
    cpath_json = os.path.join(RESULTS_DIR, "training_curves.json")
    old = json.load(open(cpath_json)) if os.path.exists(cpath_json) else {}
    old.update(CURVES); json.dump(old, open(cpath_json, "w")); CURVES.clear()

def main_units(model_name, d):
    """Every (method, rank, seed) unit of the main stage, in run order."""
    units = []
    for ri, r in enumerate(CFG["ranks"][d]):
        for method in CFG["methods"]:
            quant = method.startswith("int"); base_m, _ = split_method(method)
            det = base_m.startswith("svd") or quant
            need_ft = CFG["finetune"] and ri == CFG["ft_rank_index"] and method in CFG["ft_methods"]
            if quant and ri > 0 and not need_ft: continue
            for seed in (CFG["seeds"][:1] if det else CFG["seeds"]):
                rlab = d if quant else r
                units.append(dict(ri=ri, r=r, method=method, seed=seed, rlab=rlab, need_ft=need_ft,
                                  key=f"{model_name}|{method}|{rlab}|{seed}",
                                  cpath=comp_path(model_name, method, rlab, seed)))
    out = {}
    for u in units:                      # rank-independent units (int*) appear once; keep need_ft if any copy needs it
        if u["key"] in out: out[u["key"]]["need_ft"] |= u["need_ft"]
        else: out[u["key"]] = u
    return list(out.values())

def unit_done(u):
    needs_file = u["need_ft"] or (must_save(u["method"], u["ri"]) and not u["method"].startswith("int"))
    return STORE_GEO.has(u["key"]) and (not needs_file or os.path.exists(u["cpath"]))

MODEL_DIM = {}
def model_dim(model_name):
    if model_name not in MODEL_DIM:
        MODEL_DIM[model_name] = retry(AutoConfig.from_pretrained, model_name).hidden_size
    return MODEL_DIM[model_name]

def run_main():
    sts = None
    for model_name in CFG["models"]:
        d0 = model_dim(model_name)
        units = main_units(model_name, d0)
        todo = [u for u in units if not unit_done(u)]
        orig_done = STORE_GEO.has(f"{model_name}|original|{d0}|0")
        if not todo and orig_done:
            print(f"[done] main stage for {model_name} ({len(units)} units) — skipping"); continue
        check_time(f"main/{model_name}")
        print(f"\n===== {model_name}: {len(units) - len(todo)}/{len(units)} units done, {len(todo)} to go =====")
        if CFG["sts"] and sts is None: sts = load_stsb()
        tok = retry(AutoTokenizer.from_pretrained, model_name)
        enc_model = retry(AutoModel.from_pretrained, model_name).to(DEV).eval()
        orig_emb = enc_model.get_input_embeddings()
        E = orig_emb.weight.detach().float().clone()
        V, d = E.shape
        ev = eval_rows_for(tok, V, CFG["eval_rows"]); E_ev = E[ev].cpu().numpy()
        bytes_fp16 = V * d * 2
        # ---- tasks, tokenised once per session
        tasks = {}
        for name in CFG["datasets"]:
            t = load_task(name, CFG["probe_train"], CFG["probe_test"])
            if t is None: print(f"[skip] dataset {name} not found"); continue
            t["tr_b"] = pretokenize(tok, t["Xtr"], CFG["enc_bs"], CFG["max_len"])
            t["te_b"] = pretokenize(tok, t["Xte"], CFG["enc_bs"], CFG["max_len"])
            t["orig_te"] = encode(enc_model, t["te_b"])      # reference features for contextual fidelity
            tasks[name] = t
        if sts is not None:
            sts_b = (pretokenize(tok, list(sts[0]), CFG["enc_bs"], CFG["max_len"]),
                     pretokenize(tok, list(sts[1]), CFG["enc_bs"], CFG["max_len"]))
        lat_enc = tok(tasks[next(iter(tasks))]["Xte"][:32], padding="max_length", truncation=True,
                      max_length=CFG["max_len"], return_tensors="pt")

        def downstream(emb_module, tag, base_row):
            enc_model.set_input_embeddings(emb_module)
            try:
                for name, t in tasks.items():
                    key = f"{tag}|{name}"
                    if STORE_DS.has(key): continue
                    Ftr, Fte = encode(enc_model, t["tr_b"]), encode(enc_model, t["te_b"])
                    res = probe(Ftr, t["ytr"], Fte, t["yte"])
                    ctx = rowwise_cos(Fte, t["orig_te"])
                    STORE_DS.add({**base_row, "key": key, "dataset": name, **res, "context_cosine": ctx})
                if sts is not None and not STORE_DS.has(f"{tag}|stsb"):
                    f1, f2 = encode(enc_model, sts_b[0]), encode(enc_model, sts_b[1])
                    rho = sstats.spearmanr(np.sum(_row_normalize(f1) * _row_normalize(f2), 1), sts[2]).correlation
                    STORE_DS.add({**base_row, "key": f"{tag}|stsb", "dataset": "stsb", "spearman": rho})
            finally:
                enc_model.set_input_embeddings(orig_emb)

        # ---- uncompressed reference
        def do_original():
            base = dict(model=model_name, method="original", rank=d, seed=0, bytes=bytes_fp16, compression=1.0)
            downstream(roundtrip_fp16_(nn.Embedding.from_pretrained(E.clone(), freeze=True)).to(DEV),
                       f"{model_name}|original|{d}|0", base)
            if not STORE_GEO.has(f"{model_name}|original|{d}|0"):
                lat = measure_latency(enc_model, orig_emb, lat_enc, CFG["latency_reps"])
                STORE_GEO.add({**base, "key": f"{model_name}|original|{d}|0", "rel_error": 0.0,
                               **geometry_metrics(E_ev, E_ev, CFG["knn_k"]), **lat})
        safe_run(f"{model_name}|original|{d}|0", do_original)

        def do_unit(u):
            method, r, seed, ri, rlab, key, cpath = u["method"], u["r"], u["seed"], u["ri"], u["rlab"], u["key"], u["cpath"]
            quant = method.startswith("int"); base_m, qbits = split_method(method)
            rr = svd_rank_matched(V, d, r, CFG["G"]) if base_m == "svd_matched" else r
            t0 = time.time()
            if quant:
                emb = QuantEmbedding(E, int(method[3:])).to(DEV)
                nbytes, log = emb.serialized_bytes(), None
                if u["need_ft"] and not os.path.exists(cpath): save_module(emb, None, cpath)
            elif qbits:
                if os.path.exists(cpath):
                    emb, log = load_module(cpath)
                else:
                    base_emb, _ = get_base(E, model_name, base_m, rr, seed, label=r, ri=ri)
                    emb, log = quantize_latent(base_emb, qbits, E, geo=base_m.endswith("geo"), seed=seed,
                                               lr=family_lr(base_m))
                    roundtrip_fp16_(emb.decoder); emb = emb.eval()
                    for p_ in emb.parameters(): p_.requires_grad_(False)
                    if u["need_ft"] or must_save(method, ri): save_module(emb, log, cpath)
                nbytes = emb.serialized_bytes()
            else:
                emb, log = get_base(E, model_name, method, rr, seed, label=r, ri=ri)
                nbytes = serialized_bytes_fp16(emb)
            if log is not None: CURVES[key] = log
            if STORE_GEO.has(key): return
            _sync(); tm = time.perf_counter(); Eh = emb.materialize(); _sync()
            materialize_ms = 1000 * (time.perf_counter() - tm)
            row = dict(model=model_name, method=method, rank=rlab, eff_rank=rr,
                       seed=seed, bytes=nbytes, compression=bytes_fp16 / nbytes,
                       train_time_s=(log or {}).get("time_s", time.time() - t0), materialize_ms=materialize_ms,
                       diverged=bool(log["diverged"]) if log else False,
                       final_rec=log["rec"][-1] if log and log.get("rec") else np.nan,
                       max_grad_norm=np.nanmax(log["grad_norm"]) if log and log.get("grad_norm") else np.nan)
            row["rel_error"] = float((Eh - E).norm() / E.norm())
            row.update(geometry_metrics(E_ev, Eh[ev].cpu().numpy(), CFG["knn_k"]))
            enc_model.set_input_embeddings(emb)
            try:
                row.update(measure_latency(enc_model, emb, lat_enc, CFG["latency_reps"]))
            finally:
                enc_model.set_input_embeddings(orig_emb)
            downstream(emb, key, {k: row[k] for k in ("model", "method", "rank", "seed", "bytes", "compression")})
            STORE_GEO.add({**row, "key": key})          # written last: a unit counts as done only when complete
            print(f"{key:60s} bytes={nbytes/2**20:7.2f}MB  rel_err={row['rel_error']:.3f} "
                  f"knn={row['knn_overlap@10']:.3f}  ({time.time()-t0:.0f}s)  [{hours_used():.2f} h]")

        last_ri = None
        for n_done, u in enumerate(units):
            if u["ri"] != last_ri: BASE_CACHE.clear(); last_ri = u["ri"]
            if unit_done(u): continue
            check_time(u["key"])
            safe_run(u["key"], lambda u=u: do_unit(u))
            if n_done % 5 == 0: flush_curves()
            if DEV.type == "cuda": torch.cuda.empty_cache()
        flush_curves()
        del enc_model, tasks
        if DEV.type == "cuda": torch.cuda.empty_cache()


# %% Fixed-budget fine-tuning (P2) ---------------------------------------------------------------
_FT_TOK = {}
def _ft_tokens(tok, model_name, task):
    """Tokenise a task's texts once (no padding); batches are padded exactly as tok(..., padding=True) did."""
    k = (model_name, id(task))
    if k not in _FT_TOK:
        _FT_TOK.clear()
        kw = dict(truncation=True, max_length=CFG["max_len"])
        _FT_TOK[k] = (tok(task["Xtr"], **kw), tok(task["Xte"], **kw))
    return _FT_TOK[k]

def _batch(tok, enc, idx):
    feats = [{key: enc[key][j] for key in enc.keys()} for j in idx]
    return tok.pad(feats, padding=True, return_tensors="pt")

def finetune_eval(model_name, table, task, seed):
    set_seed(seed)
    tok = retry(AutoTokenizer.from_pretrained, model_name)
    enc_tr, enc_te = _ft_tokens(tok, model_name, task)
    model = retry(AutoModelForSequenceClassification.from_pretrained, model_name, num_labels=task["n_labels"]).to(DEV)
    if table is not None:
        model.set_input_embeddings(nn.Embedding.from_pretrained(table.float().to(DEV), freeze=True,
                                                                padding_idx=tok.pad_token_id))
    model.get_input_embeddings().weight.requires_grad_(False)    # same budget for every method
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["ft_lr"], weight_decay=0.01)
    n = len(task["Xtr"]); steps = CFG["ft_epochs"] * math.ceil(n / CFG["ft_bs"])
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    ytr = torch.tensor(task["ytr"])
    model.train()
    for ep in range(CFG["ft_epochs"]):
        perm = np.random.permutation(n)
        for i in range(0, n, CFG["ft_bs"]):
            b = perm[i:i + CFG["ft_bs"]]
            enc = _batch(tok, enc_tr, b).to(DEV)
            with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                loss = model(**enc, labels=ytr[b].to(DEV)).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(task["Xte"]), 128):
            enc = _batch(tok, enc_te, range(i, min(i + 128, len(task["Xte"])))).to(DEV)
            with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                preds.append(model(**enc).logits.argmax(-1).cpu().numpy())
    p = np.concatenate(preds)
    del model; torch.cuda.empty_cache()
    return dict(acc=accuracy_score(task["yte"], p), macro_f1=f1_score(task["yte"], p, average="macro"))

def ft_units():
    units = []
    for model_name in CFG["models"]:
        d = model_dim(model_name); r = CFG["ranks"][d][CFG["ft_rank_index"]]
        for name in CFG["datasets"]:
            if name == "ai_human" and not os.path.exists(CFG["ai_human_csv"]): continue
            for method in CFG["ft_methods"]:
                for seed in CFG["seeds"]:
                    units.append(dict(model=model_name, d=d, r=r, dataset=name, method=method, seed=seed,
                                      key=f"{model_name}|{method}|{r}|{seed}|{name}"))
    return units

def run_finetune():
    if not CFG["finetune"]: return
    units = ft_units(); todo = [u for u in units if not STORE_FT.has(u["key"])]
    print(f"\n===== fine-tuning: {len(units) - len(todo)}/{len(units)} done, {len(todo)} to go =====")
    task_cache = {}
    for u in todo:
        check_time(u["key"])
        def do(u=u):
            if u["dataset"] not in task_cache:
                task_cache.clear(); task_cache[u["dataset"]] = load_task(u["dataset"], CFG["ft_train"], CFG["ft_test"])
            task = task_cache[u["dataset"]]
            table = None
            if u["method"] != "original":
                quant = u["method"].startswith("int")
                det = quant or split_method(u["method"])[0].startswith("svd")
                cp = comp_path(u["model"], u["method"], u["d"] if quant else u["r"], 0 if det else u["seed"])
                if not os.path.exists(cp):
                    raise FileNotFoundError(f"missing compressed module {cp} (main stage not finished for it)")
                table = load_module(cp)[0].materialize().half().cpu()
            res = finetune_eval(u["model"], table, task, u["seed"])
            STORE_FT.add(dict(key=u["key"], model=u["model"], method=u["method"], rank=u["r"], seed=u["seed"],
                              dataset=u["dataset"], **res))
            print(f"FT {u['key']:70s} acc={res['acc']:.4f} f1={res['macro_f1']:.4f}  [{hours_used():.2f} h]")
        safe_run(u["key"], do)


# %% Stability study (RQ3) -----------------------------------------------------------------------
def stab_key(model_name, method, init, sched, lr, seed):
    key = f"{method}|{init}|{sched}|{lr}|{seed}"
    return key if model_name == "google/bert_uncased_L-4_H-256_A-4" else f"{model_name}|{key}"   # pilot-compatible

def stab_units():
    return [dict(model=m_, method=me, init=i, sched=sc, lr=lr, seed=sd, key=stab_key(m_, me, i, sc, lr, sd))
            for m_ in CFG["stab_models"] for me in ["kan_geo", "mlp_geo"] for i in CFG["stab_inits"]
            for sc in CFG["stab_schedules"] for lr in CFG["stab_lrs"] for sd in CFG["stab_seeds"]]

def run_stability():
    if not CFG["stability"]: return
    units = stab_units(); todo = [u for u in units if not STORE_STAB.has(u["key"])]
    print(f"\n===== stability: {len(units) - len(todo)}/{len(units)} done, {len(todo)} to go =====")
    cpath = os.path.join(RESULTS_DIR, "stability_curves.json")
    curves = json.load(open(cpath)) if os.path.exists(cpath) else {}
    loaded = {}
    for u in todo:
        check_time(u["key"])
        def do(u=u):
            if u["model"] not in loaded:
                loaded.clear()
                tok = retry(AutoTokenizer.from_pretrained, u["model"])
                E = retry(AutoModel.from_pretrained, u["model"]).get_input_embeddings().weight.detach().float().to(DEV)
                ev = eval_rows_for(tok, E.shape[0], 3000)
                loaded[u["model"]] = (E, ev, E[ev].cpu().numpy())
            E, ev, E_ev = loaded[u["model"]]
            r = CFG["ranks"][E.shape[1]][1]
            m, log = train_compressor(E, u["method"], r, u["seed"], key=u["model"], init=u["init"],
                                      schedule=u["sched"], lr=u["lr"], steps=CFG["stab_steps"])
            Eh = m.materialize()
            ok = torch.isfinite(Eh).all().item()
            gm = geometry_metrics(E_ev, Eh[ev].cpu().numpy(), CFG["knn_k"]) if ok else {}
            rec = np.array(log["rec"]) if log["rec"] else np.array([np.nan])
            thr = 1.05 * np.nanmin(rec) if np.isfinite(rec).any() else np.nan
            steps_to = int(np.array(log["step"])[np.argmax(rec <= thr)]) if np.isfinite(thr) else -1
            STORE_STAB.add(dict(key=u["key"], model=u["model"], method=u["method"], init=u["init"], schedule=u["sched"],
                                lr=u["lr"], seed=u["seed"], rank=r, diverged=log["diverged"] or not ok,
                                final_rec=float(rec[-1]), rel_error=float((Eh - E).norm() / E.norm()) if ok else np.nan,
                                steps_to_95pct=steps_to,
                                max_grad_norm=float(np.nanmax(log["grad_norm"])) if log["grad_norm"] else np.nan,
                                grad_norm_cv=float(np.std(log["grad_norm"]) / (np.mean(log["grad_norm"]) + 1e-12)) if log["grad_norm"] else np.nan,
                                **gm))
            curves[u["key"]] = log
            json.dump(curves, open(cpath, "w"))
            print(f"STAB {u['key']:60s} rec={rec[-1]:.4f} div={log['diverged']}  [{hours_used():.2f} h]")
        safe_run(u["key"], do)


# %% Progress (run any time) ------------------------------------------------------------------------
def show_progress():
    rows = []
    for model_name in (CFG["models"] if "main" in RUN_STAGES or not IN_KAGGLE else []):
        units = main_units(model_name, model_dim(model_name))
        rows.append(("main (compress + probe)", model_name.split("/")[-1], sum(unit_done(u) for u in units), len(units)))
    if CFG["finetune"] and ("finetune" in RUN_STAGES or not IN_KAGGLE):
        fu = ft_units(); rows.append(("fine-tuning", "all", sum(STORE_FT.has(u["key"]) for u in fu), len(fu)))
    if CFG["stability"]:
        su = stab_units(); rows.append(("stability", "all", sum(STORE_STAB.has(u["key"]) for u in su), len(su)))
    df = pd.DataFrame(rows, columns=["stage", "model", "done", "total"])
    df["percent"] = (100 * df.done / df.total.clip(lower=1)).round(1)
    nerr = len(pd.read_csv(ERR_PATH)) if os.path.exists(ERR_PATH) else 0
    print(df.to_string(index=False)); print(f"errors logged: {nerr}   |   this session: {hours_used():.2f} h")
    df.to_csv(os.path.join(RESULTS_DIR, "progress.csv"), index=False)
    return df

show_progress()

# %% RUN — resumes automatically; stops cleanly before SESSION_HOURS ---------------------------------
print("Stages run by this notebook:", RUN_STAGES, "| platform:", "Kaggle" if IN_KAGGLE else "Colab" if IN_COLAB else "local")
if "main" in RUN_STAGES: run_stage(run_main)
if "finetune" in RUN_STAGES: run_stage(run_finetune)
if "stability" in RUN_STAGES: run_stage(run_stability)
print("\nSELECTED STAGES COMPLETE"); show_progress()
ALL_RESULTS_READY = all(os.path.exists(os.path.join(RESULTS_DIR, f)) for f in
                        ["fidelity_and_cost.csv", "downstream_probe.csv", "downstream_finetune.csv", "stability.csv"])
if IN_KAGGLE:
    print("\nKaggle: download stability.csv and stability_curves.json from the Output tab "
          f"({RESULTS_DIR}) and put them in results_full/imports/ on your Google Drive.")

# %% Statistics ---------------------------------------------------------------------------------
def ci95(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return np.nan
    return float(sstats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))

def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p); adj = np.empty(m); running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i])); adj[i] = running
    return adj

def summarize(df, group, metrics):
    rows = []
    for keys, g in df.groupby(group):
        row = dict(zip(group, keys if isinstance(keys, tuple) else (keys,)))
        row["n"] = len(g)
        for mtr in metrics:
            if mtr in g:
                v = pd.to_numeric(g[mtr].astype(float), errors="coerce")
                row[f"{mtr}_mean"] = v.mean(); row[f"{mtr}_std"] = v.std(ddof=1); row[f"{mtr}_ci95"] = ci95(v)
        rows.append(row)
    return pd.DataFrame(rows)

def paired_tests(df, metric, by, target="kan_geo_gate",
                 comparators=("kan_geo", "kan", "mlp_geo", "mlp", "svd", "svd_matched", "int8", "int4")):
    """Seed-paired t-test & Wilcoxon (seeded methods), one-sample tests vs deterministic baselines; Holm-adjusted."""
    out = []
    for keys, g in df.groupby(by):
        t = g[g.method == target].set_index("seed")[metric]
        for c in comparators:
            cg = g[g.method == c]
            if len(t) < 2 or len(cg) == 0: continue
            if len(cg) == 1:
                diff = t.values - cg[metric].values[0]
            else:
                common = t.index.intersection(cg.set_index("seed").index)
                if len(common) < 2: continue
                diff = t.loc[common].values - cg.set_index("seed").loc[common, metric].values
            if np.allclose(diff, 0): p_t = p_w = 1.0
            else:
                p_t = sstats.ttest_1samp(diff, 0).pvalue
                try: p_w = sstats.wilcoxon(diff).pvalue
                except ValueError: p_w = np.nan
            out.append({**dict(zip(by, keys if isinstance(keys, tuple) else (keys,))), "metric": metric,
                        "target": target, "vs": c, "mean_diff": float(np.mean(diff)),
                        "ci95": ci95(diff), "n": len(diff), "p_ttest": p_t, "p_wilcoxon": p_w})
    res = pd.DataFrame(out)
    if len(res): res["p_holm"] = holm(res["p_ttest"].fillna(1.0).values)
    return res

def run_stats(results_dir):
    geo = pd.read_csv(os.path.join(results_dir, "fidelity_and_cost.csv"))
    ds = pd.read_csv(os.path.join(results_dir, "downstream_probe.csv"))
    gm = ["rel_error", "row_cosine", "knn_overlap@10", "pair_spearman", "spectral_fidelity", "eff_rank_ratio",
          "bytes", "compression", "emb_latency_ms", "model_latency_ms", "throughput_seq_s", "peak_mem_mb",
          "train_time_s", "final_rec"]
    summarize(geo, ["model", "method", "rank"], gm).to_csv(os.path.join(results_dir, "summary_fidelity.csv"), index=False)
    summarize(ds, ["model", "dataset", "method", "rank"], ["acc", "macro_f1", "context_cosine", "spearman"]).to_csv(
        os.path.join(results_dir, "summary_downstream.csv"), index=False)
    tests = []
    cls = ds[ds.dataset != "stsb"]; sts = ds[ds.dataset == "stsb"]
    comps = ("kan_geo", "kan_geo_gate", "kan", "mlp_geo", "mlp", "svd", "svd_matched", "int8", "int4", "int2",
             "kan_geo_q8", "kan_geo_q4", "mlp_geo_q8", "svd_q8")
    for tgt in CFG.get("test_targets", ["kan_geo_gate"]):
        cc = tuple(c for c in comps if c != tgt)
        tests += [paired_tests(geo, "knn_overlap@10", ["model", "rank"], target=tgt, comparators=cc),
                  paired_tests(geo, "rel_error", ["model", "rank"], target=tgt, comparators=cc)]
        if len(cls): tests.append(paired_tests(cls, "acc", ["model", "dataset", "rank"], target=tgt, comparators=cc))
        if len(sts): tests.append(paired_tests(sts, "spearman", ["model", "dataset", "rank"], target=tgt, comparators=cc))
    T = pd.concat([t for t in tests if len(t)], ignore_index=True) if any(len(t) for t in tests) else pd.DataFrame()
    if len(T): T["p_holm_all"] = holm(T["p_ttest"].fillna(1.0).values)
    T.to_csv(os.path.join(results_dir, "significance_tests.csv"), index=False)
    ft_path = os.path.join(results_dir, "downstream_finetune.csv")
    if os.path.exists(ft_path):
        ft = pd.read_csv(ft_path)
        summarize(ft, ["model", "dataset", "method", "rank"], ["acc", "macro_f1"]).to_csv(
            os.path.join(results_dir, "summary_finetune.csv"), index=False)
        fts = [paired_tests(ft, "acc", ["model", "dataset", "rank"], target=tgt,
                            comparators=tuple(c for c in CFG["ft_methods"] if c != tgt))
               for tgt in CFG.get("test_targets", ["kan_geo_gate"])]
        fts = [x for x in fts if len(x)]
        if fts: pd.concat(fts, ignore_index=True).to_csv(os.path.join(results_dir, "significance_finetune.csv"), index=False)
    st_path = os.path.join(results_dir, "stability.csv")
    if os.path.exists(st_path):
        st = pd.read_csv(st_path)
        if "model" not in st: st["model"] = CFG["models"][0]
        summarize(st, ["model", "method", "init", "schedule", "lr"], ["final_rec", "rel_error", "knn_overlap@10", "steps_to_95pct",
                                                             "max_grad_norm", "grad_norm_cv", "diverged"]).to_csv(
            os.path.join(results_dir, "summary_stability.csv"), index=False)
    return T

# %% Figures ------------------------------------------------------------------------------------
METHOD_STYLE = {"original": ("k", "*"), "svd": ("tab:gray", "o"), "svd_matched": ("tab:brown", "o"),
                "int8": ("tab:olive", "s"), "int4": ("tab:pink", "s"), "mlp": ("tab:cyan", "^"),
                "mlp_geo": ("tab:blue", "^"), "kan": ("tab:orange", "D"), "kan_geo": ("tab:red", "D"),
                "kan_geo_gate": ("tab:purple", "P"), "int2": ("tab:green", "s"),
                "svd_q8": ("dimgray", "v"), "mlp_geo_q8": ("navy", "v"), "kan_geo_q8": ("darkred", "v"),
                "kan_geo_q4": ("magenta", "v")}

def make_figures(results_dir):
    fig_dir = os.path.join(results_dir, "figures"); os.makedirs(fig_dir, exist_ok=True)
    geo = pd.read_csv(os.path.join(results_dir, "fidelity_and_cost.csv"))
    ds = pd.read_csv(os.path.join(results_dir, "downstream_probe.csv"))
    for model in geo.model.unique():
        short = model.split("/")[-1]
        # (1) Pareto: storage vs downstream accuracy, one panel per dataset
        dsm = ds[(ds.model == model)]
        names = [n for n in dsm.dataset.unique()]
        fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)
        for ax, name in zip(axes[0], names):
            sub = dsm[dsm.dataset == name]; metric = "spearman" if name == "stsb" else "acc"
            agg = sub.groupby(["method", "rank"]).agg(b=("bytes", "mean"), m=(metric, "mean"), s=(metric, "std")).reset_index()
            for meth, g in agg.groupby("method"):
                c, mk = METHOD_STYLE.get(meth, ("k", "x")); g = g.sort_values("b")
                ax.errorbar(g.b / 2 ** 20, g.m, yerr=g.s.fillna(0), color=c, marker=mk, label=meth, capsize=2,
                            linestyle="-" if len(g) > 1 else "none")
            ax.set_xscale("log"); ax.set_xlabel("serialized embedding size (MB, log)"); ax.set_ylabel(metric)
            ax.set_title(f"{short} — {name}"); ax.grid(alpha=.3)
        axes[0][-1].legend(fontsize=7, loc="lower right"); fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"pareto_{short}.png"), dpi=200); plt.close(fig)
        # (2) fidelity vs rank
        gm = geo[(geo.model == model) & (~geo.method.isin(["original", "int8", "int4"]))]
        mets = ["rel_error", "knn_overlap@10", "pair_spearman", "spectral_fidelity"]
        fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
        for ax, mtr in zip(axes, mets):
            for meth, g in gm.groupby("method"):
                a = g.groupby("rank")[mtr].agg(["mean", "std"]).reset_index(); c, mk = METHOD_STYLE.get(meth, ("k", "x"))
                ax.errorbar(a["rank"], a["mean"], yerr=a["std"].fillna(0), color=c, marker=mk, label=meth, capsize=2)
            ax.set_xlabel("rank r"); ax.set_title(mtr); ax.grid(alpha=.3)
        axes[0].legend(fontsize=7); fig.suptitle(short); fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"fidelity_vs_rank_{short}.png"), dpi=200); plt.close(fig)
        # (3) latency
        lat = geo[geo.model == model].groupby("method")[["emb_latency_ms", "model_latency_ms"]].mean().sort_values("model_latency_ms")
        ax = lat.plot.bar(figsize=(8, 3.5)); ax.set_ylabel("ms / batch (32×max_len)"); ax.set_title(f"latency — {short}")
        plt.tight_layout(); plt.savefig(os.path.join(fig_dir, f"latency_{short}.png"), dpi=200); plt.close()
    # (4) stability
    st_path = os.path.join(results_dir, "stability.csv")
    if os.path.exists(st_path):
        st = pd.read_csv(st_path); st["cfg"] = (st.model.astype(str).str.split("/").str[-1].str[:10] + " " if "model" in st else "") + st.method + "\n" + st.init + "/" + st.schedule
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        for ax, mtr in zip(axes, ["final_rec", "knn_overlap@10"]):
            if mtr not in st: continue
            labels, data = [], []
            for (cfg, lr), g in st.groupby(["cfg", "lr"]):
                v = g[mtr].dropna().values
                if len(v): labels.append(f"{cfg}\nlr={lr:g}"); data.append(v)
            ax.boxplot(data); ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, fontsize=6, rotation=90)
            ax.set_title(f"{mtr} across seeds"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "stability_boxplots.png"), dpi=200); plt.close(fig)
    # (5) training curves
    cpath = os.path.join(results_dir, "training_curves.json")
    if os.path.exists(cpath):
        curves = json.load(open(cpath)); fig, ax = plt.subplots(figsize=(7, 4))
        for k, v in curves.items():
            meth = k.split("|")[1]
            if v.get("rec"): ax.plot(v["step"], v["rec"], color=METHOD_STYLE.get(meth, ("k",))[0], alpha=.35, lw=.8)
        ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("normalised reconstruction MSE"); ax.grid(alpha=.3)
        ax.set_title("compressor training curves (colour = method)")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "training_curves.png"), dpi=200); plt.close(fig)
    return fig_dir

if globals().get("ALL_RESULTS_READY", True):
    T = run_stats(RESULTS_DIR)
    make_figures(RESULTS_DIR)
else:
    print("Statistics and figures are made once all four result files are present (run on Colab after merging).")

# %% Report tables (paste into the paper) --------------------------------------------------------
def _md(df):
    try: return df.to_markdown(index=False, floatfmt=".4g")
    except ImportError: return df.to_string(index=False)

def report(results_dir):
    lines = ["# Results summary\n", f"Mode: {MODE}\n"]
    sd = pd.read_csv(os.path.join(results_dir, "summary_downstream.csv"))
    sf = pd.read_csv(os.path.join(results_dir, "summary_fidelity.csv"))
    for (model, name), g in sd.groupby(["model", "dataset"]):
        metric = "spearman" if name == "stsb" else "acc"
        if f"{metric}_mean" not in g: continue
        t = g[["method", "rank", f"{metric}_mean", f"{metric}_std", "n"]].merge(
            sf[sf.model == model][["method", "rank", "bytes_mean", "knn_overlap@10_mean", "model_latency_ms_mean"]],
            on=["method", "rank"], how="left").sort_values(["rank", "bytes_mean"])
        lines.append(f"\n## {model} — {name} ({metric}, frozen-encoder probe)\n")
        lines.append(_md(t))
    p = os.path.join(results_dir, "summary_finetune.csv")
    if os.path.exists(p):
        lines.append("\n## Fixed-budget fine-tuning\n"); lines.append(_md(pd.read_csv(p)))
    p = os.path.join(results_dir, "summary_stability.csv")
    if os.path.exists(p):
        lines.append("\n## Stability (RQ3)\n"); lines.append(_md(pd.read_csv(p)))
    p = os.path.join(results_dir, "significance_tests.csv")
    if os.path.exists(p) and os.path.getsize(p) > 5:
        lines.append("\n## Significance (targets = %s; Holm-adjusted)\n" % ", ".join(CFG.get("test_targets", [])))
        lines.append(_md(pd.read_csv(p)))
    open(os.path.join(results_dir, "RESULTS.md"), "w").write("\n".join(lines))
    print("\n".join(lines[:60]))

if globals().get("ALL_RESULTS_READY", True):
    report(RESULTS_DIR)
print("All outputs in:", RESULTS_DIR)
