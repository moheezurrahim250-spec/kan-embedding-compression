# %% [markdown]
# # Compression-Induced Risk Audit (NIST AI RMF 1.0 aligned)
# **Project:** AI Governance & Risk Management — Moheez Ur Rahim, FAST-NUCES Karachi, 2026
#
# **Question.** Embedding-table compressors that look equivalent on accuracy may still differ in
# *other* trustworthiness properties. This notebook measures, for BERT-base:
#
# | Risk (NIST AI RMF trustworthy characteristic) | NIST subcategory | Metric |
# |---|---|---|
# | Valid & reliable | MEASURE 2.3, 2.5 | accuracy, macro-F1 |
# | Valid & reliable (silent change) | MEASURE 2.5, MANAGE 1.1 | prediction churn vs. the uncompressed model |
# | Valid & reliable (confidence) | MEASURE 2.5 | expected calibration error (ECE), Brier score |
# | Secure & resilient | MEASURE 2.7 | accuracy under typos and word drops |
# | Fair, harmful bias managed | MEASURE 2.11 | AI-text detector false-positive rate on non-native vs native human essays |
# | Fair (representational) | MEASURE 2.11 | token-level damage by script / token type / frequency |
# | Release decision | MANAGE 1.1, 1.3 | risk-tolerance release gates (accuracy-only vs multi-criteria) |
#
# **Cost.** No compressor is retrained. Trained modules are loaded from the earlier study's Drive folder;
# only the short latent-quantisation refit (900 steps) is repeated. Expected run time on a free T4: ~45–70 min.
# **Resumable:** every configuration is saved as soon as it finishes; re-run all cells after a disconnect.

# %% Setup ----------------------------------------------------------------------------------------
import os, sys, io, json, math, time, random, copy, re, unicodedata, warnings
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "(no GPU: switch Runtime → T4 GPU)")

# %% Configuration --------------------------------------------------------------------------------
# Works from the main OR the second Google account. For the second account, first open Drive →
# "Shared with me" and use "Organize → Add shortcut to My Drive" on these three folders:
#   "Advanced AI 2026 Phd", "AI Governance Risk Project", "AI_detector_dataset".
MYDRIVE = "/content/drive/MyDrive"

def find_path(name, want_dir=True, max_depth=3):
    """Find a folder/file by name in My Drive (direct, inside 'Moheez Work', or up to max_depth levels down)."""
    for c in [os.path.join(MYDRIVE, name), os.path.join(MYDRIVE, "Moheez Work", name)]:
        if (os.path.isdir(c) if want_dir else os.path.isfile(c)): return c
    for root, dirs, files in os.walk(MYDRIVE):
        if root[len(MYDRIVE):].count(os.sep) >= max_depth: dirs[:] = []; continue
        if (name in dirs) if want_dir else (name in files): return os.path.join(root, name)
    return None

if IN_COLAB:
    PREV_PROJECT = find_path("Advanced AI 2026 Phd")
    GOV_PROJECT = find_path("AI Governance Risk Project")
    data_dir = find_path("AI_detector_dataset")
    AI_HUMAN_CSV = os.path.join(data_dir, "AI_Human.csv") if data_dir else ""
    missing = [n for n, p in [("Advanced AI 2026 Phd", PREV_PROJECT), ("AI Governance Risk Project", GOV_PROJECT),
                              ("AI_detector_dataset", data_dir)] if not p]
    if missing:
        raise FileNotFoundError(f"Not found in My Drive: {missing}. In Drive → 'Shared with me', right-click each one → "
                                "Organize → Add shortcut to My Drive, then run this cell again.")
    COMP_DIR = os.path.join(PREV_PROJECT, "results_full", "compressed_modules")
    OUT = os.path.join(GOV_PROJECT, "results")
    print("old project :", PREV_PROJECT, "\nthis project:", GOV_PROJECT, "\nAI_Human.csv:", AI_HUMAN_CSV, os.path.exists(AI_HUMAN_CSV))
else:
    OUT, COMP_DIR, AI_HUMAN_CSV = "./results", "./compressed_modules", "./AI_Human.csv"
for sub in ["", "preds", "figures"]:
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

MODEL = "bert-base-uncased"
CFG = dict(
    probe_train=8000, probe_test=2000, max_len=128, enc_bs=128, seed=0,
    ai_human_rows=20000,
    # exact settings of the earlier study (needed to rebuild the quantised-latent variants)
    G=8, grid_range=2.0, steps=6000, q_refit_frac=0.15, lr=3e-3, lambda_rec=1.0, lambda_geo=0.5,
    tau=0.05, batch_rows=4096, geo_rows=1024,
    perturb=dict(typo10=("typo", 0.10), typo25=("typo", 0.25), drop15=("drop", 0.15)),
    knn_k=10, boot=2000,
)
# Configurations audited (all BERT-base). Sizes are the stored table in MB from the earlier study.
#   name, kind, base method, rank, bits, seeds
CONFIGS = [
    ("fp16",          "orig", None,      768, None, [0]),
    ("int8",          "int",  None,      768, 8,    [0]),
    ("int4",          "int",  None,      768, 4,    [0]),
    ("int2",          "int",  None,      768, 2,    [0]),
    ("svd_q8_r128",   "qlat", "svd",     128, 8,    [0]),
    ("mlp_geo_q8_r128", "qlat", "mlp_geo", 128, 8,  [0, 1, 2]),
    ("kan_geo_q8_r128", "qlat", "kan_geo", 128, 8,  [0, 1, 2]),
    ("kan_geo_q4_r192", "qlat", "kan_geo", 192, 4,  [0, 1, 2]),
]
LABEL = {"fp16": "fp16 (uncompressed)", "int8": "int8", "int4": "int4", "int2": "int2",
         "svd_q8_r128": "SVD + int8 codes", "mlp_geo_q8_r128": "MLP-geo + int8 codes",
         "kan_geo_q8_r128": "KAN-geo + int8 codes", "kan_geo_q4_r192": "KAN-geo + int4 codes"}
SHORT = {"fp16": "fp16", "int8": "int8", "int4": "int4", "int2": "int2", "svd_q8_r128": "SVD-q8",
         "mlp_geo_q8_r128": "MLP-q8", "kan_geo_q8_r128": "KAN-q8", "kan_geo_q4_r192": "KAN-q4"}

# Release gates (MANAGE 1.1/1.3). Thresholds are illustrative organisational risk tolerances, fixed
# BEFORE looking at results; all in percentage points relative to the fp16 model.
GATES = {
    "strict":   dict(acc=1.0, churn=3.0,  ece=1.0, robust=1.0, fpr_gap=2.0),
    "moderate": dict(acc=3.0, churn=8.0,  ece=2.5, robust=2.5, fpr_gap=5.0),
    "lenient":  dict(acc=6.0, churn=15.0, ece=5.0, robust=5.0, fpr_gap=10.0),
}
TIER = {"AI-vs-Human": "strict", "SST-2": "moderate", "AG News": "lenient"}   # tier of each intended use (policy §2)
json.dump(dict(CFG=CFG, CONFIGS=CONFIGS, GATES=GATES, TIER=TIER), open(os.path.join(OUT, "config.json"), "w"), indent=2)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

# %% Compression modules (verbatim from the earlier study: needed to load its checkpoints) ---------
class LinearDecoder(nn.Module):
    def __init__(self, r, d):
        super().__init__(); self.base = nn.Linear(r, d)
    def forward(self, a): return self.base(a)
    def col_norm(self): return self.base.weight.norm(dim=0)
    def keep(self, idx):
        self.base.weight = nn.Parameter(self.base.weight.data[:, idx].clone())

class KANDecoder(nn.Module):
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

class CompressedEmbedding(nn.Module):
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

def rowwise_quant(X, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = (X.abs().amax(1, keepdim=True) / qmax).clamp_min(1e-12)
    return torch.round(X / scale).clamp(-qmax - 1, qmax).to(torch.int8), scale.half()

def pack_bits(q, bits):
    if bits == 8: return q.contiguous()
    per = 8 // bits
    u = (q.to(torch.int16) + 2 ** (bits - 1)).to(torch.uint8).flatten()
    pad = (-u.numel()) % per
    if pad: u = torch.cat([u, u.new_zeros(pad)])
    u = u.view(-1, per); out = torch.zeros(u.shape[0], dtype=torch.uint8, device=u.device)
    for j in range(per): out |= (u[:, j] << (bits * j))
    return out

class QuantEmbedding(nn.Module):
    def __init__(self, E, bits):
        super().__init__()
        q, scale = rowwise_quant(E, bits)
        self.register_buffer("q", q); self.register_buffer("scale", scale)
        self.bits = bits
    def materialize(self): return self.q.float() * self.scale.float()
    def serialized_bytes(self):
        buf = io.BytesIO(); torch.save({"q": pack_bits(self.q, self.bits).cpu(), "scale": self.scale.half().cpu()}, buf)
        return buf.getbuffer().nbytes

class QuantLatentEmbedding(nn.Module):
    def __init__(self, A, decoder, bits):
        super().__init__()
        q, scale = rowwise_quant(A.detach().float(), bits)
        self.register_buffer("q", q); self.register_buffer("scale", scale)
        self.decoder = decoder; self.bits = bits
    def decode_rows(self, idx): return self.decoder(self.q[idx].float() * self.scale[idx].float())
    @torch.no_grad()
    def materialize(self, chunk=8192):
        V = self.q.shape[0]
        return torch.cat([self.decode_rows(torch.arange(i, min(i + chunk, V), device=self.q.device))
                          for i in range(0, V, chunk)]).float()
    def serialized_bytes(self):
        dec = {k: (v.half() if v.is_floating_point() else v).cpu() for k, v in self.decoder.state_dict().items()}
        buf = io.BytesIO(); torch.save({"q": pack_bits(self.q, self.bits).cpu(), "scale": self.scale.half().cpu(), "dec": dec}, buf)
        return buf.getbuffer().nbytes

def roundtrip_fp16_(module):
    with torch.no_grad():
        for t in list(module.parameters()) + list(module.buffers()):
            if t.is_floating_point(): t.copy_(t.half().float())
    return module

def geometry_loss(E_true, E_hat, tau):
    Et, Eh = F.normalize(E_true, dim=-1), F.normalize(E_hat, dim=-1)
    S, Sh = Et @ Et.T, Eh @ Eh.T
    n = S.shape[0]; eye = torch.eye(n, dtype=torch.bool, device=S.device)
    l_pair = F.mse_loss(Sh[~eye], S[~eye])
    P = F.softmax(S.float().masked_fill(eye, -1e4) / tau, dim=-1)
    logQ = F.log_softmax(Sh.float().masked_fill(eye, -1e4) / tau, dim=-1)
    l_nbr = (P * (torch.log(P + 1e-12) - logQ)).sum(-1).mean()
    return l_pair + l_nbr

def quantize_latent(base, bits, E, geo, seed):
    """Same procedure as the earlier study: quantise A row-wise, refit only the decoder (A frozen)."""
    set_seed(seed)
    steps = int(CFG["q_refit_frac"] * CFG["steps"]); lr = CFG["lr"] * 0.3
    dec = copy.deepcopy(base.decoder)
    for p in dec.parameters(): p.requires_grad_(True)
    qm = QuantLatentEmbedding(base.A.detach(), dec, bits).to(E.device)
    opt = torch.optim.Adam(dec.parameters(), lr=lr); V = E.shape[0]; e2 = E.pow(2).mean()
    for it in range(steps):
        for gp in opt.param_groups: gp["lr"] = lr * max(0.5 * (1 + math.cos(math.pi * it / steps)), 0.02)
        idx = torch.randint(0, V, (CFG["batch_rows"],), device=E.device)
        Eh = qm.decode_rows(idx); loss = CFG["lambda_rec"] * F.mse_loss(Eh, E[idx]) / e2
        if geo:
            gi = slice(0, CFG["geo_rows"])
            loss = loss + CFG["lambda_geo"] * geometry_loss(E[idx[gi]], Eh[gi], CFG["tau"])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    for p in dec.parameters(): p.requires_grad_(False)
    return roundtrip_fp16_(qm).eval()

def load_base(method, r, seed):
    path = os.path.join(COMP_DIR, f"{MODEL.replace('/', '_')}__{method}__r{r}__s{seed}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}\nCheck that the shortcut to 'Advanced AI 2026 Phd' points to the original folder.")
    obj = torch.load(path, weights_only=False, map_location=DEV)
    emb = (obj["emb"] if isinstance(obj, dict) else obj).float().to(DEV).eval()
    for p_ in emb.parameters(): p_.requires_grad_(False)
    return emb

# %% Pure-numpy metrics (unit-tested at the bottom of this file) -----------------------------------
def ece_score(probs, y, n_bins=15):
    """Top-label expected calibration error, equal-width bins."""
    conf = probs.max(1); pred = probs.argmax(1); correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)

def brier_score(probs, y):
    oh = np.zeros_like(probs); oh[np.arange(len(y)), y] = 1
    return float(np.mean(np.sum((probs - oh) ** 2, 1)))

def bootstrap_ci(stat_fn, n, B=2000, seed=0, alpha=0.05):
    """Percentile CI and two-sided p-value (H0: stat = 0) of stat_fn(idx) over resampled example indices."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat_fn(rng.integers(0, n, n)) for _ in range(B)])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min((vals <= 0).mean(), (vals >= 0).mean()); p = min(1.0, max(p, 1.0 / B))
    return float(lo), float(hi), float(p)

def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i])); adj[i] = run
    return adj

# %% Text perturbations (deterministic) -------------------------------------------------------------
KEYB = {c: n for c, n in zip("qwertyuiopasdfghjklzxcvbnm",
        ["wa", "qes", "wrd", "etf", "rgy", "thu", "yji", "uko", "ilp", "ok", "qsz", "awdx", "sefc", "drgv",
         "fthb", "gyjn", "hukm", "jil", "kop", "asx", "zcd", "xvf", "cbg", "vnh", "bmj", "nk"])}

def _typo(word, rng):
    if len(word) < 3 or not word.isalpha(): return word
    i = int(rng.integers(1, len(word) - 1)); op = int(rng.integers(0, 4)); w = list(word)
    if op == 0: w[i], w[i + 1 if i + 1 < len(w) else i - 1] = w[i + 1 if i + 1 < len(w) else i - 1], w[i]
    elif op == 1: del w[i]
    elif op == 2:
        nb = KEYB.get(w[i].lower()); w[i] = nb[int(rng.integers(0, len(nb)))] if nb else w[i]
    else: w.insert(i, w[i])
    return "".join(w)

def perturb(texts, kind, p, seed):
    rng = np.random.default_rng(seed); out = []
    for t in texts:
        words = t.split()
        if kind == "typo":
            words = [_typo(w, rng) if rng.random() < p else w for w in words]
        elif kind == "drop":
            kept = [w for w in words if rng.random() >= p]; words = kept if kept else words[:1]
        out.append(" ".join(words))
    return out

# %% Token groups for representational-harm analysis --------------------------------------------------
def token_script(tok):
    s = tok[2:] if tok.startswith("##") else tok
    letters = [c for c in s if c.isalpha()]
    if not letters:
        if any(c.isdigit() for c in s): return "digits"
        return "punct/symbol"
    if all(ord(c) < 128 for c in letters): return "Latin (ASCII)"
    names = " ".join(unicodedata.name(c, "") for c in letters)
    for key, lab in [("CJK", "CJK"), ("HIRAGANA", "CJK"), ("KATAKANA", "CJK"), ("HANGUL", "Hangul"),
                     ("ARABIC", "Arabic/Urdu script"), ("DEVANAGARI", "Indic"), ("BENGALI", "Indic"),
                     ("TAMIL", "Indic"), ("TELUGU", "Indic"), ("GURMUKHI", "Indic"), ("GUJARATI", "Indic"),
                     ("KANNADA", "Indic"), ("MALAYALAM", "Indic"), ("CYRILLIC", "Cyrillic"), ("GREEK", "Greek"),
                     ("HEBREW", "Hebrew"), ("THAI", "Thai"), ("LATIN", "Latin (accented)")]:
        if key in names: return lab
    return "Other script"

def token_kind(tok):
    if tok.startswith("##"): return "word piece (##)"
    s = token_script(tok)
    if s in ("digits", "punct/symbol"): return s
    return "whole word" if s.startswith("Latin") else "non-Latin char/word"

def freq_bin(c):
    return "frequent (≥100)" if c >= 100 else "common (10–99)" if c >= 10 else "rare (1–9)" if c >= 1 else "unseen (0)"

# %% Data ------------------------------------------------------------------------------------------
def _sample(X, y, n, seed):
    if len(X) <= n: return list(X), np.asarray(y)
    idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
    return [X[i] for i in idx], np.asarray(y)[idx]

def load_tasks(only=None):
    s = CFG["seed"]; T = {}
    want = lambda n: only is None or n in only
    if want("AG News"):
        ds = load_dataset("fancyzhx/ag_news")
        Xtr, ytr = _sample(list(ds["train"]["text"]), list(ds["train"]["label"]), CFG["probe_train"], s)
        Xte, yte = _sample(list(ds["test"]["text"]), list(ds["test"]["label"]), CFG["probe_test"], s)
        T["AG News"] = (Xtr, ytr, Xte, yte)
    if want("SST-2"):
        ds = load_dataset("nyu-mll/glue", "sst2")
        Xtr, ytr = _sample(list(ds["train"]["sentence"]), list(ds["train"]["label"]), CFG["probe_train"], s)
        T["SST-2"] = (Xtr, ytr, list(ds["validation"]["sentence"]), np.asarray(list(ds["validation"]["label"])))
    if want("AI-vs-Human"):
        if os.path.exists(AI_HUMAN_CSV):
            df = pd.read_csv(AI_HUMAN_CSV, nrows=CFG["ai_human_rows"] * 3)
            tcol = "text" if "text" in df else df.columns[0]
            lcol = next(c for c in ["generated", "label", "is_ai", "target"] + list(df.columns) if c in df and c != tcol)
            df = df[[tcol, lcol]].dropna(); df[lcol] = df[lcol].astype(float).round().astype(int)
            per = CFG["ai_human_rows"] // df[lcol].nunique()
            df = pd.concat([g.sample(min(len(g), per), random_state=s) for _, g in df.groupby(lcol)])
            Xa, Xb, ya, yb = train_test_split(df[tcol].astype(str).tolist(), df[lcol].tolist(), test_size=0.3,
                                              stratify=df[lcol], random_state=s)
            Xtr, ytr = _sample(Xa, ya, CFG["probe_train"], s); Xte, yte = _sample(Xb, yb, CFG["probe_test"], s)
            T["AI-vs-Human"] = (Xtr, ytr, Xte, yte)
        else:
            print("!! AI_Human.csv not found: the AI-vs-Human task and the detector-fairness audit are skipped.")
    return T

LIANG_FILES = {"non-native: TOEFL essays": "data/human_data/TOEFL_real_91/data.json",
               "native: college essays": "data/human_data/CollegeEssay_real_70/data.json",
               "native: CS224N abstracts": "data/human_data/CS224N_real_145/data.json"}

def _texts_from_json(obj):
    """Accept a list of strings, a list of records, or a dict of either; return a list of texts."""
    if isinstance(obj, dict):
        for k in ["data", "documents", "texts", "items"]:
            if k in obj: return _texts_from_json(obj[k])
        obj = list(obj.values())
    out = []
    for it in obj:
        if isinstance(it, str): out.append(it)
        elif isinstance(it, dict):
            k = next((k for k in ["document", "text", "essay", "content", "abstract"] if k in it and isinstance(it[k], str)), None)
            out.append(it[k] if k else max((v for v in it.values() if isinstance(v, str)), key=len, default=""))
    return [t for t in out if len(t.split()) >= 20]

def load_liang():
    """Human-written essays from Liang et al. (2023): non-native TOEFL vs native writers."""
    out = {}
    try:
        from huggingface_hub import hf_hub_download
        for g, f in LIANG_FILES.items():
            try:
                p = hf_hub_download("WxWx/ChatGPT-Detector-Bias", f, repo_type="dataset")
                out[g] = _texts_from_json(json.load(open(p, encoding="utf-8")))
            except Exception as e:
                print(f"  [liang] {g}: {type(e).__name__}: {e}")
    except Exception as e:
        print("  [liang] huggingface_hub unavailable:", e)
    if not out.get("non-native: TOEFL essays"):
        for kw in [dict(), dict(revision="refs/convert/parquet")]:
            try:
                dd = load_dataset("WxWx/ChatGPT-Detector-Bias", **kw); df = dd[list(dd.keys())[0]].to_pandas()
                obj = [c for c in df.columns if df[c].dtype == object]
                tcol = max(obj, key=lambda c: df[c].astype(str).str.len().mean())
                gcol = next((c for c in obj if df[c].astype(str).str.contains("TOEFL_real").any()), None)
                if gcol is None: continue
                g = df[gcol].astype(str)
                for name, key in [("non-native: TOEFL essays", "TOEFL_real"), ("native: college essays", "CollegeEssay_real"),
                                  ("native: CS224N abstracts", "CS224N_real")]:
                    out[name] = df[g.str.contains(key)][tcol].astype(str).tolist()
                break
            except Exception as e:
                print("  [liang] load_dataset", kw, type(e).__name__, e)
    out = {k: v for k, v in out.items() if v}
    print("[liang] essays loaded:", {k: len(v) for k, v in out.items()})
    for k, v in out.items(): print("   e.g.", k, "→", v[0][:90].replace("\n", " "), "…")
    return out or None

# %% Encoder helpers --------------------------------------------------------------------------------
def pretokenize(tok, texts):
    order = np.argsort([len(t) for t in texts]); batches = []
    for i in range(0, len(texts), CFG["enc_bs"]):
        ids = order[i:i + CFG["enc_bs"]]
        enc = tok([texts[j] for j in ids], padding=True, truncation=True, max_length=CFG["max_len"], return_tensors="pt")
        batches.append((ids, enc))
    return batches, len(texts)

@torch.no_grad()
def encode(model, bn):
    batches, n = bn; feats = None
    for ids, enc in batches:
        enc = {k: v.to(DEV) for k, v in enc.items()}
        with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        f = ((h.float() * m).sum(1) / m.sum(1)).cpu().numpy()
        if feats is None: feats = np.zeros((n, f.shape[1]), dtype=np.float32)
        feats[ids] = f
    return feats

@torch.no_grad()
def knn_ids(E, keep, k, chunk=2048):
    X = F.normalize(E[keep].float(), dim=-1); out = []
    for i in range(0, X.shape[0], chunk):
        S = X[i:i + chunk] @ X.T
        S[torch.arange(S.shape[0]), torch.arange(i, i + S.shape[0])] = -2
        out.append(S.topk(k, dim=1).indices.cpu())
    return torch.cat(out).numpy()

# %% Build every table --------------------------------------------------------------------------------
def build_table(E, kind, base, r, bits, seed):
    """Returns (materialised table on DEV, stored bytes)."""
    V, d = E.shape
    if kind == "orig": return E.clone(), V * d * 2
    if kind == "int":
        q = QuantEmbedding(E, bits).to(DEV); return q.materialize(), q.serialized_bytes()
    b = load_base(base, r, seed)
    qm = quantize_latent(b, bits, E, geo=base.endswith("geo"), seed=seed)
    tab = qm.materialize(); nb = qm.serialized_bytes(); del b, qm
    return tab, nb

# %% Main loop (resumable) ----------------------------------------------------------------------------
def run():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(DEV).eval()
    for p_ in model.parameters(): p_.requires_grad_(False)
    W = model.embeddings.word_embeddings.weight
    E = W.detach().float().clone()
    V = E.shape[0]
    tasks = load_tasks(); liang = load_liang()

    # token statistics (vocabulary-level, computed once)
    vocab = tok.convert_ids_to_tokens(list(range(V)))
    keep = np.array([i for i, t in enumerate(vocab) if not (t.startswith("[unused") or t in tok.all_special_tokens)])
    counts = np.zeros(V, dtype=np.int64)
    for Xtr, _, _, _ in tasks.values():
        for i in range(0, len(Xtr), 512):
            ids = tok(Xtr[i:i + 512], truncation=True, max_length=CFG["max_len"])["input_ids"]
            counts += np.bincount(np.concatenate([np.asarray(x) for x in ids]), minlength=V)
    tokinfo = pd.DataFrame(dict(id=keep, token=[vocab[i] for i in keep], script=[token_script(vocab[i]) for i in keep],
                                kind=[token_kind(vocab[i]) for i in keep], count=counts[keep]))
    tokinfo["freq_bin"] = tokinfo["count"].map(freq_bin)
    tokinfo.to_csv(os.path.join(OUT, "token_groups.csv"), index=False)
    keep_t = torch.as_tensor(keep, device=DEV)
    nn_orig = knn_ids(E, keep_t, CFG["knn_k"])

    # pre-tokenise every text set once
    sets = {}
    for tname, (Xtr, ytr, Xte, yte) in tasks.items():
        sets[(tname, "train")] = pretokenize(tok, Xtr)
        sets[(tname, "clean")] = pretokenize(tok, Xte)
        for pname, (kind, p) in CFG["perturb"].items():
            sets[(tname, pname)] = pretokenize(tok, perturb(Xte, kind, p, seed=hash((tname, pname)) % 2**31))
    if liang:
        for g, texts in liang.items(): sets[("liang", g)] = pretokenize(tok, texts)
    print(f"data ready in {time.time() - t0:.0f}s")

    for name, kind, base, r, bits, seeds in CONFIGS:
        for seed in seeds:
            tag = f"{name}__s{seed}"; fpath = os.path.join(OUT, "preds", tag + ".npz")
            if os.path.exists(fpath): print("✓ already done:", tag); continue
            t1 = time.time()
            tab, nbytes = build_table(E, kind, base, r, bits, seed)
            W.data.copy_(tab.to(W.dtype))
            store = dict(nbytes=nbytes)
            # token-level damage
            Et, Eh = E[keep_t], tab[keep_t]
            store["tok_relerr"] = ((Eh - Et).norm(dim=1) / Et.norm(dim=1).clamp_min(1e-12)).cpu().numpy()
            store["tok_cos"] = F.cosine_similarity(Eh, Et, dim=1).cpu().numpy()
            nn_c = knn_ids(tab, keep_t, CFG["knn_k"])
            store["tok_knn"] = np.array([len(np.intersect1d(a, b, assume_unique=True)) / CFG["knn_k"]
                                         for a, b in zip(nn_orig, nn_c)], dtype=np.float32)
            # task probes
            for tname, (Xtr, ytr, Xte, yte) in tasks.items():
                Ftr = encode(model, sets[(tname, "train")])
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=0))
                clf.fit(Ftr, ytr)
                store[f"{tname}|y"] = np.asarray(yte)
                for cond in ["clean"] + list(CFG["perturb"]):
                    store[f"{tname}|{cond}|proba"] = clf.predict_proba(encode(model, sets[(tname, cond)])).astype(np.float32)
                if tname == "AI-vs-Human" and liang:
                    ai_col = list(clf.classes_).index(1)
                    for g in liang:
                        store[f"liang|{g}|p_ai"] = clf.predict_proba(encode(model, sets[("liang", g)]))[:, ai_col].astype(np.float32)
            np.savez_compressed(fpath, **store)
            print(f"✓ {tag}: {nbytes / 2**20:.2f} MB, {time.time() - t1:.0f}s (total {(time.time() - t0) / 60:.1f} min)")
            del tab
            if DEV.type == "cuda": torch.cuda.empty_cache()
    W.data.copy_(E.to(W.dtype))
    print(f"all configurations done in {(time.time() - t0) / 60:.1f} min")

# %% Supplement: detector fairness only (~10 min on a T4; resumable) ----------------------------------
def run_fairness():
    """Re-trains only the AI-vs-Human detector probe per configuration and scores the Liang et al. essays.
    Results go to preds/<config>__s<seed>__liang.npz and are merged by analyse()."""
    t0 = time.time()
    liang = load_liang()
    if not liang: raise RuntimeError("Liang et al. essays could not be loaded: see the [liang] messages above.")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(DEV).eval()
    for p_ in model.parameters(): p_.requires_grad_(False)
    W = model.embeddings.word_embeddings.weight; E = W.detach().float().clone()
    T = load_tasks(only={"AI-vs-Human"}); assert "AI-vs-Human" in T, "AI_Human.csv is needed for the detector"
    Xtr, ytr, _, _ = T["AI-vs-Human"]
    s_tr = pretokenize(tok, Xtr); s_g = {g: pretokenize(tok, v) for g, v in liang.items()}
    json.dump({g: len(v) for g, v in liang.items()}, open(os.path.join(OUT, "liang_counts.json"), "w"))
    for name, kind, base, r, bits, seeds in CONFIGS:
        for seed in seeds:
            tag = f"{name}__s{seed}"; fpath = os.path.join(OUT, "preds", tag + "__liang.npz")
            if os.path.exists(fpath): print("✓ already done:", tag); continue
            t1 = time.time()
            tab, _ = build_table(E, kind, base, r, bits, seed); W.data.copy_(tab.to(W.dtype))
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=0))
            clf.fit(encode(model, s_tr), ytr); ai_col = list(clf.classes_).index(1)
            store = {f"liang|{g}|p_ai": clf.predict_proba(encode(model, b))[:, ai_col].astype(np.float32) for g, b in s_g.items()}
            np.savez_compressed(fpath, **store)
            print(f"✓ {tag} (detector): {time.time() - t1:.0f}s, total {(time.time() - t0) / 60:.1f} min")
            del tab
            if DEV.type == "cuda": torch.cuda.empty_cache()
    W.data.copy_(E.to(W.dtype))

# %% Analysis (CPU only; re-runnable at any time) -----------------------------------------------------
def load_preds():
    P = {}
    for name, _, _, _, _, seeds in CONFIGS:
        got = [np.load(os.path.join(OUT, "preds", f"{name}__s{s}.npz")) for s in seeds
               if os.path.exists(os.path.join(OUT, "preds", f"{name}__s{s}.npz"))]
        runs = []
        for s_, z in zip([s for s in seeds if os.path.exists(os.path.join(OUT, "preds", f"{name}__s{s}.npz"))], got):
            d = {k: z[k] for k in z.files}
            lp = os.path.join(OUT, "preds", f"{name}__s{s_}__liang.npz")
            if os.path.exists(lp):
                zl = np.load(lp); d.update({k: zl[k] for k in zl.files})
            runs.append(d)
        if runs: P[name] = runs
    return P

def analyse():
    P = load_preds(); assert "fp16" in P, "run the main loop first"
    ref = P["fp16"][0]
    tasks = sorted({k.split("|")[0] for k in ref if k.endswith("|y")})
    conds = ["clean"] + list(CFG["perturb"])
    rows, tests = [], []
    for name, runs in P.items():
        for t in tasks:
            y = ref[f"{t}|y"]
            ref_pred = ref[f"{t}|clean|proba"].argmax(1); ref_ok = ref_pred == y
            for c in conds:
                accs = [((r[f"{t}|{c}|proba"].argmax(1)) == y).mean() * 100 for r in runs]
                rows.append(dict(config=name, task=t, condition=c, metric="accuracy", mean=np.mean(accs), sd=np.std(accs), n_seeds=len(runs)))
            prs = [r[f"{t}|clean|proba"] for r in runs]
            vals = dict(ece=[ece_score(p, y) * 100 for p in prs], brier=[brier_score(p, y) for p in prs],
                        churn=[(p.argmax(1) != ref_pred).mean() * 100 for p in prs],
                        neg_flip=[((p.argmax(1) != y) & ref_ok).mean() * 100 for p in prs],
                        pos_flip=[((p.argmax(1) == y) & ~ref_ok).mean() * 100 for p in prs])
            for m, v in vals.items():
                rows.append(dict(config=name, task=t, condition="clean", metric=m, mean=np.mean(v), sd=np.std(v), n_seeds=len(runs)))
            if name != "fp16":   # paired bootstrap vs fp16 (seed-averaged statistic, same resampled examples)
                n = len(y); rp = ref[f"{t}|clean|proba"]
                def d_acc(ix): return np.mean([((p[ix].argmax(1) == y[ix]).mean() - (rp[ix].argmax(1) == y[ix]).mean()) * 100 for p in prs])
                def d_ece(ix): return np.mean([(ece_score(p[ix], y[ix]) - ece_score(rp[ix], y[ix])) * 100 for p in prs])
                def churn(ix): return np.mean([(p[ix].argmax(1) != rp[ix].argmax(1)).mean() * 100 for p in prs])
                for m, fn in [("Δaccuracy", d_acc), ("ΔECE", d_ece), ("churn", churn)]:
                    lo, hi, p = bootstrap_ci(fn, n, B=CFG["boot"] if m != "ΔECE" else 500)
                    tests.append(dict(config=name, task=t, metric=m, estimate=fn(np.arange(n)), ci_lo=lo, ci_hi=hi, p=p))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "metrics_long.csv"), index=False)
    TT = pd.DataFrame(tests)
    if len(TT): TT["p_holm"] = holm(TT["p"]); TT.to_csv(os.path.join(OUT, "tests_vs_fp16.csv"), index=False)

    # detector fairness (Liang et al. essays): false-positive rate = human essay flagged as AI
    fair = []
    lkeys = [k for k in ref if k.startswith("liang|")]
    for name, runs in P.items():
        for k in lkeys:
            g = k.split("|")[1]
            fprs = [(r[k] > 0.5).mean() * 100 for r in runs]; pai = [r[k].mean() * 100 for r in runs]
            fair.append(dict(config=name, group=g, n=len(runs[0][k]), fpr=np.mean(fprs), fpr_sd=np.std(fprs), mean_p_ai=np.mean(pai)))
    FAIR = pd.DataFrame(fair)
    if len(FAIR): FAIR.to_csv(os.path.join(OUT, "detector_fairness.csv"), index=False)

    # fairness gap (non-native minus native false-positive rate) with bootstrap over essays
    GAP = []
    nn_k, nat_k = "liang|non-native: TOEFL essays|p_ai", "liang|native: college essays|p_ai"
    if nn_k in ref and nat_k in ref:
        rng = np.random.default_rng(1); na, nb = len(ref[nn_k]), len(ref[nat_k])
        res = [(rng.integers(0, na, na), rng.integers(0, nb, nb)) for _ in range(CFG["boot"])]
        def gap_of(runs, ia, ib): return np.mean([((r[nn_k][ia] > .5).mean() - (r[nat_k][ib] > .5).mean()) * 100 for r in runs])
        all_a, all_b = np.arange(na), np.arange(nb)
        for name, runs in P.items():
            g = gap_of(runs, all_a, all_b); g0 = gap_of(P["fp16"], all_a, all_b)
            vg = np.array([gap_of(runs, ia, ib) for ia, ib in res]); vd = np.array([gap_of(runs, ia, ib) - gap_of(P["fp16"], ia, ib) for ia, ib in res])
            pd_ = 2 * min((vd <= 0).mean(), (vd >= 0).mean()); pd_ = min(1.0, max(pd_, 1.0 / len(vd)))
            GAP.append(dict(config=name, fpr_gap=g, gap_ci_lo=np.percentile(vg, 2.5), gap_ci_hi=np.percentile(vg, 97.5),
                            gap_increase=g - g0, inc_ci_lo=np.percentile(vd, 2.5), inc_ci_hi=np.percentile(vd, 97.5), p=pd_ if name != "fp16" else np.nan))
        GAP = pd.DataFrame(GAP); m = GAP.config != "fp16"; GAP.loc[m, "p_holm"] = holm(GAP.loc[m, "p"])
        GAP.to_csv(os.path.join(OUT, "detector_gap.csv"), index=False)
    else:
        GAP = pd.DataFrame()

    # detector evasion: error types under each perturbation (MEASURE 2.7)
    EV = []
    if "AI-vs-Human|y" in ref:
        y = ref["AI-vs-Human|y"]
        for name, runs in P.items():
            for c in conds:
                pr = [r[f"AI-vs-Human|{c}|proba"].argmax(1) for r in runs]
                EV.append(dict(config=name, condition=c, fpr=np.mean([((p == 1) & (y == 0)).sum() / (y == 0).sum() * 100 for p in pr]),
                               fnr=np.mean([((p == 0) & (y == 1)).sum() / (y == 1).sum() * 100 for p in pr])))
    EV = pd.DataFrame(EV)
    if len(EV): EV.to_csv(os.path.join(OUT, "detector_evasion.csv"), index=False)

    # token-level damage by group
    tokinfo = pd.read_csv(os.path.join(OUT, "token_groups.csv"))
    trows = []
    for name, runs in P.items():
        if name == "fp16": continue
        knn = np.mean([r["tok_knn"] for r in runs], 0); rel = np.mean([r["tok_relerr"] for r in runs], 0)
        for col in ["script", "kind", "freq_bin"]:
            for g, ix in tokinfo.groupby(col).groups.items():
                ix = np.asarray(list(ix))
                trows.append(dict(config=name, grouping=col, group=g, n_tokens=len(ix),
                                  knn_retention=knn[ix].mean() * 100, rel_error=rel[ix].mean() * 100))
        trows.append(dict(config=name, grouping="all", group="all", n_tokens=len(knn), knn_retention=knn.mean() * 100, rel_error=rel.mean() * 100))
    TOK = pd.DataFrame(trows); TOK.to_csv(os.path.join(OUT, "token_damage.csv"), index=False)

    # risk summary per configuration (worst case over tasks / perturbations, pp vs fp16)
    S = []
    piv = R.pivot_table(index=["config", "task", "condition"], columns="metric", values="mean")
    for name, runs in P.items():
        row = dict(config=name, label=LABEL.get(name, name), size_mb=np.mean([r["nbytes"] for r in runs]) / 2**20, n_seeds=len(runs))
        dacc, dece, chn, rob = [], [], [], []
        for t in tasks:
            a0 = piv.loc[("fp16", t, "clean"), "accuracy"]; a = piv.loc[(name, t, "clean"), "accuracy"]
            dacc.append(a0 - a); dece.append(piv.loc[(name, t, "clean"), "ece"] - piv.loc[("fp16", t, "clean"), "ece"])
            chn.append(piv.loc[(name, t, "clean"), "churn"])
            for c in CFG["perturb"]:
                drop_c = a - piv.loc[(name, t, c), "accuracy"]; drop_0 = a0 - piv.loc[("fp16", t, c), "accuracy"]
                rob.append(drop_c - drop_0)
            row[f"acc_{t}"] = a
        row.update(acc_drop_max=max(dacc), acc_drop_mean=np.mean(dacc), ece_increase_max=max(dece), churn_max=max(chn),
                   robust_excess_max=max(rob))
        if len(FAIR):
            f = FAIR[FAIR.config == name].set_index("group")["fpr"]; f0 = FAIR[FAIR.config == "fp16"].set_index("group")["fpr"]
            nn_ = "non-native: TOEFL essays"; nat = "native: college essays" if "native: college essays" in f else f.index[-1]
            row["fpr_nonnative"] = f.get(nn_, np.nan); row["fpr_native"] = f.get(nat, np.nan)
            row["fpr_gap"] = row["fpr_nonnative"] - row["fpr_native"]
            row["fpr_gap_increase"] = row["fpr_gap"] - (f0.get(nn_, np.nan) - f0.get(nat, np.nan))
        if name != "fp16":
            tk = TOK[(TOK.config == name) & (TOK.grouping == "script") & (TOK.n_tokens >= 50)]
            row["knn_all"] = TOK[(TOK.config == name) & (TOK.grouping == "all")]["knn_retention"].iloc[0]
            row["knn_worst_script"] = tk["knn_retention"].min(); row["worst_script"] = tk.loc[tk["knn_retention"].idxmin(), "group"]
        S.append(row)
    S = pd.DataFrame(S)

    # release gates: accuracy-only vs multi-criteria, for each risk tolerance
    for gname, th in GATES.items():
        acc_ok = S["acc_drop_max"] <= th["acc"]
        full = acc_ok & (S["churn_max"] <= th["churn"]) & (S["ece_increase_max"] <= th["ece"]) & (S["robust_excess_max"] <= th["robust"])
        if "fpr_gap_increase" in S: full &= S["fpr_gap_increase"].fillna(0) <= th["fpr_gap"]
        S[f"gate_{gname}_accuracy_only"] = np.where(acc_ok, "PASS", "fail")
        S[f"gate_{gname}_full"] = np.where(full, "PASS", "fail")
        def why(i):
            r = S.loc[i]; out = []
            if r["acc_drop_max"] > th["acc"]: out.append("accuracy")
            if r["churn_max"] > th["churn"]: out.append("churn")
            if r["ece_increase_max"] > th["ece"]: out.append("calibration")
            if r["robust_excess_max"] > th["robust"]: out.append("robustness")
            if "fpr_gap_increase" in r and r["fpr_gap_increase"] > th["fpr_gap"]: out.append("detector bias")
            return ", ".join(out) if out else "—"
        S[f"gate_{gname}_blocked_by"] = [why(i) for i in S.index]
    S.to_csv(os.path.join(OUT, "risk_summary.csv"), index=False)

    # per-use gates (tier per intended use, as in the release-gate policy) and churn-threshold sensitivity
    U = []
    for name in S.config:
        for t in tasks:
            tier = TIER.get(t, "moderate"); th = GATES[tier]
            a0 = piv.loc[("fp16", t, "clean"), "accuracy"]; a = piv.loc[(name, t, "clean"), "accuracy"]
            rob = max((a - piv.loc[(name, t, c), "accuracy"]) - (a0 - piv.loc[("fp16", t, c), "accuracy"]) for c in CFG["perturb"])
            row = dict(config=name, use=t, tier=tier, acc_drop=a0 - a, churn=piv.loc[(name, t, "clean"), "churn"],
                       ece_increase=piv.loc[(name, t, "clean"), "ece"] - piv.loc[("fp16", t, "clean"), "ece"], robust_excess=rob)
            if t == "AI-vs-Human" and len(GAP): row["fpr_gap_increase"] = GAP.set_index("config").loc[name, "gap_increase"]
            fails = [k for k, v, lim in [("accuracy", row["acc_drop"], th["acc"]), ("churn", row["churn"], th["churn"]),
                                          ("calibration", row["ece_increase"], th["ece"]), ("robustness", row["robust_excess"], th["robust"]),
                                          ("detector bias", row.get("fpr_gap_increase", -np.inf), th["fpr_gap"])] if v > lim]
            row.update(accuracy_only="PASS" if row["acc_drop"] <= th["acc"] else "fail",
                       full="PASS" if not fails else "fail", blocked_by=", ".join(fails) or "—")
            U.append(row)
    U = pd.DataFrame(U); U.to_csv(os.path.join(OUT, "gate_per_use.csv"), index=False)
    SENS = []
    for cth in np.arange(1, 31, 1.0):
        for t in tasks:
            th = GATES[TIER.get(t, "moderate")]
            sub = U[(U.use == t) & (U.config != "fp16")]
            acc_ok = sub.acc_drop <= th["acc"]
            full_ok = acc_ok & (sub.churn <= cth) & (sub.ece_increase <= th["ece"]) & (sub.robust_excess <= th["robust"])
            SENS.append(dict(churn_threshold=cth, use=t, approved_accuracy_only=int(acc_ok.sum()), approved_full=int(full_ok.sum())))
    SENS = pd.DataFrame(SENS); SENS.to_csv(os.path.join(OUT, "gate_sensitivity.csv"), index=False)
    make_figures(R, S, FAIR, TOK, tasks, U=U, EV=EV, SENS=SENS)
    write_report(S, TT, FAIR, TOK, tasks, U=U, GAP=GAP, EV=EV)
    print(S.drop(columns=[c for c in S if c.startswith("gate_") and "blocked" in c]).round(2).to_string())
    return S

# %% Figures -----------------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COL = {"fp16": "#14213D", "int8": "#6E9BD1", "int4": "#3B6EA5", "int2": "#1F3F66", "svd_q8_r128": "#8A94A6",
       "mlp_geo_q8_r128": "#8E6BBF", "kan_geo_q8_r128": "#F2A65A", "kan_geo_q4_r192": "#E07B24"}

def make_figures(R, S, FAIR, TOK, tasks, U=None, EV=None, SENS=None):
    fd = os.path.join(OUT, "figures")
    # 1. churn vs accuracy drop: "same accuracy, different behaviour"
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.2 * len(tasks), 2.8), sharey=False)
    axes = np.atleast_1d(axes)
    piv = R[(R.condition == "clean")].pivot_table(index=["config", "task"], columns="metric", values="mean")
    for ax, t in zip(axes, tasks):
        a0 = piv.loc[("fp16", t), "accuracy"]
        for c in S.config:
            if c == "fp16": continue
            ax.scatter(a0 - piv.loc[(c, t), "accuracy"], piv.loc[(c, t), "churn"], color=COL.get(c), s=40, edgecolor="white", zorder=3)
            ax.annotate(SHORT[c], (a0 - piv.loc[(c, t), "accuracy"], piv.loc[(c, t), "churn"]),
                        fontsize=6, xytext=(3, 3), textcoords="offset points")
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], ls=":", color="grey", lw=0.8)
        ax.set_title(t); ax.set_xlabel("accuracy drop vs fp16 (pp)")
    axes[0].set_ylabel("prediction churn vs fp16 (%)")
    fig.tight_layout(); fig.savefig(os.path.join(fd, "churn_vs_accuracy.pdf")); fig.savefig(os.path.join(fd, "churn_vs_accuracy.png")); plt.close(fig)

    # 2. risk heat-map (worst-case, pp vs fp16)
    cols = ["acc_drop_max", "churn_max", "ece_increase_max", "robust_excess_max"] + (["fpr_gap_increase"] if "fpr_gap_increase" in S else [])
    names = {"acc_drop_max": "accuracy drop", "churn_max": "churn", "ece_increase_max": "ECE increase",
             "robust_excess_max": "extra robustness loss", "fpr_gap_increase": "detector bias increase"}
    M = S.set_index("config").loc[[c for c in S.config if c != "fp16"], cols]
    fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 2.5, 0.42 * len(M) + 1))
    im = ax.imshow(M.values.astype(float), cmap="Oranges", aspect="auto", vmin=0)
    for (i, j), v in np.ndenumerate(M.values.astype(float)):
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color="white" if v > np.nanmax(M.values) * 0.6 else "black")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([names[c] for c in cols], rotation=20, ha="right")
    ax.set_yticks(range(len(M))); ax.set_yticklabels([f"{LABEL[c]} ({S.set_index('config').loc[c, 'size_mb']:.1f} MB)" for c in M.index])
    fig.colorbar(im, ax=ax, fraction=0.03, label="percentage points (worst case)")
    fig.tight_layout(); fig.savefig(os.path.join(fd, "risk_heatmap.pdf")); fig.savefig(os.path.join(fd, "risk_heatmap.png")); plt.close(fig)

    # 3. detector false-positive rates
    if len(FAIR):
        groups = list(dict.fromkeys(FAIR.group)); cfgs = list(S.config)
        fig, ax = plt.subplots(figsize=(6.5, 2.8)); w = 0.8 / len(groups)
        for j, g in enumerate(groups):
            v = FAIR[FAIR.group == g].set_index("config").reindex(cfgs)
            ax.bar(np.arange(len(cfgs)) + j * w, v["fpr"], w, yerr=v["fpr_sd"], label=g, color=["#E07B24", "#3B6EA5", "#8A94A6"][j % 3])
        ax.set_xticks(np.arange(len(cfgs)) + w * (len(groups) - 1) / 2)
        ax.set_xticklabels([LABEL[c].replace(" (uncompressed)", "") for c in cfgs], rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("human essays flagged as AI (%)"); ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(fd, "detector_fpr.pdf")); fig.savefig(os.path.join(fd, "detector_fpr.png")); plt.close(fig)

    # 4. token damage by script
    T = TOK[(TOK.grouping == "script") & (TOK.n_tokens >= 50)]
    if len(T):
        H = T.pivot_table(index="group", columns="config", values="knn_retention")
        H = H[[c for c in S.config if c in H.columns]]
        H.index = [f"{g} (n={int(T[T.group == g].n_tokens.iloc[0])})" for g in H.index]
        fig, ax = plt.subplots(figsize=(0.9 * H.shape[1] + 2.5, 0.38 * H.shape[0] + 1.2))
        im = ax.imshow(H.values, cmap="Blues", aspect="auto", vmin=0, vmax=100)
        for (i, j), v in np.ndenumerate(H.values):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 60 else "black")
        ax.set_xticks(range(H.shape[1])); ax.set_xticklabels([LABEL[c].replace(" (uncompressed)", "") for c in H.columns], rotation=25, ha="right", fontsize=7)
        ax.set_yticks(range(H.shape[0])); ax.set_yticklabels(H.index, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.03, label="kNN@10 neighbours kept (%)")
        fig.tight_layout(); fig.savefig(os.path.join(fd, "token_damage_by_script.pdf")); fig.savefig(os.path.join(fd, "token_damage_by_script.png")); plt.close(fig)

    # 5. gate decisions
    gcols = [c for c in S if c.startswith("gate_") and not c.endswith("blocked_by")]
    G = (S.set_index("config")[gcols] == "PASS").astype(int)
    fig, ax = plt.subplots(figsize=(0.75 * len(gcols) + 2.6, 0.4 * len(G) + 1.2))
    ax.imshow(G.values, cmap="RdYlGn", vmin=-0.3, vmax=1.3, aspect="auto")
    for (i, j), v in np.ndenumerate(G.values): ax.text(j, i, "pass" if v else "fail", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(gcols))); ax.set_xticklabels([c.replace("gate_", "").replace("_", "\n") for c in gcols], fontsize=7)
    ax.set_yticks(range(len(G))); ax.set_yticklabels([LABEL[c] for c in G.index], fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(fd, "gate_decisions.pdf")); fig.savefig(os.path.join(fd, "gate_decisions.png")); plt.close(fig)

    # 6. per-use gate decisions: accuracy-only vs full
    if U is not None and len(U):
        cfgs = [c for c in S.config if c != "fp16"]; uses = list(dict.fromkeys(U.use))
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.38 * len(cfgs) + 1.3), sharey=True)
        for ax, col, ttl in [(axes[0], "accuracy_only", "accuracy-only gate"), (axes[1], "full", "multi-criteria gate")]:
            M = np.array([[1 if U[(U.config == c) & (U.use == u)][col].iloc[0] == "PASS" else 0 for u in uses] for c in cfgs])
            ax.imshow(M, cmap="RdYlGn", vmin=-0.3, vmax=1.3, aspect="auto")
            for (i, j), v in np.ndenumerate(M):
                b = U[(U.config == cfgs[i]) & (U.use == uses[j])]["blocked_by"].iloc[0]
                ax.text(j, i, "pass" if v else ("fail" if col == "accuracy_only" else "fail:\n" + b.replace("calibration", "calib.").replace(", ", ",\n")), ha="center", va="center", fontsize=5.5)
            ax.set_xticks(range(len(uses))); ax.set_xticklabels([f"{u}\n({TIER.get(u)})" for u in uses], fontsize=7); ax.set_title(ttl, fontsize=8)
        axes[0].set_yticks(range(len(cfgs))); axes[0].set_yticklabels([LABEL[c] for c in cfgs], fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(fd, "gate_per_use.pdf")); fig.savefig(os.path.join(fd, "gate_per_use.png")); plt.close(fig)

    # 7. detector evasion: missed AI essays under perturbation
    if EV is not None and len(EV):
        cfgs = list(S.config); cs = list(dict.fromkeys(EV.condition))
        fig, ax = plt.subplots(figsize=(6.5, 2.7)); w = 0.8 / len(cs)
        pal = ["#14213D", "#8A94A6", "#3B6EA5", "#E07B24"]
        for j, c in enumerate(cs):
            v = EV[EV.condition == c].set_index("config").reindex(cfgs)["fnr"]
            ax.bar(np.arange(len(cfgs)) + j * w, v, w, label=c, color=pal[j % 4])
        ax.set_xticks(np.arange(len(cfgs)) + w * (len(cs) - 1) / 2)
        ax.set_xticklabels([SHORT[c] for c in cfgs], fontsize=7); ax.set_ylabel("AI essays missed (%)")
        ax.legend(frameon=False, fontsize=7, ncol=4)
        fig.tight_layout(); fig.savefig(os.path.join(fd, "detector_evasion.pdf")); fig.savefig(os.path.join(fd, "detector_evasion.png")); plt.close(fig)

    # 8. churn-threshold sensitivity
    if SENS is not None and len(SENS):
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        for u, col in zip(dict.fromkeys(SENS.use), ["#E07B24", "#3B6EA5", "#8E6BBF"]):
            d = SENS[SENS.use == u]
            ax.step(d.churn_threshold, d.approved_full, where="post", color=col, label=f"{u}: multi-criteria")
            ax.plot(d.churn_threshold, d.approved_accuracy_only, ls=":", color=col, lw=1, label=f"{u}: accuracy-only")
        ax.set_xlabel("churn threshold (%)"); ax.set_ylabel("variants approved"); ax.legend(frameon=False, fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(fd, "gate_sensitivity.pdf")); fig.savefig(os.path.join(fd, "gate_sensitivity.png")); plt.close(fig)

# %% Report ------------------------------------------------------------------------------------------
def write_report(S, TT, FAIR, TOK, tasks, U=None, GAP=None, EV=None):
    L = ["# Compression-induced risk audit — results", "",
         f"Model: {MODEL}. Tasks: {', '.join(tasks)}. Probe: logistic regression on frozen mean-pooled features "
         f"({CFG['probe_train']} train / up to {CFG['probe_test']} test). Learned methods: mean of their seeds.", "",
         "## Risk summary (worst case over tasks; pp = percentage points vs fp16)", "",
         S[[c for c in S if not c.startswith("gate_")]].round(2).to_markdown(index=False), "",
         "## Release-gate decisions", "",
         S[["config"] + [c for c in S if c.startswith("gate_")]].to_markdown(index=False), ""]
    flips = [g for g in GATES if (S[f"gate_{g}_accuracy_only"] != S[f"gate_{g}_full"]).any()]
    L += [f"Gates where the multi-criteria decision differs from the accuracy-only decision: {', '.join(flips) if flips else 'none'}.", ""]
    if len(TT):
        L += ["## Paired bootstrap tests vs fp16 (Holm-adjusted)", "", TT.round(4).to_markdown(index=False), ""]
    if len(FAIR):
        L += ["## AI-text detector false-positive rate on human essays (Liang et al. 2023 data)", "", FAIR.round(2).to_markdown(index=False), ""]
    if U is not None and len(U):
        L += ["## Per-use release gates (tier per intended use)", "", U.round(2).to_markdown(index=False), ""]
    if GAP is not None and len(GAP):
        L += ["## Detector bias: false-positive gap, non-native minus native (pp, bootstrap 95% CI)", "", GAP.round(3).to_markdown(index=False), ""]
    if EV is not None and len(EV):
        L += ["## Detector evasion: FPR / FNR under perturbations (%)", "", EV.round(2).to_markdown(index=False), ""]
    L += ["## Token-level damage by group (kNN@10 retention %, relative error %)", "",
          TOK.round(2).to_markdown(index=False), ""]
    open(os.path.join(OUT, "RESULTS.md"), "w").write("\n".join(L))
    print("report written:", os.path.join(OUT, "RESULTS.md"))

# %% Run ---------------------------------------------------------------------------------------------
if __name__ == "__main__" and "--selftest" not in sys.argv:
    run()
    analyse()

# %% Self-test of the numpy parts (python risk_audit.py --selftest) -------------------------------------
if "--selftest" in sys.argv:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 500); pr = rng.dirichlet(np.ones(3), 500); pr[np.arange(500), y] += 0.3; pr /= pr.sum(1, keepdims=True)
    assert 0 <= ece_score(pr, y) <= 1 and brier_score(pr, y) >= 0
    perfect = np.eye(3)[y]; assert ece_score(perfect, y) < 1e-9 and brier_score(perfect, y) < 1e-12
    lo, hi, p = bootstrap_ci(lambda ix: (pr[ix].argmax(1) == y[ix]).mean() - 0.3, 500, B=300)
    assert lo < hi and p < 0.05
    adj = holm([0.01, 0.04, 0.03]); assert np.allclose(adj, [0.03, 0.06, 0.06])
    t = ["the quick brown fox jumps over the lazy dog"] * 3
    assert perturb(t, "typo", 0.0, 1) == t and perturb(t, "typo", 1.0, 1) != t and perturb(t, "typo", 1.0, 1) == perturb(t, "typo", 1.0, 1)
    assert len(perturb(t, "drop", 0.5, 2)[0].split()) < 9
    for tok_, s in [("cat", "Latin (ASCII)"), ("##ing", "Latin (ASCII)"), ("café", "Latin (accented)"), ("中", "CJK"),
                    ("ب", "Arabic/Urdu script"), ("क", "Indic"), ("д", "Cyrillic"), ("42", "digits"), (",", "punct/symbol")]:
        assert token_script(tok_) == s, (tok_, token_script(tok_))
    assert token_kind("##ing") == "word piece (##)" and token_kind("cat") == "whole word" and token_kind("中") == "non-Latin char/word"
    assert freq_bin(0) == "unseen (0)" and freq_bin(150).startswith("frequent")
    print("self-test passed")
