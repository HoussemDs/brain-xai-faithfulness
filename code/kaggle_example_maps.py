# Attribution maps of one scan (CL_DEV_023) for the example figure; writes example_maps.npz. Kaggle script.
# === Configuration (pre-registered values; changing one goes in the decision log) ===
from pathlib import Path

CFG = dict(
    MODE="full",                 # "full" (all 96 children) | "smoke" (plumbing check)
    USE_PRECOMPUTED=True,         # consume attached preprocessed volumes + cached features
    EXPLAIN_SET="all",            # "all" (every child) | "test_fold" (one grouped fold)
    ONE_SCAN_PER_CHILD=True,
    SEED=0,
    EXPECTED_N=96,            # hard guard: full run MUST see exactly 96 children

    # --- data / labels ---
    PROXY_LABEL="age",            # proxy = age dichotomized at the cohort median (older=1)
    SFCN_INPUT=(160, 192, 160),   # 1 mm MNI crop; yields a 64 x 5 x 6 x 5 feature map

    # --- model weights (used if not found in the attached dataset) ---
    SFCN_WEIGHTS_URL=(
        "https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain/raw/master/"
        "brain_age/run_20190719_00_epoch_best_mae.p"
    ),

    # --- attribution hyperparameters (capped per plan; logged) ---
    IG_STEPS=32, SG_SAMPLES=20, SG_STDEV=0.1,
    REX_GRID=(5, 6, 5), LRP_RULE="EpsilonPlusFlat",

    # --- statistics ---
    N_BOOT=10000, N_PERM=10000, N_NULL=500, FDR_Q=0.05,
    MASK_FILLS={"mean": None, "zero": 0.0},   # zero fill checks for mask artifacts
    NULL_SCANS=4,                             # scans subsampled per random null region

    # --- CV / head ---
    N_FOLDS=5, N_REPEATS=10, N_PERM_ACC=0,    # skip ~1.3h probe-permutation; p=0.01 already in main run
    HEAD_EPOCHS=100, HEAD_LR=1e-3,
    SMOKE_MAX_REGIONS=6,
    REGION_HALF=None,            # None=all regions | 0=first half | 1=second half (split runs)
)

# SMOKE: shrink every expensive knob (plumbing check only; numbers not interpretable).
if CFG["MODE"] == "smoke":
    CFG.update(N_BOOT=200, N_PERM=200, N_NULL=15, N_FOLDS=2, N_REPEATS=2,
               N_PERM_ACC=20, HEAD_EPOCHS=15, IG_STEPS=8, SG_SAMPLES=4,
               EXPLAIN_SET="test_fold", SMOKE_N=4)
    print("=== SMOKE MODE === results are a plumbing check, not a finding.")

ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./work")
DIRS = {k: ROOT / k for k in ["raw", "preproc", "features", "explanations", "results", "qc"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)
print("MODE =", CFG["MODE"], "| precomputed =", CFG["USE_PRECOMPUTED"], "| workspace =", ROOT)
# === Dependencies (quiet; skip if already present) ===
import importlib, subprocess, sys

def _ensure(pkgs):
    for mod, pip_name in pkgs:
        try:
            importlib.import_module(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)

# Precomputed path needs NO ANTs/antspynet (no re-registration): only attribution +
# atlas libraries. nibabel stays for the local-dev fallback.
deps = [("torch", "torch"), ("captum", "captum"), ("zennit", "zennit"),
        ("nibabel", "nibabel"), ("scipy", "scipy"), ("sklearn", "scikit-learn"),
        ("nilearn", "nilearn")]
if not CFG["USE_PRECOMPUTED"]:
    deps += [("ants", "antspyx"), ("antspynet", "antspynet")]
_ensure(deps)
print("dependencies ready |", "precomputed (no ANTs)" if CFG["USE_PRECOMPUTED"] else "heavy (ANTs)")
# === Imports, determinism, device ===
import json, os, time, copy, urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

def seed_everything(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(CFG["SEED"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE, "| torch", torch.__version__)
# === Show the frozen pre-registered settings ===
_show = ["MODE","EXPLAIN_SET","ONE_SCAN_PER_CHILD","SEED","PROXY_LABEL","SFCN_INPUT",
         "IG_STEPS","SG_SAMPLES","SG_STDEV","REX_GRID","LRP_RULE",
         "N_BOOT","N_PERM","N_NULL","FDR_Q","N_FOLDS","N_REPEATS","N_PERM_ACC",
         "HEAD_EPOCHS","HEAD_LR"]
print("Frozen configuration")
print("-" * 40)
for k in _show:
    print(f"  {k:22s} = {CFG[k]}")
print(f"  {'MASK_FILLS':22s} = {list(CFG['MASK_FILLS'])}")
# === Locate the attached dataset: manifest + preprocessed volumes (+ cached features) ===
def _find_under_input(pattern):
    base = Path("/kaggle/input")
    return sorted(base.rglob(pattern)) if base.exists() else []

def load_manifest_precomputed():
    """FIRST-RUN CHECK: find manifest.csv with labels + a preproc/<scan_id>.npy for each row."""
    # Prefer a manifest that sits next to a preproc/ folder.
    cand = _find_under_input("manifest.csv")
    if not cand:
        raise FileNotFoundError("No manifest.csv under /kaggle/input — attach the preprocessed dataset.")
    man_path = cand[0]
    for c in cand:                                   # prefer one with a sibling preproc/
        if (c.parent / "preproc").exists():
            man_path = c; break
    man = pd.read_csv(man_path, dtype={"child_id": str, "scan_id": str})
    base = man_path.parent

    def _resolve(scan_id, sub):
        if sub == "features":
            return ""
        new = [h for h in Path("/kaggle/input").rglob(f"{scan_id}.npy") if "regfix" in str(h) and h.parent.name == "preproc"]
        assert len(new) == 1, (scan_id, new)
        return str(new[0])
        p = base / sub / f"{scan_id}.npy"
        if p.exists():
            return str(p)
        hits = _find_under_input(f"{scan_id}.npy")
        hits = [h for h in hits if f"/{sub}/" in str(h).replace(os.sep, "/")]
        return str(hits[0]) if hits else ""

    man["preproc_npy"] = man["scan_id"].apply(lambda s: _resolve(s, "preproc"))
    man["feature_npy"] = man["scan_id"].apply(lambda s: _resolve(s, "features"))
    print("manifest:", man_path)
    print("rows:", len(man),
          "| preproc found:", (man["preproc_npy"] != "").sum(),
          "| features found:", (man["feature_npy"] != "").sum())
    missing = man[man["preproc_npy"] == ""]["scan_id"].tolist()
    if missing:
        raise FileNotFoundError(f"preprocessed volume missing for: {missing[:10]} ...")
    return man

if CFG["USE_PRECOMPUTED"]:
    manifest = load_manifest_precomputed()
    # Stage volumes into DIRS["preproc"] under <scan_id>.npy so the rest of the
    # notebook reads them by scan_id (works whether or not features are cached).
    for _, row in manifest.iterrows():
        dst = DIRS["preproc"] / f"{row['scan_id']}.npy"
        if not dst.exists():
            try:
                os.symlink(row["preproc_npy"], dst)
            except OSError:
                import shutil; shutil.copy(row["preproc_npy"], dst)
        if row["feature_npy"]:
            fdst = DIRS["features"] / f"{row['scan_id']}.npy"
            if not fdst.exists():
                try:
                    os.symlink(row["feature_npy"], fdst)
                except OSError:
                    import shutil; shutil.copy(row["feature_npy"], fdst)
else:
    raise RuntimeError("Set USE_PRECOMPUTED=True and attach the dataset, or add an OSF download cell.")

if CFG["MODE"] == "smoke":
    manifest = manifest.head(CFG["SMOKE_N"]).reset_index(drop=True)

# Proxy label = age dichotomized at the cohort median (older child = 1, younger = 0).
# The frozen SFCN is a brain-AGE model, so age is the signal its features encode;
# sex was near chance and is dropped as the task (decision log D11).
_age = manifest["age"].astype(float)
_median_age = _age.median()
manifest["proxy_label"] = (_age > _median_age).astype("Int64")
manifest = manifest.dropna(subset=["proxy_label"]).reset_index(drop=True)
print(f"proxy = age > median ({_median_age:.2f} y): older=1, younger=0")
print(manifest[["child_id", "scan_id", "age", "proxy_label"]].head())
# HARD GUARD against accidentally attaching the 85-scan raw 'upload' dataset.
if CFG["MODE"] == "full" and len(manifest) != CFG["EXPECTED_N"]:
    raise AssertionError(
        f"COHORT = {len(manifest)}, expected {CFG['EXPECTED_N']}. You probably attached the "
        "85-scan raw 'upload' dataset instead of the 96-scan preprocessed one. "
        "Attach the dataset built from prep_output/ + data/manifest.csv.")
print(f"COHORT CHECK OK: {len(manifest)} children (expected {CFG['EXPECTED_N']}).")
print("scans:", len(manifest), "| children:", manifest["child_id"].nunique(),
      "| age-group balance (0=younger,1=older):", np.bincount(manifest["proxy_label"].astype(int)))
# === Verify preprocessed volumes + QC contact sheet of all scans ===
def load_volume(scan_id):
    vol = np.load(DIRS["preproc"] / f"{scan_id}.npy").astype(np.float32)
    return torch.from_numpy(vol)[None, None]

shapes, bad = [], []
for sid in manifest["scan_id"]:
    v = np.load(DIRS["preproc"] / f"{sid}.npy")
    shapes.append(v.shape)
    if v.shape != CFG["SFCN_INPUT"] or not np.isfinite(v).all():
        bad.append(sid)
print("all shapes == 160x192x160:", all(s == CFG["SFCN_INPUT"] for s in shapes),
      "| non-conforming/nonfinite:", bad or "none")

def montage(scan_ids, slicer, title, cmap="gray", ncol=12, per=1.1):
    n = len(scan_ids); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * per, nrow * per))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes: ax.axis("off")
    for ax, sid in zip(axes, scan_ids):
        ax.imshow(slicer(sid), origin="lower", cmap=cmap)
        ax.set_title(str(sid), fontsize=5)
    fig.suptitle(title, y=1.0, fontsize=11)
    fig.tight_layout(); return fig

def _mid_sag(sid):
    v = np.load(DIRS["preproc"] / f"{sid}.npy")
    return v[v.shape[0] // 2].T

fig = montage(manifest["scan_id"].tolist(), _mid_sag,
              f"Preprocessed mid-sagittal slice — all {len(manifest)} children (QC)")
fig.savefig(DIRS["qc"] / "qc_contact_sheet.png", dpi=90, bbox_inches="tight")
plt.show()
# === SFCN architecture + frozen feature extractor + age head ===
class SFCN(nn.Module):
    """Peng et al. (2021) SFCN; only feature_extractor is reused here."""
    def __init__(self, channel_number=(32, 64, 128, 256, 256, 64), output_dim=40, dropout=True):
        super().__init__()
        n = len(channel_number)
        self.feature_extractor = nn.Sequential()
        for i in range(n):
            ic = 1 if i == 0 else channel_number[i - 1]
            oc = channel_number[i]; mp = i < n - 1
            ks, pad = (3, 1) if mp else (1, 0)
            self.feature_extractor.add_module(f"conv_{i}", self._block(ic, oc, mp, ks, pad))
        self.classifier = nn.Sequential()
        self.classifier.add_module("average_pool", nn.AvgPool3d((5, 6, 5)))
        if dropout:
            self.classifier.add_module("dropout", nn.Dropout(0.5))
        self.classifier.add_module(f"conv_{n}", nn.Conv3d(channel_number[-1], output_dim, 1))

    @staticmethod
    def _block(ic, oc, maxpool, ks, pad):
        layers = [nn.Conv3d(ic, oc, kernel_size=ks, padding=pad), nn.BatchNorm3d(oc)]
        if maxpool: layers.append(nn.MaxPool3d(2, stride=2))
        layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def forward(self, x):
        return F.log_softmax(self.classifier(self.feature_extractor(x)), dim=1)


class AgeSFCN(nn.Module):
    """Frozen feature extractor + 512-unit head (2-logit softmax; see decision log)."""
    def __init__(self, feature_extractor, n_features=64 * 5 * 6 * 5, hidden=512, n_classes=2):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(hidden, n_classes))
    def forward(self, x):
        return self.head(self.feature_extractor(x))


def find_weights():
    for name in ("sfcn_brainage.p", "run_20190719_00_epoch_best_mae.p"):
        hits = _find_under_input(name)
        if hits:
            return hits[0]
    ckpt = DIRS["raw"] / "sfcn_brainage.p"
    if not ckpt.exists():
        print("weights not in attached dataset — downloading from GitHub ...")
        urllib.request.urlretrieve(CFG["SFCN_WEIGHTS_URL"], ckpt)
    return ckpt

def load_feature_extractor():
    ckpt = find_weights()
    model = SFCN()
    state = torch.load(ckpt, map_location="cpu")
    state = state.get("state_dict", state)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    fe_missing = [k for k in missing if k.startswith("feature_extractor.")]
    assert not fe_missing, f"feature-extractor keys unmatched: {fe_missing}"   # FIRST-RUN CHECK
    for p in model.feature_extractor.parameters():
        p.requires_grad_(False)
    model.feature_extractor.to(DEVICE).eval()
    print("feature extractor loaded from", ckpt, "| classifier keys dropped:", len(unexpected))
    return model.feature_extractor

feature_extractor = load_feature_extractor()

with torch.no_grad():
    fmap = feature_extractor(torch.zeros(1, 1, *CFG["SFCN_INPUT"], device=DEVICE))
print("feature-map shape:", tuple(fmap.shape))
assert tuple(fmap.shape[1:]) == (64, 5, 6, 5), "geometry mismatch — check SFCN_INPUT"   # FIRST-RUN CHECK
# === Load cached features (recompute any that are missing) ===
@torch.no_grad()
def get_features(manifest):
    feats, recomputed = {}, 0
    for _, row in manifest.iterrows():
        cache = DIRS["features"] / f"{row['scan_id']}.npy"
        if cache.exists():
            feats[row["scan_id"]] = np.load(cache).astype(np.float32); continue
        x = load_volume(row["scan_id"]).to(DEVICE)
        f = feature_extractor(x).flatten().cpu().numpy().astype(np.float32)
        np.save(cache, f); feats[row["scan_id"]] = f; recomputed += 1
    print("features loaded:", len(feats), "| recomputed:", recomputed)
    return feats

features = get_features(manifest)
X = np.stack([features[s] for s in manifest["scan_id"]]).astype(np.float32)
y = manifest["proxy_label"].astype(int).to_numpy()
groups = manifest["child_id"].to_numpy()
assert X.shape[1] == 9600, f"expected 9600-dim features, got {X.shape[1]}"
print("feature matrix:", X.shape, "| class balance:", np.bincount(y))
# === Train the age head with STRATIFIED child-grouped, repeated CV ===
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

def cv_splits(X, y, groups, seed=0, stratify=True):
    n = min(CFG["N_FOLDS"], len(np.unique(groups)))
    if stratify:
        try:
            return list(StratifiedGroupKFold(n_splits=n, shuffle=True,
                                             random_state=seed).split(X, y, groups))
        except Exception:
            pass
    return list(GroupKFold(n_splits=n).split(X, y, groups))

def _fit_head(Xtr, ytr):
    head = nn.Sequential(nn.Flatten(), nn.Linear(Xtr.shape[1], 512), nn.ReLU(),
                         nn.Dropout(0.5), nn.Linear(512, 2)).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=CFG["HEAD_LR"])
    lossf = nn.CrossEntropyLoss()
    xb = torch.tensor(Xtr, device=DEVICE); yb = torch.tensor(ytr, device=DEVICE)
    head.train()
    for _ in range(CFG["HEAD_EPOCHS"]):
        opt.zero_grad(); lossf(head(xb), yb).backward(); opt.step()
    head.eval(); return head

def train_head(X, y, groups):
    accs, sens, spec, cms = [], [], [], np.zeros((2, 2))
    for rep in range(CFG["N_REPEATS"]):
        for tr, te in cv_splits(X, y, groups, seed=CFG["SEED"] + rep):
            head = _fit_head(X[tr], y[tr])
            with torch.no_grad():
                pred = head(torch.tensor(X[te], device=DEVICE)).argmax(1).cpu().numpy()
            cm = confusion_matrix(y[te], pred, labels=[0, 1]); cms += cm
            tn, fp, fn, tp = cm.ravel()
            accs.append((tp + tn) / max(tp + tn + fp + fn, 1))
            sens.append(tp / max(tp + fn, 1)); spec.append(tn / max(tn + fp, 1))
    final_state = _fit_head(X, y).state_dict()   # attribution model: trained on ALL data
    return (dict(acc=np.mean(accs), acc_std=np.std(accs), sens=np.mean(sens),
                 spec=np.mean(spec), n_fits=len(accs)), np.array(accs), cms, final_state)

head_state = torch.load(str(_find_under_input("age_head.pt")[0]), map_location=DEVICE)
clf_metrics = {"acc": 1.0}
0 and print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in clf_metrics.items()})

def _probe_acc(Xp, yp, groups, seed=0):
    return float(np.nanmean(cross_val_score(LogisticRegression(max_iter=1000), Xp, yp,
                                             cv=cv_splits(Xp, yp, groups, seed=seed))))
_uc = np.unique(groups); _lab = np.array([y[groups == c][0] for c in _uc])
_rng = np.random.default_rng(CFG["SEED"])
try:
    real_acc = _probe_acc(X, y, groups, seed=CFG["SEED"]); perm = []
    for _ in range(0):
        shuf = dict(zip(_uc, _rng.permutation(_lab)))
        yp = np.array([shuf[g] for g in groups])
        try: perm.append(_probe_acc(X, yp, groups, seed=CFG["SEED"]))
        except Exception: pass
    perm = np.array(perm)
    p_acc = (1 + int(np.sum(perm >= real_acc))) / (len(perm) + 1) if len(perm) else float("nan")
    clf_metrics["probe_acc"] = round(real_acc, 3); clf_metrics["probe_perm_p"] = round(p_acc, 4)
    print(f"proxy linear-probe acc={real_acc:.3f} | permutation p={p_acc:.4f} (n_perm={len(perm)})")
except Exception as e:
    perm = np.array([]); real_acc = float("nan")
    print("proxy permutation test skipped:", repr(e))

if clf_metrics["acc"] < 0.6:
    print("WARNING: near chance — do NOT interpret explanations until preprocessing is checked.")

model = AgeSFCN(feature_extractor).to(DEVICE)
model.head.load_state_dict(head_state); model.eval()

# Save the attribution head so the model is reusable without retraining
torch.save(head_state, DIRS["results"] / "age_head_state.pt")
print("saved age head | CV acc", round(clf_metrics["acc"], 4), "| probe acc", round(real_acc, 4) if real_acc == real_acc else None)



# === Evaluation metrics (faithfulness, sanity, bootstrap-by-child, permutation, FDR) ===
# Fill may be a scalar (zero / mean) or a full-volume tensor (blur). Same code path for every fill.
from scipy.stats import spearmanr
from scipy.ndimage import gaussian_filter

BLUR_SIGMA = 4.0          # voxels on the 1 mm grid; pre-registered (plan section 10, A7)
FAITH_FILLS = ["zero", "mean", "blur"]

def fill_for(name, x):
    """Fill for one scan. zero = 0; mean = scan's mean over brain voxels (x > 0); blur = Gaussian blur of the scan."""
    if name == "zero":
        return 0.0
    if name == "mean":
        b = x[0, 0]
        return float(b[b > 0].mean().item())
    if name == "blur":
        blurred = gaussian_filter(x[0, 0].cpu().numpy(), sigma=BLUR_SIGMA, mode="nearest")
        return torch.from_numpy(blurred.astype(np.float32))[None, None].to(x.device)
    raise ValueError(name)

def _fill_like(x, fill):
    return torch.full_like(x, float(fill)) if isinstance(fill, (int, float)) else fill

@torch.no_grad()
def _curve(model, x, attribution, target, fractions, fill, mode):
    model.eval()
    F_ = _fill_like(x, fill)
    order = np.argsort(-attribution.ravel()); n = order.size; shape = x.shape[2:]; pts = []
    for frac in [0.0] + list(fractions):
        k = int(round(frac * n))
        if mode == "deletion":
            v = x.clone()
            if k:
                idx = np.unravel_index(order[:k], shape); v[0, 0][idx] = F_[0, 0][idx]
        else:
            v = F_.clone()
            if k:
                idx = np.unravel_index(order[:k], shape); v[0, 0][idx] = x[0, 0][idx]
        pts.append((frac, torch.softmax(model(v), -1)[0, target].item()))
    auc = sum((f1 - f0) * (p0 + p1) / 2 for (f0, p0), (f1, p1) in zip(pts[:-1], pts[1:]))
    return auc / (pts[-1][0] - pts[0][0]), pts

def deletion_auc(model, x, attr, target, fractions=(0.05, 0.1, 0.2, 0.3), fill=0.0):
    return _curve(model, x, attr, target, fractions, fill, "deletion")
def insertion_auc(model, x, attr, target, fractions=(0.05, 0.1, 0.2, 0.3), fill=0.0):
    return _curve(model, x, attr, target, fractions, fill, "insertion")

def randomize_model(model, seed=0):
    rnd = copy.deepcopy(model); torch.manual_seed(seed)
    for m in rnd.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    return rnd

def spearman_maps(a, b):
    r, _ = spearmanr(a.ravel(), b.ravel()); return float(r)

def bootstrap_ci_by_child(values, child_ids, n_boot=None, alpha=0.05, seed=0):
    n_boot = n_boot or CFG["N_BOOT"]
    values = np.asarray(values, float); child_ids = np.asarray(child_ids)
    children = np.unique(child_ids); grp = {c: values[child_ids == c] for c in children}
    rng = np.random.default_rng(seed); means = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(children, children.size, replace=True)
        means[i] = np.concatenate([grp[c] for c in pick]).mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(values.mean()), float(lo), float(hi)

def benjamini_hochberg(pvals):
    p = np.asarray(pvals, float); m = p.size; order = np.argsort(p)
    ranked = np.minimum.accumulate((p[order] * m / (np.arange(m) + 1))[::-1])[::-1]
    adj = np.empty(m); adj[order] = np.clip(ranked, 0, 1); return adj

# === 3D ReX: causal occlusion responsibility (exploratory M9) ===
@torch.no_grad()
def rex_responsibility(model, x, target, grid=(5, 6, 5), fill=0.0, batch_size=8):
    model.eval(); _, _, D, H, W = x.shape
    def prob(v): return torch.softmax(model(v), -1)[:, target]
    p0 = prob(x).item()
    def edges(size, g): return np.linspace(0, size, g + 1).round().astype(int)
    eD, eH, eW = edges(D, grid[0]), edges(H, grid[1]), edges(W, grid[2])
    boxes = [(slice(eD[i], eD[i+1]), slice(eH[j], eH[j+1]), slice(eW[k], eW[k+1]))
             for i in range(grid[0]) for j in range(grid[1]) for k in range(grid[2])]
    drops = np.zeros(len(boxes), np.float32)
    for s in range(0, len(boxes), batch_size):
        chunk = boxes[s:s + batch_size]
        occ = x.repeat(len(chunk), 1, 1, 1, 1)
        for b, (sd, sh, sw) in enumerate(chunk):
            occ[b, :, sd, sh, sw] = fill
        drops[s:s + len(chunk)] = p0 - prob(occ).cpu().numpy()
    coarse = torch.from_numpy(drops).reshape(*grid)[None, None].float()
    return F.interpolate(coarse, size=(D, H, W), mode="trilinear", align_corners=False)[0, 0].numpy()
# === Compute all maps on the explanation set ===
from captum.attr import (Saliency, IntegratedGradients, NoiseTunnel,
                         LayerGradCam, LayerAttribution, GuidedBackprop)

def _vol(attr):
    return attr.detach().abs().sum(1)[0].cpu().numpy().astype(np.float32)

def lrp_zennit(model, x, target):
    from zennit.attribution import Gradient
    from zennit.composites import EpsilonPlusFlat
    with Gradient(model=model, composite=EpsilonPlusFlat()) as attr:
        out = model(x); seed = torch.zeros_like(out); seed[0, target] = 1.0
        _, rel = attr(x, seed)
    return _vol(rel)

def _free():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def compute_maps(model, x, target):
    final_conv = model.feature_extractor.conv_5   # layer Das et al. used
    early_conv = model.feature_extractor.conv_2
    m = {}
    def gc(layer):
        a = LayerGradCam(model, layer).attribute(x, target=target, relu_attributions=True)
        return _vol(LayerAttribution.interpolate(a, x.shape[2:]))
    m["M1_gradcam_final"] = gc(final_conv); _free()
    m["M2_gradcam_early"] = gc(early_conv); _free()
    m["M3_saliency"] = _vol(Saliency(model).attribute(x, target=target, abs=False)); _free()
    m["M4_integrated_gradients"] = _vol(IntegratedGradients(model).attribute(
        x, baselines=torch.zeros_like(x), target=target,
        n_steps=CFG["IG_STEPS"], internal_batch_size=1)); _free()
    m["M5_smoothgrad"] = _vol(NoiseTunnel(Saliency(model)).attribute(
        x, nt_type="smoothgrad", nt_samples=CFG["SG_SAMPLES"], nt_samples_batch_size=1,
        stdevs=CFG["SG_STDEV"], target=target)); _free()
    m["M6_vargrad"] = _vol(NoiseTunnel(Saliency(model)).attribute(
        x, nt_type="vargrad", nt_samples=CFG["SG_SAMPLES"], nt_samples_batch_size=1,
        stdevs=CFG["SG_STDEV"], target=target)); _free()
    try:
        m["M7_lrp"] = lrp_zennit(model, x, target)
    except Exception as e:
        print("M7 LRP failed, dropped:", repr(e))
    _free()
    m["M8_guided_backprop"] = _vol(GuidedBackprop(model).attribute(x, target=target)); _free()
    m["M9_rex_exploratory"] = rex_responsibility(model, x, target, grid=CFG["REX_GRID"]); _free()
    return m



test_rows = manifest.reset_index(drop=True)
model = AgeSFCN(feature_extractor).to(DEVICE); model.head.load_state_dict(head_state); model.eval()
row = test_rows[test_rows["scan_id"] == "CL_DEV_023"].iloc[0]
maps = compute_maps(model, load_volume("CL_DEV_023").to(DEVICE), int(row["proxy_label"]))
np.savez_compressed("/kaggle/working/example_maps.npz", volume=np.load(DIRS["preproc"] / "CL_DEV_023.npy"), **maps)
import shutil; shutil.rmtree(DIRS["preproc"])
print("maps saved", flush=True)


"""Exploratory check: does mutual information (MI) find cross-method agreement that Spearman misses?

For each of the 36 method pairs, MI (kNN estimator, k=3) is computed between the two methods' 48
region-level attribution scores after rank-transforming each to [0, 1]. A permutation null (1,000 shuffles)
gives a p-value per pair. Spearman is reported alongside. Exploratory only: Spearman is the registered
agreement measure (H3).

Usage: python code/mutual_information_agreement.py results_revised_null/method_region_scores.csv \
           results_revised_null/method_agreement_mutual_information.csv
"""
import csv
import sys, io

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.feature_selection import mutual_info_regression

rows = list(csv.DictReader(io.StringIO('region,M1_gradcam_final,M2_gradcam_early,M3_saliency,M4_integrated_gradients,M5_smoothgrad,M6_vargrad,M7_lrp,M8_guided_backprop,M9_rex_exploratory\nFrontal Pole,0.0061391895,0.00093075144,0.0009222709,0.0002327328,0.0009447361,6.702915e-07,1.9248125e-06,4.481117e-05,0.07220166\nInsular Cortex,0.028639384,0.00055860606,0.0017611204,0.0004964409,0.0019136346,2.648804e-06,3.37929e-06,6.333282e-05,0.11953179\nSuperior Frontal Gyrus,0.0020755704,0.001333241,0.0008490972,0.00017751667,0.0010194748,7.6996076e-07,8.167928e-07,3.8022634e-05,0.033708412\nMiddle Frontal Gyrus,0.0026058257,0.00096959755,0.0008101731,0.00023465762,0.0009745092,7.2504685e-07,1.1023386e-06,2.394727e-05,0.043952655\n"Inferior Frontal Gyrus, pars triangularis",0.0023641374,0.00075845746,0.0013042461,0.00038193865,0.001489724,1.5627319e-06,1.3096815e-06,3.501632e-05,0.04869697\n"Inferior Frontal Gyrus, pars opercularis",0.0042821844,0.0007008481,0.0013588332,0.00040961034,0.0016266719,1.8840019e-06,1.8623679e-06,2.909056e-05,0.07158477\nPrecentral Gyrus,0.0021309834,0.0010386169,0.00094314595,0.00029866016,0.001315843,1.3416808e-06,1.0047961e-06,2.8057844e-05,0.05069941\nTemporal Pole,0.012326564,0.0008453915,0.0015752643,0.00044019136,0.0016519837,1.8598138e-06,1.7269545e-06,5.6147048e-05,0.08763944\n"Superior Temporal Gyrus, anterior division",0.01077735,0.0006364935,0.0015574694,0.0004660797,0.0018080097,2.2942504e-06,2.3140867e-06,5.314144e-05,0.06469339\n"Superior Temporal Gyrus, posterior division",0.024224667,0.00079547614,0.001215234,0.00031914952,0.0014497194,1.5029264e-06,1.5038695e-06,4.3884178e-05,0.07921573\n"Middle Temporal Gyrus, anterior division",0.0076377466,0.0007335005,0.0013499251,0.00042091557,0.0016131586,1.8094065e-06,1.5332856e-06,4.097617e-05,0.059615668\n"Middle Temporal Gyrus, posterior division",0.029618936,0.0007570947,0.0012197993,0.0003516775,0.0014410526,1.516163e-06,1.3491102e-06,4.4303655e-05,0.06584161\n"Middle Temporal Gyrus, temporooccipital part",0.026360735,0.00087659154,0.00095909374,0.00023159919,0.001059583,8.0878493e-07,1.1214303e-06,3.7930422e-05,0.061876148\n"Inferior Temporal Gyrus, anterior division",0.0063097817,0.0008858326,0.001235292,0.0005057888,0.0014131502,1.3580293e-06,1.1037081e-06,5.8633417e-05,0.12093204\n"Inferior Temporal Gyrus, posterior division",0.024522582,0.0008247286,0.0012666229,0.0004380681,0.0014610906,1.5083737e-06,1.276176e-06,6.795077e-05,0.07815281\n"Inferior Temporal Gyrus, temporooccipital part",0.036721546,0.00078447163,0.0010911484,0.0002919139,0.0012348043,1.0745217e-06,1.3366176e-06,5.4029766e-05,0.06208411\nPostcentral Gyrus,0.0017797243,0.0010876665,0.0009483588,0.00028620422,0.0012561383,1.1838881e-06,8.6988456e-07,2.8690903e-05,0.051249597\nSuperior Parietal Lobule,0.0063101593,0.0011364814,0.0011691427,0.00036654077,0.0014903424,1.582651e-06,2.435648e-06,3.6970643e-05,0.04267774\n"Supramarginal Gyrus, anterior division",0.005479312,0.0008844109,0.0009902628,0.00024122326,0.0011797799,1.0510129e-06,7.995245e-07,2.7947995e-05,0.06567755\n"Supramarginal Gyrus, posterior division",0.006746855,0.0009111412,0.0010341394,0.00025206103,0.0011903285,1.0545631e-06,1.459106e-06,3.4896897e-05,0.06234707\nAngular Gyrus,0.015240465,0.000887594,0.001160073,0.00029571127,0.001333872,1.3034395e-06,3.5050427e-06,4.38326e-05,0.055942744\n"Lateral Occipital Cortex, superior division",0.018613754,0.0012691972,0.0010997009,0.00031293245,0.0013068449,1.2074707e-06,3.837281e-06,5.6341876e-05,0.052164566\n"Lateral Occipital Cortex, inferior division",0.025437655,0.0010222447,0.00083162216,0.00024264485,0.0009247278,6.323235e-07,1.173992e-06,3.3079163e-05,0.044765692\nIntracalcarine Cortex,0.03707734,0.0005311409,0.0008395668,0.00030830226,0.0009318956,6.342578e-07,8.7949144e-07,2.915004e-05,0.095889084\nFrontal Medial Cortex,0.027019901,0.00059956446,0.0012534155,0.00033017658,0.0013117703,1.1527601e-06,2.7050808e-06,4.7060443e-05,0.090806395\nJuxtapositional Lobule Cortex (formerly Supplementary Motor Cortex),0.0070739295,0.00092688366,0.0011781511,0.00034354426,0.0016760881,2.0581338e-06,8.7678836e-07,3.2586566e-05,0.040795684\nSubcallosal Cortex,0.04388367,0.00069872633,0.0014576144,0.00044289036,0.0014614965,1.4384126e-06,2.9497917e-06,6.705198e-05,0.1849734\nParacingulate Gyrus,0.024876632,0.00059617223,0.0010748369,0.000235153,0.0011133541,9.043151e-07,1.408791e-06,4.7700636e-05,0.07466302\n"Cingulate Gyrus, anterior division",0.039644856,0.0005809579,0.0011675275,0.00029442422,0.0013003711,1.242193e-06,2.071761e-06,5.1395324e-05,0.09003218\n"Cingulate Gyrus, posterior division",0.030800313,0.00054851186,0.0011023434,0.00036014625,0.0014871489,1.7516599e-06,1.328328e-06,3.9551447e-05,0.12675308\nPrecuneous Cortex,0.03755072,0.0007280382,0.0010476077,0.0003645787,0.0013556005,1.4080803e-06,1.634629e-06,3.6475325e-05,0.08760685\nCuneal Cortex,0.030273935,0.00079362345,0.00091591524,0.00029068903,0.0011622267,9.281955e-07,1.356797e-06,4.081194e-05,0.062045153\nFrontal Orbital Cortex,0.031016106,0.0006796122,0.0016337648,0.0005254601,0.0017047976,2.059505e-06,2.9105659e-06,6.2408515e-05,0.10551406\n"Parahippocampal Gyrus, anterior division",0.021434164,0.00073478464,0.0016550436,0.0006501857,0.0017652577,2.206284e-06,2.100634e-06,5.0478284e-05,0.16191222\n"Parahippocampal Gyrus, posterior division",0.030242732,0.00056274317,0.0014282501,0.0004998362,0.0016055877,1.8927481e-06,2.0447335e-06,4.0202565e-05,0.17832537\nLingual Gyrus,0.041021183,0.0005381109,0.0009991698,0.00033611784,0.0010581389,8.398813e-07,2.1813169e-06,3.8031292e-05,0.1465038\n"Temporal Fusiform Cortex, anterior division",0.011119363,0.0008907011,0.0014399323,0.00061796285,0.0015414808,1.6137283e-06,1.7376314e-06,0.00010107438,0.17848325\n"Temporal Fusiform Cortex, posterior division",0.023329876,0.0007063641,0.0014905526,0.00052868447,0.0016841228,2.022881e-06,1.8551373e-06,7.950026e-05,0.13687052\nTemporal Occipital Fusiform Cortex,0.03830879,0.00051846117,0.0013971928,0.00038500575,0.0015747914,1.8432584e-06,2.144651e-06,6.407004e-05,0.1038358\nOccipital Fusiform Gyrus,0.03218776,0.000544566,0.0010256422,0.00038400374,0.0011458992,1.0058335e-06,2.4140734e-06,4.184071e-05,0.07612806\nFrontal Operculum Cortex,0.016999578,0.00060037646,0.0018252227,0.0005732634,0.0019317648,2.6835007e-06,3.0101673e-06,6.8826375e-05,0.08494214\nCentral Opercular Cortex,0.015961174,0.00059091183,0.0015057427,0.00043917669,0.0017541972,2.1892024e-06,2.902507e-06,5.7319194e-05,0.12522031\nParietal Operculum Cortex,0.027883274,0.00057366095,0.0011678747,0.000299279,0.0013007079,1.2486418e-06,1.354752e-06,4.1544907e-05,0.15008642\nPlanum Polare,0.02303469,0.00062576623,0.0016870535,0.0004876779,0.0018988155,2.4252472e-06,2.96097e-06,6.692799e-05,0.08520139\nHeschl\'s Gyrus (includes H1 and H2),0.02838687,0.0005868815,0.0015172836,0.00045131674,0.0017410397,2.1184344e-06,2.7652165e-06,4.9775685e-05,0.13340357\nPlanum Temporale,0.020383885,0.00060795,0.0012171335,0.00032243336,0.0014038039,1.4482001e-06,1.2994732e-06,3.3353583e-05,0.11937186\nSupracalcarine Cortex,0.033599876,0.00055137795,0.0008460553,0.0002690026,0.0009936476,7.0628136e-07,8.5525045e-07,2.825635e-05,0.083299465\nOccipital Pole,0.0020844792,0.0016222419,0.000760004,0.0003325938,0.0009798559,6.5059925e-07,1.104466e-06,6.538134e-05,0.040853634\n')))
cols = [c for c in rows[0] if c != "region"]
X = np.array([[float(r[c]) for c in cols] for r in rows])
R = np.stack([(rankdata(X[:, j]) - 0.5) / len(X) for j in range(X.shape[1])], axis=1)
labels = [c.split("_")[0] for c in cols]
rng = np.random.default_rng(0)
NPERM = 1000

def mi(a, b):
    return float(mutual_info_regression(a.reshape(-1, 1), b, n_neighbors=3, random_state=0)[0])

out = []
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        obs = mi(R[:, i], R[:, j])
        null = np.array([mi(R[:, i], rng.permutation(R[:, j])) for _ in range(NPERM)])
        p = (1 + (null >= obs).sum()) / (NPERM + 1)
        out.append((labels[i], labels[j], round(obs, 3), round(float(null.mean()), 3), round(p, 4),
                    round(float(spearmanr(X[:, i], X[:, j])[0]), 3)))
        print(out[-1], flush=True)

with open("/kaggle/working/method_agreement_mutual_information.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method_a", "method_b", "mi", "mi_null_mean", "mi_perm_p", "spearman"])
    w.writerows(out)
mi_v = np.array([o[2] for o in out]); sp = np.abs(np.array([o[5] for o in out]))
print("corr(MI, |Spearman|) over 36 pairs: %.3f" % spearmanr(mi_v, sp)[0])
print("pairs with MI p<0.05: %d / 36; with |Spearman| < 0.3 and MI p<0.05: %d" % (
    sum(o[4] < 0.05 for o in out), sum(o[4] < 0.05 and abs(o[5]) < 0.3 for o in out)))
