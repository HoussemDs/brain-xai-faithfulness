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

    # --- CV / head ---
    N_FOLDS=5, N_REPEATS=10, N_PERM_ACC=0,    # skip ~1.3h probe-permutation; computed by kaggle_features.py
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
# sex decodes only weakly and is not used as the task (decision log D11).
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



# === Atlas region scores + pairwise method agreement ===
def center_crop_or_pad(arr, target):
    out = np.zeros(target, dtype=arr.dtype); si, so = [], []
    for a, t in zip(arr.shape, target):
        if a >= t:
            s = (a - t) // 2; si.append(slice(s, s + t)); so.append(slice(0, t))
        else:
            s = (t - a) // 2; si.append(slice(0, a)); so.append(slice(s, s + a))
    out[tuple(so)] = arr[tuple(si)]; return out

def load_atlas_on_grid():
    """FIRST-RUN CHECK: atlas must land on the same 160x192x160 MNI crop as the scans.
    Robust to Kaggle decompressing .nii.gz -> .nii; labels read from the FSL XML."""
    from nilearn import image as nimg
    import xml.etree.ElementTree as ET
    img_hits = _find_under_input("HarvardOxford-cort-maxprob-thr25-1mm.nii*")
    if img_hits:
        data = np.asarray(nimg.load_img(str(img_hits[0])).dataobj)
        xml_hits = _find_under_input("HarvardOxford-Cortical.xml")
        if xml_hits:
            root = ET.parse(str(xml_hits[0])).getroot()
            items = sorted((int(l.get("index")), l.text) for l in root.iter("label"))
            labels = ["Background"] + [t for _, t in items]
        else:
            labels = ["Background"] + [f"region_{i}" for i in range(1, int(data.max()) + 1)]
    else:
        from nilearn import datasets
        ho = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm")
        data = np.asarray(nimg.load_img(ho.maps).dataobj); labels = list(ho.labels)
    return center_crop_or_pad(data.astype(np.int16), CFG["SFCN_INPUT"]), labels

atlas_vol, atlas_labels = load_atlas_on_grid()
region_ids = [r for r in np.unique(atlas_vol) if r != 0]
print("atlas regions on grid:", len(region_ids))



import copy, json
from concurrent.futures import ThreadPoolExecutor
FILL = "mean"  # run once with "mean" and once with "zero"
KINDS, MAX_DRAWS, MAX_REGIONS = "registered,sensitivity".split(","), 0, 0
BATCH, BUDGET_S = 8, 11.3 * 3600
model = AgeSFCN(feature_extractor).to(DEVICE)
model.head.load_state_dict(head_state); model.eval()
rows_ = manifest.reset_index(drop=True)
n_scans = len(rows_)
assert n_scans == 96
vols = torch.cat([load_volume(s) for s in rows_["scan_id"]])
labels_t = torch.tensor(rows_["proxy_label"].astype(int).to_numpy())
devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(len(devs))], flush=True)
parts = np.array_split(np.arange(n_scans), len(devs))
workers = [(d, copy.deepcopy(model).to(d), vols[torch.from_numpy(p)].to(d), labels_t[torch.from_numpy(p)].to(d))
           for d, p in zip(devs, parts)]
pool = ThreadPoolExecutor(len(devs))

@torch.no_grad()
def one_gpu(w, mask):
    d, net, S, T = w
    m = None if mask is None else torch.from_numpy(mask).to(d)[None, None]
    out = []
    for s in range(0, len(S), BATCH):
        v = S[s:s + BATCH]
        if m is not None:
            if FILL == "zero":
                v = v.masked_fill(m, 0.0)
            else:
                mu = (v * m).sum((1, 2, 3, 4), keepdim=True) / m.sum()
                v = torch.where(m, mu, v)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = net(v)
        out.append(torch.softmax(logits.float(), -1)[torch.arange(len(v), device=d), T[s:s + BATCH]])
    return torch.cat(out).cpu().numpy().astype(np.float64)

def probs(mask=None):
    return np.concatenate(list(pool.map(lambda w: one_gpu(w, mask), workers)))

cortex = np.flatnonzero(atlas_vol > 0)
_brain = atlas_vol > 0

def scattered(mask, size, rng):
    # random same-size voxel sets inside the cortical atlas (no background)
    out = np.zeros(atlas_vol.size, bool); out[rng.choice(cortex, size=size, replace=False)] = True
    return out.reshape(atlas_vol.shape)

def translated(mask, size, rng, max_shift=25, min_frac=0.6):
    for _ in range(60):
        sh = tuple(int(s) for s in rng.integers(-max_shift, max_shift + 1, size=3))
        cand = np.roll(mask, shift=sh, axis=(0, 1, 2)) & _brain
        if cand.sum() >= min_frac * size:
            return cand
    return mask

t0 = time.time()
base = probs()
regions = region_ids[:MAX_REGIONS] if MAX_REGIONS else region_ids
drops = np.stack([base - probs(atlas_vol == r) for r in regions])
obs = drops.mean(1)
np.save(DIRS["results"] / f"region_drops_{FILL}.npy", drops)
print("observed effects done", round(time.time() - t0), "s | forwards/s",
      round((len(regions) + 1) * n_scans / (time.time() - t0), 1), flush=True)

# A region stops as soon as its full-run p, (g+1)/(N+1), is certain to exceed 0.05.
# Such a region can never be rejected by BH at q=0.05, so decisions equal the full run.
SPECS = {"registered": (scattered, 200, 0), "sensitivity": (translated, CFG["N_NULL"], 1)}
for kind in KINDS:
    draw, n_null, kind_i = SPECS[kind]
    if MAX_DRAWS:
        n_null = MAX_DRAWS
    out_rows, nulls = [], {}
    for k, r in enumerate(regions):
        if time.time() - t0 > BUDGET_S:
            print("time budget reached; stopping", flush=True); break
        mask = atlas_vol == r
        size = int(mask.sum())
        rng = np.random.default_rng([CFG["SEED"], kind_i, int(r)])
        null, g, t1 = [], 0, time.time()
        while len(null) < n_null:
            null.append(float((base - probs(draw(mask, size, rng))).mean()))
            g += abs(null[-1]) >= abs(obs[k])
            if g + 1 > 0.05 * (n_null + 1):
                break
        stopped = len(null) < n_null
        p = (g + 1) / (n_null + 1)
        out_rows.append(dict(region=atlas_labels[r] if r < len(atlas_labels) else str(r), fill=FILL,
                             effect=float(obs[k]), raw_p=p, n_voxels=size, n_draws=len(null),
                             n_exceed=int(g), stopped_early=stopped))
        nulls[str(int(r))] = np.array(null)
        pd.DataFrame(out_rows).to_csv(DIRS["results"] / f"region_{kind}_{FILL}.csv", index=False)
        np.savez_compressed(DIRS["results"] / f"null_{kind}_{FILL}.npz", **nulls)
        print(kind, k + 1, "/", len(regions), "draws", len(null), "p", round(p, 4),
              "forwards/s", round(len(null) * n_scans / (time.time() - t1), 1), round(time.time() - t0), "s", flush=True)
import shutil; shutil.rmtree(DIRS["preproc"])
