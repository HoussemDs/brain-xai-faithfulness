# Run first: proxy classifier, 1,000-permutation test, layer probes, and the age head (age_head.pt)
# that kaggle_attributions.py and kaggle_region_test.py load.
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
    NULL_SCANS=3,                             # scans subsampled per random null region

    # --- CV / head ---
    N_FOLDS=5, N_REPEATS=10, N_PERM_ACC=1000,
    HEAD_EPOCHS=100, HEAD_LR=1e-3,
    SMOKE_MAX_REGIONS=6,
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

clf_metrics, acc_dist, cm_total, head_state = train_head(X, y, groups)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in clf_metrics.items()})

def _probe_acc(Xp, yp, groups, seed=0):
    return float(np.nanmean(cross_val_score(LogisticRegression(max_iter=1000), Xp, yp,
                                             cv=cv_splits(Xp, yp, groups, seed=seed))))
_uc = np.unique(groups); _lab = np.array([y[groups == c][0] for c in _uc])
_rng = np.random.default_rng(CFG["SEED"])
try:
    real_acc = _probe_acc(X, y, groups, seed=CFG["SEED"]); perm = []
    for _ in range(CFG["N_PERM_ACC"]):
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

# === H6 age confound + H5 layer probes ===
from sklearn.linear_model import Ridge

layer_acc = {}; age_r2 = None
if manifest["age"].notna().any():
    age = manifest["age"].astype(float).to_numpy()
    try:
        r2 = cross_val_score(Ridge(), X, age,
                             cv=cv_splits(X, age, groups, seed=CFG["SEED"], stratify=False),
                             scoring="r2")
        age_r2 = float(np.nanmean(r2)); print(f"H6 age decodable from features: R2 = {age_r2:.3f}")
    except Exception as e:
        print("H6 skipped:", repr(e))

@torch.no_grad()
def block_features(scan_ids, block):
    acts = {}; h = block.register_forward_hook(lambda m, i, o: acts.__setitem__("o", o.detach()))
    out = []
    for sid in scan_ids:
        feature_extractor(load_volume(sid).to(DEVICE)); out.append(acts["o"].flatten().cpu().numpy())
    h.remove(); return np.stack(out)

for tag, blk in [("block2", feature_extractor.conv_2), ("block6", feature_extractor.conv_5)]:
    try:
        Xb = block_features(manifest["scan_id"].tolist(), blk)
        acc = cross_val_score(LogisticRegression(max_iter=1000), Xb, y,
                              cv=cv_splits(Xb, y, groups, seed=CFG["SEED"]))
        layer_acc[tag] = float(np.nanmean(acc))
    except Exception as e:
        layer_acc[tag] = None; print(f"H5 {tag} skipped:", repr(e))
print("H5 linear-probe accuracy by block:",
      {k: (round(v, 3) if v is not None else None) for k, v in layer_acc.items()})


# === save: accuracy.json (CV accuracy, permutation p) and age_head.pt (attribution head) ===
# The repeated-CV depth profile is code/layer_probe_metrics.py.
json.dump(dict(clf=clf_metrics, age_r2=age_r2, layer_acc=layer_acc), open("/kaggle/working/accuracy.json","w"), default=float, indent=1)
torch.save(head_state, "/kaggle/working/age_head.pt")
