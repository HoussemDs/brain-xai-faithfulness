# Preprocessing: N4, brain extraction, affine registration to brain-extracted MNI152.
import subprocess, sys, shutil, glob, csv, os
subprocess.run([sys.executable,"-m","pip","install","-q","antspyx","antspynet"],check=True)
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import ants
from antspynet.utilities import brain_extraction
from antspynet.utilities.get_antsxnet_data import set_antsxnet_cache_directory

h5 = glob.glob("/kaggle/input/**/brainExtractionRobustT1.h5", recursive=True)[0]; IN = Path(h5).parent
cache = Path("/kaggle/working/cache"); cache.mkdir(exist_ok=True)
shutil.copy(IN/"brainExtractionRobustT1.h5", cache)
for a in ("mni152", "S_template3"):
    shutil.copy(IN/f"{a}.niigz.dat", cache/f"{a}.nii.gz")
set_antsxnet_cache_directory(str(cache))

def strip(img):
    return img * ants.threshold_image(brain_extraction(img, modality="t1"), 0.5, 1.0)

def crop(arr, target=(160,192,160)):
    out = np.zeros(target, arr.dtype); si, so = [], []
    for a, t in zip(arr.shape, target):
        if a >= t: s=(a-t)//2; si.append(slice(s,s+t)); so.append(slice(0,t))
        else: s=(t-a)//2; si.append(slice(0,a)); so.append(slice(s,s+a))
    out[tuple(so)] = arr[tuple(si)]; return out

template = strip(ants.image_read(str(cache/"mni152.nii.gz")))
tm = crop(template.numpy()) > 0
out = Path("/kaggle/working/preproc"); out.mkdir(exist_ok=True)
files = sorted(glob.glob("/kaggle/input/**/*.nii*", recursive=True))
files = [f for f in files if not Path(f).name.startswith(("mni152","S_template"))]
rows, mids = [], []
for f in files:
    sid = Path(f).name.split(".")[0]
    brain = strip(ants.n4_bias_field_correction(ants.image_read(f)))
    reg = ants.registration(template, brain, type_of_transform="Affine")
    v = crop(reg["warpedmovout"].numpy())
    v = np.where(v > 1e-3 * v.max(), v, 0)
    v = (v / v[v>0].mean()).astype(np.float32)
    np.save(out/f"{sid}.npy", v)
    m = v > 0
    edge = int(sum(m.take(i, axis=ax).sum() for ax in range(3) for i in (0, -1)))
    dice = 2*(m & tm).sum()/(m.sum()+tm.sum())
    rows.append([sid, round(float(m.mean()),4), edge, round(float(dice),4)]); mids.append((sid, v[:,:,80]))
    print(rows[-1], flush=True)
with open("/kaggle/working/qc.csv","w") as fh:
    w = csv.writer(fh); w.writerow(["scan_id","nonzero_fraction","face_voxels","dice_template"]); w.writerows(rows)
n = len(mids); c = min(n, 8); r = int(np.ceil(n/c))
fig, ax = plt.subplots(r, c, figsize=(2*c, 2.4*r), squeeze=False)
for a in ax.flat: a.axis("off")
for a, (sid, s) in zip(ax.flat, mids):
    a.imshow(s.T, cmap="gray", origin="lower"); a.set_title(sid, fontsize=8)
plt.tight_layout(); plt.savefig("/kaggle/working/qc.png", dpi=90)
shutil.rmtree(cache)
