
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=7)
ap.add_argument("--n_show", type=int, default=6)
ap.add_argument("--identity", action="store_true", help="Also plot SAGE → specified identity columns")
args = ap.parse_args()
FOLD = args.fold

FM = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs"
DS = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs"
NPZ = f"/home/tianyi/phd/Flow_matching_unet_centroid_adv/necessaties/fold_{FOLD}.npz"


METHODS = [
    ("Transformer",            f"{DS}/baseline_transformer_s0/fold_{FOLD}/pred_test.npy", None),
    ("Transformer + action",   f"{FM}/baseline_transformer_s0_action/fold_{FOLD}/pred_test.npy", None),
    ("Diffusion",              f"{FM}/Diffusion_transformer_s0/fold_{FOLD}/pred_test.npy", None),
    ("Diffusion + action",     f"{FM}/Diffusion_transformer_s0_ACTION/fold_{FOLD}/pred_test.npy", None),
    ("SAGE",                   f"{FM}/v5_cent05_s0_261205/fold_{FOLD}/sage_pred_test.npz", "null"),
    ("SAGE w/o sim",           f"{DS}/v5_cent05_nosim_s0/fold_{FOLD}/sage_pred_test.npz", "null"),
]
ID_RUN = f"{DS}/v5_cent05_nosim_s0/fold_{FOLD}/sage_pred_test.npz"   
ROWS = None             
OUT = f"all_methods_fold{FOLD}{'_identity' if args.identity else ''}.png"

d = np.load(NPZ)
names = [str(x) for x in d["names_test"]]
N = len(names)


def to_nhw(x):
    """Uniform to [N, H, W]"""
    x = np.asarray(x)
    if x.ndim == 5:            
        x = x[0]
    if x.ndim == 4:            
        x = x[:, 0]
    assert x.ndim == 3, f"shape incorrect：{x.shape}"
    return x


def load(path, key):
    if not os.path.isfile(path):
        return None, "file doesn't exist"
    f = np.load(path)
    if key is not None:                                   
        if key not in f.files:
            return None, f"no key {key} (have {f.files})"
        if "names_test" in f.files and [str(x) for x in f["names_test"]] != names:
            return None, "test sequence order inconsistent with npz"
        x = f[key]
    else:
        x = f
    x = to_nhw(x)
    if len(x) != N:
        return None, f"number of segments {len(x)} ≠ npz's {N}"
    return x, None


cols = [("GT", d["real_test"]), ("Sim input", d["sim_test"])]
for name, path, key in METHODS:
    x, err = load(path, key)
    if err:
        print(f"Skipping {name}: {err}  ({path})")
    else:
        cols.append((name, x))
if args.identity:
    if os.path.isfile(ID_RUN):
        f = np.load(ID_RUN)
        for k in sorted(k for k in f.files if k.startswith("S") and k[1:].isdigit()):
            x, err = load(ID_RUN, k)
            if not err:
                cols.append((f"SAGE → {k}", x))
    else:
        print(f"Skipping identity columns: {ID_RUN} doesn't exist")

rows = [names.index(r) for r in ROWS] if ROWS else list(range(min(args.n_show, N)))
acts = d["act_test"] if "act_test" in d.files else None

fig, ax = plt.subplots(len(rows), len(cols), figsize=(2.4 * len(cols), 1.7 * len(rows)), squeeze=False)
for i, r in enumerate(rows):
    for k, (name, X) in enumerate(cols):
        ax[i, k].imshow(X[r], aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
        ax[i, k].set_xticks([]); ax[i, k].set_yticks([])
        if i == 0:
            ax[i, k].set_title(name, fontsize=17)
    label = names[r] + (f"\naction {int(acts[r]) + 1}" if acts is not None else "")
    ax[i, 0].set_ylabel(label, fontsize=17)
# Draw a separator line between GT and other columns (GT is the reference, not a method)
for i in range(len(rows)):
    for sp in ax[i, 0].spines.values():
        sp.set_edgecolor("#B4621A"); sp.set_linewidth(2)
fig.suptitle(f"Held-out subject S{FOLD}: generated Doppler spectrograms "
             , fontsize=20)
plt.tight_layout()
plt.savefig(OUT, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT}: {len(rows)} rows × {len(cols)} cols ({', '.join(c[0] for c in cols)})")