"""
Generation quality on TI for SAGE and the two baselines, with the SAME probes and the SAME data
preparation as the RT-Pose evaluation (MMD² in identity-probe feature space; FID supplementary).

Size / padding handling (the important part):
  * Real data: ti_har_spec64.npz (64 Doppler x 50 frames) padded to 64 frames with each sample's
    minimum, then robust_norm -- exactly as in train_ti.py / eval_ti.py.
  * Baselines: their pred_test_raw.npy is in the ORIGINAL units, so it goes through the same
    robust_norm as the real data, then frames 50..63 are re-padded with each sample's minimum.
  * SAGE: sampled here with the null identity, then re-padded the same way.
  * Temporal ratio is computed on the 50 real frames only.
  * MSE / MAE are not reported: all models are conditioned on the action only, so a generated sample
    is not meant to match one particular real recording.

Usage (one fold per call, like the RT-Pose script):
  python eval_ti_generation.py --fold 1
  for f in 1 2 3 4 5 6 7 8 9 10; do python eval_ti_generation.py --fold $f; done
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy import linalg

exec(open("/home/tianyi/phd/Flow_matching_unet_centroid_adv/workspace/sage_in_all.py").read())   # function-only library

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--sage_seeds", default="0,1")
FOLD = ap.parse_args().fold
SAGE_SEEDS = [int(s) for s in ap.parse_args().sage_seeds.split(",")]

TI_NPZ = "/External22tb/tianyi/TI/ti_har_spec64.npz"
R = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_TI_runs"
SAGE_CK = f"{R}/ti_nosim_noorth_s0/fold_{FOLD}/last.pt"
BASELINES = {
    "Diffusion + action": f"{R}/Diffusion_s0_ACTION/fold_{FOLD}/pred_test_raw.npy",
    "Transformer + action": f"{R}/Transformer_s0_ACTION/fold_{FOLD}/pred_test_raw.npy",
}
OUT_DIR = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/RESULTSSSSSSSSSSSSS/ti_eval"
PROBE_SEEDS = [0, 1, 2, 3, 4]
W_REAL, W_PAD = 50, 64
SAGE_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
device = SAGE_DEVICE
os.makedirs(OUT_DIR, exist_ok=True)


# ------------------------------------------------------------------ data (as in eval_ti.py)
_z = np.load(TI_NPZ, allow_pickle=True)
_ACTS = [str(a) for a in _z["act_names"]]
_SUBJ = np.array([int(str(g)[1:]) for g in _z["subject"]])
_ACT = np.array([_ACTS.index(str(a)) for a in _z["action"]])
_spec = _z["spec"].astype(np.float32)[..., :W_REAL]


def pad_np(a):
    """(N, 64, 50) -> (N, 64, 64), frames 50..63 = each sample's minimum."""
    out = np.empty(a.shape[:-1] + (W_PAD,), np.float32)
    out[:] = a.min(axis=(-2, -1), keepdims=True)
    out[..., :W_REAL] = a[..., :W_REAL]
    return out


def T(a):
    """numpy (N, 64, 64) in original units -> robust_norm tensor (N, 1, 64, 64), same as the real data."""
    return robust_norm(torch.from_numpy(np.ascontiguousarray(a)).float().unsqueeze(1).to(device))


def repad(x):
    """tensor (N, 1, 64, 64): frames 50..63 = each sample's minimum over the real frames."""
    x = x.clone()
    x[..., W_REAL:] = x[..., :W_REAL].amin(dim=(2, 3), keepdim=True)
    return x


tr, te = _SUBJ != FOLD, _SUBJ == FOLD
X_tr, gt = T(pad_np(_spec[tr])), T(pad_np(_spec[te]))
s_tr = _SUBJ[tr]
a_te = torch.from_numpy(_ACT[te]).long().to(device)
assert FOLD not in set(s_tr.tolist())


# ------------------------------------------------------------------ metrics
def mmd_rbf(X, Y, sigma=None):
    X = X.double(); Y = Y.double()
    Z = torch.cat([X, Y]); D2 = torch.cdist(Z, Z) ** 2
    if sigma is None:
        sigma = torch.sqrt(D2[D2 > 0].median() / 2).item()
    K = torch.exp(-D2 / (2 * sigma ** 2)); n, m = len(X), len(Y)
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    v = (Kxx.sum() - Kxx.diag().sum()) / (n * (n - 1)) + (Kyy.sum() - Kyy.diag().sum()) / (m * (m - 1)) - 2 * Kxy.mean()
    return v.item(), sigma


def FID(X, X_ref, eps=1e-6):
    X = X.double().cpu().numpy(); X_ref = X_ref.double().cpu().numpy()
    mu1, mu2 = X.mean(0), X_ref.mean(0)
    s1, s2 = np.cov(X, rowvar=False), np.cov(X_ref, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1 + s2 - 2 * covmean.real))


classes = sorted(set(s_tr.tolist()))
nets = [train_probe(X_tr, np.array([classes.index(s) for s in s_tr]), len(classes), epochs=150, seed=s, device=device)
        for s in PROBE_SEEDS]
emb = lambda n, x: probe_embed(n, x).detach().cpu()
with torch.no_grad():
    E_gt = [emb(n, gt) for n in nets]
    E_oth = [emb(n, X_tr) for n in nets]
sig = [mmd_rbf(a, b)[1] for a, b in zip(E_gt, E_oth)]
ref = [mmd_rbf(a, b, sigma=s)[0] for a, b, s in zip(E_gt, E_oth, sig)]
fid_ref = [FID(a, b) for a, b in zip(E_gt, E_oth)]


def metrics(p):
    assert p.shape == gt.shape, (p.shape, gt.shape)
    with torch.no_grad():
        E_p = [emb(n, p) for n in nets]
    return dict(
        time_std_ratio=(p[..., :W_REAL].std(dim=3).mean() / gt[..., :W_REAL].std(dim=3).mean()).item(),
        mmd_to_gt=[mmd_rbf(e, g, sigma=s)[0] for e, g, s in zip(E_p, E_gt, sig)],
        mmd_to_others=[mmd_rbf(e, o, sigma=s)[0] for e, o, s in zip(E_p, E_oth, sig)],
        fid_to_gt=[FID(e, g) for e, g in zip(E_p, E_gt)],
        fid_to_others=[FID(e, o) for e, o in zip(E_p, E_oth)],
    )


# ------------------------------------------------------------------ predictions
preds = {}
for name, path in BASELINES.items():
    if not os.path.isfile(path):
        print(f"skip {name}: missing {path}"); continue
    P = np.load(path)                                          # (seeds, N, 1, 64, 64), original units
    meta = np.load(path.replace("pred_test_raw.npy", "pred_test_meta.npz"))
    assert (meta["idx"] == np.where(te)[0]).all(), f"{name}: test recordings / order differ"
    preds[name] = [repad(T(p[:, 0])) for p in P]

if os.path.isfile(SAGE_CK):
    model, ck = load_ckpt(SAGE_CK)
    sid = torch.full((len(gt),), -1, device=device, dtype=torch.long)
    with torch.no_grad():
        preds["SAGE (no identity)"] = [repad(sample_flow(model, torch.zeros_like(gt), sid, a_te, steps=50, seed=s))
                                       for s in SAGE_SEEDS]
    del model; torch.cuda.empty_cache()
else:
    print(f"skip SAGE: missing {SAGE_CK}")

# ------------------------------------------------------------------ figures (same layout as the baselines)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a_np = a_te.cpu().numpy()
rows_fig = [int(np.where(a_np == k)[0][0]) for k in range(len(_ACTS)) if (a_np == k).any()]
show = lambda x: x[0, :, :W_REAL].cpu().numpy()                        # (1, 64, 64) -> (64, 50)
vmin, vmax = np.percentile(gt[..., :W_REAL].cpu().numpy(), [1, 99])   # one colour scale per fold


def grid(cols, path, title_prefix=""):
    fig, ax = plt.subplots(len(rows_fig), len(cols), figsize=(2.6 * len(cols), 1.9 * len(rows_fig)), squeeze=False)
    for i, r in enumerate(rows_fig):
        for k, (name, X) in enumerate(cols):
            ax[i, k].imshow(show(X[r]), aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
            ax[i, k].set_xticks([]); ax[i, k].set_yticks([])
            if i == 0:
                ax[i, k].set_title(name, fontsize=20)
        ax[i, 0].set_ylabel(_ACTS[a_np[r]], fontsize=18)
    plt.tight_layout(); plt.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("saved", path)


# (1) SAGE alone, same layout as the diffusion check_test.png: real | seed 0 | seed 1
if "SAGE (no identity)" in preds:
    sage_dir = os.path.dirname(SAGE_CK)
    grid([(f"real S{FOLD}", gt)] + [(f"SAGE seed {s}", p) for s, p in zip(SAGE_SEEDS, preds["SAGE (no identity)"])],
         f"{sage_dir}/check_test.png")

# (2) all methods side by side: real | SAGE | Diffusion | Transformer (first seed of each)
order = [m for m in ("SAGE (no identity)", "Diffusion + action", "Transformer + action") if m in preds]
grid([(f"real S{FOLD}", gt)] + [(m.replace(" (no identity)", "").replace(" + action", ""), preds[m][0]) for m in order],
     f"{OUT_DIR}/compare_fold{FOLD}.png")


rows = {}
for name, plist in preds.items():
    ms = [metrics(p) for p in plist]
    r = dict(time_std_ratio=float(np.mean([m["time_std_ratio"] for m in ms])))
    for k in ("mmd_to_gt", "mmd_to_others", "fid_to_gt", "fid_to_others"):
        per_probe = np.mean([m[k] for m in ms], axis=0)          # average over generation seeds
        r[k], r[k + "_std"] = float(per_probe.mean()), float(per_probe.std())
    r["n_gen_seeds"] = len(plist)
    r["diversity"] = float(np.mean([(p[:, None] - p[None]).abs().mean().item() for p in plist]))
    rows[name] = r

print(f"\nTI test S{FOLD} ({len(gt)} recordings) | {len(nets)} probes trained on training subjects only")
print(f"Reference: real S{FOLD} vs others  MMD² {np.mean(ref):.3f} ± {np.std(ref):.3f} | FID {np.mean(fid_ref):.2f} ± {np.std(fid_ref):.2f}")
print(f"{'Method':<24}{'TimeRatio':>10}{'MMD²→S' + str(FOLD):>18}{'MMD²→others':>18}{'FID→S' + str(FOLD):>18}{'FID→others':>18}{'diversity':>11}")
for name, r in rows.items():
    print(f"{name:<24}{r['time_std_ratio']:>10.2f}"
          f"{r['mmd_to_gt']:>10.3f} ± {r['mmd_to_gt_std']:.3f}{r['mmd_to_others']:>10.3f} ± {r['mmd_to_others_std']:.3f}"
          f"{r['fid_to_gt']:>10.2f} ± {r['fid_to_gt_std']:.2f}{r['fid_to_others']:>10.2f} ± {r['fid_to_others_std']:.2f}"
          f"{r['diversity']:>11.4f}")

os.makedirs(OUT_DIR, exist_ok=True)
out = f"{OUT_DIR}/generation_with_baselines_fold{FOLD}.json"
json.dump(dict(fold=FOLD, ref=ref, fid_ref=fid_ref, sigma=sig, probe_seeds=PROBE_SEEDS, rows=rows),
          open(out, "w"), indent=1)
print("saved", out)