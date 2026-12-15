
import json
import os
import numpy as np
import torch

from scipy import linalg

def mmd_rbf(X, Y, sigma=None):
    
    X = X.double(); Y = Y.double()
    Z = torch.cat([X, Y])
    D2 = torch.cdist(Z, Z) ** 2
    if sigma is None:
        sigma = torch.sqrt(D2[D2 > 0].median() / 2).item()
    K = torch.exp(-D2 / (2 * sigma ** 2))
    n, m = len(X), len(Y)
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    mmd = (Kxx.sum() - Kxx.diag().sum()) / (n * (n - 1)) \
        + (Kyy.sum() - Kyy.diag().sum()) / (m * (m - 1)) \
        - 2 * Kxy.mean()
    return mmd.item(), sigma



def FID(X, X_ref, eps=1e-6):
    """Fréchet distance between two feature sets.
    X: generated features (N, D); X_ref: real features (M, D)."""
    X = X.double().cpu().numpy(); X_ref = X_ref.double().cpu().numpy()
    mu1, mu2 = X.mean(0), X_ref.mean(0)
    s1, s2 = np.cov(X, rowvar=False), np.cov(X_ref, rowvar=False)

    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        # singular product: add a small offset to both covariances and retry
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = covmean.real            # drop tiny imaginary parts from numerical error

    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1 + s2 - 2 * covmean))


exec(open("/home/tianyi/phd/Flow_matching_unet_centroid_adv/workspace/sage_in_all.py").read())   

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, required=True)
FOLD = ap.parse_args().fold

PROBE_SEEDS = [0, 1, 2, 3, 4]
NPZ = f"/home/tianyi/phd/Flow_matching_unet_centroid_adv/necessaties/fold_{FOLD}.npz"
PRED_FILES = {                                                  
    "Transformer": f"/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs/baseline_transformer_s0_action/fold_{FOLD}/pred_test.npy",
    "Transformer_no_ACTION": f"/home/tianyi/phd/Diff-SRG/SAGE_v4_runs/baseline_transformer_s0/fold_{FOLD}/pred_test.npy",
    "Diffusion": f"/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs/Diffusion_transformer_s0_ACTION/fold_{FOLD}/pred_test.npy",
    "Diffusion_no_ACTION": f"/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs/Diffusion_transformer_s0/fold_{FOLD}/pred_test.npy",
}


SAGE_NPZ = f"/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs/v5_cent05_s0_261205/fold_{FOLD}/sage_pred_test.npz"
SAGE_no_simulation = f"/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs/v5_cent05_nosim_s0/fold_{FOLD}/sage_pred_test.npz"
SAGE_no_orth = f"/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs/v5_cent05_nosim_s0_no_orth/fold_{FOLD}/sage_pred_test.npz"

SAGE_FILES = {
    "SAGE (no identity)": SAGE_NPZ,
    "SAGE w/o simulation (no identity)": SAGE_no_simulation,
    "SAGE w/o orthogonality (no identity)": SAGE_no_orth
}

device = "cuda:0" if torch.cuda.is_available() else "cpu"

assert os.path.isfile(NPZ), f"missing {NPZ}"
PRED_FILES = {k: v for k, v in PRED_FILES.items() if os.path.isfile(v) or print(f"skip {k}: no predictions for fold {FOLD}")}
SAGE_FILES = {k: v for k, v in SAGE_FILES.items() if os.path.isfile(v) or print(f"skip {k}: no predictions for fold {FOLD}")}

    

d = np.load(NPZ)
T = lambda a: torch.from_numpy(np.asarray(a)).float()[:, None].to(device)     # [N,64,298] → [N,1,64,298]


X_tr = torch.cat([T(d["real_train"]), T(d["real_val"])])
s_tr = np.concatenate([d["subj_train"], d["subj_val"]]).astype(int)
assert FOLD not in set(s_tr.tolist()), "held-out subject found in the probe training data"
gt = T(d["real_test"])
classes = sorted(set(s_tr.tolist()))
nets = [train_probe(X_tr, np.array([classes.index(s) for s in s_tr]), len(classes), epochs=150, seed=s, device=device)
        for s in PROBE_SEEDS]


def embed(net, x):
    with torch.no_grad():
        xw, _ = make_windows(x)
        return net.embed(xw).cpu()


E_gt = [embed(n_, gt) for n_ in nets]
E_oth = [embed(n_, X_tr) for n_ in nets]
sig = [mmd_rbf(a, b)[1] for a, b in zip(E_gt, E_oth)]           
ref = [mmd_rbf(a, b, sigma=s)[0] for a, b, s in zip(E_gt, E_oth, sig)]
fid_ref = [FID(a, b) for a, b in zip(E_gt, E_oth)]


preds = {}

#For baseline models
for name, path in PRED_FILES.items():
    p = np.load(path)
    preds[name] = [torch.from_numpy(x).float().to(device) for x in (p if p.ndim == 5 else p[None])]

#For SAGE models
for name, path in SAGE_FILES.items():
    s = np.load(path)
    assert list(s["names_test"]) == list(d["names_test"]), f"{name}: test order differs from the npz"
    preds[name] = [torch.from_numpy(s["null"]).float().to(device)]

#sage = np.load(SAGE_NPZ)
#assert list(sage["names_test"]) == list(d["names_test"]), "SAGE 的测试序列顺序和 npz 不一致"
#preds["SAGE (no identity)"] = [torch.from_numpy(sage["null"]).float().to(device)]
preds["Sim input (no model)"] = [T(d["sim_test"])]


nosim = np.load(SAGE_no_simulation)
assert list(nosim["names_test"]) == list(d["names_test"]), "无仿真模型的测试序列顺序和 npz 不一致"
preds["SAGE w/o simulation (no identity)"] = [torch.from_numpy(nosim["null"]).float().to(device)]



def metrics(p):
    assert p.shape == gt.shape, (p.shape, gt.shape)
    E_p = [embed(n_, p) for n_ in nets]
    return dict(
        mse=((p - gt) ** 2).mean().item(),
        mae=(p - gt).abs().mean().item(),
        time_std_ratio=(p.std(dim=3).mean() / gt.std(dim=3).mean()).item(),
        mmd_to_gt=[mmd_rbf(e, g, sigma=s)[0] for e, g, s in zip(E_p, E_gt, sig)],
        mmd_to_others=[mmd_rbf(e, o, sigma=s)[0] for e, o, s in zip(E_p, E_oth, sig)],
        fid_to_gt=[FID(e, g) for e, g in zip(E_p, E_gt)],
        fid_to_others=[FID(e, o) for e, o in zip(E_p, E_oth)],
    )


rows = {}
for name, plist in preds.items():
    ms = [metrics(p) for p in plist]
    r = {k: float(np.mean([m[k] for m in ms])) for k in ("mse", "mae", "time_std_ratio")}
    for k in ("mmd_to_gt", "mmd_to_others", "fid_to_gt", "fid_to_others"):
        per_probe = np.mean([m[k] for m in ms], axis=0)        
        r[k], r[k + "_std"] = float(per_probe.mean()), float(per_probe.std())
    r["n_gen_seeds"] = len(plist)
    rows[name] = r

print(f"\nTest S{FOLD}（{len(gt)} segments）| Feature extractors: {len(nets)} used, trained only on training subjects")
print(f"Reference：Real S{FOLD} vs Others MMD² = {np.mean(ref):.3f} ± {np.std(ref):.3f}")
print(f"Reference：Real S{FOLD} vs Others FID = {np.mean(fid_ref):.3f} ± {np.std(fid_ref):.3f}")
print(f"{'Method':<22}{'MSE':>8}{'MAE':>8}{'Time Std Ratio':>10}{'MMD²→S' + str(FOLD):>18}{'MMD²→Others':>18}{'FID→S' + str(FOLD):>18}{'FID→Others':>18}")
for name, r in rows.items():
    print(f"{name:<22}{r['mse']:>8.4f}{r['mae']:>8.4f}{r['time_std_ratio']:>10.2f}"
          f"{r['mmd_to_gt']:>10.3f} ± {r['mmd_to_gt_std']:.3f}{r['mmd_to_others']:>10.3f} ± {r['mmd_to_others_std']:.3f}"
          f"{r['fid_to_gt']:>10.3f} ± {r['fid_to_gt_std']:.3f}" f"{r['fid_to_others']:>10.3f} ± {r['fid_to_others_std']:.3f}")

os.makedirs("eval_results_WITH_FID", exist_ok = True)

json.dump(dict(fold=FOLD, ref=ref, fid_ref=fid_ref, sigma=sig, probe_seeds=PROBE_SEEDS, rows=rows),
          open(f"eval_results_WITH_FID/generation_fold{FOLD}.json", "w"), indent=1)

