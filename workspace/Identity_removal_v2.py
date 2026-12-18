# =====================================================================
# Identity removal / Edit table v2: Leave-out + Ensemble classifier
#   For each split (N_SPLITS):
#     - Train len(PROBE_SEEDS) classifiers on the training part (all subjects, including part of S7 recordings), average probabilities = ensemble
#     - The test set is the left-out recordings of S7 in this split (unseen by classifiers)
#     - Each experiment (sample_flow / edit_flow × empty identity / target) is run only on these recordings
#   Accumulate results across all splits (sum counts, average MAE / MMD)
#   Targets only include people recognizable across recordings: S2, S3, S5 (S1 0/5, S9 1/5, S4 only 1, not used)
#   Reference row: real S7 left-out recordings; real target left-out recordings (gives an "upper bound" for p_target and MMD→target)
# Run in the flow_matching2 environment
# =====================================================================
import argparse
import json
import numpy as np
import torch

exec(open("/home/tianyi/phd/Flow_matching_unet_centroid_adv/workspace/sage_in_all.py").read())  

R = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs"
ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=7)
ap.add_argument("--n_splits", type=int, default=5)
ap.add_argument("--run", default="v5_cent05_s0_261205")
args, _ = ap.parse_known_args()
FOLD = args.fold
RUN = args.run
STEPS = 50
T0_EDIT = 0.5
TARGETS = [None] + [t for t in (1, 2, 3, 5, 8, 10) if t != FOLD]   
GEN_SEEDS = [0, 1]
PROBE_SEEDS = [0, 1, 2, 3, 4]
N_SPLITS = args.n_splits
device = "cuda:0" if torch.cuda.is_available() else "cpu"

import os
CKPT = f"{R}/{RUN}/fold_{FOLD}/iter4000.pt"
assert os.path.isfile(CKPT), f"cannot find {CKPT}"
model, ck = load_ckpt(CKPT)
s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}
TARGETS = [t for t in TARGETS if t is None or t in s2i]
print("targets used:", TARGETS)
D = load_fold_tensors(FOLD)
n_tr = len(D["x1_tr"])
X_all = torch.cat([D["x1_tr"], D["x1_va"]])
subs = np.concatenate([D["s_tr"], D["s_va"]]).astype(int)
acts = np.concatenate([np.asarray(D["a_tr"].cpu()), np.asarray(D["a_va"].cpu())]).astype(int)
classes = sorted(set(subs.tolist()))
y = np.array([classes.index(s) for s in subs])
K = len(classes)
N_ACT = 6                                   # 动作类别数（标签 0–5）



def mmd_rbf(X, Y, sigma=None):
    """Unbiased MMD² (RBF kernel). X: [n, d], Y: [m, d]. If sigma=None, use median heuristic."""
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


def FID():
    # Compute Fréchet Inception Distance (FID) between two sets of features
    # X: features of generated samples, X_ref: features of real samples
    X = X.double(); X_ref = X_ref.double()
    mu_X, sigma_X = X.mean(0), torch.cov(X.T)
    mu_X_ref, sigma_X_ref = X_ref.mean(0), torch.cov(X_ref.T)
    diff = mu_X - mu_X_ref
    covmean = torch.linalg.sqrtm(sigma_X @ sigma_X_ref)
    if not torch.isfinite(covmean).all():
        covmean = torch.zeros_like(sigma_X)
    fid = diff.dot(diff) + torch.trace(sigma_X + sigma_X_ref - 2 * covmean)
    return fid.item()


def split_train_held(subs, acts, held_frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    tr, he = [], []
    for s in np.unique(subs):
        for a_ in np.unique(acts[subs == s]):
            idx = np.where((subs == s) & (acts == a_))[0]
            rng.shuffle(idx)
            k = min(int(round(len(idx) * held_frac)), len(idx) - 1)
            he += idx[:k].tolist()
            tr += idx[k:].tolist()
    return np.array(tr), np.array(he)


class Ensemble:
    def __init__(self, X, y_, X_ref_s7, X_ref_others):
        self.nets = [train_probe(X, y_, K, epochs=150, seed=s, device=device) for s in PROBE_SEEDS]
        # MMD bandwidth for each classifier: S7 training part vs other subjects' training part
        self.sig = [mmd_rbf(self.emb(i, X_ref_s7), self.emb(i, X_ref_others))[1] for i in range(len(self.nets))]

    @torch.no_grad()
    def emb(self, i, x):
        xw, _ = make_windows(x)
        return self.nets[i].embed(xw).cpu()

    @torch.no_grad()
    def predict(self, x):
        P = np.mean([probe_predict(n_, x, K)[1] for n_ in self.nets], axis=0)
        return P.argmax(1)

    def mmd(self, x, x_ref):
        if len(x_ref) < 2 or len(x) < 2:
            return float("nan")
        return float(np.mean([mmd_rbf(self.emb(i, x), self.emb(i, x_ref), sigma=self.sig[i])[0]
                              for i in range(len(self.nets))]))


class ActEnsemble:
    """Action classifier ensemble: same approach as identity classifier (only use the training part of this split, 5 seeds, average probabilities)"""
    def __init__(self, X, a_):
        self.nets = [train_probe(X, a_, N_ACT, epochs=150, seed=100 + s, device=device) for s in PROBE_SEEDS]

    @torch.no_grad()
    def predict(self, x):
        return np.mean([probe_predict(n_, x, N_ACT)[1] for n_ in self.nets], axis=0).argmax(1)


@torch.no_grad()
def integrate(x_start, t_start, sid, c, a):
    n = x_start.shape[0]
    k_steps = max(1, int(round(STEPS * (1 - t_start))))
    grid = torch.linspace(t_start, 1.0, k_steps + 1, device=device)
    x = x_start.clone()

    def vel(x_, t_):
        tt = torch.full((n,), float(t_), device=device)
        return model(xt=x_, t=tt, cond=c, subject_id=sid, action_id=a, alpha=0.0, is_test=False)[0]

    for k in range(k_steps):
        t, dt = grid[k], grid[k + 1] - grid[k]
        x_mid = x + 0.5 * dt * vel(x, t)
        x = x + dt * vel(x_mid, t + 0.5 * dt)
    return robust_norm(x.clamp(-1.2, 1.2))


# Accumulator: each row records count and sample-weighted MAE / MMD
acc = {}


def add(row, x, tgt, ens, x_src, ref_s7, ref_tgt, a_true):
    """a_true: 这批谱图"应该是"的动作（numpy，长度 = len(x)）"""
    pred = ens.predict(x)
    r = acc.setdefault(row, dict(n=0, src=0, tgt=0, act=0, mae=0.0, mmd_s7=[], mmd_tgt=[]))
    r["n"] += len(x)
    r["act"] += int((act_ens.predict(x) == a_true).sum())                           
    r["src"] += int((pred == classes.index(FOLD)).sum())
    if tgt is not None:
        r["tgt"] += int((pred == classes.index(tgt)).sum())
    if x_src is not None:
        r["mae"] += float((x - x_src).abs().mean(dim=(1, 2, 3)).sum())
    r["mmd_s7"].append(ens.mmd(x, ref_s7))
    if tgt is not None:
        r["mmd_tgt"].append(ens.mmd(x, ref_tgt[tgt]))


for sp in range(N_SPLITS):
    tr, he = split_train_held(subs, acts, seed=sp)
    s7_he = he[subs[he] == FOLD]
    if len(s7_he) == 0:
        print(f"split {sp}: S{FOLD} no recording，skipping")
        continue
    s7_tr = tr[subs[tr] == FOLD]
    ens = Ensemble(X_all[tr], y[tr], X_all[s7_tr], X_all[tr[subs[tr] != FOLD]])
    act_ens = ActEnsemble(X_all[tr], acts[tr])
    ref_s7 = X_all[s7_tr]                                                   
    ref_tgt = {t: X_all[tr[subs[tr] == t]] for t in TARGETS if t is not None}

    va_idx = torch.as_tensor(s7_he - n_tr, device=device)                
    x_src, c, a = D["x1_va"][va_idx], D["c_va"][va_idx], D["a_va"][va_idx]
    n = len(x_src)
    a_src = acts[s7_he]                                    

    add(f"real S{FOLD} (held-out)", x_src, None, ens, x_src, ref_s7, ref_tgt, acts[s7_he])
    for t in TARGETS:
        if t is None:
            continue
        t_he = he[subs[he] == t]
        if len(t_he):
            add(f"real S{t} (held-out, target ref)", X_all[t_he], t, ens, None, ref_s7, ref_tgt, acts[t_he])

    for t in TARGETS:
        name = "null" if t is None else f"S{t}"
        sid = torch.full((n,), -1 if t is None else s2i[t], device=device, dtype=torch.long)
        for gs in GEN_SEEDS:
            g = torch.Generator(device=device).manual_seed(1000 * sp + gs)
            noise = torch.randn(x_src.shape, generator=g, device=device)
            add(f"sample_flow → {name}", integrate(noise, 0.0, sid, c, a), t, ens, x_src, ref_s7, ref_tgt, a_src)
            x_t0 = (1 - T0_EDIT) * noise + T0_EDIT * x_src
            add(f"edit_flow(t0={T0_EDIT}) → {name}", integrate(x_t0, T0_EDIT, sid, c, a), t, ens, x_src, ref_s7, ref_tgt, a_src)
    print(f"split {sp} done  (S7 held n={n})")


if f"real S{FOLD} (held-out)" not in acc:
    raise SystemExit(f"S{FOLD} has no held-out recording in any split, this fold cannot be used for identity removal experiments")
rows = {}
for k, r in acc.items():
    rows[k] = dict(n=r["n"], p_S7=r["src"] / r["n"], act_acc=r["act"] / r["n"],
                   p_tgt=(r["tgt"] / r["n"]) if r["mmd_tgt"] else float("nan"),
                   mae=(r["mae"] / r["n"]) if r["mae"] else float("nan"),
                   mmd_S7=float(np.nanmean(r["mmd_s7"])),
                   mmd_tgt=float(np.nanmean(r["mmd_tgt"])) if r["mmd_tgt"] else float("nan"))
p_ref = rows[f"real S{FOLD} (held-out)"]["p_S7"]
for r in rows.values():
    r["removed"] = (1 - r["p_S7"] / p_ref) if p_ref > 0 else float("nan")   # Meaningless if the source subject cannot be recognized

print(f"\nfold {FOLD} | {N_SPLITS} splits × {len(PROBE_SEEDS)} probes (ensemble) | gen seeds {GEN_SEEDS} | p_ref={p_ref:.2f}")
print(f"{'experiment':36s} {'n':>4s} {'p_src':>6s} {'removed':>8s} {'p_tgt':>6s} {'MAE':>7s} {'MMD→src':>8s} {'MMD→tgt':>8s} {'action':>7s}")
for k, r in rows.items():
    print(f"{k:36s} {r['n']:4d} {r['p_S7']:6.2f} {r['removed']:8.2f} {r['p_tgt']:6.2f} "
          f"{r['mae']:7.4f} {r['mmd_S7']:8.4f} {r['mmd_tgt']:8.4f} {r['act_acc']:7.2f}")
json.dump(dict(rows=rows, p_ref=p_ref, run=RUN, splits=N_SPLITS, probe_seeds=PROBE_SEEDS, gen_seeds=GEN_SEEDS),
          open(f"identity_removal_v2_{RUN}_fold{FOLD}.json", "w"), indent=1)



