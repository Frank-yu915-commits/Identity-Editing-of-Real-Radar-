import argparse, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
exec(open("/home/tianyi/phd/Flow_matching_unet_centroid_adv/workspace/sage_in_all.py").read())   # function-only library


ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--run", default="v5_cent05_s0_261205")       # final model
ap.add_argument("--n_show", type=int, default=4)                       # held-out recordings to show
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])   # editing-noise seeds
args = ap.parse_args()

R = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs"
OUT_DIR = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/RESULTSSSSSSSSSSSSS/figures_edit_ablation_WITH_SIMULATION"
os.makedirs(OUT_DIR, exist_ok=True)
STEPS, T0 = 50, 0.5                                           # same settings as the evaluation
device = "cuda:0" if torch.cuda.is_available() else "cpu"


model, ck = load_ckpt(f"{R}/{args.run}/fold_{args.fold}/iter4000.pt")
model.to(device).eval()
s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}
D = load_fold_tensors(args.fold, device=device)
targets = sorted(s2i)   

sub_tr = np.array([int(m[0]) for m in D["meta_tr"]])
act_tr = D["a_tr"].cpu().numpy().astype(int)
covered = {t: set(act_tr[sub_tr == t].tolist()) for t in targets}

def integrate(x_start, t_start, sid, c, a):
    """Midpoint integration from t_start to 1 (same as Identity_removal_v2.py)."""
    k_steps = max(1, int(round(STEPS * (1 - t_start))))
    grid = torch.linspace(t_start, 1.0, k_steps + 1, device=device)
    x = x_start.clone()
    def vel(x_, t_):
        tt = torch.full((x_.shape[0],), float(t_), device=device)
        return model(xt=x_, t=tt, cond=c, subject_id=sid, action_id=a, alpha=0.0, is_test=False)[0]
    for k in range(k_steps):
        t, dt = grid[k], grid[k + 1] - grid[k]
        x_mid = x + 0.5 * dt * vel(x, t)
        x = x + dt * vel(x_mid, t + 0.5 * dt)
    return robust_norm(x.clamp(-1.2, 1.2))



n = min(args.n_show, len(D["x1_va"]))
x_src, c, a = D["x1_va"][:n], D["c_va"][:n], D["a_va"][:n]
names = [f"S{m[0]}-{m[1]}" for m in D["meta_va"][:n]]
ref = [None, None] + [D["x1_tr"][np.where(sub_tr == t)[0][0]] for t in targets]

# ---- one figure per seed ----
for seed in args.seeds:
    g = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(x_src.shape, generator=g, device=device)
    x_t0 = (1 - T0) * noise + T0 * x_src

    cols = [("Source (real)", x_src)]
    with torch.no_grad():
        for t in [None] + targets:
            sid = torch.full((n,), -1 if t is None else s2i[t], device=device, dtype=torch.long)
            cols.append(("→ null" if t is None else f"→ S{t}", integrate(x_t0, T0, sid, c, a)))

    fig, ax = plt.subplots(n + 1, len(cols), figsize=(2.0 * len(cols), 1.6 * (n + 1)), squeeze=False)
    for k, (title, X) in enumerate(cols):
        ax[0, k].set_title(title, fontsize=20)
        if ref[k] is not None:
            ax[0, k].imshow(ref[k][0].cpu().numpy(), aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
        for r in range(n):
            ax[r + 1, k].imshow(X[r, 0].cpu().numpy(), aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
            if k >= 2 and int(a[r]) not in covered[targets[k - 2]]:
                ax[r + 1, k].text(0.02, 0.9, f"no a{int(a[r]) + 1}", color="white", fontsize=13,
                                  transform=ax[r + 1, k].transAxes, va="top")
    for r in range(n + 1):
        for k in range(len(cols)):
            ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
    ax[0, 0].set_ylabel("target\n(real example)", fontsize=15)
    for r in range(n):
        ax[r + 1, 0].set_ylabel(f"{names[r]}\naction {int(a[r]) + 1}", fontsize=15)
    fig.suptitle(f"Identity editing, held-out S{args.fold} (t0 = {T0}, {args.run}, seed {seed})", fontsize=20)
    plt.tight_layout()

    # run name + seed in the file name, so orth / no-orth and seeds don't overwrite each other
    out = f"{OUT_DIR}/edit_grid_fold{args.fold}_{args.run}_seed{seed}.png"
    plt.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("saved", out)