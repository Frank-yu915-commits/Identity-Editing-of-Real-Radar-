"""
Transformer baseline (same architecture and training recipe as the RT-Pose version) on TI, 10-fold LOSO.

Differences from the RT-Pose version:
  * Self-contained: does NOT exec sage_in_all.py. Data come from ti_har_spec64.npz.
  * TI has no simulation, so the sim part of the input is all zeros; the input is
    [zeros(64 Doppler bins) | one-hot action] per time step, exactly like the diffusion baseline.
    Consequence: the model is deterministic and sees only the action, so it can only learn one
    spectrogram per action (roughly the per-action mean). This is what the baseline can do without sim.
  * Only the 50 real frames are modelled; frames 50..63 are re-padded with each sample's minimum
    before saving, as in the data pipeline.
  * Scaling to [0, 1] uses percentiles of the training subjects only (saved to norm.json), the same as
    train_diffusion_ti.py, and predictions are also saved in the original units for evaluation.
  * Validation: 1 random recording per training subject (as before), used only for early stopping / LR.

Usage:
  python train_transformer_ti.py                  # all 10 folds
  python train_transformer_ti.py --folds 1,2
"""
import os
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import argparse
import json
import random
import re
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TI_NPZ = "/External22tb/tianyi/TI/ti_har_spec64.npz"
OUT = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_TI_runs/Transformer_s0_ACTION"
NUM_ACT = 6
T_VALID = 50          # real frames
T_PAD = 64
SEED = 0
STEPS = 5500
VAL_EVERY = 10
PATIENCE = 30
BATCH = 32
LR = 5e-5
TEMP_W = 1.6
VAL_PER_SUBJECT = 1
device = "cuda:0" if torch.cuda.is_available() else "cpu"

X_KEYS = ["X", "x", "spec", "specs", "data", "doppler"]
S_KEYS = ["subj", "subject", "subjects", "sid"]
A_KEYS = ["act", "action", "actions", "y", "label", "labels"]

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerAutoencoder(nn.Module):
    def __init__(self, input_dim, output_dim, output_seq_len, d_model=256, nhead=8, num_layers=6, dim_feedforward=512):
        super().__init__()
        self.output_seq_len = output_seq_len
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, batch_first=True), num_layers)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, batch_first=True), num_layers)
        self.output_layer = nn.Linear(d_model, output_dim)

    def forward(self, src):
        memory = self.encoder(self.pos_encoder(self.embedding(src)))
        tgt = F.interpolate(memory.transpose(1, 2), size=self.output_seq_len, mode="linear", align_corners=False).transpose(1, 2)
        return self.output_layer(self.decoder(self.pos_encoder(tgt), memory))


# ------------------------------------------------------------------ data
def _pick(d, keys, what):
    for k in keys:
        if k in d.files:
            return d[k]
    raise KeyError(f"no {what} array in {TI_NPZ}; keys are {d.files}")


def load_ti():
    d = np.load(TI_NPZ, allow_pickle=True)
    X = _pick(d, X_KEYS, "spectrogram").astype(np.float32)[:, :, :T_VALID]     # (N, 64 Doppler, 50 time)
    subj = np.array([int(re.sub(r"\D", "", str(s))) for s in _pick(d, S_KEYS, "subject")])
    a = _pick(d, A_KEYS, "action")
    if a.dtype.kind in "US" or a.dtype == object:
        names = sorted(set(map(str, a)))
        act = np.array([names.index(str(s)) for s in a])
    else:
        names, act = None, a.astype(int)
    assert len(np.unique(act)) == NUM_ACT
    return X, subj, act, names


def repad(x_img):
    """(N, 64, 50) -> (N, 64, 64), frames 50..63 = each sample's minimum."""
    N = len(x_img)
    out = np.empty((N, x_img.shape[1], T_PAD), np.float32)
    out[:] = x_img.reshape(N, -1).min(1)[:, None, None]
    out[:, :, :T_VALID] = x_img
    return out

def to_seq(img):
    """(N, 64 Doppler, T) -> (N, T, 64)"""
    return img.transpose(1, 2)



def make_input(n, act, T=T_VALID, n_bins=64):
    """zero 'sim' sequence + one-hot action at every time step -> (N, T, 64 + 6)"""
    zeros = torch.zeros(n, T, n_bins, device=act.device)
    oh = F.one_hot(act.long(), NUM_ACT).float()[:, None, :].expand(-1, T, -1)
    return torch.cat([zeros, oh], dim=2)




def loss_fn(pred, gt):
    mse = F.mse_loss(pred, gt)
    temp = F.mse_loss(pred[:, 1:] - pred[:, :-1], gt[:, 1:] - gt[:, :-1])
    return mse + TEMP_W * temp, mse


# ------------------------------------------------------------------ main
ap = argparse.ArgumentParser()
ap.add_argument("--folds", default=",".join(map(str, range(1, 11))))
args = ap.parse_args()
FOLDS = [int(f) for f in args.folds.split(",")]

X, subj, act_all, act_names = load_ti()
print(f"TI {X.shape}, subjects {sorted(set(subj.tolist()))}, actions {act_names}")

for fold in FOLDS:
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    fold_dir = f"{OUT}/fold_{fold}"
    os.makedirs(fold_dir, exist_ok=True)

    te = np.where(subj == fold)[0]
    pool = np.where(subj != fold)[0]
    assert fold not in set(subj[pool].tolist())

    # scaling from training subjects only
    lo, hi = np.percentile(X[pool], [1, 99])
    scale = lambda a: np.clip((a - lo) / (hi - lo), 0, 1)
    json.dump(dict(lo=float(lo), hi=float(hi), act_names=act_names, t_valid=T_VALID),
              open(f"{fold_dir}/norm.json", "w"), indent=1)

    # validation: VAL_PER_SUBJECT random recordings per training subject
    rng = random.Random(SEED)
    by_sub = defaultdict(list)
    for j in pool:
        by_sub[int(subj[j])].append(int(j))
    val_idx = sorted(sum((rng.sample(js, VAL_PER_SUBJECT) for _, js in sorted(by_sub.items())), []))
    tr_idx = sorted(set(pool.tolist()) - set(val_idx))
    json.dump(dict(train=tr_idx, val=val_idx, test=te.tolist()), open(f"{fold_dir}/split.json", "w"), indent=1)
    print(f"\n==== fold {fold} | train {len(tr_idx)} | val {len(val_idx)} | test S{fold} {len(te)} ====")

    T = lambda a: torch.from_numpy(a).float().to(device)
    Ytr, Yva = to_seq(T(scale(X[tr_idx]))), to_seq(T(scale(X[val_idx])))
    Xtr = make_input(len(tr_idx), torch.from_numpy(act_all[tr_idx]).to(device))
    Xva = make_input(len(val_idx), torch.from_numpy(act_all[val_idx]).to(device))
    Xte = make_input(len(te), torch.from_numpy(act_all[te]).to(device))

    model = TransformerAutoencoder(input_dim=Xtr.shape[2], output_dim=Ytr.shape[2], output_seq_len=T_VALID).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.7, patience=6, min_lr=1e-5)

    best, bad, hist = float("inf"), 0, []
    for step in range(STEPS):
        model.train()
        b = torch.randint(0, len(Xtr), (min(BATCH, len(Xtr)),), device=device)
        loss, _ = loss_fn(model(Xtr[b]), Ytr[b])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % VAL_EVERY == 0:
            model.eval()
            with torch.no_grad():
                v_loss, v_mse = loss_fn(model(Xva), Yva)          # early stopping / LR on validation only
            hist.append(dict(step=step + 1, train=loss.item(), val=v_loss.item(), val_mse=v_mse.item()))
            sched.step(v_loss.item())
            if v_loss.item() < best:
                best, bad = v_loss.item(), 0
                torch.save(model.state_dict(), f"{fold_dir}/best_val.pt")
            else:
                bad += 1
            if (step + 1) % 500 == 0:
                print(f"  step {step + 1} | train {loss.item():.4f} | val {v_loss.item():.4f} | best {best:.4f}")
            if bad >= PATIENCE:
                print(f"  early stop at step {step + 1}")
                break

    # ---- test: generate for every recording of the held-out subject (same action labels)
    model.load_state_dict(torch.load(f"{fold_dir}/best_val.pt", map_location=device))
    model.eval()
    with torch.no_grad():
        pred = model(Xte).transpose(1, 2).clamp(0, 1).cpu().numpy()          # (N, 64, 50) in [0, 1]
    real = scale(X[te])
    P = repad(pred)[None, :, None]                                            # (1 seed, N, 1, 64, 64)
    np.save(f"{fold_dir}/pred_test.npy", P)
    np.save(f"{fold_dir}/pred_test_raw.npy", P * (hi - lo) + lo)
    np.savez(f"{fold_dir}/pred_test_meta.npz", idx=te, act=act_all[te], subj=fold, seeds=[SEED])

    time_ratio = pred.std(axis=2).mean() / real.std(axis=2).mean()
    same_act = [np.abs(pred[act_all[te] == a][:, None] - pred[act_all[te] == a][None]).mean()
                for a in range(NUM_ACT) if (act_all[te] == a).sum() > 1]
    print(f"  test S{fold}: mean gen {pred.mean():.3f} real {real.mean():.3f} | time ratio {time_ratio:.2f} | "
          f"diversity within an action {np.mean(same_act):.4f} (0 = identical outputs, expected without sim)")
    json.dump(dict(history=hist, best_val=best, time_ratio=float(time_ratio)),
              open(f"{fold_dir}/result.json", "w"), indent=1)

    # ---- check figure: one real recording per action vs the Transformer output
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [int(np.where(act_all[te] == a)[0][0]) for a in range(NUM_ACT) if (act_all[te] == a).any()]
    fig, ax = plt.subplots(len(rows), 2, figsize=(5.2, 1.9 * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        ax[i, 0].imshow(real[r], aspect="auto", origin="lower", vmin=0, vmax=1)
        ax[i, 1].imshow(pred[r], aspect="auto", origin="lower", vmin=0, vmax=1)
        ax[i, 0].set_ylabel(act_names[act_all[te][r]] if act_names else f"A{act_all[te][r]}", fontsize=17)
        for a_ in ax[i]:
            a_.set_xticks([]); a_.set_yticks([])
    ax[0, 0].set_title(f"real S{fold}", fontsize=20); ax[0, 1].set_title("Transformer", fontsize=20)
    plt.tight_layout(); plt.savefig(f"{fold_dir}/check_test.png", dpi=130, bbox_inches="tight"); plt.close(fig)

print("\nall folds done")