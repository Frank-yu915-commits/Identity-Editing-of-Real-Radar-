
import os, glob, json
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import numpy as np
import torch
import torch.nn.functional as F

from cm.script_util_cond import create_model_and_diffusion, model_and_diffusion_defaults
from cm.karras_diffusion import karras_sample

NPZ_DIR = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/necessaties"
RUN_DIR = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs/Diffusion_transformer_s0_ACTION"          # diffusion_loso_v4.py 的 out_dir
FOLDS = [7]                                   
SEEDS = [0]                                   
STEPS = 40                                    
H, W = 64, 298
device = "cuda:0"
SPLIT = "test"

NUM_ACT = 6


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



def gen_metrics(pred, gt, D, fold, seed=7, probe_epochs=150):
    out = {}
    #
    out["mse"] = ((pred - gt) ** 2).mean().item()
    out["mae"] = (pred - gt).abs().mean().item()

    
    std_pred = pred.std(dim=3).mean().item()                  
    std_gt = gt.std(dim=3).mean().item()
    out["time_std_ratio"] = std_pred / (std_gt + 1e-8)

    
    X_all = torch.cat([D["x1_tr"], D["x1_va"]])
    subs = np.concatenate([D["s_tr"], D["s_va"]]).astype(int)
    classes = sorted(set(subs.tolist()))
    net = train_probe(X_all, np.array([classes.index(s) for s in subs]), len(classes),
                      epochs=probe_epochs, seed=seed, device=pred.device)

    def embed(x):
        with torch.no_grad():
            xw, _ = make_windows(x)
            return net.embed(xw).cpu()

    E_pred = embed(pred)
    E_gt = embed(gt)                                               
    E_oth = embed(X_all[torch.tensor(subs != fold, device=X_all.device)])   
    _, sigma = mmd_rbf(E_gt, E_oth)                                
    out["sigma"] = sigma
    out["mmd_to_gt_subject"], _ = mmd_rbf(E_pred, E_gt, sigma=sigma)        
    out["mmd_to_others"], _ = mmd_rbf(E_pred, E_oth, sigma=sigma)
    out["ref_gt_vs_others"], _ = mmd_rbf(E_gt, E_oth, sigma=sigma)          
    return out


def last_ema_checkpoint(fold_dir):
    
    files = sorted(glob.glob(os.path.join(fold_dir, "ema_*.pt")))
    assert files, f"{fold_dir} 下没有 EMA 权重"
    return files[-1]                                            


def pad16(x):
    _, _, h, w = x.shape
    return F.pad(x, (0, (16 - w % 16) % 16, 0, (16 - h % 16) % 16))



N_CHECK = 6              
SEEDS = [0, 1]           

for fold in FOLDS:
    d = np.load(os.path.join(NPZ_DIR, f"fold_{fold}.npz"))
    sim = torch.from_numpy(d[f"sim_{SPLIT}"]).float()[:, None]      # [N,1,64,298]，[0,1]
    real = torch.from_numpy(d[f"real_{SPLIT}"]).float()[:, None]
    names = d[f"names_{SPLIT}"]
    if SPLIT == "train":
        sim, real, names = sim[:N_CHECK], real[:N_CHECK], names[:N_CHECK]

    
    ck = last_ema_checkpoint(os.path.join(RUN_DIR, f"fold_{fold}"))
    cfg = model_and_diffusion_defaults()
    cfg.update(dict(in_ch=2 + NUM_ACT, out_ch=1, attention_resolutions="8"))
    model, diffusion = create_model_and_diffusion(**cfg)
    model.load_state_dict(torch.load(ck, map_location="cpu"))
    model.to(device).eval()
    print(f"fold {fold} | {SPLIT} | {len(sim)} 段 | {ck}")

    act = torch.from_numpy(d[f"act_{SPLIT}"]).long()                 # [N]，0–5
    if SPLIT == "train":
        sim, real, names, act = sim[:N_CHECK], real[:N_CHECK], names[:N_CHECK], act[:N_CHECK]
    onehot = F.one_hot(act, NUM_ACT).float()[:, :, None, None].expand(-1, -1, H, W)   # [N, 6, 64, 298]
    cond = pad16(torch.cat([sim * 2 - 1, onehot], dim=1)).to(device)                 # [N, 7, 64, 304]

    
    preds = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        with torch.no_grad():
            N, _, Hp, Wp = cond.shape
            x = karras_sample(diffusion, model, shape=(N, 1, Hp, Wp), steps=STEPS,
                  device=device, model_kwargs={"y": cond}, clip_denoised=True)
        x = x[..., :H, :W]
        x = ((x + 1) / 2).clamp(0, 1)
        preds.append(x.cpu())                                          

    out_dir = os.path.join(RUN_DIR, f"fold_{fold}")
    np.save(os.path.join(out_dir, f"pred_{SPLIT}.npy"), torch.stack(preds).numpy())   

    
    p0 = preds[0]

    
    print(f"  MAE {(p0 - real).abs().mean():.4f}")
    
    print(f"  time rario {p0.std(dim=3).mean() / real.std(dim=3).mean():.2f} (close to 1 is normal, much less than 1 = collapse)")
    
    if len(preds) > 1:
        print(f"  difference between two seeds {(preds[0] - preds[1]).abs().mean():.4f} (close to 0 = output does not vary with noise, suspicious)")

    # 
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(sim)
    fig, ax = plt.subplots(n, 1 + len(preds), figsize=(4 * (1 + len(preds)), 1.8 * n), squeeze=False)
    for r in range(n):
        ax[r, 0].imshow(real[r, 0].numpy(), aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
        for k, p in enumerate(preds):
            ax[r, k + 1].imshow(p[r, 0].numpy(), aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
        ax[r, 0].set_ylabel(str(names[r]), fontsize=9)
        for k in range(1 + len(preds)):
            ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
    ax[0, 0].set_title(f"GT ({SPLIT})")
    for k in range(len(preds)):
        ax[0, k + 1].set_title(f"Diffusion seed {SEEDS[k]}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"check_{SPLIT}.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_dir}/check_{SPLIT}.png")

    #plotting
    import matplotlib.pyplot as plt
    for i in range(len(sim)):  
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.title("Real")
        plt.imshow(real[i, 0].cpu().numpy(), aspect="auto", origin="lower")
        plt.subplot(1, 2, 2)
        plt.title("Pred")
        plt.imshow(preds[0][i, 0].cpu().numpy(), aspect="auto", origin="lower")
        plt.savefig(os.path.join(out_dir, f"pred_{i}.png"))