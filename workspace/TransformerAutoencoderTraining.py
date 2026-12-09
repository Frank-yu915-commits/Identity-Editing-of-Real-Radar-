# =====================================================================
# Transformer 基线 —— 改成和 SAGE 完全相同的数据、划分和评估
#   数据：load_fold_tensors（v4 仿真 + 真实 GT，都是 [N,1,64,298]，每段 robust_norm 到 [0,1]）
#   划分：和 SAGE 同一个 split.json（每个训练受试者留 1 段做验证）
#   选模型 / 早停 / 调学习率：只看验证集，测试受试者训练全程不碰
#   测试：训练结束后只测一次，保存预测，之后和 SAGE 用同一套指标比较
#
# 用法：先 exec 干净的 sage_all.py（只有函数、没有测试代码的那份），再运行本文件。
# 带 ____ 的地方由你来填，旁边注释写了要填什么。
# =====================================================================
import json, os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import defaultdict

def make_split(D, seed=0, val_per_subject=1):
    """复现 train_sage 里的验证集划分，返回 (train 名单, val 名单)"""
    rng_v = random.Random(seed)
    by_sub = defaultdict(list)
    for j, (sb, sq, _) in enumerate(D["meta_tr"]):
        by_sub[int(sb)].append(j)
    val_idx = []
    for sb, js in sorted(by_sub.items()):
        if val_per_subject > 0 and len(js) > val_per_subject:
            val_idx += rng_v.sample(js, val_per_subject)
    name = lambda j: f"S{D['meta_tr'][j][0]}-{D['meta_tr'][j][1]}"
    tr = [name(j) for j in range(len(D["meta_tr"])) if j not in set(val_idx)]
    return dict(train=tr, val=[name(j) for j in val_idx])

def mmd_rbf(X, Y, sigma=None):
    """无偏 MMD²（高斯核）。X: [n, d]，Y: [m, d]。sigma=None 时用中位数启发式。"""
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


exec(open("/home/tianyi/phd/Flow_matching_unet_centroid_adv/workspace/sage_in_all.py").read())   # 函数库

R = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs"
SPLIT_FROM = "v5_swap_s0"            # 用这个 SAGE 运行的 split.json，保证验证序列完全一样
OUT = f"{R}/baseline_transformer_s0_action"
FOLDS = [1, 2, 3, 4, 5, 7, 9]
SEED = 0
STEPS = 5500                          # 和原来的 epoch 数一样（每个 epoch 只有 1 个 batch）
VAL_EVERY = 10
PATIENCE = 30                         # 连续 30 次验证没变好就停（= 300 步）
BATCH = 32
LR = 5e-5
TEMP_W = 1.6         # 时间差分损失的权重（原方法的一部分，保留，但不再根据测试集调）
SAGE_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"                 
device = SAGE_DEVICE

NUM_ACT= 6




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
    """和原来的结构一模一样，没有改"""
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


def to_seq(x):
    """[N, 1, 64(多普勒), 298(时间)] → Transformer 要的 [N, 时间, 多普勒]"""
    return x.squeeze(1).transpose(1, 2)                            # 空 1：先去掉通道维，再交换最后两维

def to_seq_act(c, a):
    seq = to_seq(c)
    oh = F.one_hot(a.long(), NUM_ACT).float()                         # [N, 6]
    oh = oh[:, None, :].expand(-1, seq.shape[1], -1)                  # [N, 298, 6]，每一帧都一样
    return torch.cat([seq, oh], dim=2)



def to_img(y):
    """[N, 时间, 多普勒] → [N, 1, 64, 298]，和 GT 一样的形状，方便用 SAGE 的评估函数"""
    return y.transpose(1, 2).unsqueeze(1)                          # 空 2：空 1 的逆操作


def loss_fn(pred, gt):
    mse = F.mse_loss(pred, gt)
    temp = F.mse_loss(pred[:, 1:] - pred[:, :-1], gt[:, 1:] - gt[:, :-1])   # 时间差分损失（原方法）
    return mse + TEMP_W * temp, mse


# =====================================================================
# 生成任务的评估指标（和昨天编辑任务用同一种特征和 MMD，便于之后和 SAGE 生成模式放进同一张表）
#   pred, gt：[N, 1, 64, 298]，都在 robust_norm 之后的 0~1 空间
# =====================================================================
def gen_metrics(pred, gt, D, fold, seed=7, probe_epochs=150):
    out = {}
    # ---- 1. 配对误差：每段预测和它自己的 GT 比 ----
    out["mse"] = ((pred - gt) ** 2).mean().item()
    out["mae"] = (pred - gt).abs().mean().item()

    # ---- 2. 时间方向的变化：预测 vs GT（塌陷成平均图时会远小于 1）----
    #   数据是 [N, 1, 多普勒, 时间]，沿时间轴算标准差
    std_pred = pred.std(dim=3).mean().item()                  # 空 7：时间轴是第几维？
    std_gt = gt.std(dim=3).mean().item()
    out["time_std_ratio"] = std_pred / (std_gt + 1e-8)

    # ---- 3. MMD：和昨天一样，用身份分类器的特征（64 帧窗口），所有比较用同一个 sigma ----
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
    E_gt = embed(gt)                                               # 测试受试者自己的真实录制
    E_oth = embed(X_all[torch.tensor(subs != fold, device=X_all.device)])   # 其他受试者的真实录制
    _, sigma = mmd_rbf(E_gt, E_oth)                                # 带宽只用真实数据定一次
    out["sigma"] = sigma
    out["mmd_to_gt_subject"], _ = mmd_rbf(E_pred, E_gt, sigma=sigma)        # 空 8：和"测试受试者的真实录制"比
    out["mmd_to_others"], _ = mmd_rbf(E_pred, E_oth, sigma=sigma)
    out["ref_gt_vs_others"], _ = mmd_rbf(E_gt, E_oth, sigma=sigma)          # 参照：真实的这个人 vs 其他人
    return out


for fold in FOLDS:
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    D = load_fold_tensors(fold, device=device)                    # 训练受试者在 *_tr，测试受试者在 *_va
    names = [f"S{m[0]}-{m[1]}" for m in D["meta_tr"]]
    split = make_split(D, seed=SEED)
    f_old = f"{R}/{SPLIT_FROM}/fold_{fold}/split.json"
    if os.path.isfile(f_old):                                   # 已有的 fold：核对
        assert set(json.load(open(f_old))["val"]) == set(split["val"])
        print(f"fold {fold}: 和已有 split.json 一致")
    else:                                                       # 没有的 fold：存一份
        os.makedirs(f"{R}/splits_s{SEED}", exist_ok=True)
        json.dump(split, open(f"{R}/splits_s{SEED}/fold_{fold}.json", "w"), indent=1)
        print(f"fold {fold}: 新生成，验证集 {split['val']}")


    # ---- 1. 按 SAGE 的 split.json 切出验证集（来自训练受试者）----
    val_idx = [j for j, nm in enumerate(names) if nm in split["val"]]     # 空 3：split.json 里哪个键是验证序列？
    tr_idx = [j for j, nm in enumerate(names) if nm in split["train"]]
    assert set(val_idx).isdisjoint(tr_idx) and len(val_idx) > 0
    print(f"\n==== fold {fold} | 训练 {len(tr_idx)} 段 | 验证 {len(val_idx)} 段 | 测试 S{fold} {len(D['x1_va'])} 段 ====")

    Xtr = to_seq_act(D["c_tr"][tr_idx], D["a_tr"][tr_idx]); Ytr = to_seq(D["x1_tr"][tr_idx])
    Xva = to_seq_act(D["c_tr"][val_idx], D["a_tr"][val_idx]); Yva = to_seq(D["x1_tr"][val_idx])
    Xte = to_seq_act(D["c_va"], D["a_va"]); Yte = to_seq(D["x1_va"])

    model = TransformerAutoencoder(input_dim=Xtr.shape[2], output_dim=Ytr.shape[2], output_seq_len=Ytr.shape[1]).to(device)   # 空 4
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.7, patience=6, min_lr=1e-5)

    os.makedirs(f"{OUT}/fold_{fold}", exist_ok=True)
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
                v_loss, v_mse = loss_fn(model(Xva), Yva)        # 空 5：早停和调学习率只能看哪个集合？
            hist.append(dict(step=step + 1, train=loss.item(), val=v_loss.item(), val_mse=v_mse.item()))
            sched.step(v_loss.item())
            if v_loss.item() < best:
                best, bad = v_loss.item(), 0
                torch.save(model.state_dict(), f"{OUT}/fold_{fold}/best_val.pt")
            else:
                bad += 1
            if (step + 1) % 500 == 0:
                print(f"  step {step + 1} | train {loss.item():.4f} | val {v_loss.item():.4f} | best {best:.4f}")
            if bad >= PATIENCE:
                print(f"  早停于第 {step + 1} 步（验证集 {PATIENCE} 次没有变好）")
                break

    # ---- 2. 训练结束，加载验证集最好的模型，在测试受试者上只测这一次 ----
    model.load_state_dict(torch.load(f"{OUT}/fold_{fold}/best_val.pt", map_location=device))
    model.eval()
    with torch.no_grad():
        pred = to_img(model(Xte))                                  # [N,1,64,298]
        # 换输入的敏感度：把每段的仿真输入换成另一段的，看预测变多少（和 SAGE 的 C4 同一个思路）
        perm = torch.roll(torch.arange(len(Xte), device=Xte.device), 1)
        pred_swap = to_img(model(Xte[perm]))                            # 空 6：换成另一段的仿真输入
    gt = D["x1_va"]
    m = gen_metrics(pred, gt, D, fold)
    m["input_sensitivity"] = (pred - pred_swap).abs().mean().item()     # ≈ 0 = 输出不随输入变化
    print(f"  测试 S{fold}：MSE {m['mse']:.4f} | MAE {m['mae']:.4f} | 时间变化比 {m['time_std_ratio']:.2f} | "
          f"换输入敏感度 {m['input_sensitivity']:.4f}")
    print(f"           MMD 到测试受试者真实录制 {m['mmd_to_gt_subject']:.4f} | 到其他人 {m['mmd_to_others']:.4f} | "
          f"参照（真实 S{fold} vs 其他人）{m['ref_gt_vs_others']:.4f}")
    np.save(f"{OUT}/fold_{fold}/pred_test.npy", pred.cpu().numpy())            # 之后和 SAGE 用同一套指标比较
    json.dump(dict(history=hist, best_val=best, metrics=m, split_from=SPLIT_FROM),
              open(f"{OUT}/fold_{fold}/result.json", "w"), indent=1)

print("\n全部 fold 完成")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOT_RUN = "v5_swap_s0"                      # 主模型
for fold in FOLDS:
    SAGE_CK = f"{R}/{PLOT_RUN}/fold_{fold}/iter4000.pt"
    if not os.path.isfile(SAGE_CK):
        print(f"fold {fold}: 没有 SAGE 模型，跳过画图")
        continue
    D = load_fold_tensors(fold, device=device)
    pred = torch.from_numpy(np.load(f"{OUT}/fold_{fold}/pred_test.npy")).to(device)   # 读回已保存的预测
    sage, ck = load_ckpt(SAGE_CK, device=device)
    s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}

    n_show = min(6, len(D["x1_va"]))
    c, a = D["c_va"][:n_show], D["a_va"][:n_show]
    cols = [("GT", D["x1_va"][:n_show]), ("Sim input", c), ("Transformer", pred[:n_show])]
    with torch.no_grad():
        sid_null = torch.full((n_show,), -1, device=device, dtype=torch.long)
        cols.append(("SAGE (no identity)", sample_flow(sage, c, sid_null, a, steps=101, seed=0)))
        for s in [t for t in (1, 2, 3) if t in s2i]:              # 测试受试者本人不在模型里
            sid = torch.full((n_show,), s2i[s], device=device, dtype=torch.long)
            cols.append((f"SAGE → S{s}", sample_flow(sage, c, sid, a, steps=101, seed=0)))

    fig, ax = plt.subplots(n_show, len(cols), figsize=(2.2 * len(cols), 1.6 * n_show), squeeze=False)
    for r in range(n_show):
        for k, (name, X) in enumerate(cols):
            ax[r, k].imshow(X[r, 0].cpu().numpy(), aspect="auto", origin="lower", cmap="viridis")
            if r == 0:
                ax[r, k].set_title(name, fontsize=8)
            if k == 0:
                sub, seq, _ = D["meta_va"][r]
                ax[r, k].set_ylabel(f"S{sub}-{seq}\naction {int(a[r]) + 1}", fontsize=7)
            ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
    plt.tight_layout()
    plt.savefig(f"{OUT}/fold_{fold}/method_grid.png", dpi=130)
    plt.close()



mean_gt = D["x1_tr"].mean(dim=0)[0].cpu().numpy()     # 所有训练 GT 的平均，[64, 298]
plt.imshow(mean_gt, aspect="auto", origin="lower", cmap="viridis"); plt.savefig("mean_gt.png")