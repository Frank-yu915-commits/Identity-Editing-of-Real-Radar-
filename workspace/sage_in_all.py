
# =====================================================================
# 0. Imports
# =====================================================================
import glob
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as TF
import torch.nn.utils.parametrizations as param
import torch.optim as optim
from scipy.ndimage import zoom
from scipy.optimize import linear_sum_assignment

import torch.nn.functional as F   

SAGE_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
GT_ROOT_DEFAULT = "/ExtraLargeDrive/tianyi/RT-Pose-synth_v4"
SIM_ROOT_DEFAULT = "/ExtraLargeDrive/tianyi/RT-Pose-synth_v4"

EXCLUDE_DEFAULT = {(3, 30), (2, 13)}
GATE_OVERRIDE = None    



def robust_norm(x, low_pct=0.01, high_pct=0.98, eps=1e-8):
    """Per-sample 1-98 percentile normalization, compatible with [B, C, H, W]"""
    flat = x.reshape(x.size(0), -1)
    n = flat.size(1)
    lo, _ = torch.kthvalue(flat, max(1, int(n * low_pct)), dim=1)
    hi, _ = torch.kthvalue(flat, max(1, int(n * high_pct)), dim=1)
    lo, hi = lo.reshape(-1, 1, 1, 1), hi.reshape(-1, 1, 1, 1)
    return (torch.clamp(x, lo, hi) - lo) / (hi - lo + eps)


def doppler_profile(x):
    
    w = TF.relu(x - x.median(dim=2, keepdim=True).values) + 1e-6
    f = torch.linspace(-1, 1, x.shape[2], device=x.device, dtype=x.dtype).view(1, 1, -1, 1)
    den = w.sum(2, keepdim=True)
    c = (w * f).sum(2, keepdim=True) / den
    sp = torch.sqrt(((f - c) ** 2 * w).sum(2, keepdim=True) / den + 1e-8)
    return c[:, 0, 0], sp[:, 0, 0]


def _pearson(a, b, eps=1e-6):
    a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + eps)


def motion_consistency_loss(x_gen, x_ref):
    
    cg, sg = doppler_profile(x_gen)
    cr, sr = doppler_profile(x_ref)
    r = _pearson(cg, cr)
    loss = (1 - r).mean() + TF.mse_loss(cg, cr) + 0.5 * TF.mse_loss(sg, sr)
    return loss, r.mean().item()


def batch_ot_coupling(x0, x1):
    with torch.no_grad():
        dist = torch.cdist(x0.reshape(x0.shape[0], -1), x1.reshape(x1.shape[0], -1))
        _, idx = linear_sum_assignment(dist.cpu().numpy())
        idx = torch.from_numpy(idx).to(x0.device)
    return x1[idx], idx


class EvalWrappedModel(nn.Module):
    
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, x, cond=None, subject_id=None, action_id=None, id_scale=None, **kwargs):
        if torch.is_tensor(t) and t.dim() > 0 and t.shape[0] == 1:
            t = t.squeeze()
        extra = {} if id_scale is None else {"id_scale": id_scale}
        out, _, _ = self.model(xt=x, t=t, cond=cond, subject_id=subject_id, action_id=action_id,
                               alpha=0.0, is_test=False, **extra)
        return out


@torch.no_grad()
def sample_flow(model, cond, subject_id, action_id, steps=50, seed=0, w_c=1.0, w_s=None,
                batch=32, clamp=1.2):
    """
    Midpoint method integrates from noise to t=1, returns robust_norm result.
    w_c: condition strength (guidance: v = v_null + w_c·(v_cond − v_null); 1 = normal, 0 = no condition)
    w_s: identity strength (only valid for new model; None = not pass)
    """
    outs = []
    for b0 in range(0, cond.shape[0], batch):
        c = cond[b0:b0 + batch]
        sid = subject_id[b0:b0 + batch]
        aid = action_id[b0:b0 + batch]
        g = torch.Generator(device=c.device).manual_seed(seed + b0)
        x = torch.randn(c.shape, generator=g, device=c.device)
        null = torch.zeros_like(c)
        extra = {} if w_s is None else {"id_scale": w_s}

        def vel(x_, t_):
            tt = torch.full((x_.shape[0],), float(t_), device=x_.device)
            v_c = model(xt=x_, t=tt, cond=c, subject_id=sid, action_id=aid, alpha=0.0,
                        is_test=False, **extra)[0]
            if w_c == 1.0:
                return v_c
            v_u = model(xt=x_, t=tt, cond=null, subject_id=sid, action_id=aid, alpha=0.0,
                        is_test=False, **extra)[0]
            return v_u + w_c * (v_c - v_u)

        grid = torch.linspace(0, 1, steps + 1, device=c.device)
        for k in range(steps):
            t0, dt = grid[k], grid[k + 1] - grid[k]
            x_mid = x + 0.5 * dt * vel(x, t0)
            x = x + dt * vel(x_mid, t0 + 0.5 * dt)
        outs.append(robust_norm(x.clamp(-clamp, clamp)))
    return torch.cat(outs)


ACTION_MAP = {
    (1, '4'): 6, (1, '5'): 5, (1, '6'): 4, (1, '7'): 3, (1, '8'): 4,
    (2, '9'): 4, (2, '10'): 4, (2, '12'): 2, (2, '13'): 2, (2, '14'): 6, (2, '15'): 6,
    (3, '20'): 2, (3, '21'): 2, (3, '22'): 2, (3, '23'): 2, (3, '24'): 4, (3, '25'): 5,
    (3, '27'): 1, (3, '29'): 1, (3, '30'): 5,
    (4, '36'): 4,
    (5, '48'): 1, (5, '49'): 1, (5, '50'): 1, (5, '51'): 1, (5, '52'): 2, (5, '53'): 3,
    (6, '66'): 2,
    (7, '158'): 5, (7, '159'): 5, (7, '160'): 4, (7, '161'): 6, (7, '162'): 2,
    (7, '163'): 2, (7, '164'): 1, (7, '165'): 1, (7, '166'): 2, (7, '168'): 6,
    (8, '177'): 6,
    (9, '181'): 6, (9, '182'): 6,
    (10, '236'): 5,
}

def get_action_map():
    """Action labels by (subject, sequence); overrides old version that only queries by sequence number"""
    return dict(ACTION_MAP)



def _extract_seq_id_from_name(filename):
    # Consistent with inf_test_gen_4Dradar_cross: GT = subject{n}/{seq}.npy
    m = re.fullmatch(r"(\d+)\.npy", os.path.basename(filename))
    return m.group(1) if m else None


def _resize_batch_2d(x3d, target_hw):
    h_t, w_t = target_hw
    if x3d.shape[1:] == (h_t, w_t):
        return x3d.astype(np.float32)
    zh, zw = h_t / max(x3d.shape[1], 1), w_t / max(x3d.shape[2], 1)
    return zoom(x3d, (1, zh, zw), order=1).astype(np.float32)


def _to_thw(arr, sub_id, seq_id, tag):
    
    arr = np.asarray(arr)
    if not np.issubdtype(arr.dtype, np.number):
        print(f"  ✗ {tag} is not a number: S{sub_id} Seq {seq_id}, dtype={arr.dtype}")
        return None
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.moveaxis(arr, -1, 0)
    elif arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    elif arr.ndim != 3:
        print(f"  ✗ {tag} dimension not supported: S{sub_id} Seq {seq_id}, shape={arr.shape}")
        return None
    return np.ascontiguousarray(arr, dtype=np.float32)


def _normalize_x1_array(x1_raw, sub_id, seq_id):
    return _to_thw(x1_raw, sub_id, seq_id, "GT")


def _normalize_f_array(f_raw, sub_id, seq_id, target_hw, t_expected=None):
    """Convert cond to [T, H_t, W_t]. If number of frames does not match but last dimension equals GT frame count, treat last dimension as time axis."""
    arr = np.asarray(f_raw)
    if t_expected is not None and arr.ndim == 3 and arr.shape[0] != t_expected \
            and arr.shape[-1] == t_expected:
        print(f"  ! cond time axis is last, transposed: S{sub_id} Seq {seq_id}, shape={arr.shape}")
        arr = np.moveaxis(arr, -1, 0)
    arr = _to_thw(arr, sub_id, seq_id, "Cond")
    return None if arr is None else _resize_batch_2d(arr, target_hw)


def _md5(path, nbytes=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        h.update(fh.read(nbytes))
    h.update(str(os.path.getsize(path)).encode())
    return h.hexdigest()


def _num(k):
    if isinstance(k, (int, np.integer)) and not isinstance(k, bool):
        return int(k)
    m = re.search(r"(\d+)", str(k))
    return int(m.group(1)) if m else None


def _make_action_lookup(action_map):
    by_sub_seq, by_seq = {}, {}
    for k, v in action_map.items():
        if isinstance(v, dict):                              # {sub: {seq: act}}
            for seq, act in v.items():
                by_sub_seq[(_num(k), _num(seq))] = int(act)
        elif isinstance(k, tuple) and len(k) == 2:            # {(sub, seq): act}
            by_sub_seq[(_num(k[0]), _num(k[1]))] = int(v)
        else:                                                 # {seq: act}
            by_seq[_num(k)] = int(v)

    def lookup(sub_id, seq_id):
        key = (int(sub_id), int(seq_id))
        if key in by_sub_seq:
            return by_sub_seq[key]
        return by_seq.get(int(seq_id))

    print(f"Action labels: by (subject, sequence) {len(by_sub_seq)} entries | by sequence only {len(by_seq)} entries")
    return lookup


# ---------------------------------------------------------------
# Main function
# ---------------------------------------------------------------
def build_loso_fold_data(
    val_subject_id,
    base_root=None,
    sim_root=None,
    use_gt_as_fallback_cond=False,
    target_hw=(64, 298),
    target_subjects=(1, 2, 3, 4, 5, 7, 9),
    exclude_seqs=None,          
    return_meta=False,
    verbose=True,
    cond_log=False,             #
):
    exclude_seqs = set(exclude_seqs or [])

    candidate_roots = ["/ExtraLargeDrive/tianyi/RT-Pose", "/data/tianyi/RT-pose"]
    if base_root is None:
        base_root = next((p for p in candidate_roots if os.path.isdir(p)), candidate_roots[0])
    base_root = os.path.abspath(base_root)
    sim_root = os.path.abspath(sim_root or base_root)

    lookup_action = _make_action_lookup(get_action_map())

    print(f"GT root   : {base_root}")
    print(f"Cond root : {sim_root}")
    print(f"Target shape  : {target_hw}")

    def find_condition_file(sub_id, seq_id):
        subject_dir = os.path.join(sim_root, f"subject{sub_id}")
        exact = [
            os.path.join(subject_dir, f"{seq_id}_seq_output", "_synthDopplerData_FullHeatmap.npy"),
            os.path.join(subject_dir, f"sim_seq_{seq_id}.npy"),
            os.path.join(subject_dir, f"coarse_seq_{seq_id}.npy"),
            os.path.join(subject_dir, f"seq_{seq_id}.npy"),
            os.path.join(subject_dir, f"subject{sub_id}_seq_{seq_id}.npy"),
        ]
        for p in exact:
            if os.path.isfile(p):
                return p, "exact"

        matches = set(glob.glob(os.path.join(subject_dir, f"*{seq_id}*.npy")))
        matches |= set(glob.glob(os.path.join(subject_dir, f"*{seq_id}*", "*.npy")))
        valid = sorted(
            p for p in matches
            if not os.path.basename(p).startswith("gt_seq_")                 # Exclude GT
            and _extract_seq_id_from_name(p) is None                         # Exclude {seq}.npy
            and int(seq_id) in [int(x) for x in re.findall(r"\d+", os.path.relpath(p, subject_dir))]
        )
        if len(valid) == 1:
            return valid[0], "glob"
        if len(valid) > 1:
            print(f"  ✗ Found multiple cond files: S{sub_id} Seq {seq_id}")
            for p in valid:
                print(f"      {p}")
        return None, None

    tr = {"x1": [], "f": [], "a": [], "s": [], "meta": []}
    va = {"x1": [], "f": [], "a": [], "s": [], "meta": []}
    stats = Counter()
    gt_hashes = {}

    for sub_id in target_subjects:
        gt_files = sorted(p for p in glob.glob(os.path.join(base_root, f"subject{sub_id}", "*.npy"))
                          if _extract_seq_id_from_name(p) is not None)
        print(f"\n[*] Subject {sub_id}: {len(gt_files)} GT files")

        for gf in gt_files:
            seq_id = int(_extract_seq_id_from_name(gf))
            if (sub_id, seq_id) in exclude_seqs:
                stats["exclude"] += 1
                continue

            h = _md5(gf)
            if h in gt_hashes:
                print(f"  ⚠ GT content duplicated: S{sub_id} Seq {seq_id} with S{gt_hashes[h][0]} Seq {gt_hashes[h][1]}")
                stats["GT duplicate"] += 1
            gt_hashes.setdefault(h, (sub_id, seq_id))

            action_id = lookup_action(sub_id, seq_id)
            if action_id is None:
                print(f"  ✗ Missing action label: S{sub_id} Seq {seq_id}")
                stats["missing label"] += 1
                continue

            cond_path, how = find_condition_file(sub_id, seq_id)
            if cond_path is None:
                if not use_gt_as_fallback_cond:
                    print(f"  ✗ Cannot find cond: S{sub_id} Seq {seq_id}")
                    stats["missing cond"] += 1
                    continue
                print(f"  ! Cannot find cond, use GT as fallback: S{sub_id} Seq {seq_id}")
                stats["GT as cond"] += 1

            try:
                x1 = _normalize_x1_array(np.load(gf), sub_id, seq_id)
                if x1 is None:
                    stats["GT read failed"] += 1
                    continue
                x1 = _resize_batch_2d(x1, target_hw)

                if cond_path is None:
                    f = x1.copy()
                else:
                    f_raw = np.load(cond_path)
                    if cond_log:
                        f_raw = np.log1p(np.clip(f_raw, 0, None))
                    f = _normalize_f_array(f_raw, sub_id, seq_id, target_hw,
                                           t_expected=x1.shape[0])
                    if f is None:
                        stats["cond read failed"] += 1
                        continue

                if x1.shape != f.shape:
                    print(f"  ✗ Shape mismatch: S{sub_id} Seq {seq_id}, GT={x1.shape}, Cond={f.shape}")
                    stats["shape mismatch"] += 1
                    continue

                if cond_path is not None and np.allclose(x1, f):
                    print(f"  ⚠ cond and GT have same values: S{sub_id} Seq {seq_id} ({cond_path})")
                    stats["cond==GT"] += 1

                T = x1.shape[0]
                bucket = va if sub_id == val_subject_id else tr
                bucket["x1"].append(x1)
                bucket["f"].append(f)
                bucket["a"].append(np.full(T, action_id, dtype=np.int64))
                bucket["s"].append(np.full(T, sub_id, dtype=np.int64))
                bucket["meta"] += [(sub_id, seq_id, cond_path or "GT")] * T
                stats[f"success({how or 'GT'})"] += 1
                if verbose:
                    tag = "Val  " if bucket is va else "Train"
                    print(f"  ✓ {tag} S{sub_id} Seq {seq_id} | action {action_id} | T={T} | "
                          f"cond={'GT' if cond_path is None else os.path.relpath(cond_path, sim_root)}")
            except Exception as e:
                print(f"  ✗ Read failed: S{sub_id} Seq {seq_id}: {type(e).__name__}: {e}")
                stats["exception"] += 1

    print("\n========== Summary ==========")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    print(f"  Training sequences: {len(tr['x1'])} | Validation sequences: {len(va['x1'])}")

    if not tr["x1"]:
        raise ValueError("No training data loaded")
    if not va["x1"]:
        raise ValueError(f"没有加载到留出受试者 S{val_subject_id} 的数据")

    def cat(d):
        return (np.concatenate(d["x1"]).astype(np.float32),
                np.concatenate(d["f"]).astype(np.float32),
                np.concatenate(d["a"]).astype(np.int64),
                np.concatenate(d["s"]).astype(np.int64))

    train, val = cat(tr), cat(va)
    print(f"  训练帧 {train[0].shape} | 验证帧 {val[0].shape}")
    print(f"  训练动作 {np.unique(train[2])} | 训练受试者 {np.unique(train[3])}")
    print(f"  验证动作 {np.unique(val[2])} | 验证受试者 {np.unique(val[3])}")

    for name, arr in [("训练", train[2]), ("验证", val[2])]:
        if arr.min() < 1 or arr.max() > 6:
            raise ValueError(f"{name}动作标签超出 1~6: {np.unique(arr)}")
    if val_subject_id in set(train[3].tolist()):
        raise ValueError(f"LOSO 泄露: S{val_subject_id} 出现在训练集")

    if return_meta:
        return train, val, tr["meta"], va["meta"]
    return train, val

# =====================================================================
# 3. Model
# =====================================================================
class SAGEGradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.neg() * ctx.alpha, None


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
    args = t.float().view(-1, 1) * 1000.0 * freqs.view(1, -1)
    return torch.cat([args.sin(), args.cos()], dim=-1)


class SAGEResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, groups=8):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(TF.silu(self.n1(x)))
        h = h + self.t(temb)[:, :, None, None]
        h = self.c2(TF.silu(self.n2(h)))
        return h + self.skip(x)


class SAGEDomainClassifier(nn.Module):
    def __init__(self, in_dim, num_domains, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, 256), nn.ReLU(),
                                 nn.Linear(256, num_domains))

    def forward(self, x):
        return self.net(x)


class SAGEUNet(nn.Module):
    def __init__(self, hidden_dim=256, num_subjects=10, num_domains=None, num_actions=12,
                 emb_dim=64, base_ch=64, split_ratio=0.75, use_orth=True,
                 cond_fusion="bottleneck", multiscale_adv=False, use_cond=True,
                 adv_scope="cond", adv_stats="mean", id_gate="none", gate_init=2.0,
                 gate_ws=False):
        super().__init__()
        num_domains = num_domains or num_subjects
        ch, mid = base_ch, hidden_dim
        tdim = ch * 4
        self.ch = ch
        self.use_orth = use_orth
        self.use_cond = use_cond          # False = use only action (ablation), condition treated as empty
        assert cond_fusion in ("bottleneck", "early")
        self.cond_fusion = cond_fusion
        # In early fusion, skip connections carry cond information, must add adversarial in decoder layers too
        self.multiscale_adv = multiscale_adv or cond_fusion == "early"

        self.t_mlp = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))

        # U-Net encoder (processes only xt)
        self.in_conv = nn.Conv2d(2 if cond_fusion == "early" else 1, ch, 3, padding=1)
        self.img_feat = nn.Conv2d(1, ch, 3, padding=1)     # Only for get_features
        self.r0 = SAGEResBlock(ch, ch, tdim)
        self.down0 = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
        self.r1 = SAGEResBlock(ch, ch * 2, tdim)
        self.down1 = nn.Conv2d(ch * 2, ch * 2, 3, stride=2, padding=1)
        self.r2 = SAGEResBlock(ch * 2, mid, tdim)

        # Condition encoder: downsample to bottleneck resolution, concatenate and fuse
        self.cond_enc = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(ch * 2, mid, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(mid, mid, 3, padding=1),
        )
        self.fuse = nn.Conv2d(mid * 2, mid, 1)
        self.r_fuse = SAGEResBlock(mid, mid, tdim)

        # partition
        self.split_im = max(8, min(mid - 8, int(round(mid * split_ratio / 8)) * 8))
        id_dim = mid - self.split_im
        # Adversarial scope:
        #   adv_scope="content"：only apply adversarial loss to content channels (original design)
        #   adv_scope="all"    ：apply adversarial loss to all bottleneck channels, then inject target identity into identity channels
        #                        (otherwise source identity can leak directly to output through identity channels)
        #   adv_stats="mean"    ：classifier only looks at channel mean
        #   adv_stats="meanstd" ：looks at both mean and standard deviation (identity/style information often resides in second-order statistics)
        #   adv_scope="cond"   ：only apply adversarial loss to the output of the conditional encoder cond_enc(c) (source identity can only come from the condition; requires bottleneck fusion)
        assert adv_scope in ("content", "all", "cond") and adv_stats in ("mean", "meanstd")
        assert not (adv_scope == "cond" and cond_fusion != "bottleneck"), "adv_scope='cond' 需要 cond_fusion='bottleneck'"
        self.adv_scope, self.adv_stats = adv_scope, adv_stats
        adv_dim = (self.split_im if adv_scope == "content" else mid) * (2 if adv_stats == "meanstd" else 1)
        self.domain_classifier = SAGEDomainClassifier(adv_dim, num_domains)

        # embedding and AdaIN
        self.subject_emb = nn.Embedding(num_subjects, emb_dim)
        self.null_subject = nn.Parameter(torch.zeros(emb_dim))   # subject_id = -1 → null identity
        self.action_emb = nn.Embedding(num_actions, emb_dim)
        self.proj_s = param.orthogonal(nn.Linear(emb_dim, emb_dim)) if use_orth else nn.Identity()
        self.ada_content = nn.Linear(emb_dim, 2 * self.split_im)     # motion → content
        self.ada_identity = nn.Linear(emb_dim, 2 * id_dim)           # subject → identity
        for lin in (self.ada_content, self.ada_identity):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

        # Gated identity modulation (id_gate="gated"):
        #   h_id = AdaIN(h, w_s · 目标身份)                     —— 作用在瓶颈全部通道（不依赖分区）
        #   g    = sigmoid(MLP[time embedding, identity embedding, channel-wise mean of h])  —— 每个通道一个 0~1 的门
        #   h    = g ⊙ h + (1 − g) ⊙ h_id                      —— g→1 keep original features; g→0 switch to target identity modulated features
        #   network learns by itself: which time steps and channels to remove/retain human features. When w_s=0, h_id only performs instance normalization (removes original channel statistics, does not inject new identity)
        assert id_gate in ("none", "gated")
        self.id_gate = id_gate
        self.last_gate = None          # Gate from latest forward pass (detached, for recording/visualization)
        self.gate_live = None          # Gate from latest forward pass (with grad, for gate binarization regularization)
        self.gate_override = None      # For evaluation: set to a number (e.g., 0.5) to fix gate to constant (ablate learned gate usefulness)
        self.gate_ws = gate_ws         # True: add identity strength w_s to gate input
        if id_gate == "gated":
            self.ada_id_all = nn.Linear(emb_dim, 2 * mid)
            nn.init.zeros_(self.ada_id_all.weight); nn.init.zeros_(self.ada_id_all.bias)
            self.gate_mlp = nn.Sequential(nn.Linear(tdim + emb_dim + mid + (1 if gate_ws else 0), mid),
                                          nn.SiLU(), nn.Linear(mid, mid))
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.constant_(self.gate_mlp[-1].bias, gate_init)     # Initial g≈0.88: prioritize keeping first

        self.r_mid = SAGEResBlock(mid, mid, tdim)

        # Decoder (skip only from xt)
        self.r_up1 = SAGEResBlock(mid + ch * 2, ch * 2, tdim)
        self.r_up0 = SAGEResBlock(ch * 2 + ch, ch, tdim)
        if self.multiscale_adv:
            self.dc_up1 = SAGEDomainClassifier(ch * 2, num_domains)
            self.dc_up0 = SAGEDomainClassifier(ch, num_domains)
            self.ada_up1 = nn.Linear(emb_dim, 2 * ch * 2)
            self.ada_up0 = nn.Linear(emb_dim, 2 * ch)
            for lin in (self.ada_up1, self.ada_up0):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    
    def get_features(self, x):
        return self.img_feat(x)

    @staticmethod
    def _pad4(x):
        H, W = x.shape[-2:]
        return TF.pad(x, (0, (-W) % 4, 0, (-H) % 4), mode="replicate"), H, W

    @staticmethod
    def _adain(h, params):
        g, b = params.chunk(2, dim=-1)
        return TF.instance_norm(h) * (1 + g[:, :, None, None]) + b[:, :, None, None]

    def subject_embedding(self, subject_id):
        sid = subject_id.clamp(min=0)
        e = self.subject_emb(sid)
        null = (subject_id < 0).unsqueeze(-1)
        return torch.where(null, self.null_subject.expand_as(e), e)

    def forward(self, xt, t, cond, subject_id=None, action_id=None, alpha=1.0, is_test=False,
                id_scale=1.0):
        """id_scale: identity injection strength (0 = do not inject target identity, 1 = normal, >1 = enhanced)"""
        if not self.use_cond or cond is None:
            cond = torch.zeros_like(xt)
        B = xt.shape[0]
        if not torch.is_tensor(t):
            t = torch.tensor(float(t), device=xt.device)
        t = t.reshape(-1)
        if t.numel() == 1:
            t = t.expand(B)
        temb = self.t_mlp(timestep_embedding(t, self.ch))

        x, H, W = self._pad4(xt)
        c, _, _ = self._pad4(cond)

        inp = torch.cat([x, c], dim=1) if self.cond_fusion == "early" else x
        s0 = self.r0(self.in_conv(inp), temb)
        s1 = self.r1(self.down0(s0), temb)  
        h = self.r2(self.down1(s1), temb)

        ce = None
        if self.cond_fusion == "bottleneck":
            ce = self.cond_enc(c)
            h = self.fuse(torch.cat([h, ce], dim=1))
        h = self.r_fuse(h, temb)

        content = h[:, :self.split_im]
        identity = h[:, self.split_im:]

        # Adversarial: content (which will enter the decoder) should not contain subject information
        adv_src = {"content": content, "all": h, "cond": ce}[self.adv_scope]
        adv_feat = adv_src.mean(dim=(2, 3))
        if self.adv_stats == "meanstd":
            adv_feat = torch.cat([adv_feat, adv_src.flatten(2).std(dim=2)], dim=1)
        domain_logits = self.domain_classifier(SAGEGradReverse.apply(adv_feat, alpha))
        latent_semantic_feat = content.mean(dim=(2, 3))

        # Identity strength can be a scalar or a value for each sample [B]
        ws = torch.as_tensor(id_scale, device=xt.device, dtype=torch.float32).reshape(-1)
        ws = ws.expand(B) if ws.numel() == 1 else ws
        ws_col = ws[:, None]

        s_emb = None
        if action_id is not None:
            content = self._adain(content, self.ada_content(self.action_emb(action_id)))
        if self.id_gate == "gated":
            sid = subject_id if subject_id is not None else torch.full((B,), -1, device=xt.device, dtype=torch.long)
            s_emb = self.proj_s(self.subject_embedding(sid))
            h = torch.cat([content, identity], dim=1)
            h_id = self._adain(h, ws_col * self.ada_id_all(s_emb))
            gin = [temb, s_emb, h.mean(dim=(2, 3))] + ([ws_col] if self.gate_ws else [])
            g = torch.sigmoid(self.gate_mlp(torch.cat(gin, dim=1)))
            if self.gate_override is not None:
                g = torch.full_like(g, float(self.gate_override))
            self.gate_live = g
            self.last_gate = g.detach()
            h = g[:, :, None, None] * h + (1 - g[:, :, None, None]) * h_id
        else:
            if subject_id is not None:
                s_emb = self.proj_s(self.subject_embedding(subject_id))
                identity = self._adain(identity, ws_col * self.ada_identity(s_emb))
            h = torch.cat([content, identity], dim=1)

        h = self.r_mid(h, temb)
        logits = [domain_logits]

        h = TF.interpolate(h, size=s1.shape[-2:], mode="nearest")
        h = self.r_up1(torch.cat([h, s1], dim=1), temb)
        if self.multiscale_adv:
            # Strip: the skip-merged decoder features should not contain source subject information
            logits.append(self.dc_up1(SAGEGradReverse.apply(h.mean(dim=(2, 3)), alpha)))
            # Re-inject the target subject
            if s_emb is not None:
                h = self._adain(h, id_scale * self.ada_up1(s_emb))

        h = TF.interpolate(h, size=s0.shape[-2:], mode="nearest")
        h = self.r_up0(torch.cat([h, s0], dim=1), temb)
        if self.multiscale_adv:
            logits.append(self.dc_up0(SAGEGradReverse.apply(h.mean(dim=(2, 3)), alpha)))
            if s_emb is not None:
                h = self._adain(h, id_scale * self.ada_up0(s_emb))

        v = self.out(h)[..., :H, :W]
        # The training script performs a cross-entropy on domain_logits: when using multi-scale, take the average of logits from all scales
        domain_logits = torch.stack(logits, 0).mean(0)
        return v, domain_logits, latent_semantic_feat



class CentroidManager:
    """Motion centroid loss (same as the version in the original notebook)"""
    def __init__(self, num_classes, feature_dim, device):
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.device = device
        self.centroids = torch.zeros(num_classes, feature_dim, device=device)
        self.counts = torch.zeros(num_classes, device=device)

    def _ensure_feature_dim(self, features):
        if features.dim() != 2:
            raise ValueError(f"features should be 2D [B, D], but got {features.shape}")
        if features.size(1) != self.feature_dim:
            self.feature_dim = features.size(1)
            self.centroids = torch.zeros(self.num_classes, self.feature_dim, device=self.device)
            self.counts = torch.zeros(self.num_classes, device=self.device)

    def get_centroid_loss(self, features, labels, m, s=32.0):
        self._ensure_feature_dim(features)
        if labels.max() >= self.num_classes or labels.min() < 0:
            return torch.tensor(0.0, device=self.device, requires_grad=True)
        fn = TF.normalize(features, p=2, dim=1)
        cn = TF.normalize(self.centroids, p=2, dim=1)
        cos = torch.mm(fn, cn.t())
        target = cos.gather(1, labels.view(-1, 1))
        cos_m = cos.clone()
        with torch.no_grad():
            cos_m.scatter_(1, labels.view(-1, 1), target - m)
        return TF.cross_entropy(cos_m * s, labels)

    @torch.no_grad()
    def update_centroids(self, features, labels, momentum=0.99):
        self._ensure_feature_dim(features)
        for i in range(self.num_classes):
            mask = labels == i
            if mask.any():
                f = features[mask].mean(dim=0)
                self.centroids[i] = f if self.counts[i] == 0 else momentum * self.centroids[i] + (1 - momentum) * f
                self.counts[i] += 1



def build_model_from_ckpt(ck, device=SAGE_DEVICE):
    sd = ck.get("model_state", ck)
    n = sd["subject_emb.weight"].shape[0]
    if "fuse.weight" in sd:
        hidden = sd["fuse.weight"].shape[0]
        adv_scope = ck.get("adv_scope", "content")
        adv_stats = ck.get("adv_stats", "mean")
        if "ada_content.weight" in sd:
            split_im = sd["ada_content.weight"].shape[0] // 2
        else:
            split_im = sd["domain_classifier.net.1.weight"].shape[1]
        fusion = "early" if sd["in_conv.weight"].shape[1] == 2 else "bottleneck"
        use_orth = any(k.startswith("proj_s.") for k in sd)
        id_gate = "gated" if "gate_mlp.0.weight" in sd else "none"
        gate_ws = False
        if id_gate == "gated":
            tdim_ = sd["t_mlp.2.weight"].shape[0]
            gate_ws = sd["gate_mlp.0.weight"].shape[1] == tdim_ + sd["subject_emb.weight"].shape[1] + hidden + 1
        m = SAGEUNet(hidden_dim=hidden, num_subjects=n, num_domains=n, split_ratio=split_im / hidden,
                     adv_scope=adv_scope, adv_stats=adv_stats, id_gate=id_gate, gate_ws=gate_ws,
                     use_orth=use_orth, cond_fusion=fusion, use_cond=not ck.get("action_only", False))
        name = f"SAGEUNet (fusion={fusion}, split={split_im}/{hidden}, orth={use_orth}, id_gate={id_gate})"
    else:
        if "GaitFlowVelocityModel" not in globals():
            raise NameError("This is a checkpoint of the old model: first run the cell in the notebook that defines GaitFlowVelocityModel")
        m = globals()["GaitFlowVelocityModel"](hidden_dim=sd["encoder.weight"].shape[0],
                                               num_subjects=n, num_domains=n)
        name = "GaitFlowVelocityModel（old model）"
    m.load_state_dict(sd, strict=True)
    m = m.to(device).eval()
    if ck.get("gate_fixed") is not None and getattr(m, "id_gate", "none") == "gated":
        m.gate_override = float(ck["gate_fixed"])
        print(f"(The gate was fixed to {ck['gate_fixed']} during training of this model)")
    if GATE_OVERRIDE is not None and getattr(m, "id_gate", "none") == "gated":
        m.gate_override = GATE_OVERRIDE
        print(f"⚠ The gate is fixed to the constant {GATE_OVERRIDE} (GATE_OVERRIDE; for ablation, remember to set back to None after testing)")
    print(f"Model: {name} | Condition source: {ck.get('cond_source', 'sim')} | Iteration {ck.get('iter', '?')}")
    return m


def load_ckpt(path, device=SAGE_DEVICE):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return build_model_from_ckpt(ck, device), ck


def load_fold_tensors(fold, gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, cond_log=True,
                      exclude=EXCLUDE_DEFAULT, cond_source="sim", device=SAGE_DEVICE):
   
    train, val, meta_tr, meta_va = build_loso_fold_data(
        fold, base_root=gt_root, sim_root=sim_root, use_gt_as_fallback_cond=False,
        exclude_seqs=exclude, cond_log=cond_log, return_meta=True, verbose=False)
    if cond_source == "gt":
        train = (train[0], train[0].copy(), train[2], train[3])
        val = (val[0], val[0].copy(), val[2], val[3])
        print("⚠ Diagnostic mode: condition = real GT")

    def T(a):
        return robust_norm(torch.from_numpy(np.ascontiguousarray(a)).float().unsqueeze(1).to(device))

    return dict(
        x1_tr=T(train[0]), c_tr=T(train[1]), a_tr=torch.from_numpy(train[2] - 1).long().to(device),
        s_tr=train[3], meta_tr=meta_tr,
        x1_va=T(val[0]), c_va=T(val[1]), a_va=torch.from_numpy(val[2] - 1).long().to(device),
        s_va=val[3], meta_va=meta_va)


# =====================================================================
# 5. Training
# =====================================================================
def train_sage(results_dir, folds=(7,), model_type="new", cond_fusion="early", split_ratio=0.75,
               use_orth=True, action_only=False, cond_source="sim", dann_lambda=0.1,
               adv_weight=1.0, cent_t_min=0.5, adv_scope="content", adv_stats="mean",
               id_gate="none", gate_init=2.0, gate_lr=None,
               swap_frac=0.0, swap_weight=0.02, swap_act_weight=0.02, swap_t=(0.2, 0.8), swap_warmup=1000,
               probe_epochs=100, swap_loss="ce", n_guides=1, guide_augment=False, swap_margin=0.2,
               swap_ws=(1.0, 1.0), gate_bin=0.0, gate_ws=False, gate_fixed=None, motion_weight=0.0,
               swap_src_weight=1.0, dann_warmup=2000, iterations=6000, batch_size=64, lr=3e-5, cent_weight=0.002,
               cond_drop=0.15, subj_drop=0.15, save_every=500, log_every=100, seed=0,
               eval_every=100, eval_n_noise=8, val_seqs_per_subject=1, log_heldout=False,
               gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    """
    model_type: "new" = SAGEUNet; "old" = GaitFlowVelocityModel (as referenced in the notebook).
cond_source: "sim" = simulated condition; "gt" = for diagnostic purposes (uses real ground truth as the condition; cannot be included in the final paper).
Ablation settings: dann_lambda=0 (no adversarial training) / split_ratio=0.8 (4:1 ratio) / use_orth=False / action_only=True.
Adversarial training (standard DANN implementation):
adv_weight: Weight for the domain classifier's own loss (the classifier always learns to identify "who it is" normally).
dann_lambda: The upper limit for the Gradient Reversal Layer (GRL) inversion strength; it only controls the gradients backpropagated to the feature extractor. A value of 0 means no inversion (used as a baseline/control).
(Note: In the previous implementation, the entire domain loss was multiplied by 1e-4, which effectively prevented the classifier from learning, rendering the adversarial mechanism useless.)
Centroid loss:
cent_weight: Weight (previously 0.002, but the gradient was overwhelmed by other losses; a value around 0.05 is recommended).
cent_t_min: Calculated only for samples where t > cent_t_min (at small t, xt consists almost entirely of noise, and features cannot accurately reflect the action).
eval_every: Frequency (in training iterations) for recording loss curves (using fixed noise and time points).
val_seqs_per_subject: Number of sequences held out from each training subject to form the validation set (subjects with only one sequence are excluded); 0 = no validation set created. The validation set is not used for training; it serves to monitor for overfitting and determine the number of iterations.
log_heldout : Whether to log the loss for test subjects (default: False; the test set is not consulted during training).
id_gate     : "none" = original partitioned AdaIN identity injection; "gated" = gated identity modulation (see the description in SAGEUNet).
gate_init   : Initial bias for the gate (2.0 → g ≈ 0.88; 0.0 → g = 0.5).
gate_lr     : Separate learning rate for the gating modules (gate_mlp, ada_id_all); if None, it defaults to the global `lr`.


Since Adam moves by at most approximately `lr` per step, a value of `lr=3e-5` would result in a maximum shift of 0.12 over 4,000 steps—making the gate effectively untrainable. A value of `1e-3` is recommended.
Identity-swap training (enabled when `swap_frac > 0`):

Before training begins, two convolutional classifiers are trained—using only the training sequences from the current fold (excluding the validation set and test subjects)—and then frozen:
An identity classifier (for training subjects) and an action classifier (for 6 action classes).

For each batch, a proportion of samples defined by `swap_frac` undergoes identity swapping, where the identity is replaced by that of another training subject (sampled via `t ~ U(swap_t)`).
Two additional losses are applied to the model's prediction, `x1_pred` (note: since there is no ground truth for the swapped identity, flow-matching loss is not used):
`swap_weight`     × CE(identity_classifier(x1_pred), target_identity)   — enforcing the target identity.
`swap_act_weight` × CE(action_classifier(x1_pred), original_action)     — ensuring the action remains unchanged.
This process begins only after `swap_warmup` epochs. During evaluation, a separately trained classifier must be used (otherwise, it would be self-validation).
Enhanced version (Recommended: `swap_loss="proto"`, `n_guides=3`, `guide_augment=True`, `gate_bin=0.05`, `gate_ws=True`, `swap_ws=(1,2)`):
`swap_loss="proto"`: Uses feature distance instead of hard classification (to avoid premature saturation) and explicitly penalizes resemblance to the source subject:
Identity: $(1 - \cos(\text{target\_center})) + \text{relu}(\cos(\text{source\_center}) - \cos(\text{target\_center}) + \text{swap\_margin})$
Action: $(1 - \cos(\text{original\_action\_center}))$
`n_guides` / `guide_augment`: Employs an ensemble of classifiers; uses strong augmentation during classifier training (making them harder to "fool").
`gate_bin`: A binarization regularizer for the gate, defined as $\text{mean}(g \cdot (1-g))$, which encourages each channel to be either retained or replaced.
`gate_ws`: Includes $w_s$ in the gate input; `swap_ws`: Randomizes the $w_s$ value for swapped samples within this range (ensuring that $w_s > 1$ is also covered during training).
`gate_fixed`: Keeps the gate constant (e.g., 0.5) during training—an ablation study representing "full-channel identity modulation without learning the gate."
`motion_weight`: The weight for the motion consistency loss applied to swapped samples (ensuring that the frame-wise Doppler centroid and spread remain consistent with the original data; see `motion_consistency_loss`).
Identity can be swapped, but motion must remain unchanged—this prevents the model from "cheating" by ignoring the conditioning input. Recommended value: 0.1.
`swap_src_weight`: The weight assigned to the "distance from source identity" term within the `proto` loss (1 = original behavior; 0 = omitted, requiring only similarity to the target).
Returns: Paths to `last.pt` for each fold; loss curves are saved in `fold_x/history.json`.
    """
    assert iterations > dann_warmup, "iterations 必须大于 dann_warmup，否则对抗损失不会生效"
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in locals().items() if k not in ("results_dir",)}
    cfg["folds"] = list(folds)
    (results_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    out_paths = {}

    for fold in folds:
        print("\n" + "=" * 60 + f"\n>>> Fold {fold}（留出 S{fold}）| {results_dir.name}\n" + "=" * 60)
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        fold_dir = results_dir / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)

        D = load_fold_tensors(fold, gt_root, sim_root, cond_source=cond_source, device=device)
        assert fold not in set(D["s_tr"].tolist()), "留出受试者出现在训练集里"
        subjects = sorted(np.unique(D["s_tr"]).tolist())
        subj_to_idx = {int(s): i for i, s in enumerate(subjects)}
        # Validation set: hold out val_seqs_per_subject sequences per training subject (subjects with 1 sequence don't hold out)
        rng_v = random.Random(seed)
        by_sub = defaultdict(list)
        for j, (sb, sq, _) in enumerate(D["meta_tr"]):
            by_sub[int(sb)].append(j)
        val_idx = []
        for sb, js in sorted(by_sub.items()):
            if val_seqs_per_subject > 0 and len(js) > val_seqs_per_subject:
                val_idx += rng_v.sample(js, val_seqs_per_subject)
        tr_idx = [j for j in range(len(D["meta_tr"])) if j not in set(val_idx)]
        tr_t = torch.tensor(tr_idx, device=device)
        S_all = torch.tensor([subj_to_idx[int(s)] for s in D["s_tr"]], device=device)
        X1, FC, A, S = D["x1_tr"][tr_t], D["c_tr"][tr_t], D["a_tr"][tr_t], S_all[tr_t]
        if val_idx:
            va_t = torch.tensor(val_idx, device=device)
            VAL = (D["x1_tr"][va_t], D["c_tr"][va_t], D["a_tr"][va_t], S_all[va_t])
            print("验证集序列:", [f"S{D['meta_tr'][j][0]}-{D['meta_tr'][j][1]}" for j in val_idx])
        else:
            VAL = None
        print(f"训练样本 {len(X1)} | 受试者 {subjects} | 动作 {sorted(set((A + 1).tolist()))} | "
              f"留出 S{fold} {len(D['x1_va'])} 段（训练中不使用）")

        if model_type == "new":
            vf = SAGEUNet(hidden_dim=256, num_subjects=len(subjects), num_domains=len(subjects),
                          split_ratio=split_ratio, use_orth=use_orth, cond_fusion=cond_fusion,
                          use_cond=not action_only,
                          adv_scope=adv_scope, adv_stats=adv_stats, id_gate=id_gate,
                          gate_init=gate_init, gate_ws=gate_ws).to(device)
            if gate_fixed is not None:
                assert id_gate == "gated", "gate_fixed 需要 id_gate='gated'"
                vf.gate_override = float(gate_fixed)
        else:
            vf = globals()["GaitFlowVelocityModel"](hidden_dim=256, num_subjects=len(subjects),
                                                    num_domains=len(subjects)).to(device)
        cm = CentroidManager(num_classes=6, feature_dim=vf.split_im, device=device)

        id_clf = act_clf = None
        n_sub = len(subjects)
        if swap_frac > 0:
            assert model_type == "new" and n_sub >= 2
            print(f"身份交换训练：先训练冻结的分类器（只用训练序列 {len(X1)} 段）……")
            id_guides, act_guides = [], []
            for gk in range(n_guides):
                n1 = train_probe(X1, S.cpu().numpy(), n_sub, epochs=probe_epochs, seed=seed + 101 + 17 * gk,
                                 device=device, augment=guide_augment)
                n2 = train_probe(X1, A.cpu().numpy(), 6, epochs=probe_epochs, seed=seed + 202 + 17 * gk,
                                 device=device, augment=guide_augment)
                if swap_loss == "proto":
                    id_guides.append(ProtoGuide(n1, X1, S, n_sub)); act_guides.append(ProtoGuide(n2, X1, A, 6))
                else:
                    id_guides.append(n1); act_guides.append(n2)
            id_clf, act_clf = id_guides[0] if swap_loss != "proto" else id_guides[0].net, \
                              act_guides[0] if swap_loss != "proto" else act_guides[0].net
            for net_ in [g_ if swap_loss != "proto" else g_.net for g_ in id_guides + act_guides]:
                net_.eval()
                for p_ in net_.parameters():
                    p_.requires_grad_(False)
            with torch.no_grad():
                pi, _ = probe_predict(id_clf, X1, n_sub); pa, _ = probe_predict(act_clf, X1, 6)
            print(f"  冻结分类器在训练数据上：身份 {(pi == S.cpu().numpy()).mean():.0%} | "
                  f"动作 {(pa == A.cpu().numpy()).mean():.0%}（训练集上的准确率，只是确认它学会了）")
        gate_params = [p_ for n_, p_ in vf.named_parameters() if n_.startswith(("gate_mlp.", "ada_id_all."))]
        if gate_params and gate_lr is not None:
            gid = {id(p_) for p_ in gate_params}
            # No weight decay on gate params: L2 would pull gate weights and bias toward 0, i.e., gate toward sigmoid(0)=0.5
            opt = optim.Adam([{"params": [p_ for p_ in vf.parameters() if id(p_) not in gid], "lr": lr,
                               "weight_decay": 1e-4},
                              {"params": gate_params, "lr": gate_lr, "weight_decay": 0.0}])
            print(f"门控模块单独学习率 {gate_lr}（{sum(p_.numel() for p_ in gate_params)} 个参数）")
        else:
            opt = optim.Adam(vf.parameters(), lr=lr, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iterations)

        # Fixed evaluation noise and time steps: curves only reflect model changes, unaffected by random sampling
        g_eval = torch.Generator(device=device).manual_seed(seed + 12345)

        def _fixed(x):
            reps = x.repeat(eval_n_noise, 1, 1, 1)
            x0e = torch.randn(reps.shape, generator=g_eval, device=device)
            te = torch.rand(reps.shape[0], generator=g_eval, device=device).reshape(-1, 1, 1, 1)
            return reps, x0e, te

        S_va = torch.full((len(D["x1_va"]),), -1, device=device, dtype=torch.long)
        eval_sets = {"train": (X1, FC, A, S)}
        if VAL is not None:
            eval_sets["val"] = VAL
        if log_heldout:
            eval_sets["heldout"] = (D["x1_va"], D["c_va"], D["a_va"], S_va)
        eval_fixed = {k: _fixed(v[0]) for k, v in eval_sets.items()}

        @torch.no_grad()
        def _eval_losses():
            vf.eval()
            out = {}
            for k, (x1e, ce, ae, se) in eval_sets.items():
                reps, x0e, te = eval_fixed[k]
                ce = ce.repeat(eval_n_noise, 1, 1, 1); ae = ae.repeat(eval_n_noise); se = se.repeat(eval_n_noise)
                if model_type != "new":
                    se = se.clamp(min=0)
                xte = (1 - te) * x0e + te * reps
                tot, cnt = 0.0, 0
                for b0 in range(0, len(xte), 64):          # Process in chunks to avoid GPU memory issues
                    sl = slice(b0, b0 + 64)
                    pv = vf(xt=xte[sl], t=te[sl].reshape(-1), action_id=ae[sl], cond=ce[sl],
                            subject_id=se[sl], alpha=0.0)[0]
                    tot += TF.mse_loss(pv, (reps - x0e)[sl], reduction="sum").item()
                    cnt += pv.numel()
                out[k] = tot / cnt
            vf.train()
            return out

        history = []
        t_start = time.time()
        for i in range(iterations):
            vf.train()
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, len(X1), (batch_size,), device=device)
            x1_raw, cond, act, sub = X1[idx], FC[idx], A[idx], S[idx]
            x0 = torch.randn_like(x1_raw)
            x1, ot = batch_ot_coupling(x0, x1_raw)
            cond, act, sub = cond[ot], act[ot], sub[ot]

            t = torch.rand(batch_size, device=device).reshape(-1, 1, 1, 1)
            xt = (1 - t) * x0 + t * x1
            target_v = x1 - x0

            sub_in = sub
            if model_type == "new":
                if cond_drop > 0:
                    dc = torch.rand(batch_size, device=device) < cond_drop
                    cond = torch.where(dc[:, None, None, None], torch.zeros_like(cond), cond)
                if subj_drop > 0:
                    ds = torch.rand(batch_size, device=device) < subj_drop
                    sub_in = torch.where(ds, torch.full_like(sub, -1), sub)

            # GRL strength: 0 before warmup (classifier learns normally but no reversal), then linearly increase to dann_lambda
            lam = 0.0 if i < dann_warmup else dann_lambda * min(1.0, (i - dann_warmup + 1) / dann_warmup)
            alpha = lam
            pred_v, dom_logits, feat = vf(xt=xt, t=t.squeeze(), action_id=act, cond=cond,
                                          subject_id=sub_in, alpha=alpha)
            pred_x1 = xt + (1 - t) * pred_v
            g_main = getattr(vf, "gate_live", None) if gate_bin > 0 else None
            loss_fm = TF.mse_loss(pred_v, target_v)
            loss_recon = TF.mse_loss(pred_x1, x1)
            loss_dom = TF.cross_entropy(dom_logits, sub, label_smoothing=0.1)
            loss_feat = torch.tensor(0.0, device=device)
            if hasattr(vf, "get_features"):
                with torch.no_grad():
                    tgt = vf.get_features(x1)
                loss_feat = TF.mse_loss(vf.get_features(pred_x1), tgt)
            m = 0.05 * min(1.0, max(0.0, (i - iterations * 0.25) / (iterations * 0.25)))
            cmask = t.view(-1) > cent_t_min
            if cmask.sum() >= 2:
                loss_cent = cm.get_centroid_loss(feat[cmask], act[cmask], m=m, s=24.0)
            else:
                loss_cent = torch.tensor(0.0, device=device)
            total = loss_fm + 0.1 * loss_feat + 0.1 * loss_recon + cent_weight * loss_cent + adv_weight * loss_dom

            if g_main is not None:
                total = total + gate_bin * (g_main * (1 - g_main)).mean()

            swap_hit = None
            if id_clf is not None and i >= swap_warmup:
                k = max(2, int(round(batch_size * swap_frac)))
                js = torch.randint(0, len(X1), (k,), device=device)
                x1s, cs, as_, ss = X1[js], FC[js], A[js], S[js]
                tgt = (ss + 1 + torch.randint(0, n_sub - 1, (k,), device=device)) % n_sub   # Must be ≠ original identity
                ts = (swap_t[0] + (swap_t[1] - swap_t[0]) * torch.rand(k, device=device)).reshape(-1, 1, 1, 1)
                xts = (1 - ts) * torch.randn_like(x1s) + ts * x1s
                wss = swap_ws[0] + (swap_ws[1] - swap_ws[0]) * torch.rand(k, device=device)
                vs = vf(xt=xts, t=ts.reshape(-1), action_id=as_, cond=cs, subject_id=tgt, alpha=0.0,
                        id_scale=wss)[0]
                if gate_bin > 0 and getattr(vf, "gate_live", None) is not None:
                    total = total + gate_bin * (vf.gate_live * (1 - vf.gate_live)).mean()
                x1p = (xts + (1 - ts) * vs).clamp(-0.5, 1.5)
                ar = torch.arange(k, device=device)
                if swap_loss == "proto":
                    l_id = l_ac = 0.0; hit_id = hit_ac = 0.0
                    for gi, ga in zip(id_guides, act_guides):
                        ci = gi.cos(x1p); ca = ga.cos(x1p)
                        c_t, c_s = ci[ar, tgt], ci[ar, ss]
                        l_id = l_id + ((1 - c_t) + swap_src_weight * TF.relu(c_s - c_t + swap_margin)).mean()
                        l_ac = l_ac + (1 - ca[ar, as_]).mean()
                        hit_id += (ci.argmax(1) == tgt).float().mean().item()
                        hit_ac += (ca.argmax(1) == as_).float().mean().item()
                    ng = len(id_guides)
                    loss_swap = swap_weight * l_id / ng + swap_act_weight * l_ac / ng
                    swap_hit = (hit_id / ng, hit_ac / ng)
                else:
                    lid = sum(probe_logits(g_, x1p, n_sub) for g_ in id_guides) / len(id_guides)
                    lac = sum(probe_logits(g_, x1p, 6) for g_ in act_guides) / len(act_guides)
                    loss_swap = swap_weight * TF.cross_entropy(lid, tgt) + swap_act_weight * TF.cross_entropy(lac, as_)
                    swap_hit = ((lid.argmax(1) == tgt).float().mean().item(), (lac.argmax(1) == as_).float().mean().item())
                total = total + loss_swap
                if motion_weight > 0:
                    l_mo, motion_r = motion_consistency_loss(x1p, x1s)
                    total = total + motion_weight * l_mo
                    swap_hit = swap_hit + (motion_r,)

            total.backward()
            torch.nn.utils.clip_grad_norm_(vf.parameters(), 1.0)
            opt.step(); sched.step()
            if cmask.sum() >= 1:
                cm.update_centroids(feat[cmask].detach(), act[cmask])

            if (i + 1) % eval_every == 0 or i == 0:
                ev = _eval_losses()
                dom_acc = (dom_logits.argmax(1) == sub).float().mean().item()
                gate_mean = float(vf.last_gate.mean()) if getattr(vf, "last_gate", None) is not None else None
                history.append(dict(iter=i + 1, gate=gate_mean, swap_target=swap_hit[0] if swap_hit else None,
                                    swap_action=swap_hit[1] if swap_hit else None,
                                    train_batch_fm=loss_fm.item(), train_total=total.item(),
                                    dom=loss_dom.item(), dom_acc=dom_acc, lam=lam, cent=loss_cent.item(),
                                    train_fm=ev["train"], val_fm=ev.get("val"), heldout_fm=ev.get("heldout")))
            if (i + 1) % log_every == 0:
                print(f"[{i+1}/{iterations}] total {total.item():.4f} | fm {loss_fm.item():.4f} | "
                      f"recon {loss_recon.item():.4f} | dom {loss_dom.item():.3f} acc {(dom_logits.argmax(1) == sub).float().mean().item():.0%} (GRL={lam:.3f}) | "
                      f"cent {loss_cent.item():.3f}"
                      + (f" | swap 目标 {swap_hit[0]:.0%} 动作 {swap_hit[1]:.0%}" if swap_hit else "")
                      + (f" 运动相关 {swap_hit[2]:.2f}" if swap_hit and len(swap_hit) > 2 else "")
                      + (f" | gate {float(vf.last_gate.mean()):.2f}" if getattr(vf, "last_gate", None) is not None else "")
                      + f" | {time.time() - t_start:.0f}s")
            if (i + 1) % save_every == 0 or i + 1 == iterations:
                ck = dict(model_state=vf.state_dict(), subj_to_idx=subj_to_idx, iter=i + 1,
                          model="SAGEUNet" if model_type == "new" else "GaitFlowVelocityModel",
                          cond_source=cond_source, action_only=action_only, cond_drop=cond_drop,
                          subj_drop=subj_drop, cond_fusion=cond_fusion, split_ratio=split_ratio,
                          use_orth=use_orth, dann_lambda=dann_lambda, adv_weight=adv_weight,
                          adv_scope=adv_scope, adv_stats=adv_stats, id_gate=id_gate,
                          swap_frac=swap_frac, swap_weight=swap_weight, swap_act_weight=swap_act_weight,
                          swap_loss=swap_loss, n_guides=n_guides, gate_bin=gate_bin, gate_ws=gate_ws,
                          gate_fixed=gate_fixed, motion_weight=motion_weight, swap_src_weight=swap_src_weight,
                          cent_weight=cent_weight, cent_t_min=cent_t_min,
                          adv_version="dann_v2", sim_root=sim_root, cond_log=True)
                torch.save(ck, fold_dir / f"iter{i+1}.pt")
                torch.save(ck, fold_dir / "last.pt")
        (fold_dir / "history.json").write_text(json.dumps(history, indent=1))
        (fold_dir / "split.json").write_text(json.dumps(dict(
            train=[f"S{D['meta_tr'][j][0]}-{D['meta_tr'][j][1]}" for j in tr_idx],
            val=[f"S{D['meta_tr'][j][0]}-{D['meta_tr'][j][1]}" for j in val_idx],
            test=sorted({f"S{m[0]}-{m[1]}" for m in D["meta_va"]})), indent=1))
        out_paths[fold] = str(fold_dir / "last.pt")
        print(f"✓ Fold {fold} 完成 | {time.time() - t_start:.0f}s | {out_paths[fold]}")
        torch.cuda.empty_cache()
    return out_paths


def plot_history(run_dirs, fold=7, out="loss_curves.png", smooth=1):
    """
    run_dirs: 一个或多个结果目录（train_sage 的 results_dir），可以是 dict {名字: 目录}
    画三张图：流匹配损失（训练集 vs 留出受试者，固定噪声）、域分类损失和 λ、质心损失
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if isinstance(run_dirs, (str, Path)):
        run_dirs = {Path(run_dirs).name: run_dirs}
    elif isinstance(run_dirs, (list, tuple)):
        run_dirs = {Path(d).name: d for d in run_dirs}

    def sm(v):
        v = np.asarray(v, float)
        if smooth <= 1 or len(v) < smooth:
            return v
        return np.convolve(v, np.ones(smooth) / smooth, mode="valid")

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    for k, (name, d) in enumerate(run_dirs.items()):
        h = json.loads((Path(d) / f"fold_{fold}" / "history.json").read_text())
        it = np.array([r["iter"] for r in h])
        col = f"C{k}"
        tr = sm([r["train_fm"] for r in h])
        ax[0].plot(it[len(it) - len(tr):], tr, "-", color=col, label=f"{name} · train")
        if h[0].get("val_fm") is not None:
            va = sm([r["val_fm"] for r in h])
            ax[0].plot(it[len(it) - len(va):], va, "--", color=col, label=f"{name} · validation")
        if h[0].get("heldout_fm") is not None:
            te = sm([r["heldout_fm"] for r in h])
            ax[0].plot(it[len(it) - len(te):], te, ":", color=col, alpha=0.5, label=f"{name} · test S{fold} (monitor only)")
        ax[1].plot(it, [r["dom"] for r in h], "-", color=col, label=f"{name} · domain CE")
        if "dom_acc" in h[0]:
            ax[1].plot(it, [r["dom_acc"] for r in h], "--", color=col, alpha=0.6, label=f"{name} · domain acc")
        ax[2].plot(it, [r["cent"] for r in h], "-", color=col, label=name)
        lam = [r["lam"] for r in h]
        if max(lam) > 0:
            ax1b = ax[1].twinx()
            ax1b.plot(it, lam, ":", color=col, alpha=0.6)
            ax1b.set_ylabel("λ (dotted)")
    ax[0].set_title("flow-matching loss (fixed noise)"); ax[0].set_xlabel("iteration"); ax[0].set_yscale("log")
    ax[1].set_title("domain classifier loss"); ax[1].set_xlabel("iteration")
    ax[2].set_title("centroid loss"); ax[2].set_xlabel("iteration")
    for a in ax:
        a.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)


# =====================================================================
# 6. Inspection: Check if model uses condition
# =====================================================================
def _mse_per(a, b):
    return ((a - b) ** 2).flatten(1).mean(1)


def _partners(meta, acts, rng):
    """每个样本配一个搭档：同受试者同动作、不同序列（找不到就放宽）"""
    n = len(meta)
    out, kind = [], []
    for i in range(n):
        sub, seq = meta[i][0], meta[i][1]
        sa = [j for j in range(n) if meta[j][0] == sub and meta[j][1] != seq and acts[j] == acts[i]]
        s_ = [j for j in range(n) if meta[j][0] == sub and meta[j][1] != seq]
        anyj = [j for j in range(n) if j != i]
        if sa:
            out.append(rng.choice(sa)); kind.append("同人同动作")
        elif s_:
            out.append(rng.choice(s_)); kind.append("同人")
        else:
            out.append(rng.choice(anyj)); kind.append("任意")
    return out, kind


def check_cond_usage(ckpt, fold=7, cond_source="sim", steps=50, seed=0, save_fig="cond_usage",
                     gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    """
    [A] 条件本身的逐样本信息（与模型无关）
    [B] C4 比值：换条件引起的输出变化 / 换噪声引起的变化（≪1 = 不用条件）
    [C] 生成结果是否更接近自己的 GT；换成搭档条件后是否更像搭档
    """
    model, ck = load_ckpt(ckpt, device)
    subj_to_idx = {int(k): v for k, v in ck.get("subj_to_idx", {}).items()}
    D = load_fold_tensors(fold, gt_root, sim_root, cond_source=cond_source, device=device)
    rng = random.Random(seed)
    results = {}
    for name, x1, c, a, s, meta in [("训练受试者", D["x1_tr"], D["c_tr"], D["a_tr"], D["s_tr"], D["meta_tr"]),
                                     (f"留出 S{fold}", D["x1_va"], D["c_va"], D["a_va"], D["s_va"], D["meta_va"])]:
        n = len(x1)
        p, kind = _partners(meta, a.tolist(), rng)
        p = torch.tensor(p, device=device)
        sid = torch.tensor([subj_to_idx.get(int(v), 0) for v in s], device=device)
        print(f"\n==================== {name} ====================")
        print(f"样本 {n} | 搭档: " + ", ".join(f"{k} {kind.count(k)}" for k in sorted(set(kind))))

        own, oth = _mse_per(c, x1), _mse_per(c, x1[p])
        print(f"[A] 条件直接当预测：自己 {own.mean():.4f} | 搭档 {oth.mean():.4f} | "
              f"自己更近 {(own < oth).float().mean():.0%}（随机 50%）")

        g = lambda cc, sd: sample_flow(model, cc, sid, a, steps=steps, seed=sd)
        perm = torch.randperm(n, device=device)
        g_true, g_swap, g_perm = g(c, seed), g(c[p], seed), g(c[perm], seed)
        g_zero, g_seed = g(torch.zeros_like(c), seed), g(c, seed + 10_000)
        d_seed = _mse_per(g_true, g_seed).mean().item()
        d_swap = _mse_per(g_true, g_swap).mean().item()
        d_perm = _mse_per(g_true, g_perm).mean().item()
        d_zero = _mse_per(g_true, g_zero).mean().item()
        print(f"[B] C4 比值（相对换噪声 {d_seed:.4f}）：换搭档 {d_swap / d_seed:.2f} | "
              f"打乱 {d_perm / d_seed:.2f} | 置零 {d_zero / d_seed:.2f}")
        print(f"    到 GT 的 MSE：真条件 {_mse_per(g_true, x1).mean():.4f} | 换搭档 {_mse_per(g_swap, x1).mean():.4f} | "
              f"打乱 {_mse_per(g_perm, x1).mean():.4f} | 置零 {_mse_per(g_zero, x1).mean():.4f}")
        go, gp = _mse_per(g_true, x1), _mse_per(g_true, x1[p])
        so, sp = _mse_per(g_swap, x1), _mse_per(g_swap, x1[p])
        print(f"[C] 生成更接近自己 GT 的比例 {(go < gp).float().mean():.0%} | "
              f"换搭档条件后更像搭档 {(sp < so).float().mean():.0%}（随机 50%）")
        results[name] = dict(c4_swap=d_swap / d_seed, c4_zero=d_zero / d_seed,
                             own_closer=(go < gp).float().mean().item(),
                             follow_partner=(sp < so).float().mean().item())
        if save_fig:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                k = min(4, n)
                fig, ax = plt.subplots(k, 4, figsize=(16, 2.6 * k), squeeze=False)
                for r in range(k):
                    for col, (img, ttl) in enumerate([(c[r], "cond"), (x1[r], "GT"),
                                                      (g_true[r], "gen: own cond"), (g_swap[r], "gen: partner cond")]):
                        ax[r, col].imshow(img[0].cpu().numpy(), aspect="auto", origin="lower")
                        ax[r, col].set_title(f"#{r} {ttl}", fontsize=8); ax[r, col].axis("off")
                plt.tight_layout()
                fn = f"{save_fig}_{'train' if name == '训练受试者' else 'heldout'}.png"
                plt.savefig(fn, dpi=90); plt.close(fig)
                print(f"    [saved] {fn}")
            except Exception as e:
                print("    画图失败:", e)
    print("\n读法：[B] 比值 ≥ 0.3 左右说明模型在用条件；0.01–0.05 = 基本不用。"
          "[C] 两个比例都明显 > 50% 才说明逐样本跟着条件走。")
    return results


# =====================================================================
# 7. Scan: condition strength × identity strength (new model, requires cond_drop / subj_drop > 0 during training)
# =====================================================================
def _clf_feat(x):
    x = x.detach().cpu().numpy()[:, 0]
    prof = x.mean(axis=2)
    W = (x.shape[2] // 4) * 4
    small = x[:, :, :W].reshape(x.shape[0], x.shape[1] // 4, 4, W // 4, 4).mean(axis=(2, 4))
    return np.concatenate([prof, small.reshape(x.shape[0], -1)], axis=1)


def guidance_sweep(ckpt, fold=7, w_c_list=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0), w_s_list=(0.0, 1.0, 2.0),
                   n_repeat=3, steps=50, seed=0, save_fig="guidance_sweep.png",
                   gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model, ck = load_ckpt(ckpt, device)
    assert isinstance(model, SAGEUNet), "扫描需要新模型 SAGEUNet"
    if not ck.get("cond_drop") or not ck.get("subj_drop"):
        print("⚠ 训练时没有条件丢弃或身份丢弃，空条件 / 空身份没被学过，扫描结果不可靠")
    subj_to_idx = {int(k): v for k, v in ck["subj_to_idx"].items()}
    n_sub = len(subj_to_idx)
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    a_tr_np, a_va_np = D["a_tr"].cpu().numpy(), D["a_va"].cpu().numpy()
    S_tr = torch.tensor([subj_to_idx[int(s)] for s in D["s_tr"]], device=device)

    act_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    act_clf.fit(_clf_feat(D["x1_tr"]), a_tr_np)
    sub_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    sub_clf.fit(_clf_feat(D["x1_tr"]), S_tr.cpu().numpy())
    print(f"参照：真实 S{fold} 雷达的动作准确率 {(act_clf.predict(_clf_feat(D['x1_va'])) == a_va_np).mean():.0%}")

    tgt = (S_tr + 1) % n_sub
    sid_va = torch.full_like(D["a_va"], -1)
    print(f"\n{'w_c':>4} {'w_s':>4} | {'动作准确率':>8} {'配对MSE':>8} | {'判成目标':>8} {'判成源':>8}")
    rows = []
    for w_c in w_c_list:
        for w_s in w_s_list:
            acc, mse, ht, hs = [], [], [], []
            for r in range(n_repeat):
                gv = sample_flow(model, D["c_va"], sid_va, D["a_va"], steps, seed + r, w_c=w_c, w_s=w_s)
                acc.append((act_clf.predict(_clf_feat(gv)) == a_va_np).mean())
                mse.append(((gv - D["x1_va"]) ** 2).mean().item())
                gt_ = sample_flow(model, D["c_tr"], tgt, D["a_tr"], steps, seed + 100 + r, w_c=w_c, w_s=w_s)
                pred = sub_clf.predict(_clf_feat(gt_))
                ht.append((pred == tgt.cpu().numpy()).mean())
                hs.append((pred == S_tr.cpu().numpy()).mean())
            row = (w_c, w_s, np.mean(acc), np.mean(mse), np.mean(ht), np.mean(hs))
            rows.append(row)
            print(f"{w_c:>4} {w_s:>4} | {row[2]:>8.0%} {row[3]:>8.4f} | {row[4]:>8.0%} {row[5]:>8.0%}")
    print(f"随机水平：动作约 {1 / len(np.unique(a_tr_np)):.0%} | 受试者 {1 / n_sub:.0%}")
    R = np.array(rows)
    if save_fig:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(15, 4))
            for w_s in w_s_list:
                mk = R[:, 1] == w_s
                for k, col in enumerate([2, 4, 5]):
                    ax[k].plot(R[mk, 0], R[mk, col], "o-", label=f"w_s={w_s}")
            for a_, ttl in zip(ax, ["action accuracy (held-out)", "classified as TARGET", "classified as SOURCE"]):
                a_.set_xlabel("condition strength w_c"); a_.set_title(ttl); a_.set_ylim(0, 1); a_.legend()
            plt.tight_layout(); plt.savefig(save_fig, dpi=100); plt.close(fig)
            print("saved", save_fig)
        except Exception as e:
            print("画图失败:", e)
    return R


# =====================================================================
# 7b. Identity test: generate using held-out subject condition (avoid confusion from memorizing training data)
# =====================================================================
def identity_test_heldout(ckpt, fold=7, w_c=1.0, w_s_list=(0.0, 1.0, 2.0), n_repeat=3, steps=50, seed=0,
                          gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    """
    源 = 留出受试者 S{fold}（生成模型没见过）；目标 = 每个训练受试者，以及空身份。
    受试者分类器用全部 7 个受试者的真实雷达训练（只用于评估，不参与生成模型训练）。
      判成源（S{fold}）：越低 = 源身份去得越干净
      判成目标         ：越高 = 指定的身份注入得越成功
    随机水平 = 1 / 受试者数。
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model, ck = load_ckpt(ckpt, device)
    subj_to_idx = {int(k): v for k, v in ck["subj_to_idx"].items()}
    idx_to_subj = {v: k for k, v in subj_to_idx.items()}
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)

    # Subject classifier: training subjects + held-out subject's real radar
    X_all = torch.cat([D["x1_tr"], D["x1_va"]])
    y_all = np.concatenate([D["s_tr"], D["s_va"]]).astype(int)
    # class_weight="balanced": subject sequence counts vary greatly (S7 has 9 sequences, S4 has only 1),
    # With imbalance, classifier biases uncertain samples toward large class, "classified as source" gets overestimated
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
    feats = _clf_feat(X_all)
    loo = cross_val_predict(clf, feats, y_all, cv=LeaveOneOut())
    print(f"参照：真实雷达的受试者识别（留一交叉验证）{(loo == y_all).mean():.0%} | "
          f"其中 S{fold} {(loo[y_all == fold] == fold).mean():.0%} | 随机 {1 / len(set(y_all)):.0%}")
    print(f"     真实雷达里，其他受试者被误判成 S{fold} 的比例 {(loo[y_all != fold] == fold).mean():.0%}"
          f"（分类器对 S{fold} 的偏向）")
    clf.fit(feats, y_all)

    n = len(D["c_va"])
    targets = [(-1, "空身份")] + [(i, f"S{idx_to_subj[i]}") for i in sorted(idx_to_subj)]
    print(f"\n源 = S{fold}（{n} 段）| 条件强度 w_c = {w_c}")
    print(f"{'目标':>6} {'w_s':>4} | {'判成源 S' + str(fold):>9} {'判成目标':>8} | 预测分布")
    rows = []
    for w_s in w_s_list:
        for tid, tname in targets:
            sid = torch.full((n,), tid, device=device, dtype=torch.long)
            preds = []
            for r in range(n_repeat):
                g = sample_flow(model, D["c_va"], sid, D["a_va"], steps, seed + r, w_c=w_c, w_s=w_s)
                preds.append(clf.predict(_clf_feat(g)))
            preds = np.concatenate(preds)
            p_src = (preds == fold).mean()
            p_tgt = (preds == idx_to_subj[tid]).mean() if tid >= 0 else float("nan")
            dist = Counter(preds.tolist())
            dist_s = " ".join(f"S{k}:{v / len(preds):.0%}" for k, v in sorted(dist.items()))
            print(f"{tname:>6} {w_s:>4} | {p_src:>9.0%} {p_tgt if tid < 0 else p_tgt:>8.0%} | {dist_s}")
            rows.append(dict(target=tname, w_s=w_s, p_source=p_src, p_target=p_tgt))
    print("\n读法：理想情况是 w_s 越大，判成目标越高、判成源越低；空身份时判成源应接近随机。"
          "\n     和 dann_lambda=0 的模型对比，才能说明去身份是对抗训练的作用。")
    return rows


# =====================================================================
# 7c. More reliable identity measurement: windowing + small CNN + sequence-wise validation
# =====================================================================
def make_windows(x, win=64, stride=32):
    """x: [N,1,H,W] → [N*K,1,H,win]，返回窗口和每个窗口所属的样本编号"""
    W = x.shape[-1]
    starts = list(range(0, W - win + 1, stride))
    wins = torch.cat([x[..., s0:s0 + win] for s0 in starts], dim=0)       # [K*N,1,H,win]
    owner = torch.arange(x.shape[0], device=x.device).repeat(len(starts))
    return robust_norm(wins), owner


class SubjectProbeCNN(nn.Module):
    def __init__(self, n_cls, ch=16):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(1, ch), blk(ch, ch * 2), blk(ch * 2, ch * 4), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(ch * 4, n_cls))

    def forward(self, x):
        return self.head(self.f(x))

    def embed(self, x):
        return self.f(x).flatten(1)


def _augment_windows(xb):
    """更强的增强：多普勒平移、增益、噪声、模糊（模拟生成结果）、时间/频率遮挡"""
    B = xb.shape[0]
    xb = torch.roll(xb, shifts=int(torch.randint(-3, 4, (1,))), dims=2)
    xb = xb * (0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=xb.device))
    xb = xb + 0.03 * torch.randn_like(xb)
    if torch.rand(1).item() < 0.5:
        xb = TF.avg_pool2d(xb, 3, stride=1, padding=1)
    H, W = xb.shape[-2:]
    f0 = int(torch.randint(0, H - 4, (1,))); t0 = int(torch.randint(0, W - 8, (1,)))
    xb = xb.clone(); xb[..., f0:f0 + 4, :] = 0; xb[..., :, t0:t0 + 8] = 0
    return xb


def train_probe(x, y, n_cls, epochs=150, lr=1e-3, seed=0, device=SAGE_DEVICE, win=64, stride=32,
                augment=False):
    """x: [N,1,H,W] 整段谱图；y: [N] 类别 0..n_cls-1。按窗口训练，类别加权平衡。"""
    torch.manual_seed(seed)
    xw, owner = make_windows(x.to(device), win, stride)
    yw = torch.as_tensor(y, device=device)[owner]
    counts = torch.bincount(yw, minlength=n_cls).float().clamp(min=1)
    weight = (counts.sum() / (n_cls * counts))
    net = SubjectProbeCNN(n_cls).to(device)
    opt = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xw), device=device)
        for b0 in range(0, len(xw), 64):
            idx = perm[b0:b0 + 64]
            xb = xw[idx]
            if augment:
                xb = _augment_windows(xb)
            else:
                shift = torch.randint(-2, 3, (1,)).item()                 # Slight Doppler shift augmentation
                xb = torch.roll(xb, shifts=shift, dims=2)
            loss = TF.cross_entropy(net(xb), yw[idx], weight=weight)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def probe_embed(net, x, win=64, stride=32):
    """可微：整段谱图 → 各窗口特征取平均 [N, D]"""
    xw, owner = make_windows(x, win, stride)
    e = net.embed(xw)
    E = torch.zeros(x.shape[0], e.shape[1], device=x.device, dtype=e.dtype).index_add(0, owner, e)
    return E / torch.bincount(owner, minlength=x.shape[0]).unsqueeze(1).to(e.dtype)


class ProtoGuide:
    """冻结的分类器 + 各类别在特征空间的中心（去均值、归一化），用于不饱和的特征距离损失"""
    def __init__(self, net, X, y, n_cls):
        self.net = net.eval()
        for p_ in net.parameters():
            p_.requires_grad_(False)
        with torch.no_grad():
            E = probe_embed(net, X)
            self.mu = E.mean(0, keepdim=True)
            E = TF.normalize(E - self.mu, dim=1)
            y = torch.as_tensor(y, device=X.device)
            P = torch.stack([E[y == c].mean(0) if (y == c).any() else torch.zeros_like(E[0]) for c in range(n_cls)])
            self.P = TF.normalize(P, dim=1)

    def cos(self, x):
        e = TF.normalize(probe_embed(self.net, x) - self.mu, dim=1)
        return e @ self.P.t()                                 # [N, num_classes]


def probe_logits(net, x, n_cls, win=64, stride=32):
    """可微版本：整段谱图 → 各窗口 logits 取平均（用于身份交换训练的损失）"""
    xw, owner = make_windows(x, win, stride)
    lg = net(xw)
    L = torch.zeros(x.shape[0], n_cls, device=x.device, dtype=lg.dtype).index_add(0, owner, lg)
    return L / torch.bincount(owner, minlength=x.shape[0]).unsqueeze(1).to(lg.dtype)


@torch.no_grad()
def probe_predict(net, x, n_cls, win=64, stride=32):
    """整段谱图 → 各窗口概率取平均 → 每段一个预测"""
    xw, owner = make_windows(x, win, stride)
    p = TF.softmax(net(xw), dim=1)
    P = torch.zeros(x.shape[0], n_cls, device=x.device).index_add_(0, owner, p)
    P = P / torch.bincount(owner, minlength=x.shape[0]).unsqueeze(1).float()
    return P.argmax(1).cpu().numpy(), P.cpu().numpy()


def validate_probe(fold=7, n_splits=5, epochs=150, seed=0, gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT,
                   device=SAGE_DEVICE):
    """在真实雷达上验证身份分类器：按序列分组交叉验证（同一段序列的窗口不会同时出现在训练和测试里）"""
    from sklearn.model_selection import StratifiedGroupKFold
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    X = torch.cat([D["x1_tr"], D["x1_va"]])
    subs = np.concatenate([D["s_tr"], D["s_va"]]).astype(int)
    classes = sorted(set(subs.tolist()))
    y = np.array([classes.index(s) for s in subs])
    pred = np.full(len(y), -1)
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y, groups=np.arange(len(y)))):
        net = train_probe(X[tr], y[tr], len(classes), epochs=epochs, seed=seed + k, device=device)
        pred[te], _ = probe_predict(net, X[te], len(classes))
    acc = (pred == y).mean()
    print(f"真实雷达的受试者识别（按序列分组 {n_splits} 折）：{acc:.0%} | 随机 {1 / len(classes):.0%}")
    for c, s_ in enumerate(classes):
        m = y == c
        print(f"  S{s_}（{m.sum()} 段）：识别率 {(pred[m] == c).mean():.0%} | 被误判成它的比例 "
              f"{((pred == c) & ~m).sum() / max((~m).sum(), 1):.0%}")
    print("读法：总识别率明显高于随机（比如 ≥ 40%），这个分类器才适合拿来测生成结果。")
    return acc


def identity_test_cnn(ckpt, fold=7, w_c=1.0, w_s_list=(0.0, 1.0, 2.0), n_repeat=2, steps=50, seed=0,
                      probe_epochs=150, gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    """用卷积身份分类器（全部受试者的真实雷达训练）测生成结果：判成源 / 判成目标"""
    model, ck = load_ckpt(ckpt, device)
    subj_to_idx = {int(k): v for k, v in ck["subj_to_idx"].items()}
    idx_to_subj = {v: k for k, v in subj_to_idx.items()}
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    X = torch.cat([D["x1_tr"], D["x1_va"]])
    subs = np.concatenate([D["s_tr"], D["s_va"]]).astype(int)
    classes = sorted(set(subs.tolist()))
    y = np.array([classes.index(s) for s in subs])
    net = train_probe(X, y, len(classes), epochs=probe_epochs, seed=seed, device=device)
    src_c = classes.index(fold)

    n = len(D["c_va"])
    targets = [(-1, "空身份")] + [(i, f"S{idx_to_subj[i]}") for i in sorted(idx_to_subj)]
    print(f"\n源 = S{fold}（{n} 段）| 条件强度 w_c = {w_c} | 分类器：卷积网络，窗口 64 帧")
    print(f"{'目标':>6} {'w_s':>4} | {'判成源':>6} {'判成目标':>8} | 预测分布")
    rows = []
    for w_s in w_s_list:
        for tid, tname in targets:
            sid = torch.full((n,), tid, device=device, dtype=torch.long)
            preds = []
            for r in range(n_repeat):
                g = sample_flow(model, D["c_va"], sid, D["a_va"], steps, seed + r, w_c=w_c, w_s=w_s)
                preds.append(probe_predict(net, g, len(classes))[0])
            preds = np.concatenate(preds)
            p_src = (preds == src_c).mean()
            p_tgt = (preds == classes.index(idx_to_subj[tid])).mean() if tid >= 0 else float("nan")
            dist = Counter(preds.tolist())
            dist_s = " ".join(f"S{classes[k]}:{v / len(preds):.0%}" for k, v in sorted(dist.items()))
            print(f"{tname:>6} {w_s:>4} | {p_src:>6.0%} {p_tgt:>8.0%} | {dist_s}")
            rows.append(dict(target=tname, w_s=w_s, p_source=p_src, p_target=p_tgt))
    return rows


# =====================================================================
# 8. Can simulation and real match (model-independent)
# =====================================================================
def sim_real_nn_check(fold=7, sim_log=True, gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT):
    train, val = build_loso_fold_data(fold, base_root=gt_root, sim_root=sim_root,
                                      use_gt_as_fallback_cond=False, exclude_seqs=EXCLUDE_DEFAULT,
                                      cond_log=sim_log, verbose=False)
    X = np.concatenate([train[0], val[0]]).astype(np.float32)
    C = np.concatenate([train[1], val[1]]).astype(np.float32)
    A = np.concatenate([train[2], val[2]])

    def rn(v):
        lo, hi = np.percentile(v, 1), np.percentile(v, 98)
        return np.clip((v - lo) / (hi - lo + 1e-8), 0, 1)

    def zs(v):
        v = v - v.mean(); return v / (np.linalg.norm(v) + 1e-8)

    keep = np.ones(X.shape[1], bool); keep[26:39] = False
    PX = np.stack([zs(rn(x).mean(1)[keep]) for x in X])
    PC = np.stack([zs(rn(c).mean(1)[keep]) for c in C])

    def acc(Q, R, ex):
        M = Q @ R.T
        if ex:
            np.fill_diagonal(M, -np.inf)
        return (A[M.argmax(1)] == A).mean()

    chance = sum((A == a).mean() ** 2 for a in np.unique(A))
    print(f"Action nearest neighbor (zero Doppler band removed, random ~{chance:.0%}): real→real {acc(PX, PX, True):.0%} | "
          f"sim→sim {acc(PC, PC, True):.0%} | sim→real {acc(PC, PX, False):.0%}")


# =====================================================================
# Usage example (run one by one in notebook)
# =====================================================================
# 1) Train new model (simulation condition, early fusion), only run fold 7
# paths = train_sage("/home/tianyi/phd/Diff-SRG/SAGE_v4_runs/main_new", folds=[7])
#
# 2) Diagnosis: use real GT as condition, check if new structure can utilize condition
# paths = train_sage(".../SAGE_v4_runs/oracle_new", folds=[7], cond_source="gt")
# check_cond_usage(paths[7], fold=7, cond_source="gt")
#
# 3) Check if main model uses condition
# check_cond_usage("/home/tianyi/phd/Diff-SRG/SAGE_v4_runs/main_new/fold_7/last.pt", fold=7)
#
# 4) Ablation using only action
# train_sage(".../SAGE_v4_runs/action_only", folds=[7], action_only=True)
#
# 5) Condition strength × identity strength
# guidance_sweep(".../SAGE_v4_runs/main_new/fold_7/last.pt", fold=7)
#
# 4b) Loss curves (training set vs held-out subjects; can plot multiple experiments)
# plot_history({"main": ".../main_s0", "lambda0": ".../lambda0_s0"}, fold=7)
#
# 5b) Identity test (use held-out subject condition, avoid memory confusion)
# identity_test_heldout(".../SAGE_v4_runs/main_new/fold_7/last.pt", fold=7)
#
# 5c) More reliable identity measurement: validate classifier first, then test generation results
# validate_probe(fold=7)
# identity_test_cnn(".../fold_7/last.pt", fold=7)
#
# 
#
# 7) Can simulation and real match
# sim_real_nn_check(fold=7, sim_root="/ExtraLargeDrive/tianyi/RT-Pose-synth_v4")


# =====================================================================
# 10. Evaluate on validation set by checkpoint (for iteration selection, no test subjects)
# =====================================================================
@torch.no_grad()
def eval_checkpoints(run_dir, fold=7, steps=50, n_seed=2, n_train_ref=16, seed=0, out_prefix=None,
                     gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    """
    Evaluate run_dir/fold_x/iter*.pt sequentially, using only validation set (held-out sequences from training subjects, see split.json),
    plus a small training sequence subset as reference. Test subject S{fold} is completely unused.
    Metrics:
      val_mse      : generation vs GT (real condition, avg over n_seed noise) -- select model by this, lower is better
      val_mse_zero : generation error when condition is zeroed
      val_gain     : val_mse_zero − val_mse (>0 means condition helps generation)
      val_c4       : output change with different condition / output change with different noise (higher = uses condition more)
      val_own      : proportion of generation closer to own GT than others' GT (random 50%)
      tr_c4        : C4 on training sequences (reference)
    Returns list[dict] and saves {out_prefix}.csv and {out_prefix}.png
    """
    fold_dir = Path(run_dir) / f"fold_{fold}"
    split = json.loads((fold_dir / "split.json").read_text())
    val_names, tr_names = set(split["val"]), set(split["train"])
    ckpts = sorted(fold_dir.glob("iter*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
    if not ckpts:
        raise FileNotFoundError(f"No iter*.pt found in {fold_dir}")

    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    names = [f"S{m[0]}-{m[1]}" for m in D["meta_tr"]]
    vi = [j for j, nm in enumerate(names) if nm in val_names]
    ti = [j for j, nm in enumerate(names) if nm in tr_names]
    random.Random(seed).shuffle(ti)
    ti = sorted(ti[:n_train_ref])
    assert vi, "Validation sequences in split.json not found in data"
    assert not any(int(D["meta_tr"][j][0]) == fold for j in vi + ti)
    print(f"Validation sequences {len(vi)}: {[names[j] for j in vi]}")
    print(f"Training reference {len(ti)} sequences | {len(ckpts)} checkpoints | Test subject S{fold} not included")

    def subset(idx):
        t = torch.tensor(idx, device=device)
        return D["x1_tr"][t], D["c_tr"][t], D["a_tr"][t], [int(D["s_tr"][j]) for j in idx]

    VX, VC, VA, VS = subset(vi)
    TX, TC, TA, TS = subset(ti)

    def c4_and_mse(model, s2i, x1, c, a, s, nseed):
        sid = torch.tensor([s2i[v] for v in s], device=device)
        p = torch.roll(torch.arange(len(x1), device=device), 1)      # Replace with condition from another sequence
        gens = [sample_flow(model, c, sid, a, steps=steps, seed=seed + 1000 * k) for k in range(nseed)]
        g_true = gens[0]
        g_seed = gens[1] if nseed > 1 else sample_flow(model, c, sid, a, steps=steps, seed=seed + 1000)
        g_swap = sample_flow(model, c[p], sid, a, steps=steps, seed=seed)
        d_seed = _mse_per(g_true, g_seed).mean().item()
        c4 = _mse_per(g_true, g_swap).mean().item() / max(d_seed, 1e-12)
        mse = torch.stack([_mse_per(g, x1) for g in gens]).mean().item()
        own = (_mse_per(g_true, x1) < _mse_per(g_true, x1[p])).float().mean().item()
        return c4, mse, own, sid

    rows = []
    for cp in ckpts:
        model, ck = load_ckpt(str(cp), device)
        s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}
        v_c4, v_mse, v_own, vsid = c4_and_mse(model, s2i, VX, VC, VA, VS, n_seed)
        g0 = sample_flow(model, torch.zeros_like(VC), vsid, VA, steps=steps, seed=seed)
        v_mse0 = _mse_per(g0, VX).mean().item()
        t_c4 = c4_and_mse(model, s2i, TX, TC, TA, TS, 2)[0] if ti else float("nan")
        r = dict(iter=int(ck.get("iter", 0)), val_mse=v_mse, val_mse_zero=v_mse0,
                 val_gain=v_mse0 - v_mse, val_c4=v_c4, val_own=v_own, tr_c4=t_c4)
        rows.append(r)
        print(f"iter {r['iter']:>5} | val MSE {v_mse:.4f} (置零 {v_mse0:.4f}, 增益 {r['val_gain']:+.4f}) | "
              f"val C4 {v_c4:.2f} | 更近自己 {v_own:.0%} | train C4 {t_c4:.2f}")
        del model
        torch.cuda.empty_cache()

    best = min(rows, key=lambda r: r["val_mse"])
    print(f"\n按验证集生成误差最低：iter {best['iter']}（val MSE {best['val_mse']:.4f}, val C4 {best['val_c4']:.2f}）")
    print("读法：C4 随迭代上升 → 多训有用；增益 ≤ 0 → 条件没帮上忙。验证序列少，差别 <0.002 的视为持平，取更早的那个。")

    out_prefix = out_prefix or str(Path(run_dir) / f"ckpt_eval_fold{fold}")
    import csv
    with open(f"{out_prefix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        it = [r["iter"] for r in rows]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        ax[0].plot(it, [r["val_mse"] for r in rows], "o-", label="val, true cond")
        ax[0].plot(it, [r["val_mse_zero"] for r in rows], "s--", label="val, zero cond")
        ax[0].set_title("generation MSE vs GT (validation)"); ax[0].set_xlabel("iteration"); ax[0].legend()
        ax[1].plot(it, [r["val_c4"] for r in rows], "o-", label="validation")
        ax[1].plot(it, [r["tr_c4"] for r in rows], "s--", label="train (reference)")
        ax[1].axhline(0.3, color="gray", ls=":", lw=1)
        ax[1].set_title("C4 ratio (condition use)"); ax[1].set_xlabel("iteration"); ax[1].legend()
        plt.tight_layout(); plt.savefig(f"{out_prefix}.png", dpi=110); plt.close(fig)
        print("saved", f"{out_prefix}.png", f"{out_prefix}.csv")
    except Exception as e:
        print("画图失败:", e)
    return rows


# =====================================================================
# 11. Identity test at feature level: how much "who is this" info remains in content features
# =====================================================================
@torch.no_grad()
def _extract_bottleneck(model, x1, c, a, t_list, n_noise, seed, device, batch=64):
    """对每段序列、每个 t、每个噪声，取瓶颈 content / identity 两部分的 均值+标准差"""
    cap = {}
    hk = model.r_fuse.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o))
    g = torch.Generator(device=device).manual_seed(seed)
    Fc, Fi, idx, tt = [], [], [], []
    try:
        for t in t_list:
            for k in range(n_noise):
                x0 = torch.randn(x1.shape, generator=g, device=device)
                xt = (1 - t) * x0 + t * x1
                for b0 in range(0, len(x1), batch):
                    sl = slice(b0, b0 + batch)
                    n = len(x1[sl])
                    model(xt=xt[sl], t=torch.full((n,), float(t), device=device), cond=c[sl],
                          subject_id=torch.full((n,), -1, device=device, dtype=torch.long),
                          action_id=a[sl], alpha=0.0, is_test=False)
                    h = cap["h"]
                    con, ide = h[:, :model.split_im], h[:, model.split_im:]
                    stat = lambda z: torch.cat([z.mean((2, 3)), z.flatten(2).std(2)], 1)
                    Fc.append(stat(con).cpu()); Fi.append(stat(ide).cpu())
                    idx += list(range(b0, b0 + n)); tt += [t] * n
    finally:
        hk.remove()
    return torch.cat(Fc).numpy(), torch.cat(Fi).numpy(), np.array(idx), np.array(tt)


def feature_identity_probe(ckpts, fold=7, t_list=(0.5, 0.7, 0.9), n_noise=8, seed=0,
                           gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    x1 = torch.cat([D["x1_tr"], D["x1_va"]]); c = torch.cat([D["c_tr"], D["c_va"]])
    a = torch.cat([D["a_tr"], D["a_va"]])
    subj = np.concatenate([D["s_tr"], D["s_va"]]).astype(int)
    seqs = [f"S{m[0]}-{m[1]}" for m in list(D["meta_tr"]) + list(D["meta_va"])]
    cnt = Counter(subj.tolist())
    keep = np.array([cnt[s] >= 2 for s in subj])
    print(f"受试者（≥2 段）: {sorted(s for s in cnt if cnt[s] >= 2)} | 去掉: "
          f"{sorted(s for s in cnt if cnt[s] < 2)} | 序列 {keep.sum()} 段")
    kt = torch.tensor(np.where(keep)[0], device=device)
    x1, c, a = x1[kt], c[kt], a[kt]
    subj = subj[keep]; seqs = [s for s, k in zip(seqs, keep) if k]
    act = a.cpu().numpy()

    def probe(X, y, groups):
        pred = np.empty_like(y)
        for tr, te in LeaveOneGroupOut().split(X, y, groups):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
            clf.fit(X[tr], y[tr]); pred[te] = clf.predict(X[te])
        return pred

    results = {}
    for name, cp in ckpts.items():
        model, _ = load_ckpt(cp, device)
        Fc, Fi, idx, tt = _extract_bottleneck(model, x1, c, a, t_list, n_noise, seed, device)
        y_s, y_a = subj[idx], act[idx]
        groups = np.array([seqs[j] for j in idx])
        p_sc = probe(Fc, y_s, groups); p_ac = probe(Fc, y_a, groups); p_si = probe(Fi, y_s, groups)
        r = {}
        for lab, sel in [("全部 t", np.ones(len(idx), bool))] + [(f"t={t}", tt == t) for t in t_list]:
            r[lab] = dict(id_content=balanced_accuracy_score(y_s[sel], p_sc[sel]),
                          act_content=balanced_accuracy_score(y_a[sel], p_ac[sel]),
                          id_identity=balanced_accuracy_score(y_s[sel], p_si[sel]))
        held = (y_s == fold)
        r["S7 召回(content)"] = float((p_sc[held] == fold).mean()) if held.any() else float("nan")
        results[name] = r
        del model; torch.cuda.empty_cache()

    n_s, n_a = len(set(subj.tolist())), len(set(act.tolist()))
    print(f"\n随机水平：身份 {1/n_s:.0%}（{n_s} 人）| 动作 {1/n_a:.0%}（{n_a} 类）")
    print(f"{'模型':<10}{'t':<8}{'身份@content ↓':>16}{'动作@content ↑':>16}{'身份@identity':>16}")
    for name, r in results.items():
        for lab in ["全部 t"] + [f"t={t}" for t in t_list]:
            v = r[lab]
            print(f"{name:<10}{lab:<8}{v['id_content']:>16.0%}{v['act_content']:>16.0%}{v['id_identity']:>16.0%}")
        print(f"{name:<10}留出 S{fold} 在 content 上被认出的比例: {r['S7 召回(content)']:.0%}")
    print("\n读法：λ>0 时 身份@content 应比 λ=0 低（越接近随机越好），同时 动作@content 不应明显下降。")
    return results


# =====================================================================
# 12. Does simulation condition contain identity info? (determines where to add adversarial loss)
# =====================================================================
def _cnn_cv(X, labels, n_splits=5, epochs=150, seed=0, device=SAGE_DEVICE):
    """卷积分类器 + 按序列分组交叉验证，返回 (平衡准确率, 每段预测, 类别列表)"""
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold
    classes = sorted(set(labels.tolist()))
    y = np.array([classes.index(v) for v in labels])
    k = min(n_splits, min(Counter(y.tolist()).values()) if len(set(y)) > 1 else 2)
    k = max(2, k)
    pred = np.full(len(y), -1)
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y, groups=np.arange(len(y)))):
        net = train_probe(X[tr], y[tr], len(classes), epochs=epochs, seed=seed + f, device=device)
        pred[te], _ = probe_predict(net, X[te], len(classes))
    return balanced_accuracy_score(y, pred), np.array(classes)[pred], classes


@torch.no_grad()
def _cond_enc_feats(model, c, n_chunk=8):
    """cond_enc(c) 的输出按时间轴切成 n_chunk 段，每段取 均值+标准差 → 每段序列 n_chunk 个向量"""
    x, _, _ = model._pad4(c)
    h = model.cond_enc(x)                                   # [N, C, h, w]
    W = h.shape[-1]
    edges = np.linspace(0, W, n_chunk + 1).astype(int)
    feats, owner = [], []
    for k in range(n_chunk):
        z = h[..., edges[k]:edges[k + 1]]
        feats.append(torch.cat([z.mean((2, 3)), z.flatten(2).std(2)], 1).cpu())
        owner.append(torch.arange(len(c)))
    return torch.cat(feats).numpy(), torch.cat(owner).numpy()


def cond_identity_probe(fold=7, ckpts=None, n_splits=5, epochs=150, seed=0,
                        gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    X = torch.cat([D["x1_tr"], D["x1_va"]]); C = torch.cat([D["c_tr"], D["c_va"]])
    subs = np.concatenate([D["s_tr"], D["s_va"]]).astype(int)
    acts = torch.cat([D["a_tr"], D["a_va"]]).cpu().numpy() + 1
    n_seq = Counter(subs.tolist())
    keep = np.array([n_seq[s] >= 2 for s in subs])           # Subjects with only 1 sequence cannot cross-validate
    kt = torch.tensor(np.where(keep)[0], device=device)
    X, C, subs, acts = X[kt], C[kt], subs[keep], acts[keep]
    n_s, n_a = len(set(subs.tolist())), len(set(acts.tolist()))
    print(f"受试者 {sorted(set(subs.tolist()))}（{len(subs)} 段）| 随机：身份 {1/n_s:.0%}，动作 {1/n_a:.0%}")
    for s in sorted(set(subs.tolist())):
        print(f"  S{s}: {(subs == s).sum()} 段，动作 {sorted(set(acts[subs == s].tolist()))}")

    rows = []
    for name, data in [("① 真实雷达 GT", X), ("② 仿真条件", C)]:
        id_acc, id_pred, _ = _cnn_cv(data, subs, n_splits, epochs, seed, device)
        ac_acc, _, _ = _cnn_cv(data, acts, n_splits, epochs, seed, device)
        rows.append((name, id_acc, ac_acc))
        print(f"{name}: 身份 {id_acc:.0%} | 动作 {ac_acc:.0%}")
        for s in sorted(set(subs.tolist())):
            m = subs == s
            print(f"    S{s} 识别率 {(id_pred[m] == s).mean():.0%} | 判成: "
                  + ", ".join(f"S{k}:{v}" for k, v in sorted(Counter(id_pred[m].tolist()).items())))

    for name, cp in (ckpts or {}).items():
        model, _ = load_ckpt(cp, device)
        Fe, owner = _cond_enc_feats(model, C)
        groups = owner
        res = []
        for lab in (subs, acts):
            y = lab[owner]
            pred = np.empty_like(y)
            for tr, te in LeaveOneGroupOut().split(Fe, y, groups):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
                clf.fit(Fe[tr], y[tr]); pred[te] = clf.predict(Fe[te])
            res.append(balanced_accuracy_score(y, pred))
        rows.append((f"③ cond_enc [{name}]", res[0], res[1]))
        print(f"③ cond_enc [{name}]: 身份 {res[0]:.0%} | 动作 {res[1]:.0%}")
        del model; torch.cuda.empty_cache()

    print(f"\n{'输入':<24}{'身份':>8}{'动作':>8}   （随机：身份 {1/n_s:.0%}，动作 {1/n_a:.0%}）")
    for name, a_, b_ in rows:
        print(f"{name:<24}{a_:>8.0%}{b_:>8.0%}")
    print("\n读法：② 的身份接近随机 → 源身份基本进不来；明显高于随机 → 对抗应加在条件编码器输出上。"
          "\n      ③ 里 λ=0.1 比 λ=0 身份更低、动作不降 → 对抗在条件这一路起了作用。")
    return rows


# =====================================================================
# 13. Gate visualization: when and which channels does network keep/remove human features
# =====================================================================
@torch.no_grad()
def gate_profile(ckpt, fold=7, t_list=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
                 target="own", seed=0, save_fig="gate_profile", gt_root=GT_ROOT_DEFAULT,
                 sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    
    model, ck = load_ckpt(ckpt, device)
    assert getattr(model, "id_gate", "none") == "gated", "这个模型没有门控（id_gate='none'）"
    s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    x1, c, a = D["x1_tr"], D["c_tr"], D["a_tr"]
    sid = torch.tensor([s2i[int(s)] for s in D["s_tr"]], device=device)
    if target == "null":
        sid = torch.full_like(sid, -1)
    elif target == "swap":                                   # Replace with another training subject (same as during training swap)
        sid = (sid + 1) % len(s2i)
    g_gen = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for t in t_list:
        x0 = torch.randn(x1.shape, generator=g_gen, device=device)
        xt = (1 - t) * x0 + t * x1
        model(xt=xt, t=torch.full((len(x1),), float(t), device=device), cond=c, subject_id=sid,
              action_id=a, alpha=0.0, is_test=False)
        rows.append(model.last_gate.mean(0).cpu().numpy())
    G = np.stack(rows)                                   # [len(t), num_channels]
    print(f"门值（1 = 保留原特征，0 = 换成目标身份调制） | 身份 = {target}")
    for t, r in zip(t_list, G):
        print(f"  t={t:<5} 平均 {r.mean():.2f} | 最小 {r.min():.2f} | 最大 {r.max():.2f} | "
              f"<0.5 的通道 {int((r < 0.5).sum())}/{len(r)}")
    if save_fig:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            order = np.argsort(G.mean(0))
            fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
            ax[0].plot(t_list, G.mean(1), "o-"); ax[0].set_ylim(0, 1)
            ax[0].set_xlabel("t (0 = noise, 1 = data)"); ax[0].set_ylabel("mean gate"); ax[0].set_title("gate vs time")
            im = ax[1].imshow(G[:, order].T, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis",
                              extent=[t_list[0], t_list[-1], 0, G.shape[1]])
            ax[1].set_xlabel("t"); ax[1].set_ylabel("channel (sorted)"); ax[1].set_title("gate per channel")
            plt.colorbar(im, ax=ax[1]); plt.tight_layout()
            plt.savefig(f"{save_fig}_{target}.png", dpi=110); plt.close(fig)
            print("saved", f"{save_fig}_{target}.png")
        except Exception as e:
            print("画图失败:", e)
    return G


# =====================================================================
# 14. Motion consistency check: does velocity curve of simulation/generation match real radar?
# =====================================================================
@torch.no_grad()
def motion_check(fold=7, ckpt=None, w_s=1.0, steps=50, seed=0, gt_root=GT_ROOT_DEFAULT,
                 sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    model = s2i = None
    if ckpt:
        model, ck = load_ckpt(ckpt, device)
        s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}
    out = {}
    for name, x1, c, a, subs in [("训练受试者", D["x1_tr"], D["c_tr"], D["a_tr"], D["s_tr"]),
                                 (f"留出 S{fold}", D["x1_va"], D["c_va"], D["a_va"], D["s_va"])]:
        n = len(x1)
        cr, _ = doppler_profile(x1); cs, _ = doppler_profile(c)
        perm = torch.roll(torch.arange(n, device=device), 1)
        r_own = _pearson(cs, cr); r_oth = _pearson(cs, cr[perm])
        line = (f"{name}（{n} 段）| 仿真 vs 自己的真实 r = {r_own.mean():.2f} | "
                f"仿真 vs 别的真实 r = {r_oth.mean():.2f} | 自己更相关的比例 {(r_own > r_oth).float().mean():.0%}")
        res = dict(sim_own=r_own.mean().item(), sim_other=r_oth.mean().item())
        if model is not None:
            sid = torch.tensor([s2i.get(int(v), -1) for v in subs], device=device)
            g = sample_flow(model, c, sid, a, steps=steps, seed=seed, w_s=w_s)
            cg, _ = doppler_profile(g)
            r_g = _pearson(cg, cr); r_go = _pearson(cg, cr[perm])
            line += (f"\n    生成 vs 自己的真实 r = {r_g.mean():.2f} | 生成 vs 别的真实 r = {r_go.mean():.2f} | "
                     f"自己更相关 {(r_g > r_go).float().mean():.0%}")
            res.update(gen_own=r_g.mean().item(), gen_other=r_go.mean().item())
        print(line)
        out[name] = res
    
    return out


@torch.no_grad()
def motion_align_check(fold=7, max_lag=60, scales=(0.8, 0.9, 1.0, 1.1, 1.25), gt_root=GT_ROOT_DEFAULT,
                       sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    x1 = torch.cat([D["x1_tr"], D["x1_va"]]); c = torch.cat([D["c_tr"], D["c_va"]])
    meta = list(D["meta_tr"]) + list(D["meta_va"])
    cr, _ = doppler_profile(x1); cs, _ = doppler_profile(c)
    cr, cs = cr.cpu().numpy(), cs.cpu().numpy()
    W = cr.shape[1]

    def best(a, b):
        top = (-2.0, 0, 1.0, 1)
        for sc in scales:
            idx = np.clip(np.round(np.arange(W) * sc).astype(int), 0, W - 1)
            bb = b[idx]
            for sign in (1, -1):
                for lag in range(-max_lag, max_lag + 1):
                    if lag >= 0:
                        u, v = a[lag:], sign * bb[:W - lag]
                    else:
                        u, v = a[:W + lag], sign * bb[-lag:]
                    if len(u) < W // 2:
                        continue
                    r = np.corrcoef(u, v)[0, 1]
                    if np.isfinite(r) and r > top[0]:
                        top = (r, lag, sc, sign)
        return top

    n = len(cr)
    rows = [best(cr[j], cs[j]) for j in range(n)]
    ctrl = [best(cr[j], cs[(j + 1) % n])[0] for j in range(n)]
    r0 = [np.corrcoef(cr[j], cs[j])[0, 1] for j in range(n)]
    print(f"{'序列':<10}{'不对齐 r':>9}{'最佳 r':>8}{'平移(帧)':>9}{'缩放':>6}{'符号':>5}{'对照最佳 r':>11}")
    for j in range(n):
        r, lag, sc, sg = rows[j]
        print(f"S{meta[j][0]}-{meta[j][1]:<7}{r0[j]:>9.2f}{r:>8.2f}{lag:>9d}{sc:>6.2f}{sg:>5d}{ctrl[j]:>11.2f}")
    best_r = np.array([r[0] for r in rows]); ctrl = np.array(ctrl)
    lags = np.array([r[1] for r in rows]); signs = np.array([r[3] for r in rows])
    print(f"\n平均：不对齐 {np.nanmean(r0):.2f} | 最佳 {best_r.mean():.2f} | 对照最佳 {ctrl.mean():.2f} | "
          f"最佳 > 对照的比例 {(best_r > ctrl).mean():.0%}")
    print(f"最佳平移的中位数 {np.median(lags):.0f} 帧 | 符号为负的比例 {(signs < 0).mean():.0%}")
    print("读法：最佳 r 明显高于对照、而且平移/符号比较一致 → 时间没对齐（或速度方向反了），修好后仿真就能用；"
          "\n      最佳 r 和对照差不多 → 不是对齐问题，仿真的速度本身就不对。")
    return rows, ctrl


# =====================================================================
# 15. Identity editing: replace identity from real recording, keep motion
# =====================================================================
@torch.no_grad()
def edit_flow(model, x_real, cond, subject_id, action_id, t0=0.5, steps=50, seed=0, w_s=1.0, w_c=1.0,
              batch=32, clamp=1.2):
   
    outs = []
    n_steps = max(1, int(round(steps * (1 - t0))))
    for b0 in range(0, x_real.shape[0], batch):
        xr = x_real[b0:b0 + batch]; c = cond[b0:b0 + batch]
        sid = subject_id[b0:b0 + batch]; aid = action_id[b0:b0 + batch]
        g = torch.Generator(device=xr.device).manual_seed(seed + b0)
        x = (1 - t0) * torch.randn(xr.shape, generator=g, device=xr.device) + t0 * xr
        null = torch.zeros_like(c)

        def vel(x_, t_):
            tt = torch.full((x_.shape[0],), float(t_), device=x_.device)
            v_c = model(xt=x_, t=tt, cond=c, subject_id=sid, action_id=aid, alpha=0.0,
                        is_test=False, id_scale=w_s)[0]
            if w_c == 1.0:
                return v_c
            v_u = model(xt=x_, t=tt, cond=null, subject_id=sid, action_id=aid, alpha=0.0,
                        is_test=False, id_scale=w_s)[0]
            return v_u + w_c * (v_c - v_u)

        grid = torch.linspace(t0, 1, n_steps + 1, device=xr.device)
        for k in range(n_steps):
            ta, dt = grid[k], grid[k + 1] - grid[k]
            x_mid = x + 0.5 * dt * vel(x, ta)
            x = x + dt * vel(x_mid, ta + 0.5 * dt)
        outs.append(robust_norm(x.clamp(-clamp, clamp)))
    return torch.cat(outs)



def identity_edit_test(ckpt, fold=7, t0_list=(0.3, 0.5, 0.7), w_s=1.0, n_repeat=2, steps=50, seed=0,
                       probe_epochs=150, source="real", gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT,
                       device=SAGE_DEVICE):
    
    model, ck = load_ckpt(ckpt, device)
    s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}
    i2s = {v: k for k, v in s2i.items()}
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    X = torch.cat([D["x1_tr"], D["x1_va"]])
    subs = np.concatenate([D["s_tr"], D["s_va"]]).astype(int)
    classes = sorted(set(subs.tolist()))
    y = np.array([classes.index(s) for s in subs])
    net = train_probe(X, y, len(classes), epochs=probe_epochs, seed=seed, device=device)
    src_c = classes.index(fold)
    A_all = torch.cat([D["a_tr"], D["a_va"]]).cpu().numpy()
    anet = train_probe(X, A_all, 6, epochs=probe_epochs, seed=seed + 123, device=device, augment=True)
    x_real, c, a = D["x1_va"], D["c_va"], D["a_va"]
    a_np = a.cpu().numpy()
    xr = x_real if source == "real" else c
    n = len(xr)
    p0 = probe_predict(net, xr, len(classes))[0]
    pa0 = probe_predict(anet, xr, 6)[0]
    cr, _ = doppler_profile(x_real)
    print(f"\n起点 = S{fold} {'真实录制' if source == 'real' else '仿真条件'}（{n} 段）| 起点被认成源：{(p0 == src_c).mean():.0%} | "
          f"起点动作准确率 {(pa0 == a_np).mean():.0%} | w_s = {w_s}")
    print(f"{'t0':>4} {'目标':>6} | {'判成源':>6} {'判成目标':>8} | {'动作准确率':>8} | {'运动 r':>6} {'MSE':>7} | 预测分布")
    targets = [(-1, "空身份")] + [(i, f"S{i2s[i]}") for i in sorted(i2s)]
    rows = []
    for t0 in t0_list:
        for tid, tname in targets:
            sid = torch.full((n,), tid, device=device, dtype=torch.long)
            preds, rs, ms, acts = [], [], [], []
            for r in range(n_repeat):
                g = edit_flow(model, xr, c, sid, a, t0=t0, steps=steps, seed=seed + r, w_s=w_s)
                preds.append(probe_predict(net, g, len(classes))[0])
                acts.append((probe_predict(anet, g, 6)[0] == a_np).mean())
                cg, _ = doppler_profile(g)
                rs.append(_pearson(cg, cr).mean().item())
                ms.append(_mse_per(g, x_real).mean().item())
            preds = np.concatenate(preds)
            p_src = (preds == src_c).mean()
            p_tgt = (preds == classes.index(i2s[tid])).mean() if tid >= 0 else float("nan")
            dist = " ".join(f"S{classes[k]}:{v / len(preds):.0%}" for k, v in sorted(Counter(preds.tolist()).items()))
            print(f"{t0:>4} {tname:>6} | {p_src:>6.0%} {p_tgt:>8.0%} | {np.mean(acts):>8.0%} | "
                  f"{np.mean(rs):>6.2f} {np.mean(ms):>7.4f} | {dist}")
            rows.append(dict(t0=t0, target=tname, p_source=p_src, p_target=p_tgt, action_acc=float(np.mean(acts)),
                             motion_r=float(np.mean(rs)), mse=float(np.mean(ms))))

    import matplotlib.pyplot as plt
    plt.figure()
    plt.title(f"t0={t0}, target={tname}")
    dist = np.bincount(preds, minlength=len(classes)) / len(preds)
    plt.plot(range(len(classes)), dist, marker='o', label=f"t0={t0} {tname}")
    plt.xlabel("Class")
    plt.ylabel("Proportion")
    plt.legend([f"t0={t0} {tname}"])
    # Save in current directory, filename includes t0 and target identity
    plt.savefig(f"./t0_{t0}_target_{tname}.png")
    print(f"Saved plot to ./t0_{t0}_target_{tname}.png")
    plt.close()
    
    return rows


# =====================================================================
# 16. Motion preservation: does action change when identity/identity strength is modified?
# =====================================================================
def action_preservation_test(ckpt, fold=7, w_s_list=(0.0, 1.0, 2.0), w_c=1.0, n_repeat=2, steps=50, seed=0,
                             probe_epochs=150, probe_seed=123, gt_root=GT_ROOT_DEFAULT,
                             sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    
    model, ck = load_ckpt(ckpt, device)
    s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}
    i2s = {v: k for k, v in s2i.items()}
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    X = torch.cat([D["x1_tr"], D["x1_va"]])
    A_all = torch.cat([D["a_tr"], D["a_va"]]).cpu().numpy()
    net = train_probe(X, A_all, 6, epochs=probe_epochs, seed=probe_seed, device=device, augment=True)
    c, a = D["c_va"], D["a_va"]
    a_np = a.cpu().numpy()
    n = len(c)
    p_real = probe_predict(net, D["x1_va"], 6)[0]
    print(f"\n源 = S{fold}（{n} 段）| w_c = {w_c} | 真实录制的动作准确率 {(p_real == a_np).mean():.0%}（上限参照）"
          f" | 随机 {1/len(set(A_all.tolist())):.0%}")

    def gen_pred(tid, w_s):
        sid = torch.full((n,), tid, device=device, dtype=torch.long)
        return [probe_predict(net, sample_flow(model, c, sid, a, steps, seed + r, w_c=w_c, w_s=w_s), 6)[0]
                for r in range(n_repeat)]

    ref = gen_pred(-1, 0.0)                       # Reference: null identity, w_s=0
    targets = [(-1, "空身份")] + [(i, f"S{i2s[i]}") for i in sorted(i2s)]
    print(f"{'目标':>6} {'w_s':>4} | {'动作准确率':>8} {'动作一致性':>8}")
    rows = []
    for w_s in w_s_list:
        for tid, tname in targets:
            preds = gen_pred(tid, w_s)
            acc = np.mean([(p == a_np).mean() for p in preds])
            cons = np.mean([(p == q).mean() for p, q in zip(preds, ref)])
            print(f"{tname:>6} {w_s:>4} | {acc:>8.0%} {cons:>8.0%}")
            rows.append(dict(target=tname, w_s=w_s, action_acc=float(acc), action_consistency=float(cons)))
    accs = [r["action_acc"] for r in rows if r["target"] != "空身份"]
    cons = [r["action_consistency"] for r in rows if r["target"] != "空身份"]
    print(f"\n指定身份后平均：动作准确率 {np.mean(accs):.0%} | 动作一致性 {np.mean(cons):.0%}")
    print("读法：动作一致性高（如 ≥ 80%）且不随 w_s 下降 → 换身份不改动作（解耦）；"
          "动作准确率可以和 λ=0 的模型、真实录制比较。")
    return rows


R = "/home/tianyi/phd/Diff-SRG/SAGE_v4_runs"





def cond_action_test(ckpt, fold=7, n_repeat=2, steps=50, seed=0, probe_epochs=150, probe_seed=123,
                     gt_root=GT_ROOT_DEFAULT, sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
    

    model, ck = load_ckpt(ckpt, device)
    s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)
    X = torch.cat([D["x1_tr"], D["x1_va"]])
    A_all = torch.cat([D["a_tr"], D["a_va"]]).cpu().numpy()
    net = train_probe(X, A_all, 6, epochs=probe_epochs, seed=probe_seed, device=device, augment=True)
    out = {}
    for name, c, a, subs in [("训练受试者", D["c_tr"], D["a_tr"], D["s_tr"]),
                             (f"留出 S{fold}", D["c_va"], D["a_va"], D["s_va"])]:
        an = a.cpu().numpy(); n = len(an)
        rng = random.Random(seed)
        j = []
        for i in range(n):
            same = [k for k in range(n) if an[k] != an[i] and subs[k] == subs[i]]
            anyk = [k for k in range(n) if an[k] != an[i]]
            j.append(rng.choice(same or anyk) if (same or anyk) else i)
        j = torch.tensor(j, device=device)
        sid = torch.tensor([s2i.get(int(v), -1) for v in subs], device=device)

        def pred(cc, aa):
            return [probe_predict(net, sample_flow(model, cc, sid, aa, steps, seed + r), 6)[0] for r in range(n_repeat)]

        p_norm = pred(c, a); p_conf = pred(c[j], a); p_ref = pred(c[j], a[j])
        ai, aj = an, an[j.cpu().numpy()]
        f = lambda P, tgt: np.mean([(p == tgt).mean() for p in P])
        res = dict(normal_label=f(p_norm, ai), conflict_follow_label=f(p_conf, ai),
                   conflict_follow_cond=f(p_conf, aj), ref_follow=f(p_ref, aj))
        out[name] = res
        print(f"\n{name} ({n} sequences)")
        print(f"  ① Label i + condition i: classified as action i {res['normal_label']:.0%}")
        print(f"  ② Label i + condition j: classified as label's action {res['conflict_follow_label']:.0%} | "
              f"classified as condition's action {res['conflict_follow_cond']:.0%}")
        print(f"  ③ Label j + condition j: classified as action j {res['ref_follow']:.0%}")
    print("\nInterpretation: in ②, 'classified as condition's action' clearly higher than random (~17%) and comparable to 'classified as label's action' → model indeed extracts action info from condition;"
          "\n      close to random → action only from label, condition provides other attributes.")



def cond_attribute_test(ckpt, fold=7, steps=50, seed=0, gt_root=GT_ROOT_DEFAULT,
                        sim_root=SIM_ROOT_DEFAULT, device=SAGE_DEVICE):
   
    model, ck = load_ckpt(ckpt, device)
    s2i = {int(k): v for k, v in ck["subj_to_idx"].items()}
    D = load_fold_tensors(fold, gt_root, sim_root, device=device)

    def attrs(x):
        c_, s_ = doppler_profile(x)
        env = x.mean(dim=2)[:, 0]                                    # [N, W] frame-wise energy
        return dict(energy=x.mean(dim=(1, 2, 3)), spectral_width=s_.mean(1), centroid=c_.mean(1), envelope=env)

    def corr(a, b):
        a = a - a.mean(); b = b - b.mean()
        return float((a * b).sum() / (a.norm() * b.norm() + 1e-8))

    out = {}
    for name, x1, c, a, subs in [("Training subjects", D["x1_tr"], D["c_tr"], D["a_tr"], D["s_tr"]),
                                 (f"Held-out S{fold}", D["x1_va"], D["c_va"], D["a_va"], D["s_va"])]:
        n = len(x1)
        sid = torch.tensor([s2i.get(int(v), -1) for v in subs], device=device)
        j = torch.roll(torch.arange(n, device=device), 1)
        g_i = sample_flow(model, c, sid, a, steps=steps, seed=seed)
        g_j = sample_flow(model, c[j], sid, a, steps=steps, seed=seed)
        Ac, Acj, Ag, Agj, Ax, Axj = attrs(c), attrs(c[j]), attrs(g_i), attrs(g_j), attrs(x1), attrs(x1[j])
        print(f"\n{name} ({n} sequences)     condition→output    condition vs real (how accurately simulation captures this attribute)")
        res = {}
        for k in ["energy", "spectral width", "centroid"]:
            dc = Acj[k] - Ac[k]; dg = Agj[k] - Ag[k]; dx = Axj[k] - Ax[k]
            r_cg, r_cx = corr(dc, dg), corr(dc, dx)
            res[k] = (r_cg, r_cx)
            print(f"  {k:<18}            {r_cg:>6.2f}         {r_cx:>6.2f}")
        # Envelope: compare temporal curve correlation segment-wise (output envelope vs condition envelope; condition envelope vs real envelope)
        r_env_g = _pearson(Ag["envelope"], Ac["envelope"]).mean().item()
        r_env_gj = _pearson(Agj["envelope"], Acj["envelope"]).mean().item()
        r_env_x = _pearson(Ax["envelope"], Ac["envelope"]).mean().item()
        print(f"  Energy envelope (temporal curve)  output follow condition r = {(r_env_g + r_env_gj) / 2:.2f} | condition follow real r = {r_env_x:.2f}")
        res["envelope"] = ((r_env_g + r_env_gj) / 2, r_env_x)
        out[name] = res
    print("\nInterpretation: 'condition→output' clearly positive = condition brings this attribute into output;"
          "\n      only when 'condition vs real' is also positive does this attribute help generate real data (including unseen subjects).")





#ck = f"{R}/v8_swap_motion_s1/fold_7/iter4000.pt"
#identity_edit_test(ck, fold=7, t0_list=(0.3, 0.5, 0.7), source="real")   # Starting from real recording



import json, shutil
#R = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs"   # First confirm v5_main_s0 is in this directory
#RUN = f"{R}/v5_cent_0.05_s0"

#cfg = json.load(open(f"{RUN}/config.json"))


#shutil.copy(f"{RUN}/config.json", f"{RUN}/config_fold_.json")      # Backup: train_sage will overwrite config.json

#kwargs = {k: v for k, v in cfg.items() if k != "folds"}
#train_sage(RUN, **kwargs)        

#R = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs"
#cfg = json.load(open(f"{R}/v5_cent05_s0_261205/config_fold7.json"))      # Backup; use config.json if missing
#cfg.update(cent_weight=0.002, cent_t_min=0.0, dann_warmup = 1000)                    # Ensure return to main model centroid settings


#lam = 0.1
#cfg["dann_lambda"] = lam
#kwargs = {k: v for k, v in cfg.items() if k != "folds"}
#print(lam, {k: kwargs[k] for k in ["dann_lambda", "adv_weight", "dann_warmup", "cent_weight", "swap_frac"]})
#train_sage(f"{R}/v5_dann{str(lam).replace('.', '')}_s0_adv_scope_cond", folds=[7], **kwargs)



