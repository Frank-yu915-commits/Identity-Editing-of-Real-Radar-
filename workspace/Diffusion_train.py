"""
Diffusion 基线 —— 改成和 SAGE 完全相同的数据和划分
  数据：export_fold_npz.py 导出的 fold_{受试者}.npz（v4 仿真 + 真实 GT，[0,1]，64×298）
  训练：只用 *_train（不含验证序列，也不含测试受试者）
  选模型：固定训练步数，用最后的 EMA 权重 —— 事先定好，不看测试受试者
  模型、扩散过程、TrainLoop：和原来的完全一样，没有改
带 ____ 的地方由你来填。
"""
import os
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import argparse
import numpy as np
import torch as th
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cm import dist_util, logger
from cm.resample import create_named_schedule_sampler
from cm.script_util_cond import (
    model_and_diffusion_defaults, create_model_and_diffusion, args_to_dict, add_dict_to_argparser,
)
from cm.train_util_cond import TrainLoop

NPZ_DIR = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/necessaties"
FOLDS = [1, 2, 3, 4, 5, 7, 9]          # 用受试者编号命名 fold，和 SAGE 一致（原来是 0~6 的序号，容易混）


class myDopplerDataset(Dataset):
    """
    sim: 条件，real: 目标，形状 [N, 64, 298]，已经在 [0,1]（每段 robust_norm，和 SAGE 一样）
    原来用整个训练集的最小/最大值归一化，现在不需要了：只做 [0,1] → [-1,1]
    """
    def __init__(self, sim, real):
        assert sim.shape == real.shape and sim.ndim == 3
        self.sim = sim.astype(np.float32)
        self.real = real.astype(np.float32)

    def __len__(self):
        return len(self.sim)

    def __getitem__(self, i):
        x = self.sim[i] * 2 - 1                                  # 空 1：把 self.sim[i] 从 [0,1] 映射到 [-1,1]
        y = self.real[i] * 2 - 1                                 # 空 2：同样处理 self.real[i]
        cond = th.from_numpy(x).unsqueeze(0)                     # [1, 64, 298]
        target = th.from_numpy(y).unsqueeze(0)

        def _pad16(t):                                           # 原来就有：补到 16 的倍数（64×298 → 64×304）
            _, h, w = t.shape
            ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
            return F.pad(t, (0, pw, 0, ph)) if (ph or pw) else t

        return _pad16(cond), _pad16(target)


def train_loso_fold(args, fold):
    fold_out_dir = os.path.join(args.out_dir, f"fold_{fold}")
    os.makedirs(fold_out_dir, exist_ok=True)
    logger.configure(dir=fold_out_dir)

    d = np.load(os.path.join(NPZ_DIR, f"fold_{fold}.npz"))
    sim_tr, real_tr = d["sim_train"], d["real_train"]          # 空 3：训练只能用哪两个数组？
    assert fold not in set(d["subj_train"].tolist()), "测试受试者混进了训练集"
    logger.log(f"fold {fold}: 训练 {len(sim_tr)} 段，受试者 {sorted(set(d['subj_train'].tolist()))}；"
               f"验证 {len(d['sim_val'])} 段和测试 S{fold} {len(d['sim_test'])} 段都不参与训练")

    model, diffusion = create_model_and_diffusion(**args_to_dict(args, model_and_diffusion_defaults().keys()))
    model.to(dist_util.dev())
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    dataset = myDopplerDataset(sim_tr, real_tr)
    batch_size = args.global_batch_size if args.batch_size == -1 else args.batch_size
    batch_size = min(batch_size, len(dataset))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=False)

    TrainLoop(
        model=model, diffusion=diffusion, data=loader, batch_size=batch_size, microbatch=args.microbatch,
        lr=args.lr, ema_rate=args.ema_rate, log_interval=args.log_interval, save_interval=args.save_interval,
        resume_checkpoint=None, use_fp16=args.use_fp16, fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler, weight_decay=args.weight_decay, lr_anneal_steps=args.lr_anneal_steps,
    ).run_loop()
    logger.log(f"fold {fold} 训练完成。测试时用最后一步的 EMA 权重（事先定好，不按测试结果挑）。")


def create_argparser():
    defaults = model_and_diffusion_defaults()
    defaults.update(dict(
        schedule_sampler="lognormal", lr=1e-4, weight_decay=0.0, lr_anneal_steps=12000,
        global_batch_size=4, batch_size=-1, microbatch=2, ema_rate="0.9999",
        log_interval=100, save_interval=3000, resume_checkpoint="",
        use_fp16=False, fp16_scale_growth=1e-3, in_ch=2, out_ch=1, attention_resolutions="8",
        out_dir="./train_results/v4_loso/",
    ))
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    parser.add_argument("--folds", type=str, default=",".join(map(str, FOLDS)))
    return parser


def main():
    args = create_argparser().parse_args()
    for fold in [int(f) for f in args.folds.split(",")]:
        print(f"\n{'=' * 60}\nfold {fold}：留出 S{fold}\n{'=' * 60}")
        train_loso_fold(args, fold)


if __name__ == "__main__":
    main()