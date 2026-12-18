
import json, os
import numpy as np

exec(open("/home/tianyi/phd/Flow_matching_unet_centroid_adv/workspace/sage_in_all.py").read())   

R = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/SAGE_v4_runs"
SPLIT_FROM = "v5_cent05_nosim_s0"            
OUT = "/home/tianyi/phd/Flow_matching_unet_centroid_adv/necessaties/no_sim_no_orth"
FOLDS = [1, 2, 3, 4, 5, 7, 9]
os.makedirs(OUT, exist_ok=True)

for fold in FOLDS:
    D = load_fold_tensors(fold)
    split = json.load(open(f"{R}/{SPLIT_FROM}/fold_{fold}/split.json"))
    names = [f"S{m[0]}-{m[1]}" for m in D["meta_tr"]]
    tr = [j for j, nm in enumerate(names) if nm in split["train"]]
    va = [j for j, nm in enumerate(names) if nm in split["val"]]
    assert tr and va and set(tr).isdisjoint(va)

    g = lambda t, idx=None: (t if idx is None else t[idx])[:, 0].cpu().numpy().astype(np.float32)
    a = lambda t, idx=None: (t if idx is None else t[idx]).cpu().numpy().astype(np.int64)
    np.savez_compressed(
        f"{OUT}/fold_{fold}_centroid_261205.npz",
        real_train=g(D["x1_tr"], tr), sim_train=g(D["c_tr"], tr),
        act_train=a(D["a_tr"], tr), subj_train=np.asarray(D["s_tr"])[tr].astype(np.int64),
        real_val=g(D["x1_tr"], va), sim_val=g(D["c_tr"], va),
        act_val=a(D["a_tr"], va), subj_val=np.asarray(D["s_tr"])[va].astype(np.int64),
        real_test=g(D["x1_va"]), sim_test=g(D["c_va"]),
        act_test=a(D["a_va"]), subj_test=np.asarray(D["s_va"]).astype(np.int64),
        names_train=np.array([names[j] for j in tr]), names_val=np.array([names[j] for j in va]),
        names_test=np.array([f"S{m[0]}-{m[1]}" for m in D["meta_va"]]),
        split_from=np.array(SPLIT_FROM),
    )
    print(f"fold {fold}: 训练 {len(tr)} | 验证 {len(va)} | 测试 S{fold} {len(D['x1_va'])} 段 → {OUT}/fold_{fold}.npz")

