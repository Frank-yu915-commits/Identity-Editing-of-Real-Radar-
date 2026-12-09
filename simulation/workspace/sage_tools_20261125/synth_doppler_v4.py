"""
simulation Doppler v4: complete global trajectory, fill missing frames, fix the same person based on existing OSX per-frame mesh

Issue with OSX output:
  (1) smplx_mesh_cam is relative to the cropped box virtual camera → cannot use for global position
  (2) Per-frame estimation, no temporal constraint → pose jitter
  (3) person_k index is the order of detection results in each frame → may switch identities
  (4) Frames with undetected persons are skipped → adjacent files may not be adjacent frames

v4 approach:
  - Rerun the same detector (yolov5s + same NMS threshold) on the original video frames to get the same detection box order as before
  - Use IoU of boxes for tracking, select the same person in each frame, corresponding obj is frame_{i}_person_{k}.obj
  - Global trajectory estimated from boxes (pinhole model): depth Z ∝ 1/box height, x = (u−cx)·Z/f
    Overall depth scaled to --target_depth (unknown focal length does not matter, scaling cancels out)
  - Local pose = obj vertices − centroid
  - Linear interpolation for missing frames; median filter + strong smoothing for global trajectory, light smoothing for local pose
  - Radar placed at camera origin, compute radial velocity histogram (same as v3)

Usage:
  python synth_doppler_v4.py --mesh_dir <folder containing frame_XXXX_person_K.obj> \
      --frames_dir <corresponding video frames folder> --output_folder <output> --no_occlusion
  If --frames_dir is not given, it will automatically look for images in mesh_dir, mesh_dir/frames, or ../frames.
"""
import argparse
import glob
import os
import re
import warnings
from multiprocessing import Pool, cpu_count

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from tqdm import tqdm

CFG = {}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh_dir", required=True)
    p.add_argument("--frames_dir", default="")
    p.add_argument("--output_folder", required=True)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--target_depth", type=float, default=3.0)
    p.add_argument("--focal_ratio", type=float, default=1.0, help="lens ≈ focal_ratio × image width")
    p.add_argument("--smooth", type=int, default=11, help="Local pose smoothing window")
    p.add_argument("--smooth_global", type=int, default=31, help="Global trajectory smoothing window")
    p.add_argument("--median_global", type=int, default=7)
    p.add_argument("--num_bins", type=int, default=64)
    p.add_argument("--vmax", type=float, default=1.5)
    p.add_argument("--flip_sign", action="store_true")
    p.add_argument("--no_occlusion", action="store_true")
    p.add_argument("--max_gap", type=int, default=15, help="Alert if there are more than this many consecutive missing frames")
    return p.parse_args()



def find_frames_dir(mesh_dir, given):
    if given:
        return given
    for c in [mesh_dir, os.path.join(mesh_dir, "frames"),
              os.path.join(os.path.dirname(mesh_dir), "frames")]:
        if os.path.isdir(c) and any(f.lower().endswith((".png", ".jpg", ".jpeg")) for f in os.listdir(c)):
            return c
    raise FileNotFoundError(f"找不到视频帧文件夹，请用 --frames_dir 指定（mesh_dir={mesh_dir}）")


def detect_all(image_files):
    """same as OSX script, return boxes [x, y, w, h] for each frame in NMS order"""
    detector = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True, verbose=False)
    out = []
    for path in tqdm(image_files, desc="detect"):
        img = cv2.imread(path)[:, :, ::-1].copy()
        with torch.no_grad():
            res = detector(img)
        det = res.xyxy[0][res.xyxy[0][:, 5] == 0].cpu().numpy()
        boxes = [[d[0], d[1], d[2] - d[0], d[3] - d[1]] for d in det]
        conf = [float(d[4]) for d in det]
        idx = cv2.dnn.NMSBoxes(boxes, conf, 0.5, 0.4) if boxes else []
        idx = np.array(idx).reshape(-1).tolist()
        out.append([boxes[i] for i in idx])
    return out


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-8)


def track(dets):
    """Select one person per frame: take the largest box in the first frame, then take the box with the largest IoU with the previous frame"""
    choice, prev = [], None
    for boxes in dets:
        if not boxes:
            choice.append(None)
            continue
        if prev is None:
            k = int(np.argmax([b[2] * b[3] for b in boxes]))
        else:
            ious = [iou(prev, b) for b in boxes]
            k = int(np.argmax(ious))
            if ious[k] < 0.1:                         # Lost track: take the largest box and restart
                k = int(np.argmax([b[2] * b[3] for b in boxes]))
        choice.append(k)
        prev = boxes[k]
    return choice


def load_vertices(path):
    return trimesh.load(path, process=False, force="mesh").vertices.astype(np.float32)



def init_worker(cfg):
    CFG.update(cfg)


def frame_hist(job):
    i, v1, v2 = job
    try:
        vel = (v2 - v1) * CFG["fps"]
        sensor = np.zeros(3)
        if CFG["no_occlusion"]:
            vis = np.ones(len(v1), bool)
        else:
            mesh = trimesh.Trimesh(vertices=v1, faces=CFG["faces"], process=False)
            vis = ~mesh.ray.intersects_any(v1 + 1e-4 * (sensor - v1), sensor - v1)
            if not vis.any():
                return i, None, "no visible vertices"
        los = v1[vis] - sensor
        los /= np.linalg.norm(los, axis=1, keepdims=True)
        vr = np.einsum("ij,ij->i", vel[vis], los)
        if CFG["flip_sign"]:
            vr = -vr
        bins = np.linspace(-CFG["vmax"], CFG["vmax"], CFG["num_bins"] + 1)
        return i, np.histogram(vr, bins=bins)[0].astype(np.float32), float((np.abs(vr) > CFG["vmax"]).mean())
    except Exception as e:
        return i, None, f"{type(e).__name__}: {e}"


def sg(x, w, axis=0):
    if not w or w < 5 or len(x) < 7:
        return x
    w = w if w % 2 == 1 else w + 1
    w = min(w, len(x) - (1 - len(x) % 2))
    return savgol_filter(x, window_length=w, polyorder=2, axis=axis)


def main():
    args = parse_args()
    warnings.filterwarnings("ignore")

    frames_dir = find_frames_dir(args.mesh_dir, args.frames_dir)
    images = sorted(f for f in glob.glob(os.path.join(frames_dir, "*"))
                    if f.lower().endswith((".png", ".jpg", ".jpeg")))
    H, W = cv2.imread(images[0]).shape[:2]
    print(f"mesh: {args.mesh_dir}\nframes: {frames_dir} | {len(images)} 张 | {W}x{H}")

    objs = {}
    for f in glob.glob(os.path.join(args.mesh_dir, "**", "frame_*_person_*.obj"), recursive=True):
        m = re.search(r"frame_(\d+)_person_(\d+)\.obj$", os.path.basename(f))
        objs[(int(m.group(1)), int(m.group(2)))] = f
    keys = sorted(objs)
    print(f"找到 obj {len(objs)} 个" + (f" | 帧号 {keys[0][0]}–{keys[-1][0]} | 例 {os.path.basename(objs[keys[0]])}"
                                     if keys else " ← mesh_dir 下没有 frame_*_person_*.obj"))
    print(f"图片例: {os.path.basename(images[0])} … {os.path.basename(images[-1])}")
    if not objs:
        raise SystemExit("没有找到 obj，检查 --mesh_dir")

    dets = detect_all(images)
    choice = track(dets)
    T = len(images)

    # 每帧对应的 obj 和框
    paths, boxes = [None] * T, [None] * T
    mismatch = 0
    for t, k in enumerate(choice):
        if k is None:
            continue
        if (t, k) in objs:
            paths[t], boxes[t] = objs[(t, k)], dets[t][k]
        else:
            mismatch += 1
    valid = np.array([p is not None for p in paths])
    print(f"有效帧 {valid.sum()}/{T} | 检测到多人的帧 {sum(len(d) > 1 for d in dets)} | "
          f"检测与 obj 编号对不上 {mismatch}")
    gaps, run = [], 0
    for v in valid:
        run = 0 if v else run + 1
        gaps.append(run)
    if max(gaps) > args.max_gap:
        print(f"  ⚠ 最长连续缺帧 {max(gaps)} 帧，插值会不可靠")
    if valid.sum() < 10:
        raise SystemExit("有效帧太少")

    vidx = np.where(valid)[0]
    with Pool(cpu_count()) as pool:
        Vv = np.stack(list(tqdm(pool.imap(load_vertices, [paths[t] for t in vidx], chunksize=8),
                                total=len(vidx), desc="load")))
    faces = trimesh.load(paths[vidx[0]], process=False, force="mesh").faces

    # Local pose: remove centroid, interpolate missing frames
    local_v = Vv - Vv.mean(axis=1, keepdims=True)
    tt = np.arange(T)
    local = np.empty((T,) + local_v.shape[1:], np.float32)
    flat_v = local_v.reshape(len(vidx), -1)
    local_flat = np.stack([np.interp(tt, vidx, flat_v[:, j]) for j in range(flat_v.shape[1])], axis=1)
    local = local_flat.reshape((T,) + local_v.shape[1:]).astype(np.float32)
    local = sg(local, args.smooth)

    # 全局轨迹：由检测框估计（相机坐标，单位米）
    B = np.array([boxes[t] for t in vidx], np.float64)          # x, y, w, h
    u = B[:, 0] + B[:, 2] / 2
    v = B[:, 1] + B[:, 3] / 2
    h = B[:, 3]
    f = args.focal_ratio * W
    Z = 1.0 / h
    Z = Z / np.median(Z) * args.target_depth
    X = (u - W / 2) * Z / f
    Y = (v - H / 2) * Z / f
    G = np.stack([np.interp(tt, vidx, c) for c in (X, Y, Z)], axis=1)
    if args.median_global >= 3:
        G = median_filter(G, size=(args.median_global | 1, 1), mode="nearest")
    G = sg(G, args.smooth_global)

    # In OSX camera coordinates, y is down and z is forward; local pose is in the same coordinate system, directly add
    V = local + G[:, None, :].astype(np.float32)
    gs = np.linalg.norm(np.diff(G, axis=0), axis=1) * args.fps
    print(f"global trajectory: depth {G[:, 2].min():.2f}–{G[:, 2].max():.2f} m | lateral {G[:, 0].min():.2f}–{G[:, 0].max():.2f} m | "
          f"overall speed median {np.median(gs):.2f}, p95 {np.percentile(gs, 95):.2f} m/s")

    cfg = dict(fps=args.fps, num_bins=args.num_bins, vmax=args.vmax, flip_sign=args.flip_sign,
               no_occlusion=args.no_occlusion, faces=faces)
    jobs = [(i, V[i], V[i + 1]) for i in range(T - 1)]
    cols, oor, errs = [None] * len(jobs), [], []
    with Pool(cpu_count(), initializer=init_worker, initargs=(cfg,)) as pool:
        for i, hst, info in tqdm(pool.imap(frame_hist, jobs, chunksize=4), total=len(jobs), desc="doppler"):
            if hst is None:
                errs.append((i, info))
            else:
                cols[i] = hst
                oor.append(info)
    zero = np.zeros(args.num_bins, np.float32)
    heat = np.stack([c if c is not None else zero for c in cols], axis=1)

    os.makedirs(args.output_folder, exist_ok=True)
    np.save(os.path.join(args.output_folder, "_synthDopplerData_FullHeatmap.npy"), heat)
    np.save(os.path.join(args.output_folder, "global_traj.npy"), G.astype(np.float32))
    print(f"frame {heat.shape[1]} | failed {len(errs)} | out of range {np.mean(oor) if oor else float('nan'):.1%}")

    fig, ax = plt.subplots(3, 1, figsize=(11, 9))
    ax[0].plot(G[:, 0], label="x"); ax[0].plot(G[:, 2], label="depth z")
    ax[0].set_title("global trajectory from bbox (m)"); ax[0].legend()
    ax[1].plot(gs); ax[1].set_title("global speed (m/s)")
    ax[2].imshow(np.log1p(heat), aspect="auto", origin="lower", extent=[0, heat.shape[1], -args.vmax, args.vmax])
    ax[2].set_title("synthetic Doppler (log1p)"); ax[2].set_ylabel("m/s"); ax[2].set_xlabel("frame")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_folder, "_synthDopplerData_FullHeatmap.png"), dpi=100)
    plt.close()
    print("saved", args.output_folder)


if __name__ == "__main__":
    main()