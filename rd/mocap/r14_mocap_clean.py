"""r14_mocap_clean.py v2 - 動作捕捉壞幀偵測與插補（CPU，無 GPU）

問題背景：原版 MV 是劇情剪輯，舞蹈窗口內夾 0.5-1.5s 特寫（臉/手/腳/眼睛）。
GVHMR 在特寫上仍會輸出骨架，但那是猜的：實測 w201 特寫段 pelvis 旋轉量達 1.2 rad
（正常 0.25 rad）、root_rot 單幀跳 127°，直接餵 guide 會出現「整個人上下顛倒」。

v2 用三種訊號聯合判定壞幀：
  a) 腿/腳關鍵點（COCO-17: 11-16）平均信心 < leg_th        → 全身不可見
  b) pelvis / hips 關節旋轉量 > max(pelvis_abs_deg, k*median) → 姿態爆走
  c) root_rot 相鄰角速度 > root_rate_deg/frame 且持續      → 全域朝向翻轉
再把壞幀區間前後各擴張 guard 幀，並反覆檢查邊界幀本身是否仍離群（最多 +back 幀），
最後用 slerp（四元數）/ 線性（root_t）內插，並輸出殘餘跳變量當驗收指標。

用法：
  python r14_mocap_clean.py <window_dir> [--leg-th 0.22] [--guard 2] [--dry-run] [--force]

輸出：<window_dir>/motion.json（就地；原檔備份 motion_raw.json）
      <window_dir>/motion_clean_report.json
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

LEG = [11, 12, 13, 14, 15, 16]
PELVIS, HIPS = 0, 1


# ------------------------------------------------------------------ quaternion utils
def aa_to_quat(aa):
    th = np.linalg.norm(aa, axis=-1, keepdims=True)
    half = th * 0.5
    small = th < 1e-8
    axis = np.where(small, 0.0, aa / np.where(small, 1.0, th))
    return np.concatenate([axis * np.sin(half), np.cos(half)], axis=-1)


def quat_to_aa(q):
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w = np.clip(q[..., 3], -1.0, 1.0)
    ang = 2.0 * np.arccos(w)
    s = np.sqrt(np.maximum(1.0 - w * w, 0.0))
    small = s < 1e-8
    axis = np.where(small[..., None], 0.0, q[..., :3] / np.where(small, 1.0, s)[..., None])
    return axis * ang[..., None]


def qang(a, b):
    """兩四元數之間的最小旋轉角（度）。"""
    d = np.abs(np.sum(a * b, axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(d, -1.0, 1.0)))


def slerp(q0, q1, t):
    d = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(d < 0.0, -q1, q1)
    d = np.abs(d)
    om = np.arccos(np.clip(d, -1.0, 1.0))
    so = np.sin(om)
    lin = om < 1e-6
    s0 = np.where(lin, 1.0 - t, np.sin((1.0 - t) * om) / np.where(lin, 1.0, so))
    s1 = np.where(lin, t, np.sin(t * om) / np.where(lin, 1.0, so))
    return s0 * q0 + s1 * q1


def runs_of(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append([start, i - 1])
            start = None
    if start is not None:
        out.append([start, len(mask) - 1])
    return out


def dilate(runs, n, F):
    return [[max(0, s - n), min(F - 1, e + n)] for s, e in runs] if runs else []


def merge(runs):
    if not runs:
        return []
    runs = sorted(runs)
    out = [list(runs[0])]
    for s, e in runs[1:]:
        if s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('window_dir')
    ap.add_argument('--leg-th', type=float, default=0.22)
    ap.add_argument('--pelvis-abs-deg', type=float, default=90.0)
    ap.add_argument('--pelvis-k', type=float, default=3.0)
    ap.add_argument('--root-rate-deg', type=float, default=45.0)
    ap.add_argument('--guard', type=int, default=2)
    ap.add_argument('--yaw-rate-deg', type=float, default=40.0)
    ap.add_argument('--tilt-deg', type=float, default=55.0)
    ap.add_argument('--back', type=int, default=3)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--valid-mask', default=None,
                    help='body_valid.json from r15_body_valid.py: joints the clip does not actually '
                         'show are HOLD-filled instead of trusting GVHMR guesses (R02)')
    ap.add_argument('--joint-vis-th', type=float, default=0.5,
                    help='a joint is untrusted when its supporting landmarks visibility < this')
    ap.add_argument('--mode', choices=['conservative', 'aggressive'], default='conservative',
                    help='conservative: 只殺翻轉/瞬移，壞幀用 HOLD 上一良好姿態（不混合，避免肢體被平均成歪斜）；'
                         'aggressive: 舊行為（leg 信心+骨盆角+擴張+slerp），插值比例容易 >50%')
    a = ap.parse_args()

    wdir = Path(a.window_dir).resolve()
    mpath = wdir / 'motion.json'
    pt = wdir / 'gvhmr' / 'clip' / 'hmr4d_results.pt'
    if not mpath.exists() or not pt.exists():
        print(f'CLEAN_SKIP {wdir}: missing motion.json or hmr4d_results.pt')
        return 1

    import torch
    kp = torch.load(str(pt), map_location='cpu', weights_only=False)['kp2d'].numpy()
    n_src = kp.shape[0]
    leg_src = kp[:, LEG, 2].mean(1)
    bad_src = leg_src < a.leg_th

    m = json.load(open(mpath, encoding='utf-8'))
    F = int(m['frames'])
    idx = np.clip(np.round(np.arange(F) * n_src / F).astype(int), 0, n_src - 1)
    bad_leg = bad_src[idx]
    leg_f = leg_src[idx]

    root_rot = np.array(m['root_rot'], dtype=np.float64)          # (F,4)
    root_t = np.array(m['root_t'], dtype=np.float64)              # (F,3)
    body_aa = np.array(m['body_aa'], dtype=np.float64)            # (F,63)
    nj = body_aa.shape[1] // 3
    body_q = aa_to_quat(body_aa.reshape(F, nj, 3))                # (F,nj,4)
    root_q = root_rot / np.maximum(np.linalg.norm(root_rot, axis=1, keepdims=True), 1e-12)

    # b) 姿態爆走
    pel_deg = qang(body_q[:, PELVIS], np.array([0.0, 0.0, 0.0, 1.0]))
    hips_deg = qang(body_q[:, HIPS], np.array([0.0, 0.0, 0.0, 1.0]))
    pel_med = float(np.median(pel_deg))
    pel_lim = max(a.pelvis_abs_deg, a.pelvis_k * max(pel_med, 10.0))
    bad_pose = (pel_deg > pel_lim) | (hips_deg > pel_lim)

    # c) 全域朝向跳變
    rate = np.zeros(F)
    rate[1:] = qang(root_q[1:], root_q[:-1])
    bad_root = np.zeros(F, dtype=bool)
    bad_root[1:] |= rate[1:] > a.root_rate_deg
    bad_root[:-1] |= rate[1:] > a.root_rate_deg

    # d) root 朝向：yaw-only 重建（GVHMR 在遮擋/特寫會整個人翻 180°）
    def qmat(q):                     # wxyz -> 3x3
        w, x, y, z = q
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
            [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]])
    mats = np.stack([qmat(q) for q in root_q])
    fwd = np.einsum('nij,j->ni', mats, np.array([0.0, 0.0, 1.0]))
    up = np.einsum('nij,j->ni', mats, np.array([0.0, 1.0, 0.0]))
    yaw = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))
    tilt = np.degrees(np.arccos(np.clip(up[:, 1], -1.0, 1.0)))
    dyaw = np.zeros(F)
    dyaw[1:] = np.abs(np.degrees(np.diff(yaw)))
    bad_yaw = tilt > a.tilt_deg
    bad_yaw[1:] |= dyaw[1:] > a.yaw_rate_deg
    bad_yaw[:-1] |= dyaw[1:] > a.yaw_rate_deg
    runs_yaw = merge(dilate(runs_of(bad_yaw), a.guard, F))
    for s, e in runs_yaw:            # yaw 壞段線性內插
        good_y = np.setdiff1d(np.arange(F), np.arange(s, e + 1))
        if good_y.size >= 2:
            yaw[s:e + 1] = np.interp(np.arange(s, e + 1), good_y, yaw[good_y])
    rep_yaw = {'tilt_max_deg': round(float(tilt.max()), 2), 'dyaw_max_deg': round(float(dyaw.max()), 2),
               'yaw_runs': runs_yaw}
    # 重建 yaw-only root（保持直立，避免上下顛倒/翻轉）
    cy = np.cos(yaw / 2.0)
    sy = np.sin(yaw / 2.0)
    root_q_yaw = np.stack([cy, np.zeros_like(cy), sy, np.zeros_like(cy)], axis=-1)

    if a.mode == 'conservative':
        # 只殺真正會毀掉 guide 的訊號：整個人翻倒/傾倒、root 瞬移。姿態抖動交給 HOLD，不做混合。
        bad = bad_root | (tilt > a.tilt_deg)
    else:
        bad = bad_leg | bad_pose | bad_root | bad_yaw
    gd = 1 if a.mode == 'conservative' else a.guard
    runs = merge(dilate(runs_of(bad), gd, F))

    # 邊界幀反覆檢查（邊界本身離群就把 run 撐大）
    for _ in range(1 if a.mode == 'conservative' else a.back):
        grew = False
        for r in runs:
            s, e = r
            for edge, step in ((s, -1), (e, 1)):
                j = edge + step
                if 0 <= j < F and (bad_pose[j] or bad_root[j]) and not (s <= j <= e):
                    if step < 0:
                        r[0] = j
                    else:
                        r[1] = j
                    grew = True
        if not grew:
            break
    runs = merge(runs)
    bad_fixed = np.zeros(F, dtype=bool)
    for s, e in runs:
        bad_fixed[s:e + 1] = True

    # e) root TRANSLATION cleaning. GVHMR root_t is estimated in camera space, so when the source
    # cuts to a close-up the implied body scale/position jumps (measured: root height 1.22 -> 2.42 m
    # inside one 5 s window => the mannequin flew out of the tracking camera frame). Detect per-axis
    # spikes + out-of-band excursions, interpolate, then low-pass.
    rt = np.asarray(m['root_t'], dtype=float).copy()
    d_t = np.diff(rt, axis=0) if F > 1 else np.zeros((1, 3))
    pre_jump = float(np.abs(d_t).max())
    pre_span = [round(float(rt[:, i].max() - rt[:, i].min()), 3) for i in range(3)]
    # ROBUST path: median filter (kills isolated GVHMR garbage but keeps real travel), then Hann
    # low-pass; then clamp only the RESIDUAL, so overall travel survives while pops die.
    hh = 3
    med = np.empty_like(rt)
    for i in range(F):
        med[i] = np.median(rt[max(0, i - hh):min(F, i + hh + 1)], axis=0)
    ker = np.hanning(11)[:, None]
    ker = ker / ker.sum()
    rp = np.pad(med, ((5, 5), (0, 0)), mode='edge')
    smooth = np.stack([np.convolve(rp[:, ax], ker[:, 0], mode='valid') for ax in range(3)], axis=1)
    # vertical: a dancer's pelvis height is nearly constant -> clip the smoothed height into a
    # +-12 cm band around its median (kills the close-up scale shift, keeps real bob).
    h_med = float(np.median(smooth[:, 1]))
    smooth[:, 1] = np.clip(smooth[:, 1], h_med - 0.12, h_med + 0.12)
    # speed limit the path: no single frame may teleport (caps at 0.9 m/s horizontally)
    vmax = np.array([0.045, 0.030, 0.045])
    path = smooth.copy()
    for i in range(1, F):
        step = np.clip(path[i] - path[i - 1], -vmax, vmax)
        path[i] = path[i - 1] + step
    rt = path + np.clip(rt - path, -0.05, 0.05)
    post_jump = float(np.abs(np.diff(rt, axis=0)).max()) if F > 1 else 0.0
    rep_t = {'root_t_pre_max_jump_m': round(pre_jump, 4),
             'root_t_post_max_jump_m': round(post_jump, 4),
             'root_t_pre_span_m': pre_span,
             'root_t_span_m': [round(float(rt[:, i].max() - rt[:, i].min()), 3) for i in range(3)]}

    rep = {
        'window': wdir.name,
        'frames': F,
        'src_frames': int(n_src),
        'leg_conf_p05': round(float(np.percentile(leg_src, 5)), 4),
        'leg_conf_median': round(float(np.percentile(leg_src, 50)), 4),
        'bad_leg_frames': int(bad_leg.sum()),
        'bad_pose_frames': int(bad_pose.sum()),
        'bad_root_frames': int(bad_root.sum()),
        'pelvis_deg_median': round(pel_med, 2),
        'pelvis_deg_limit': round(pel_lim, 2),
        'root_rate_max_deg': round(float(rate.max()), 2),
        'runs_final': runs,
        'bad_frames': int(bad_fixed.sum()),
        'bad_frac': round(float(bad_fixed.mean()), 4),
        'action': 'none',
    }
    rep.update(rep_yaw)
    rep.update(rep_t)

    # ---- R02: per-joint visibility HOLD ----------------------------------------------
    # GVHMR emits a skeleton even where the clip shows no body (w402: hips 0.37 / knees 0.13 /
    # ankles 0.07 visibility - a waist-up shot).  Interpolating those guesses fabricates motion
    # that never happened; holding the last visible pose is the honest option.
    joint_vis = None
    if a.valid_mask:
        bv = json.load(open(a.valid_mask, encoding='utf-8'))
        jv = np.asarray(bv['joint_vis'], dtype=float)
        if jv.shape[0] != F:
            jv = np.stack([np.interp(np.linspace(0, 1, F), np.linspace(0, 1, jv.shape[0]),
                                     jv[:, k]) for k in range(jv.shape[1])], axis=1)
        joint_vis = jv
        rep['valid_mask'] = {'file': os.path.basename(a.valid_mask), 'joint_vis_th': a.joint_vis_th,
                             'joints_untrusted': {nm: round(float((jv[:, i] < a.joint_vis_th).mean()), 3)
                                                  for i, nm in enumerate(bv.get('joints', range(jv.shape[1])))}
                             if 'joints' in bv else {}}

    good = ~bad_fixed
    if runs and not a.dry_run and good.sum() >= 2:
        frames = np.arange(F)
        gi = frames[good]

        def interp_vec(arr):
            out = arr.copy()
            for k in range(arr.shape[1]):
                out[:, k] = np.interp(frames, frames[good], arr[good, k])
            return out

        def interp_quat(q, hold=True):
            out = q.copy()
            for f in np.nonzero(bad_fixed)[0]:
                lo = gi[gi < f]
                hi = gi[gi > f]
                for j in range(q.shape[1]):
                    if lo.size == 0:
                        out[f, j] = q[hi[0], j]
                    elif hi.size == 0:
                        out[f, j] = q[lo[-1], j]
                    else:
                        p, n = lo[-1], hi[0]
                        t = (f - p) / float(n - p)
                        if a.mode == 'conservative' and hold:
                            # HOLD (no blending: averaging two distant poses bends the limbs) but
                            # ramp into the next good pose over the last 3 frames, otherwise the run
                            # ends with a snap (measured 169 deg in one frame before this ramp).
                            if n - f <= 3:
                                w = max(0.0, min(1.0, (f - (n - 4)) / 4.0))
                                out[f, j] = slerp(q[p, j], q[n, j], w)
                            else:
                                out[f, j] = q[p, j]
                        else:
                            out[f, j] = slerp(q[p, j], q[n, j], t)
            return out

        new_root_t = rt                      # e) 已內插 + 低通（位移不再突跳）
        new_root_q = interp_quat(root_q_yaw[:, None, :], hold=False)[:, 0, :]   # root 走 slerp（yaw 線性混合天然平滑）；HOLD 會造成 169°/幀的突跳
        new_body_q = interp_quat(body_q)
        if joint_vis is not None:
            for j in range(new_body_q.shape[1]):
                untrusted = joint_vis[:, j] < a.joint_vis_th
                if not untrusted.any():
                    continue
                last = None
                for f in range(F):
                    if not untrusted[f]:
                        last = f
                        continue
                    src = last if last is not None else (np.nonzero(~untrusted)[0][:1].tolist() or [0])[0]
                    new_body_q[f, j] = new_body_q[src, j]
            rep['per_joint_hold_frames'] = int(np.sum(np.any(joint_vis < a.joint_vis_th, axis=1)))

        # 殘餘跳變驗收
        post_rate = np.zeros(F)
        post_rate[1:] = qang(new_root_q[1:], new_root_q[:-1])
        post_pel = qang(new_body_q[:, PELVIS], np.array([0.0, 0.0, 0.0, 1.0]))
        rep['post_root_rate_max_deg'] = round(float(post_rate.max()), 2)
        rep['post_pelvis_deg_max'] = round(float(post_pel.max()), 2)

        if not (wdir / 'motion_raw.json').exists():
            shutil.copy2(mpath, wdir / 'motion_raw.json')
        m['root_t'] = np.round(new_root_t, 6).tolist()
        m['root_rot'] = np.round(new_root_q, 6).tolist()
        m['body_aa'] = np.round(quat_to_aa(new_body_q).reshape(F, nj * 3), 6).tolist()
        m['cleaned'] = {'tool': 'r14_mocap_clean.py v2', 'leg_th': a.leg_th,
                        'bad_frames': int(bad_fixed.sum()), 'runs': runs}
        with open(mpath, 'w', encoding='utf-8') as f:
            json.dump(m, f)
        rep['action'] = 'interpolated'
        rep['backup'] = str(wdir / 'motion_raw.json')

    with open(wdir / 'motion_clean_report.json', 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print('CLEAN', rep['window'], rep['action'], 'bad', rep['bad_frames'],
          f"({rep['bad_frac']*100:.1f}%)",
          'leg', rep['bad_leg_frames'], 'pose', rep['bad_pose_frames'], 'root', rep['bad_root_frames'],
          'runs', runs, 'post_rate', rep.get('post_root_rate_max_deg'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
