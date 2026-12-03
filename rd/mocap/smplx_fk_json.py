"""SMPL-X 参数序列 -> 世界座標关节 JSON（CPU，Blender 重定向中介格式）。
預期 GVHMR 輸出 keys（以實際 npz 為準，缺 body_poses 時自動試 rotmat/other 別名）：
  body_poses (T,69 axis-angle, 23 joints) 或 smplx_params/body_poses
  global_rolls (T,23), translations (T,3) 或 transl (T,3), betas (10)
用法: python smplx_fk_json.py --in motion.npz --out joints.json [--fps 12]
"""
import sys, json, argparse, pathlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from smplx import SMPLX

BODY = 'D:/AI-Design/mocap/gvhmr-mod/inputs/body_models'

def load_params(npz_path):
    d = dict(np.load(npz_path, allow_pickle=True))
    def pick(*names):
        for n in names:
            for k, v in d.items():
                if k == n or k.endswith('/' + n):
                    return np.asarray(v, dtype=np.float64)
        return None
    body = pick('body_poses', 'body_pose', 'smplx_body_poses')
    if body is None:
        raise SystemExit('keys missing body_poses; got: %s' % list(d.keys()))
    if body.ndim == 3 and body.shape[2] == 9:  # rotmat -> axis-angle
        from scipy.spatial.transform import Rotation
        body = Rotation.from_matrix(body.reshape(-1, 3, 3)).as_rotvec().reshape(body.shape[0], -1)
    trans = pick('translations', 'transl')
    rolls = pick('global_rolls', 'global_roll')
    betas = pick('betas')
    if betas is not None and betas.ndim > 1:
        betas = betas[0]
    return dict(body=body, trans=trans, rolls=rolls, betas=betas)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fps', type=float, default=12.0)
    a = ap.parse_args()
    P = load_params(a.inp)
    T = P['body'].shape[0]
    if P['body'].shape[1] == 63:  # SMPL (21 body joints after root) -> pad to SMPLX 69
        P['body'] = np.concatenate([P['body'], np.zeros((T, 6))], axis=1)
    dev = 'cpu'
    model = SMPLX(model_path=BODY + '/smplx', use_pca=False,
                  create_body_only=True, flat_hand_mean=True)
    bb = torch.zeros(100, dtype=torch.float32)
    if P['betas'] is not None:
        n = min(len(P['betas']), 100)
        bb[:n] = torch.tensor(np.asarray(P['betas'], dtype=np.float32).ravel()[:n])
    rows = []
    with torch.no_grad():
        for t in range(T):
            bp = torch.tensor(P['body'][t], dtype=torch.float32)
            kw = dict(betas=bb,
                      body_pose=bp[:63],
                      global_pose=bp[63:66],
                      left_hand_pose=bp[66:111] if P['body'].shape[1] >= 111 else torch.zeros(45),
                      right_hand_pose=bp[111:156] if P['body'].shape[1] >= 156 else torch.zeros(45),
                      jaw=torch.zeros(3), leye=torch.zeros(3), reye=torch.zeros(3),
                      expression=torch.zeros(100),
                      translation=torch.tensor(P['trans'][t] if P['trans'] is not None else [0, 0, 0],
                                               dtype=torch.float32))
            out = model(**kw)
            J = out.joints[0, :22].numpy()      # 22 body joints
            R = out.joints  # rotations not directly out; use full_pose FK via joints diff fallback
            rows.append(J.tolist())
    obj = dict(format='smplx_joints_v1', fps=a.fps, joints=22, frames=T, data=rows,
               note='world-space joint positions (m), SMPL-X body order 0=pelvis')
    pathlib.Path(a.out).write_text(json.dumps(obj), encoding='utf-8')
    print('wrote', a.out, 'frames=', T)

if __name__ == '__main__':
    main()
