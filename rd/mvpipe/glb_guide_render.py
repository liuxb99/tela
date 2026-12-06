# -*- coding: utf-8 -*-
"""R15 GLB guide renderer: skinned GLB mesh + mannequin FK -> clean guide mp4 (CPU only).

WHY this file exists (R06/R07):
  The only rigged GLB on this machine is rd/mocap/out_shot01/baosi_skinned.glb.  Its weights came
  from the r09 fallback (bone-heat FAILED, auto_ok:false), so whether it is usable as a *guide*
  (instead of the rigid-segment mannequin) is exactly what R07 must quantify.
  The GLB cannot be imported by Blender's glTF importer at all (its animation channels use
  "samplers":[i] and sampler.output is a dict -> io_scene_gltf2 assert isinstance(x,int)), and its
  node hierarchy carries no rest TRS, so Blender's own armature rest is garbage.  We therefore do
  what validate_glb.py proved works: parse the GLB binary ourselves, take POSITION/JOINTS_0/
  WEIGHTS_0, and pose the mesh with linear blend skinning driven by the SAME FK convention as
  rd/mocap/r14_mannequin_guide.py (delta rotations about the r09 rig rest heads).

FK convention copied verbatim from r14_mannequin_guide.py:
  - q_root (F,4) wxyz y-up -> q_root_zup; body_aa (F,21,3) -> q_from_aa_yup; chain over PAR.
  - delta[n] = qg[t][n] @ qg[0][n]^-1 ; headT[n] = headT[parent] + delta[parent] @ (rest_head[n] -
    rest_head[parent]); rotT[n] = delta[n] @ rest_rot[n].
  - root_t (y-up) -> (x,-z,y)*H_RATIO; floor fit so the lowest capsule point sits at z=0.03.
  - camera: per-frame SEGS extents, median height/width, 78%/85% fill, 50mm/36mm, smoothed tracking.
Skinning:  v' = sum_k w_k * ( T(headT_i + off) @ delta_i @ T(-rest_head_i) ) v_rest
  The mesh in the GLB is bound at base_frame (default 14) of the shot01 motion, so it is first
  un-posed with that same FK at bf (--base-motion/--bf) and then re-posed with the target motion.

Usage:
  blender -b -P glb_guide_render.py -- --glb <glb> --motion <motion.json> [--shot 301]
        [--out rd/mvpipe/runs/glb_guide] [--tag x] [--res 1344x768] [--frames 1,40]
        [--engine cycles|workbench] [--samples 12] [--bf 14] [--base-motion <shot01 motion.json>]
        [--crf 16] [--no-flatten]
Outputs: <out>/frames<NN>_glb[_tag]/f%04d.png, <out>/guide_shot<NN>_glb[_tag].mp4,
         <out>/mvpipe_glb_metrics_shot<NN>[_tag].json, <out>/montage_shot<NN>_glb[_tag].png (subset).
"""
import sys, os, json, math, re, time, pathlib, struct, subprocess
import numpy as np

RD = pathlib.Path('D:/AI-Design/tela-native/rd')


def arg(name, default=None):
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if name in a:
        i = a.index(name)
        if i + 1 < len(a) and not a[i + 1].startswith('--'):
            return a[i + 1]
        return True
    return default


GLB = pathlib.Path(arg('--glb', str(RD / 'mocap/out_shot01/baosi_skinned.glb')))
MOTION = pathlib.Path(arg('--motion', str(RD / 'r14/windows/wA/w301/motion.json')))
BASE_MOTION = pathlib.Path(arg('--base-motion', str(RD / 'r11/shots/01_job-1795756465806436/gvhmr/motion.json')))
SHOT = int(arg('--shot', 301))
OUT = pathlib.Path(arg('--out', str(RD / 'mvpipe/runs/glb_guide')))
if not OUT.is_absolute():
    OUT = RD / OUT
RES = arg('--res', '1344x768')
RW, RH = [int(v) for v in RES.split('x')]
SUBSET = arg('--frames', None)
MODE = arg('--mode', 'retarget')          # retarget = mannequin FK; baked = GLB's own animation
ENGINE = arg('--engine', 'cycles')
SAMPLES = int(arg('--samples', '12'))
BF = int(arg('--bf', '14'))
TAG = arg('--tag', '')
TAG_S = f'_{TAG}' if TAG else ''
CRF = arg('--crf', '16')
FLATTEN = not bool(arg('--no-flatten', False))
OUT.mkdir(parents=True, exist_ok=True)

NAMES = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle',
         'right_ankle', 'spine3', 'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar', 'head',
         'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist']
PAR = {'pelvis': None, 'left_hip': 'pelvis', 'right_hip': 'pelvis', 'spine1': 'pelvis',
       'left_knee': 'left_hip', 'right_knee': 'right_hip', 'spine2': 'spine1', 'left_ankle': 'left_knee',
       'right_ankle': 'right_knee', 'spine3': 'spine2', 'left_foot': 'left_ankle', 'right_foot': 'right_ankle',
       'neck': 'spine3', 'left_collar': 'neck', 'right_collar': 'neck', 'head': 'neck',
       'left_shoulder': 'left_collar', 'right_shoulder': 'right_collar', 'left_elbow': 'left_shoulder',
       'right_elbow': 'right_shoulder', 'left_wrist': 'left_elbow', 'right_wrist': 'right_elbow'}
H_RATIO = 1.618 / 1.7174
SEGS = [
    ('pelvis', 'pelvis', 'spine1', 0.128),
    ('hip_l', 'pelvis', 'left_hip', 0.088), ('hip_r', 'pelvis', 'right_hip', 0.088),
    ('spine2', 'spine1', 'spine2', 0.130), ('spine3', 'spine2', 'spine3', 0.128),
    ('chest', 'spine3', 'neck', 0.100), ('neck', 'neck', 'head', 0.044),
    ('clav_l', 'neck', 'left_collar', 0.054), ('clav_r', 'neck', 'right_collar', 0.054),
    ('uarm_l', 'left_collar', 'left_shoulder', 0.050), ('uarm_r', 'right_collar', 'right_shoulder', 0.050),
    ('farm_l', 'left_shoulder', 'left_elbow', 0.046), ('farm_r', 'right_shoulder', 'right_elbow', 0.046),
    ('hand_l', 'left_elbow', 'left_wrist', 0.036), ('hand_r', 'right_elbow', 'right_wrist', 0.036),
    ('thigh_l', 'left_hip', 'left_knee', 0.077), ('thigh_r', 'right_hip', 'right_knee', 0.077),
    ('shin_l', 'left_knee', 'left_ankle', 0.058), ('shin_r', 'right_knee', 'right_ankle', 0.058),
    ('ankle_l', 'left_ankle', 'left_foot', 0.044), ('ankle_r', 'right_ankle', 'right_foot', 0.044),
    ('foot_l', 'left_foot', 'left_foot_tip', 0.038), ('foot_r', 'right_foot', 'right_foot_tip', 0.038),
]


# ---------------------------------------------------------------- GLB parse (no bpy)
def _read_glb(path):
    data = pathlib.Path(path).read_bytes()
    if data[:4] != b'glTF':
        raise SystemExit(f'not a GLB: {path}')
    jlen = int.from_bytes(data[12:16], 'little')
    gj = json.loads(data[20:20 + jlen].decode('utf-8'))
    blen = int.from_bytes(data[20 + jlen + 4:20 + jlen + 8], 'little')
    blob = data[20 + jlen + 8:20 + jlen + 8 + blen]

    def acc(ai):
        a = gj['accessors'][ai]
        bv = gj['bufferViews'][a['bufferView']]
        base = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        n = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]
        dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32,
              5126: np.float32}[a['componentType']]
        return np.frombuffer(blob, dt, a['count'] * n, base).reshape(a['count'], n)

    prim = gj['meshes'][0]['primitives'][0]
    attrs = prim['attributes']
    V = acc(attrs['POSITION']).astype(np.float64)
    F = acc(prim['indices']).astype(np.int64).reshape(-1, 3)
    J = acc(attrs['JOINTS_0']).astype(np.int64)
    W = acc(attrs['WEIGHTS_0']).astype(np.float64)
    skin = gj['skins'][0]
    nodes = gj['nodes']
    joint_names = []
    for ni in skin['joints']:
        joint_names.append(nodes[ni].get('name', f'node{ni}'))
    out = {'V': V, 'F': F, 'J': J, 'W': W, 'joint_names': joint_names,
           'skin_joints': len(skin['joints']), 'nodes': len(nodes),
           'animations': len(gj.get('animations', [])), 'bytes': len(data),
           'joint_nodes': skin['joints']}
    if gj.get('animations'):
        out['ibm'] = acc(skin['inverseBindMatrices']).astype(np.float64).reshape(-1, 4, 4, order='F')
        an = gj['animations'][0]
        ch = {}
        for c in an['channels']:
            s = an['samplers'][c['samplers'][0]]
            ch[(c['target']['node'], c['target']['path'])] = acc(s['output']['accessor'])
        out['anim_channels'] = ch
    return out


# ---------------------------------------------------------------- FK (verbatim convention)
def load_motion(path):
    mj = json.load(open(path, encoding='utf-8'))
    return (np.array(mj['root_rot'], float), np.array(mj['body_aa'], float).reshape(-1, 21, 3),
            np.array(mj['root_t'], float), pathlib.Path(path))


def qg_chain(motion):
    from mathutils import Quaternion
    q_root, bp, rt, _ = motion
    F = q_root.shape[0]

    def q_from_aa_yup(a):
        ang = float(np.linalg.norm(a))
        if ang < 1e-9:
            return Quaternion((1, 0, 0, 0))
        ax = np.array([a[0], -a[2], a[1]]) / ang
        return Quaternion((math.cos(ang / 2), *(ax * math.sin(ang / 2))))

    def q_root_zup(qwxyz):
        w, x, y, z = qwxyz
        s = math.sqrt(max(1e-12, 1 - w * w))
        ang = 2 * math.acos(max(-1.0, min(1.0, w)))
        ax = np.array([x, -z, y]) / s
        return Quaternion((math.cos(ang / 2), *(ax * math.sin(ang / 2))))

    qg_t = []
    for t in range(F):
        qg = {}
        for n in NAMES:
            p = PAR[n]
            qg[n] = q_root_zup(q_root[t]) if p is None else qg[p] @ q_from_aa_yup(bp[t, NAMES.index(n) - 1])
        qg_t.append(qg)
    dq0_inv = {n: qg_t[0][n].inverted() for n in NAMES}
    return qg_t, dq0_inv, F, rt


def frame_targets(qg_t, dq0_inv, F, rest_head, rest_rot):
    rotT, headT, delta = {}, {}, {}
    for n in NAMES:
        tt = 1 if (F > 1) else 0          # frame 1 everywhere: caller picks t explicitly
        dq = qg_t[tt][n] @ dq0_inv[n]
        delta[n] = dq
        rotT[n] = dq.to_matrix() @ rest_rot[n]
        p = PAR[n]
        headT[n] = rest_head[n].copy() if p is None else headT[p] + delta[p].to_matrix() @ (rest_head[n] - rest_head[p])
    return rotT, headT, delta


def motion_targets(motion, rest_head, rest_rot, bf_override=None):
    """Per-frame (rotT, headT, delta) for every frame, plus dxyz/dzf."""
    q_root, bp, rt, _ = motion
    qg_t, dq0_inv, F, _ = qg_chain(motion)
    frames = []
    for t in range(F):
        rotT, headT, delta = {}, {}, {}
        for n in NAMES:
            tt = 1 if (t == 0 and F > 1) else t
            dq = qg_t[tt][n] @ dq0_inv[n]
            delta[n] = dq
            rotT[n] = dq.to_matrix() @ rest_rot[n]
            p = PAR[n]
            headT[n] = rest_head[n].copy() if p is None else headT[p] + delta[p].to_matrix() @ (rest_head[n] - rest_head[p])
        frames.append((rotT, headT, delta))
    rtz = np.stack([rt[:, 0], -rt[:, 2], rt[:, 1]], axis=1)
    dxyz = (rtz - rtz[0]) * H_RATIO
    # floor fit: lowest SEGS point over the whole clip -> z = 0.03 (identical to mannequin guide)
    mins = []
    for t in range(F):
        rotT, headT = frames[t][0], frames[t][1]
        zlo = []
        for name, a, b, r in SEGS:
            pa = headT[a]
            pb = headT[b[:-4]] + rotT[b[:-4]] @ REST_VEC[b[:-4]] if b.endswith('_tip') else headT[b]
            zlo.append(min(pa.z, pb.z) - r)
        mins.append(min(zlo) + dxyz[t, 2])
    dzf = 0.03 - float(min(mins))
    return frames, dxyz, dzf, F


# ---------------------------------------------------------------- LBS
def pose_matrices(frame, rest_head, off):
    rotT, headT, delta = frame
    Ms = np.zeros((22, 4, 4))
    for i, n in enumerate(NAMES):
        M = np.eye(4)
        M[:3, :3] = np.array(delta[n].to_matrix())
        M[:3, 3] = np.array(headT[n]) + off
        Tneg = np.eye(4)
        Tneg[:3, 3] = -np.array(rest_head[n])
        Ms[i] = M @ Tneg
    return Ms


def skin(mesh, Ms):
    V, J, W = mesh['V'], mesh['J'], mesh['W']
    R = Ms[:, :3, :3]
    t = Ms[:, :3, 3]
    P = np.zeros_like(V)
    for k in range(4):
        idx = J[:, k]
        A = R[idx]
        b = t[idx]
        P += W[:, k][:, None] * (np.einsum('nij,nj->ni', A, V) + b)
    return P


# ---------------------------------------------------------------- GLB's own baked animation
GLB_PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def baked_matrices(mesh, fi):
    """Ms[j] = G(fi)[j] @ IBM[j]  (validate_glb.py recipe, order='F' IBM)."""
    ch, ibm, jn = mesh['anim_channels'], mesh['ibm'], mesh['joint_nodes']
    G = np.zeros((22, 4, 4))
    for i in range(22):
        nd = jn[i]
        q = ch[(nd, 'rotation')][fi]
        x, y, z, w = q
        M = np.eye(4)
        M[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        M[:3, 3] = ch[(nd, 'translation')][fi]
        p = GLB_PARENT[i]
        G[i] = (G[p] @ M) if p >= 0 else M
    return np.einsum('nij,njk->nik', G, ibm)


# ---------------------------------------------------------------- main (bpy)
def main():
    import bpy, mathutils
    from mathutils import Vector, Matrix
    global REST_VEC

    t_start = time.time()
    print('GLB', GLB, GLB.stat().st_size, 'bytes')
    mesh = _read_glb(GLB)
    print('GLB mesh verts', len(mesh['V']), 'tris', len(mesh['F']), 'skin joints', mesh['skin_joints'],
          'joint names', mesh['joint_names'][:3], '...', mesh['joint_names'][-1])

    # --- r09 rest skeleton (same as mannequin guide), then clear scene
    bpy.ops.wm.open_mainfile(filepath=str(RD / 'mocap/r09/rigged_fast.blend'))
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    rest_head = {n: arm.data.bones[n].head_local.copy() for n in NAMES}
    rest_rot = {n: arm.data.bones[n].matrix_local.to_3x3().copy() for n in NAMES}
    rest_vec = {n: (arm.data.bones[n].tail_local - arm.data.bones[n].head_local) for n in NAMES}
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    REST_VEC = rest_vec

    # map GLB skin joint order -> NAMES index (names are J_pelvis etc.)
    gi = []
    for nm in mesh['joint_names']:
        key = nm[2:] if nm.startswith('J_') else nm
        if key not in NAMES:
            raise SystemExit(f'unmapped joint name in GLB: {nm}')
        gi.append(NAMES.index(key))
    gi = np.array(gi, dtype=np.int64)
    # remap JOINTS_0 (skin array index) -> mannequin NAMES index
    Jm = gi[mesh['J']]
    mesh['J'] = Jm

    BAKED = (MODE == 'baked')
    if BAKED:
        assert 'anim_channels' in mesh, 'GLB has no animation, --mode baked impossible'
        F = mesh['anim_channels'][(mesh['joint_nodes'][0], 'translation')].shape[0]
        V0 = mesh['V'].copy()
        dzf = 0.0
        tframes, dxyz = None, None
        print('BAKED mode: GLB own animation, F', F)
        # camera: per-frame mesh bbox (sampled every 4th frame), fixed front view
        sF = list(range(0, F, 4))
        per_frames = []
        for fi in sF:
            P = skin(mesh, baked_matrices(mesh, fi))
            per_frames.append([P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(),
                               P[:, 2].min(), P[:, 2].max()])
        pf = np.array(per_frames)
        pf_full = np.repeat(pf, 4, axis=0)[:F]
        tcx = (pf_full[:, 0] + pf_full[:, 1]) / 2
        tcy = (pf_full[:, 4] + pf_full[:, 5]) / 2
        tcz = (pf_full[:, 2] + pf_full[:, 3]) / 2
        hmin, hmax = pf_full[:, 0], pf_full[:, 1]
        vmin, vmax = pf_full[:, 4], pf_full[:, 5]
        W = float(np.percentile(hmax - hmin, 85))
        Hh = float(np.percentile(vmax - vmin, 50))
        D = float(np.percentile(pf_full[:, 3] - pf_full[:, 2], 50))
        k = np.hanning(15)[:, None] / np.hanning(15).sum()

        def _smooth(a):
            pad = 7
            ap = np.pad(a, (pad, pad), mode='edge')
            return np.convolve(ap, k[:, 0], mode='valid')

        TCX, TCY = _smooth(tcx), _smooth(tcy)
        TCZ = _smooth(tcz)
    else:
        # --- target motion (w301 etc.)
        tgt = load_motion(MOTION)
        tframes, dxyz, dzf, F = motion_targets(tgt, rest_head, rest_rot)
        print('TARGET motion', MOTION.name, 'F', F, 'dzf', round(dzf, 4))

        # --- un-pose mesh from the bind frame of the base motion (shot01) back to rest
        V0 = mesh['V'].copy()
        if FLATTEN and BASE_MOTION.exists():
            base = load_motion(BASE_MOTION)
            bframes, _, _, BF_n = motion_targets(base, rest_head, rest_rot)
            bf = max(0, min(BF, BF_n - 1))
            # base motion's own floor offset: recompute from base frames
            brtz = np.stack([base[2][:, 0], -base[2][:, 2], base[2][:, 1]], axis=1)
            bdxyz = (brtz - brtz[0]) * H_RATIO
            bmins = []
            for t in range(BF_n):
                rotT, headT = bframes[t][0], bframes[t][1]
                zlo = []
                for name, a, b, r in SEGS:
                    pa = headT[a]
                    pb = headT[b[:-4]] + rotT[b[:-4]] @ rest_vec[b[:-4]] if b.endswith('_tip') else headT[b]
                    zlo.append(min(pa.z, pb.z) - r)
                bmins.append(min(zlo) + bdxyz[t, 2])
            bdzf = 0.03 - float(min(bmins))
            off_b = np.array([bdxyz[bf, 0], bdxyz[bf, 1], bdxyz[bf, 2] + bdzf])
            Mb = pose_matrices(bframes[bf], rest_head, off_b)
            Minv = np.linalg.inv(Mb)
            V0 = skin({'V': mesh['V'], 'J': mesh['J'], 'W': mesh['W']}, Minv)
            print('FLATTEN bf', bf, 'base motion', BASE_MOTION.name)
        else:
            print('FLATTEN off (mesh used as-is)')

        # --- camera fitted exactly like the mannequin guide
        pts = []
        for t in range(F):
            rotT, headT, delta = tframes[t]
            off = np.array([dxyz[t, 0], dxyz[t, 1], dxyz[t, 2] + dzf])
            for name, a, b, r in SEGS:
                pa = headT[a]
                pb = headT[b[:-4]] + rotT[b[:-4]] @ rest_vec[b[:-4]] if b.endswith('_tip') else headT[b]
                pts.append(np.array(pa) + off)
                pts.append(np.array(pb) + off)
        pts = np.array(pts, dtype=float)
        per = pts.reshape(F, -1, 3)
        lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
        vmin, vmax = per[:, :, 2].min(axis=1), per[:, :, 2].max(axis=1)
        hmin, hmax = per[:, :, 0].min(axis=1), per[:, :, 0].max(axis=1)
        sh = float(np.median(vmax - vmin))
        sw = float(np.percentile(hmax - hmin, 75))
        W, Hh, D = max(float(hi[0] - lo[0]), sw), sh, float(hi[1] - lo[1])
        k = np.hanning(15)[:, None] / np.hanning(15).sum()

        def _smooth(a):
            pad = 7
            ap = np.pad(a, (pad, pad), mode='edge')
            return np.convolve(ap, k[:, 0], mode='valid')

        TCX, TCY, TCZ = _smooth((hmin + hmax) / 2), _smooth((vmin + vmax) / 2), _smooth(per[:, :, 1].mean(axis=1))
        TCZ = np.full_like(TCZ, float(np.median(per[:, :, 1].mean(axis=1))))

    # --- build mesh object
    me = bpy.data.meshes.new('GLBBody')
    me.from_pydata([tuple(v) for v in V0], [], [tuple(f) for f in mesh['F']])
    me.validate()
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    mat = bpy.data.materials.new('GLBMat')
    mat.use_nodes = True
    nb = mat.node_tree.nodes.get('Principled BSDF')
    nb.inputs['Base Color'].default_value = (0.80, 0.55, 0.60, 1)   # GLB material placeholder
    nb.inputs['Roughness'].default_value = 0.80
    mat.diffuse_color = (0.80, 0.55, 0.60, 1.0)
    me.materials.append(mat)
    ob = bpy.data.objects.new('GLBBody', me)
    bpy.context.scene.collection.objects.link(ob)

    # --- ground (same as mannequin guide)
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0.0))
    ground = bpy.context.active_object
    gmat = bpy.data.materials.new('GM')
    gmat.use_nodes = True
    gmat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value = (0.42, 0.42, 0.44, 1)
    gmat.diffuse_color = (0.40, 0.41, 0.44, 1.0)
    ground.data.materials.append(gmat)

    cd = bpy.data.cameras.new('Cam')
    cd.lens = 50
    cd.sensor_width = 36
    cam = bpy.data.objects.new('Cam', cd)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    hfov = 2 * math.atan(cd.sensor_width / 2 / cd.lens)
    vfov = 2 * math.atan((cd.sensor_width * RH / RW) / 2 / cd.lens)
    need_v = (Hh / 2) / math.tan(vfov / 2) / 0.78
    need_h = (W / 2) / math.tan(hfov / 2) / 0.85
    dist = max(need_h, need_v)
    direction = mathutils.Vector((0.20, -1.0, 0.10)).normalized() if not BAKED \
        else mathutils.Vector((0.0, -1.0, 0.06)).normalized()

    def set_cam(f):
        target = mathutils.Vector((float(TCX[f]), float(TCZ[f]), float(TCY[f])))
        cam.location = target + direction * dist
        cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()

    set_cam(0)
    print('GLB CAM bbox', [round(v, 2) for v in (W, Hh, D)], 'dist', round(dist, 2),
          'vfov', round(math.degrees(vfov), 1), 'mode', MODE,
          'target0', [round(float(TCX[0]), 2), round(float(TCZ[0]), 2), round(float(TCY[0]), 2)])

    # --- render settings (mannequin guide parity)
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = RW, RH
    sc.render.resolution_percentage = 100
    sc.render.fps = 24
    sc.render.image_settings.file_format = 'PNG'
    sc.render.use_compositing = False
    if ENGINE == 'workbench':
        sc.render.engine = 'BLENDER_WORKBENCH'
        sd = sc.display.shading
        sd.light = 'STUDIO'
        sd.color_type = 'MATERIAL'
        sd.show_shadows = True
        sd.shadow_intensity = 0.30
        sd.show_cavity = True
        sd.cavity_type = 'WORLD'
        sd.show_specular_highlight = True
        sc.display.render_aa = '8'
        sc.world = bpy.data.worlds.new('W')
        sc.world.use_nodes = True
        sc.world.node_tree.nodes['Background'].inputs[0].default_value = (0.19, 0.20, 0.22, 1)
    else:
        sc.render.engine = 'CYCLES'
        sc.cycles.device = 'CPU'
        sc.cycles.samples = SAMPLES
        sc.cycles.use_denoising = True
        sc.world = bpy.data.worlds.new('W')
        sc.world.use_nodes = True
        sc.world.node_tree.nodes['Background'].inputs[0].default_value = (0.16, 0.17, 0.19, 1)
        ld = bpy.data.lights.new('Key', 'AREA')
        ld.energy, ld.size = 400, 5
        lo_ = bpy.data.objects.new('Key', ld)
        sc.collection.objects.link(lo_)
        lo_.location = (2.2, -3.0, 2.6)
        lo_.rotation_euler = (math.radians(48), 0, math.radians(35))

    frame_dir = OUT / f'frames{SHOT:02d}_glb{TAG_S}'
    frame_dir.mkdir(exist_ok=True)
    for f in frame_dir.glob('f*.png'):
        f.unlink()

    def deform(t):
        if BAKED:
            Ms = baked_matrices(mesh, t)
        else:
            off = np.array([dxyz[t, 0], dxyz[t, 1], dxyz[t, 2] + dzf])
            Ms = pose_matrices(tframes[t], rest_head, off)
        P = skin({'V': V0, 'J': mesh['J'], 'W': mesh['W']}, Ms)
        me.vertices.foreach_set('co', P.ravel())
        me.update()
        set_cam(t)

    # --- weight quality statistics (R07 evidence)
    Wsum = mesh['W'].sum(axis=1)
    dom = mesh['W'].max(axis=1)
    used = np.bincount(mesh['J'].ravel(), minlength=22)
    wq = {
        'weights_sum_min': round(float(Wsum.min()), 4), 'weights_sum_max': round(float(Wsum.max()), 4),
        'dominant_min': round(float(dom.min()), 4),
        'verts_dominant_lt_0_5': int((dom < 0.5).sum()),
        'verts_dominant_lt_0_3': int((dom < 0.3).sum()),
        'joint_vertex_use_min': int(used.min()), 'joint_vertex_use_max': int(used.max()),
        'joints_unused': int((used == 0).sum()),
        'weights_source': 'r09 fallback (bone-heat FAILED, auto_ok:false)',
    }
    print('GLB WEIGHTS', json.dumps(wq, ensure_ascii=False))

    if SUBSET:
        frames = [int(v) for v in SUBSET.split(',')]
        sc.frame_start, sc.frame_end = min(frames), max(frames)
        t0 = time.time()
        outs = []
        for f in frames:
            deform(min(max(f - 1, 0), F - 1))
            p = frame_dir / f'f{f:04d}.png'
            sc.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            outs.append(p)
        dur = round(time.time() - t0, 1)
        lst = OUT / f'_montage_list_shot{SHOT:02d}_glb{TAG_S}.txt'
        lst.write_text('\n'.join(f"file '{p.as_posix()}'" for p in outs), encoding='utf-8')
        mpath = OUT / f'montage_shot{SHOT:02d}_glb{TAG_S}.png'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(lst),
                        '-vf', 'scale=640:-1,tile=3x2', '-frames:v', '1', str(mpath)], check=False)
        print('GLB SUBSET_DONE', frames, 's', dur, mpath)
        meta = {'mode': MODE, 'engine': ENGINE, 'samples': SAMPLES if ENGINE != 'workbench' else None,
                'frames_subset': frames, 'render_s': dur, 'res': [RW, RH], 'fps': 24,
                'glb': str(GLB), 'glb_bytes': GLB.stat().st_size, 'motion': str(MOTION),
                'base_motion': str(BASE_MOTION), 'bf': BF, 'flatten': FLATTEN,
                'verts': int(len(mesh['V'])), 'tris': int(len(mesh['F'])),
                'skin_joints': mesh['skin_joints'], 'weights': wq, 'dzf': round(dzf, 4),
                'cam_dist': round(dist, 2), 'montage': str(mpath), 'utc': time.strftime('%Y-%m-%dT%H:%M:%S')}
        json.dump(meta, open(OUT / f'mvpipe_glb_metrics_shot{SHOT:02d}_glb{TAG_S}.json', 'w', encoding='utf-8'),
                  indent=1, ensure_ascii=False)
    else:
        sc.frame_start, sc.frame_end = 1, F
        for f in range(1, F + 1):
            set_cam(f - 1)
            cam.keyframe_insert('location', frame=f)
            cam.keyframe_insert('rotation_euler', frame=f)
        # bake vertex deformation per frame as shape keys? No: render loop with a frame handler
        # is simplest and deterministic (one deform before each still render).
        t0 = time.time()
        for f in range(1, F + 1):
            deform(f - 1)
            sc.render.filepath = str(frame_dir / f'f{f:04d}.png')
            bpy.ops.render.render(write_still=True)
            if f % 10 == 0:
                print('GLB FRAME', f, '/', F, 'elapsed', round(time.time() - t0, 1))
        dur = round(time.time() - t0, 1)
        gpath = OUT / f'guide_shot{SHOT:02d}_glb{TAG_S}.mp4'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', '24', '-start_number', '1',
                        '-i', str(frame_dir / 'f%04d.png'), '-c:v', 'libx264', '-crf', str(CRF),
                        '-pix_fmt', 'yuv420p', str(gpath)], check=True)
        print('GLB GUIDE_DONE', SHOT, 's', dur, gpath)
        meta = {'mode': MODE, 'engine': ENGINE, 'samples': SAMPLES if ENGINE != 'workbench' else None,
                'frames': F, 'render_s': dur, 's_per_frame': round(dur / F, 2),
                'res': [RW, RH], 'fps': 24, 'glb': str(GLB), 'glb_bytes': GLB.stat().st_size,
                'glb_sha256': None, 'motion': str(MOTION), 'base_motion': str(BASE_MOTION),
                'bf': BF, 'flatten': FLATTEN, 'verts': int(len(mesh['V'])), 'tris': int(len(mesh['F'])),
                'skin_joints': mesh['skin_joints'], 'weights': wq, 'dzf': round(dzf, 4),
                'cam_dist': round(dist, 2), 'guide': str(gpath),
                'manifest': 'mvpipe guide --backend glb writes the mvpipe-side manifest',
                'utc': time.strftime('%Y-%m-%dT%H:%M:%S')}
        json.dump(meta, open(OUT / f'mvpipe_glb_metrics_shot{SHOT:02d}_glb{TAG_S}.json', 'w', encoding='utf-8'),
                  indent=1, ensure_ascii=False, default=str)
    print('GLB_TOTAL_S', round(time.time() - t_start, 1))


if __name__ == '__main__':
    main()
