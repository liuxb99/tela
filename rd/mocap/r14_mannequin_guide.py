# -*- coding: utf-8 -*-
"""R14 mannequin guide: GVHMR motion -> connected rigid-segment mannequin -> clean guide mp4.

WHY (root causes found by evidence, 2026-12-05):
 1. r13_guide_render.py skinned the candidate GLB to the r09 rig whose weights were computed by
    bone_segment_distance_softmax with bone-heat FAILED (r09_report.json auto_ok:false) -> the
    guide frames are a spiky shattered mesh (rd/r13/frames04/f0060.png).
 2. r13's FK quaternion transfer was also broken twice over:
    - translation used rest_head[n]-rest_tail[parent]; in this rig child head == parent tail, so
      the offset is exactly 0 -> all bones collapsed onto their parent;
    - translation rotated by rotT[parent] (which already contains rest_rot) instead of the delta
      rotation -> double-counted rest orientation;
    - the 'pelvis' bone is a 1.0 m dummy root pointing +Z, so any use of its tail shifts the body.
    (Its hips sit at z=-0.315, i.e. children are NOT at the parent's tail.)
 3. r13's camera was hard-coded at (2.6,-3.2,0.95) while the root drifts -> subject leaves frame.
FIX: no skinning at all. The SMPL joint positions come from a corrected FK chain (delta rotation
applied to head-to-head rest offsets); each body part is a rigid capsule BETWEEN TWO JOINTS, so it
can only move, never tear, and adjacent capsules share their joint position exactly. The camera is
fitted to the whole clip's motion bbox, so the subject cannot drift out of frame.

Usage:
  blender -b -P r14_mannequin_guide.py -- --shot 4 [--res 1344x768] [--frames 1,40,80]
        [--engine workbench|cycles] [--out rd/r14] [--tag test]
Outputs: <out>/framesNN[_tag]/f%04d.png, <out>/guide_shotNN[_tag].mp4, <out>/r14_guide_metrics_shotNN[_tag].json
"""
import sys, json, math, pathlib, subprocess, time
import numpy as np
import bpy, mathutils
from mathutils import Vector, Quaternion, Matrix

RD = pathlib.Path('D:/AI-Design/tela-native/rd')


def arg(name, default=None):
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if name in a:
        i = a.index(name)
        if i + 1 < len(a) and not a[i + 1].startswith('--'):
            return a[i + 1]
        return True
    return default


IDX = int(arg('--shot', '4'))
RES = arg('--res', '1344x768')
RW, RH = [int(v) for v in RES.split('x')]
SUBSET = arg('--frames', None)
ENGINE = arg('--engine', 'workbench')
OUT = RD / arg('--out', 'r14')
TAG = arg('--tag', '')
TAG_S = f'_{TAG}' if TAG else ''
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

# body parts: (name, joint_a, joint_b, radius).  joint_b == '<joint>_tip' means the bone tip.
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
HEAD_R = 0.098

MOTION = arg('--motion', None)   # explicit motion.json (window clips); default = r11 shot's gvhmr/motion.json
if MOTION:
    mj = json.load(open(MOTION, encoding='utf-8'))
else:
    man = json.load(open(RD / 'r11/manifest.json', encoding='utf-8'))
    m = next(x for x in man if int(x['idx']) == IDX)
    mj = json.load(open(pathlib.Path(m['dir']) / 'gvhmr/motion.json', encoding='utf-8'))
q_root = np.array(mj['root_rot'], float)      # (F,4) wxyz y-up
bp = np.array(mj['body_aa'], float).reshape(-1, 21, 3)
rt = np.array(mj['root_t'], float)            # (F,3) y-up
F = q_root.shape[0]
# no frame assert: window clips carry their own frame count
print('R14 MOTION shot', IDX, 'F', F)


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


# --- rest skeleton from the r09 rig, then drop every object (no skinning) ---
bpy.ops.wm.open_mainfile(filepath=str(RD / 'mocap/r09/rigged_fast.blend'))
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
rest_head = {n: arm.data.bones[n].head_local.copy() for n in NAMES}
rest_rot = {n: arm.data.bones[n].matrix_local.to_3x3().copy() for n in NAMES}
rest_vec = {n: (arm.data.bones[n].tail_local - arm.data.bones[n].head_local) for n in NAMES}
print('R14 REST head z', {n: round(rest_head[n].z, 3) for n in ('pelvis', 'head', 'left_ankle', 'left_foot')})
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

# --- FK: correct delta-rotation chain ---
qg_t = []
for t in range(F):
    qg = {}
    for n in NAMES:
        p = PAR[n]
        qg[n] = q_root_zup(q_root[t]) if p is None else qg[p] @ q_from_aa_yup(bp[t, NAMES.index(n) - 1])
    qg_t.append(qg)
dq0_inv = {n: qg_t[0][n].inverted() for n in NAMES}


def frame_targets(t):
    """world rot of bone n = delta_n @ rest_rot_n; head propagates by delta_parent applied to the
    rest offset between the two bone HEADS (this rig's children are not always at parent tails)."""
    rotT, headT, delta = {}, {}, {}
    for n in NAMES:
        # t=0 gives delta=identity => the mannequin renders its REST T-pose on frame 1 (seen in every
        # montage tile 0). Borrow frame 1's delta so no guide starts with a T-pose.
        tt = 1 if (t == 0 and F > 1) else t
        dq = qg_t[tt][n] @ dq0_inv[n]
        delta[n] = dq
        rotT[n] = dq.to_matrix() @ rest_rot[n]
        p = PAR[n]
        headT[n] = rest_head[n].copy() if p is None else headT[p] + delta[p].to_matrix() @ (rest_head[n] - rest_head[p])
    return rotT, headT


rtz = np.stack([rt[:, 0], -rt[:, 2], rt[:, 1]], axis=1)
dxyz = (rtz - rtz[0]) * H_RATIO
targets = [frame_targets(t) for t in range(F)]


def tip(headT, rotT, n):
    return headT[n] + rotT[n] @ rest_vec[n]


def part_pts(headT, rotT, a, b):
    pa = headT[a]
    pb = tip(headT, rotT, b[:-4]) if b.endswith('_tip') else headT[b]
    return pa, pb


# floor fit: lowest foot geometry -> z = 0.03
mins = []
for t in range(F):
    rotT, headT = targets[t]
    zlo = []
    for name, a, b, r in SEGS:
        pa, pb = part_pts(headT, rotT, a, b)
        zlo.append(min(pa.z, pb.z) - r)
    mins.append(min(zlo) + dxyz[t, 2])
dzf = 0.03 - float(min(mins))
print('R14 FLOOR raw_min', round(float(min(mins)), 4), 'dzf', round(dzf, 4))

# --- build the mannequin: one rigid capsule/sphere per part ---
mat = bpy.data.materials.new('BodyM')
mat.use_nodes = True
nb = mat.node_tree.nodes.get('Principled BSDF')
nb.inputs['Base Color'].default_value = (0.82, 0.80, 0.76, 1)
nb.inputs['Roughness'].default_value = 0.55
mat.diffuse_color = (0.82, 0.80, 0.76, 1.0)   # Workbench MATERIAL mode colour

bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=1.0)
SPH = bpy.context.active_object
bpy.ops.object.shade_smooth()
SPH.data.materials.append(mat)
bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=1.0, depth=1.0)
CYL = bpy.context.active_object
bpy.ops.object.shade_smooth()
CYL.data.materials.append(mat)
SPH_MESH, CYL_MESH = SPH.data, CYL.data
bpy.data.objects.remove(SPH, do_unlink=True)
bpy.data.objects.remove(CYL, do_unlink=True)

made = []
for name, a, b, r in SEGS:
    ob = bpy.data.objects.new(f'p_{name}', CYL_MESH)
    bpy.context.scene.collection.objects.link(ob)
    ob.rotation_mode = 'QUATERNION'
    made.append((name, a, b, r, ob))
head = bpy.data.objects.new('p_head', SPH_MESH)
bpy.context.scene.collection.objects.link(head)
head.rotation_mode = 'QUATERNION'
head.scale = (HEAD_R, HEAD_R, HEAD_R)

for t in range(F):
    rotT, headT = targets[t]
    off = Vector((dxyz[t, 0], dxyz[t, 1], dxyz[t, 2] + dzf))
    for name, a, b, r, ob in made:
        pa, pb = part_pts(headT, rotT, a, b)
        pa, pb = pa + off, pb + off
        d = pb - pa
        L = d.length
        ob.location = pa + d * 0.5
        ob.rotation_quaternion = d.normalized().to_track_quat('Z', 'Y') if L > 1e-6 else Quaternion((1, 0, 0, 0))
        ob.scale = (r, r, max(L, 0.01))
        ob.keyframe_insert('location', frame=t + 1)
        ob.keyframe_insert('rotation_quaternion', frame=t + 1)
    # head sphere above the neck->head joint
    pn, ph = headT['neck'], headT['head']
    d = (tip(headT, rotT, 'head') - ph)
    head.location = ph + off + d.normalized() * (0.045 if d.length > 1e-6 else 0.0)
    head.keyframe_insert('location', frame=t + 1)

# --- ground ---
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0.0))
ground = bpy.context.active_object
gmat = bpy.data.materials.new('GM')
gmat.use_nodes = True
gmat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value = (0.42, 0.42, 0.44, 1)
gmat.diffuse_color = (0.40, 0.41, 0.44, 1.0)
ground.data.materials.append(gmat)

# --- camera fitted to the clip-wide motion bbox ---
pts = []
for t in range(F):
    rotT, headT = targets[t]
    off = np.array([dxyz[t, 0], dxyz[t, 1], dxyz[t, 2] + dzf])
    for name, a, b, r in SEGS:
        pa, pb = part_pts(headT, rotT, a, b)
        pts.append(np.array(pa) + off)
        pts.append(np.array(pb) + off)
pts = np.array(pts, dtype=float)
per = pts.reshape(F, -1, 3)                     # (frames, joints*2, xyz)  col1=depth col2=height
lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
vmin, vmax = per[:, :, 2].min(axis=1), per[:, :, 2].max(axis=1)
hmin, hmax = per[:, :, 0].min(axis=1), per[:, :, 0].max(axis=1)
# MEDIAN framing: outliers (close-up misdetections, big travel) must not shrink the subject.
# px_* = per-frame extents -> median scale; centre = median position.
sh = float(np.median(vmax - vmin))                      # subject height (m)
sw = float(np.percentile(hmax - hmin, 75))              # arm span-ish width
cx = float(np.median((hmin + hmax) / 2))
cy = float(np.median((vmin + vmax) / 2))
cz = float(np.median(per[:, :, 1].mean(axis=1)))
W, Hh, D = max(float(hi[0] - lo[0]), sw), sh, float(hi[1] - lo[1])
cd = bpy.data.cameras.new('Cam')
cd.lens = 50
cd.sensor_width = 36
cam = bpy.data.objects.new('Cam', cd)
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam
hfov = 2 * math.atan(cd.sensor_width / 2 / cd.lens)
vfov = 2 * math.atan((cd.sensor_width * RH / RW) / 2 / cd.lens)
need_v = (Hh / 2) / math.tan(vfov / 2) / 0.78          # subject ~78% of frame height
need_h = (W / 2) / math.tan(hfov / 2) / 0.85
dist = max(need_h, need_v)
direction = mathutils.Vector((0.20, -1.0, 0.10)).normalized()
# TRACKING camera: centre follows the SMOOTHED subject centre. A single static median frame
# cannot hold a dancer who travels (v3 static-median cropped the head off in frames 1-2), and a
# clip-wide bbox shrinks the subject to 39% of frame height. Smoothing = steadicam feel, no jitter.
tcx = (hmin + hmax) / 2
tcy = (vmin + vmax) / 2
tcz = per[:, :, 1].mean(axis=1)
k = np.hanning(15)[:, None] / np.hanning(15).sum()


def _smooth(a):
    pad = 7
    ap = np.pad(a, (pad, pad), mode='edge')
    return np.convolve(ap, k[:, 0], mode='valid')


TCX, TCY, TCZ = _smooth(tcx), _smooth(tcy), _smooth(tcz)
TCZ = np.full_like(TCZ, float(np.median(tcz)))   # fixed camera depth -> constant apparent scale

# --- R02 camera-motion compensation (optional) -------------------------------------------
# --camtrack camera.json (r15_camera_track.py) holds the ORIGINAL clip's cumulative camera
# motion, measured on the background with the dancer masked out.  A fixed virtual camera
# cannot match a handheld original, so part of any screen-space pose error is camera, not
# mocap.  With --camtrack the guide camera reproduces zoom (dolly), pan/tilt (target offset)
# and roll of the original; without it the render is byte-identical to R14.
CAMTRACK = arg('--camtrack', None)
CS = np.ones(F)
CTX = np.zeros(F)
CTY = np.zeros(F)
CROLL = np.zeros(F)
if CAMTRACK:
    cj = json.load(open(CAMTRACK, encoding='utf-8'))

    def _rs(v, n):
        a = np.asarray(v, dtype=float)
        if a.size == 0:
            return np.zeros(n)
        if a.size == n:
            return a
        return np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, a.size), a)

    CS = _rs(cj['scale'], F)
    CTX = _rs(cj['tx'], F)
    CTY = _rs(cj['ty'], F)
    CROLL = _rs(cj.get('rot', []), F)
    print('R14 CAMTRACK', pathlib.Path(CAMTRACK).name,
          'zoom', round(float(CS.min()), 3), round(float(CS.max()), 3),
          'pan', round(float(np.abs(CTX).max()), 3), round(float(np.abs(CTY).max()), 3),
          'roll_deg', round(float(np.abs(CROLL).max()), 2))


def set_cam(f):
    # pts columns are (X, depth, height) -> blender (X, Y=depth, Z=height). Swapping these put the
    # camera on the floor looking at a point 1.1 m deep / 0 m high (only feet in frame).
    target = mathutils.Vector((float(TCX[f]), float(TCZ[f]), float(TCY[f])))
    d = dist / max(float(CS[f]), 1e-3)          # original zoomed in (scale>1) => we dolly in
    if CAMTRACK:
        # image-space pan (x right, y down) -> world offset at the subject plane
        wx = float(CTX[f]) * 2.0 * d * math.tan(hfov / 2.0)
        wz = -float(CTY[f]) * 2.0 * d * math.tan(vfov / 2.0)
        target = target + mathutils.Vector((wx, 0.0, wz))
    cam.location = target + direction * d
    q = (target - cam.location).to_track_quat('-Z', 'Y')
    if CAMTRACK and abs(float(CROLL[f])) > 1e-6:
        q = q @ mathutils.Quaternion((0.0, 0.0, 1.0), math.radians(float(CROLL[f])))
    cam.rotation_euler = q.to_euler()


set_cam(0)
print('R14 CAM world lo', [round(float(v),2) for v in lo], 'hi', [round(float(v),2) for v in hi] )
print('R14 CAM median bbox', [round(v, 2) for v in (W, Hh, D)], 'dist', round(dist, 2),
      'target0', [round(float(TCX[0]), 2), round(float(TCZ[0]), 2), round(float(TCY[0]), 2)],
      'vfov_deg', round(math.degrees(vfov), 1),
      'mode', 'tracking-smoothed+camtrack' if CAMTRACK else 'tracking-smoothed')

# --- render settings ---
sc = bpy.context.scene
sc.render.resolution_x, sc.render.resolution_y = RW, RH
sc.render.resolution_percentage = 100
sc.render.fps = 24
sc.render.image_settings.file_format = 'PNG'
sc.render.use_compositing = False
if ENGINE == 'workbench':
    sc.render.engine = 'BLENDER_WORKBENCH'
    sh = sc.display.shading
    sh.light = 'STUDIO'
    sh.color_type = 'MATERIAL'
    sh.show_shadows = True
    sh.shadow_intensity = 0.30
    sh.show_cavity = True
    sh.cavity_type = 'WORLD'
    sh.show_specular_highlight = True
    sc.display.render_aa = '8'
    sc.world = bpy.data.worlds.new('W')
    sc.world.use_nodes = True
    sc.world.node_tree.nodes['Background'].inputs[0].default_value = (0.19, 0.20, 0.22, 1)
else:
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 12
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

frame_dir = OUT / f'frames{IDX:02d}{TAG_S}'
frame_dir.mkdir(exist_ok=True)
for f in frame_dir.glob('f*.png'):
    f.unlink()

if SUBSET:
    frames = [int(v) for v in SUBSET.split(',')]
    sc.frame_start, sc.frame_end = min(frames), max(frames)
    t0 = time.time()
    outs = []
    for f in frames:
        sc.frame_set(f)
        set_cam(min(max(f - 1, 0), F - 1))
        p = frame_dir / f'f{f:04d}.png'
        sc.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        outs.append(p)
    dur = round(time.time() - t0, 1)
    # 3x3 montage via ffmpeg tile of the selected frames
    lst = OUT / f'_montage_list_shot{IDX:02d}{TAG_S}.txt'
    lst.write_text('\n'.join(f"file '{p.as_posix()}'" for p in outs), encoding='utf-8')
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(lst),
                    '-vf', 'scale=640:-1,tile=3x2', '-frames:v', '1',
                    str(OUT / f'montage_shot{IDX:02d}{TAG_S}.png')], check=False)
    print('R14 SUBSET_DONE', frames, 's', dur)
else:
    sc.frame_start, sc.frame_end = 1, F
    for f in range(1, F + 1):                    # bake the tracking camera to fcurves
        set_cam(f - 1)
        cam.keyframe_insert('location', frame=f)
        cam.keyframe_insert('rotation_euler', frame=f)
    sc.render.filepath = str(frame_dir / 'f')
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    dur = round(time.time() - t0, 1)
    gpath = OUT / f'guide_shot{IDX:02d}{TAG_S}.mp4'
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', '24', '-start_number', '1',
                    '-i', str(frame_dir / 'f%04d.png'), '-c:v', 'libx264', '-crf', '16',
                    '-pix_fmt', 'yuv420p', str(gpath)], check=True)
    print('R14 GUIDE_DONE', IDX, 's', dur, gpath)
    json.dump({'shot': IDX, 'frames': F, 'fps': 24, 'res': [RW, RH], 'guide': str(gpath),
               'render_s': dur, 'engine': ENGINE, 'dzf': round(dzf, 4),
               'h_ratio': round(H_RATIO, 4), 'cam_dist': round(dist, 2),
               'bbox_w_h_d': [round(W, 3), round(Hh, 3), round(D, 3)],
               'fixes': ['fk_translation=head-to-head x parent delta',
                         'pelvis dummy-root tail avoided',
                         'rigid capsules between joints (no skinning)',
                         'camera fitted to clip-wide motion bbox',
                         'camtrack: ' + (pathlib.Path(CAMTRACK).name if CAMTRACK else 'off')]},
              open(OUT / f'r14_guide_metrics_shot{IDX:02d}{TAG_S}.json', 'w', encoding='utf-8'),
              indent=1, ensure_ascii=False)
