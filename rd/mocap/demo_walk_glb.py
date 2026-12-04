# -*- coding: utf-8 -*-
"""SMPLX 骨架 -> Blender headless -> rigged+animated GLB（CPU 工具鏈驗證，不佔 GPU）。
輸入：FK JSON（GVHMR 之後會餵真的；本 demo 用程序化 walk cycle）。"""
import sys, json, subprocess, math, pathlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
RD = pathlib.Path('D:/AI-Design/tela-native/rd/mocap')
BLENDER = r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'

# ---- 1) 程序化 FK JSON（22 关节 axis-angle，z-up y-forward）----
J = ['pelvis','left_hip','right_hip','spine1','left_knee','right_knee','spine2',
     'left_ankle','right_ankle','right_ankle','spine3','left_foot','right_foot','neck','chest',
     'left_collar','right_collar','head','left_shoulder','right_shoulder',
     'left_elbow','right_elbow','left_wrist','right_wrist']
J = ['pelvis','left_hip','right_hip','spine1','left_knee','right_knee','spine2',
     'left_ankle','right_ankle','spine3','left_foot','right_foot','neck','chest',
     'left_collar','right_collar','head','left_shoulder','right_shoulder',
     'left_elbow','right_elbow','left_wrist','right_wrist']
frames = []
for f in range(90):
    t = f / 30.0 * 2 * math.pi
    s_l, s_r = 0.35*math.sin(t), 0.35*math.sin(t+math.pi)
    vals = {
      'pelvis': (0,0,0), 'left_hip': (s_l,0,0), 'right_hip': (s_r,0,0),
      'spine1': (0.03,0,0), 'left_knee': (max(0,-s_l)*1.2,0,0), 'right_knee': (max(0,-s_r)*1.2,0,0),
      'spine2': (0.02,0,0), 'left_ankle': (-s_l*0.5,0,0), 'right_ankle': (-s_r*0.5,0,0),
      'spine3': (0.01,0,0), 'left_foot': (0,0,0), 'right_foot': (0,0,0),
      'neck': (0.05*math.sin(t*2),0,0), 'chest': (0,0.02*math.sin(t),0),
      'left_collar': (0,0,0), 'right_collar': (0,0,0),
      'head': (0.04*math.sin(t+1),0,0),
      'left_shoulder': (0.1,0,0.3*math.sin(t+math.pi)), 'right_shoulder': (0.1,0,0.3*math.sin(t)),
      'left_elbow': (-0.4,0,0), 'right_elbow': (-0.4,0,0),
      'left_wrist': (0,0,0), 'right_wrist': (0,0,0)}
    frames.append({'frame': f, 'global_rot': [0,0,0],
                   'joint_rots': [list(vals.get(n,(0,0,0))) for n in J],
                   'root_pos': [0, 0.02*math.sin(t*2), 0.92+0.02*abs(math.sin(t*2))],
                   'locomotion': [0,0,0]})
fk = {'fps': 30, 'joint_order': J, 'frames': frames}
(RD / 'walk_demo_fk.json').write_text(json.dumps(fk), encoding='utf-8')
print('FK JSON frames=', len(frames))

# ---- 2) Blender：armature FK + 骨骼動畫 -> GLB ----
BS = r'''
import bpy, json, mathutils, sys
spec = json.load(open(sys.argv[sys.argv.index('--bspec')+1], encoding='utf-8'))
TREE = {'pelvis':None,'left_hip':'pelvis','right_hip':'pelvis','spine1':'pelvis',
 'left_knee':'left_hip','right_knee':'right_hip','spine2':'spine1',
 'left_ankle':'left_knee','right_ankle':'right_knee','spine3':'spine2',
 'left_foot':'left_ankle','right_foot':'right_ankle','neck':'spine3','chest':'spine3',
 'left_collar':'chest','right_collar':'chest','head':'neck',
 'left_shoulder':'left_collar','right_shoulder':'right_collar',
 'left_elbow':'left_shoulder','right_elbow':'right_shoulder',
 'left_wrist':'left_elbow','right_wrist':'right_elbow'}
# 局部偏移（z-up, y-forward）；骨長=|off|
OFF = {'pelvis':(0,0,0.92),'left_hip':(-0.06,-0.02,-0.03),'right_hip':(0.06,-0.02,-0.03),
 'spine1':(0,0.01,0.06),'left_knee':(0,-0.02,-0.45),'right_knee':(0,-0.02,-0.45),
 'spine2':(0,0.01,0.06),'left_ankle':(0,0,-0.42),'right_ankle':(0,0,-0.42),
 'spine3':(0,0.01,0.06),'left_foot':(0,-0.06,-0.06),'right_foot':(0,-0.06,-0.06),
 'neck':(0,0.01,0.07),'chest':(0,0.01,0.12),
 'left_collar':(-0.06,0.02,0.02),'right_collar':(0.06,0.02,0.02),
 'head':(0,0.01,0.12),'left_shoulder':(-0.06,0.01,0.01),'right_shoulder':(0.06,0.01,0.01),
 'left_elbow':(0,-0.02,-0.28),'right_elbow':(0,-0.02,-0.28),
 'left_wrist':(0,-0.01,-0.24),'right_wrist':(0,-0.01,-0.24)}
bpy.ops.object.mode_set(mode='OBJECT') if bpy.context.object and bpy.context.object.mode!='OBJECT' else None
for _ob in list(bpy.data.objects):
    bpy.data.objects.remove(_ob, do_unlink=True)
arm_data = bpy.data.armatures.new('rig')
arm = bpy.data.objects.new('rig', arm_data)
bpy.context.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
eb = arm_data.edit_bones
for name in TREE:  # 父先於子：TREE 插入順序即層級順序
    b = eb.new(name)
    off = mathutils.Vector(OFF[name])
    par = TREE[name]
    if par is None:
        b.head = mathutils.Vector((0,0,0)); b.tail = b.head + off
    else:
        pb = eb[par]
        b.head = pb.tail.copy(); b.tail = b.head + off
        b.parent = eb[par]; b.use_connect = True
bpy.ops.object.mode_set(mode='OBJECT')
scn = bpy.context.scene
scn.frame_start = 1; scn.frame_end = len(spec['frames']); scn.render.fps = spec['fps']
order = spec['joint_order']
for fr in spec['frames']:
    f = fr['frame'] + 1
    bpy.ops.object.mode_set(mode='POSE')
    arm.location = fr['root_pos']
    for i, name in enumerate(order):
        pb = arm.pose.bones.get(name)
        if not pb: continue
        aa = mathutils.Vector(fr['joint_rots'][i])
        pb.rotation_mode = 'AXIS_ANGLE'
        pb.rotation_axis_angle = (aa.x, aa.y, aa.z, aa.length) if aa.length > 1e-6 else (0,1,0,0)
    for name in order:
        pb = arm.pose.bones.get(name)
        if pb: pb.keyframe_insert('rotation_axis_angle', frame=f)
    arm.keyframe_insert('location', frame=f)
    bpy.ops.object.mode_set(mode='OBJECT')
bpy.ops.object.mode_set(mode='POSE')
bpy.context.view_layer.update()
bpy.ops.export_scene.gltf(filepath=sys.argv[sys.argv.index('--bglb')+1],
    export_format='GLB', export_animations=True, export_skins=True, export_yup=True)
print('GLB_WRITTEN', sys.argv[sys.argv.index('--bglb')+1])
'''
bs_path = RD / 'blender_fk_glb.py'
bs_path.write_text(BS, encoding='utf-8')
out_glb = RD / 'walk_demo.glb'
r = subprocess.run([BLENDER, '-b', '-P', str(bs_path), '--',
                    '--bspec', str(RD/'walk_demo_fk.json'), '--bglb', str(out_glb)],
                   capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
print('blender rc=', r.returncode)
print('OUT tail:', (r.stdout or '')[-400:])
print('ERR tail:', (r.stderr or '')[-400:])
if out_glb.exists():
    print('glb bytes=', out_glb.stat().st_size)
