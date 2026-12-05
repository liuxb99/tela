import bpy, json, sys
bpy.ops.wm.open_mainfile(filepath=r"D:/AI-Design/tela-native/rd/mocap/r09/rigged_fast.blend")
arm = next(o for o in bpy.data.objects if o.type=="ARMATURE")
print("ARM", arm.name, "scale", tuple(arm.scale), "loc", tuple(arm.location), "rot", tuple(arm.rotation_euler))
for b in arm.data.bones:
    print("BONE", b.name, "len", round(b.length,4), "head", [round(v,3) for v in b.head_local], "tail", [round(v,3) for v in b.tail_local])
print("OBJCOUNT", [(o.name,o.type,tuple(round(v,3) for v in o.dimensions)) for o in bpy.data.objects])
