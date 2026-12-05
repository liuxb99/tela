"""How many frames of each candidate window are actually scorable against the clip?
usable = the ground-truth clip shows the whole body (both knees and both ankles inside the
image) AND the upstream motion cleaner did not interpolate that frame."""
import sys, pathlib, numpy as np
RD = pathlib.Path(r"D:\AI-Design\tela-native\rd"); QC = RD / "r13" / "qc"
sys.path.insert(0, str(QC))
import motion_qc as M
import r04_w04_qc as Q

targets = []
for d in sorted((RD / "r14" / "windows").glob("w*")):
    for wd in sorted(d.glob("w*")):
        p = wd / "clip.mp4"
        if p.exists():
            targets.append((wd.name, p))

lm, mp = M.make_landmarker()
for name, p in targets:
    c = M.load_clip(lm, mp, p)
    body = Q.body_in_frame_mask(c)
    cle, interp = Q.cleaner_runs(p.parent)
    im = np.zeros(c["F"], bool)
    idx = [i for i in interp if i < c["F"]]
    im[np.array(idx, int)] = True
    usable = body & ~im
    print(f"{name}: F={c['F']} det={c['det']:.2f} body_in_frame={body.mean():.3f} "
          f"cleaner_interp={im.mean():.3f} USABLE={usable.mean():.3f} (n={int(usable.sum())})")
