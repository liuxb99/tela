import pathlib
p = pathlib.Path("r13/qc/r04_w04_qc.py")
s = p.read_text(encoding="utf-8")
old = '''def _costume_frame_valid(st):
    """A band frame is only interpretable when the box actually sits on the body.

    Two measured false negatives motivated this guard (lead checked the frames): w503 f98
    gave waist_red = waist_skin = 0.000 together (both arms raised -> the torso box lands on
    background/shadow, nothing red and nothing skin), and w501 f98 had red 0.394 / skin 0.380
    (a raised arm plus the red sheer veil crossing the band). Neither is a wardrobe change;
    treating them as `breach` makes the gate say something it did not measure.
    """
    if st is None:
        return False, "no-band"
    if st["waist_red"] + st["waist_skin"] < 0.50:
        return False, "band-on-background (red+skin<0.50)"
    if st["band_h_frac"] < 0.03 or st["band_w_frac"] < 0.03:
        return False, "band-too-small (pose box collapsed)"
    return True, "ok"'''
new = '''def _costume_frame_valid(st, lm=None):
    """A band frame is only interpretable when the torso it measures is actually visible.

    Measured false negatives motivated this guard (lead checked the frames): w503 f98 gave
    waist_red = waist_skin = 0.000 together (both arms raised -> the torso box lands on
    background/shadow, nothing red and nothing skin), w501 f98 had red 0.394 / skin 0.380 (a
    raised arm plus the red sheer veil crossing the band), and w403 f48 is an extreme close-up
    of shoulder/chest where the *waist* never enters the frame. None is a wardrobe change;
    reporting them as `breach` makes the gate say something it did not measure.
    """
    if st is None:
        return False, "no-band"
    if lm is not None and np.isfinite(lm[0, 0]):
        need = [M.IDX["l_sh"], M.IDX["r_sh"], M.IDX["l_hip"], M.IDX["r_hip"]]
        pts = lm[need]
        inside = np.all((pts[:, :2] >= 0.0) & (pts[:, :2] <= 1.0))
        confident = np.all(pts[:, 3] > 0.3)
        if not (inside and confident):
            return False, "torso-out-of-frame / low-confidence (close-up)"
    if st["waist_red"] + st["waist_skin"] < 0.50:
        return False, "band-on-background (red+skin<0.50)"
    if st["band_h_frac"] < 0.03 or st["band_w_frac"] < 0.03:
        return False, "band-too-small (pose box collapsed)"
    return True, "ok"'''
assert old in s
s = s.replace(old, new)
old2 = '        ok, why = _costume_frame_valid(st)'
new2 = '        ok, why = _costume_frame_valid(st, lms[f])'
assert old2 in s
s = s.replace(old2, new2)
p.write_text(s, encoding="utf-8")

q = pathlib.Path("r13/qc/probe_waist.py")
t = q.read_text(encoding="utf-8")
oldp = '''def frame_valid(st):'''
newp = '''def frame_valid(st, lm=None):'''
t = t.replace(oldp, newp)
oldq = '''    if st["waist_red"] + st["waist_skin"] < 0.50:'''
newq = '''    if lm is not None and np.isfinite(lm[0, 0]):
        need = [M.IDX["l_sh"], M.IDX["r_sh"], M.IDX["l_hip"], M.IDX["r_hip"]]
        pts = lm[need]
        inside = np.all((pts[:, :2] >= 0.0) & (pts[:, :2] <= 1.0))
        confident = np.all(pts[:, 3] > 0.3)
        if not (inside and confident):
            return False, "torso-out-of-frame / low-confidence (close-up)"
    if st["waist_red"] + st["waist_skin"] < 0.50:'''
assert oldq in t
t = t.replace(oldq, newq, 1)
t = t.replace('                ok, why = frame_valid(st)', '                ok, why = frame_valid(st, c["lms"][f])')
q.write_text(t, encoding="utf-8")
print("ok")
