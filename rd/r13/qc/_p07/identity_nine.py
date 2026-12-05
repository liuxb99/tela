"""Nine-window identity / costume consistency (one pass, all batches).

Computes the person-mask HSV histogram (24x8x8), the face HSV histogram (16x8x8) and the
garment saturation/dominant-hue descriptors for the 6 fixed crop frames of every generated
window in w04 + wA + wB + wC, then reports cross-window cosine similarity (the actual "same
character across the cut" evidence) and the same-window gen-vs-clip control (different session,
so it is the negative control).

Run:  D:\\AI-Design\\mocap\\env\\Scripts\\python.exe r13\\qc\\_p07\\identity_nine.py
Out:  r13/qc/r04_identity_nine.{json,md}
"""
import json
import pathlib
import sys

import numpy as np

QC = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QC))
RD = QC.parents[1]

import r04_w04_qc as W          # noqa: E402
import motion_qc as M           # noqa: E402

CROP_FRAMES = W.CROP_FRAMES
BATCHES = [("w04", "w04"), ("wA", "wA"), ("wB", "wB"), ("wC", "wC")]
OUT_JSON = QC / "r04_identity_nine.json"
OUT_MD = QC / "r04_identity_nine.md"


def windows_of(root):
    root = pathlib.Path(root)
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if (p / "clip.mp4").exists())


def pick_gen(w):
    t = sorted(w.glob("tela*.mp4"))
    t = [p for p in t if not p.stem.endswith("_v1")] or t
    return t[0] if t else None


def descriptors(lm_mp, path):
    if path is None:
        return None
    c = W.load_clip_robust(lm_mp, path, retry=False)
    frames = W.read_frames(path, CROP_FRAMES)
    hist, fhist, garm, masks = [], [], [], []
    for f in CROP_FRAMES:
        img = frames.get(f)
        if img is None:
            continue
        H, Wd = img.shape[:2]
        lm = c["lms"][f] if f < c["F"] else None
        b = W.identity_block(img, lm, Wd, H)
        if b["hist"] is not None:
            hist.append(b["hist"])
        if b["face_hist"] is not None:
            fhist.append(b["face_hist"])
        if b.get("garment") and b["garment"].get("saturated_frac") is not None:
            garm.append(b["garment"])
        if b.get("mask_frac") is not None:
            masks.append(b["mask_frac"])
    if not hist:
        return None
    h = np.mean(np.stack(hist), axis=0)
    h = h / (np.linalg.norm(h) + 1e-12)
    fh = np.mean(np.stack(fhist), axis=0) if fhist else None
    if fh is not None:
        fh = fh / (np.linalg.norm(fh) + 1e-12)
    hue = h.reshape(24, 8, 8).sum(axis=(1, 2))
    hue = hue / (hue.sum() + 1e-12)
    return {"hist": h, "face_hist": fh, "n_hist_frames": len(hist),
            "n_face_frames": len(fhist),
            "garment": {k: float(np.median([g[k] for g in garm]))
                        for k in ("saturated_frac", "dominant_hue", "dominant_hue_frac")} if garm else None,
            "mask_frac": float(np.median(masks)) if masks else None,
            "hue_marginal": [round(float(x), 4) for x in hue]}


def main():
    lm_mp = M.make_landmarker()
    rows = {}
    for batch, sub in BATCHES:
        for w in windows_of(RD / "r14" / "windows" / sub):
            gen = pick_gen(w)
            clip = w / "clip.mp4"
            print(f"[{batch}] {w.name} gen={gen.name if gen else None}", flush=True)
            dg = descriptors(lm_mp, gen)
            dc = descriptors(lm_mp, clip) if clip.exists() else None
            if dg is None:
                continue
            rows[w.name] = {"batch": batch, "gen": dg,
                            "clip": dc if dc else None}

    names = sorted(rows, key=lambda n: (BATCHES.index(next(b for b, s in BATCHES if b == rows[n]["batch"])), n))
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ha, hb = rows[a]["gen"]["hist"], rows[b]["gen"]["hist"]
            fa, fb = rows[a]["gen"]["face_hist"], rows[b]["gen"]["face_hist"]
            pairs.append({"kind": "gen vs gen (cross-window)", "a": a, "b": b,
                          "batch_a": rows[a]["batch"], "batch_b": rows[b]["batch"],
                          "hist": round(W.cosine(ha, hb), 4) if W.cosine(ha, hb) is not None else None,
                          "face": round(W.cosine(fa, fb), 4) if (fa is not None and fb is not None
                                                                 and W.cosine(fa, fb) is not None) else None,
                          "hue_circ_deg": _circ(rows[a]["gen"]["garment"], rows[b]["gen"]["garment"]),
                          "area_a": round(rows[a]["gen"]["garment"]["saturated_frac"], 4) if rows[a]["gen"]["garment"] else None,
                          "area_b": round(rows[b]["gen"]["garment"]["saturated_frac"], 4) if rows[b]["gen"]["garment"] else None})
    ctrl = []
    for n in names:
        if not rows[n]["clip"]:
            continue
        d = rows[n]
        ctrl.append({"kind": "gen vs clip (same window, negative control)", "a": n, "b": n,
                     "hist": _r(W.cosine(d["gen"]["hist"], d["clip"]["hist"])),
                     "face": _r(W.cosine(d["gen"]["face_hist"], d["clip"]["face_hist"]))})
    cross = [p for p in pairs]
    hist_v = [p["hist"] for p in cross if p["hist"] is not None]
    face_v = [p["face"] for p in cross if p["face"] is not None]
    ctrl_h = [p["hist"] for p in ctrl if p["hist"] is not None]
    ctrl_f = [p["face"] for p in ctrl if p["face"] is not None]
    res = {"mode": "nine-window identity", "crop_frames": CROP_FRAMES,
           "n_windows": len(names), "windows": names,
           "pairs": pairs, "control": ctrl,
           "summary": {"cross_hist_mean": _r(np.mean(hist_v)) if hist_v else None,
                       "cross_hist_min": _r(np.min(hist_v)) if hist_v else None,
                       "cross_face_mean": _r(np.mean(face_v)) if face_v else None,
                       "cross_face_min": _r(np.min(face_v)) if face_v else None,
                       "control_hist_mean": _r(np.mean(ctrl_h)) if ctrl_h else None,
                       "control_face_mean": _r(np.mean(ctrl_f)) if ctrl_f else None,
                       "n_pairs": len(hist_v)},
           "descriptors": {n: {"batch": rows[n]["batch"],
                               "gen": {k: (rows[n]["gen"][k] if k != "hist" and k != "face_hist"
                                           else None) for k in ("n_hist_frames", "n_face_frames",
                                                                "garment", "mask_frac", "hue_marginal")},
                               } for n in names}}
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    L = ["# Nine-window identity / costume consistency (w04 + wA + wB + wC)", ""]
    L.append(f"Person-mask HSV histogram (24×8×8) + face HSV histogram (16×8×8), "
             f"6 fixed crop frames per window (f{CROP_FRAMES}), cosine similarity.")
    L.append("")
    s = res["summary"]
    L.append(f"* cross-window hist: mean **{s['cross_hist_mean']}**, min **{s['cross_hist_min']}** "
             f"({s['n_pairs']} pairs)")
    L.append(f"* cross-window face: mean **{s['cross_face_mean']}**, min **{s['cross_face_min']}**")
    L.append(f"* same-window gen vs clip control (different session): hist "
             f"**{s['control_hist_mean']}**, face **{s['control_face_mean']}**")
    L.append("")
    L.append("| pair | batch | hist | face | dominant-hue circ |")
    L.append("|---|---|---|---|---|")
    for p in cross:
        L.append(f"| {p['a']} ↔ {p['b']} | {p['batch_a']}/{p['batch_b']} | {p['hist']} | "
                 f"{p['face']} | {p['hue_circ_deg']}° |")
    L.append("")
    L.append("| window | gen frames (hist/face) | garment sat frac | dominant hue | mask frac |")
    L.append("|---|---|---|---|---|")
    for n in names:
        g = rows[n]["gen"]
        gar = g["garment"] or {}
        L.append(f"| {n} | {g['n_hist_frames']}/{g['n_face_frames']} | "
                 f"{_r(gar.get('saturated_frac'))} | {gar.get('dominant_hue')} | {_r(g['mask_frac'])} |")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(res["summary"], ensure_ascii=False), flush=True)
    print(f"wrote {OUT_JSON} / {OUT_MD}")


def _r(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def _circ(ga, gb):
    if not ga or not gb or ga.get("dominant_hue") is None or gb.get("dominant_hue") is None:
        return None
    a, b = float(ga["dominant_hue"]), float(gb["dominant_hue"])
    a = a * 2.0 if a <= 180 else a       # both stored 0-180 (OpenCV)
    b = b * 2.0 if b <= 180 else b
    d = abs(a - b) % 360
    return round(min(d, 360 - d), 1)


if __name__ == "__main__":
    main()
