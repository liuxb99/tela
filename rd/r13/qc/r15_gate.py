"""R15 acceptance gate - one command, one JSON, per-window PASS/FAIL.

Gate definition (agreed with the lead, R15):
  G1  gen -> guide pose fidelity          PRIMARY evidence
        median joint error <= 0.25 torso units AND null z >= 2
        (block-shuffle 8 frames x 30, selection-aware for the left/right convention;
         same definition as the frozen R04 gate)
  G2  camera-compensated motion energy    NECESSARY, NOT SUFFICIENT
        gen vs clip, Pearson r >= 0.35 AND null z >= 2 (null recomputed here, every run)
  G3  diagnostics (NOT gated, reported for interpretation)
        root travel ratio gen/clip, costume tier, ankle visibility (footwork trust)

Explicitly NOT used as an R15 hard gate: clip-side pose / joint angle / root DTW / beat.
Reason: real pairings are indistinguishable from gen(i)-vs-clip(j) controls
(rigid 0.416 vs 0.423, ratio 0.983), because the reference footage is cinematic
(body fully in frame on ~24% of frames, cutaways, inverted aerial shots, camera motion).

Frame counts are never hard-coded: windows of 36/48/60/124 frames all work.

Usage:
  python r15_gate.py --tag wA
  python r15_gate.py --tag wA,wB,wC
  python r15_gate.py --dir r14/windows/w6 --tag-name w6
  python r15_gate.py --tag wA --win w301            # single window, debugging
  python r15_gate.py --tag wA --force-camera        # recompute camera model
  python r15_gate.py --tag wA --out-json r13/qc/r15_gate_wA.json

Output: r15_gate_<name>.json (default under rd/r13/qc/) + a console table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import motion_qc as M                      # noqa: E402
import r04_w04_qc as R                     # noqa: E402  (pose extraction, costume guard)
import r15_camera_compensate as C          # noqa: E402  (camera motion model + caches)
import r15_dance_sync as S                 # noqa: E402  (energy / root / feet)
from r04_rhythm_gate import scene_scores, merge_cuts   # noqa: E402

QC = M.QC

G1_MED = 0.25          # torso units
G1_Z = 2.0
G2_R = 0.35
G2_Z = 2.0
N_NULL = 30
SEED = 1234

GATE_NOTE = (
    "G1 is the primary evidence (gen vs guide, same world frame). G2 is necessary but NOT "
    "sufficient. G3 is diagnostic only. Clip-side pose/angle/root-DTW/beat are deliberately "
    "not gated: they do not separate real pairings from gen(i)-vs-clip(j) controls."
)


# --------------------------------------------------------------------------- helpers
def _f(x, nd=3):
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except Exception:
        return str(x)
    return f"{v:.{nd}f}" if np.isfinite(v) else "n/a"


def discover(tag=None, root=None, wins=None):
    """Window dicts with clip/guide/gen; *_v1.mp4 falls back only if nothing else exists."""
    roots = []
    if root:
        roots = [Path(root)]
    elif tag:
        roots = [M.RD / "r14" / "windows" / t for t in tag]
    else:
        roots = [M.RD / "r14" / "windows"]
    out = []
    for rt in roots:
        if not rt.is_dir():
            print(f"[warn] missing root {rt}", flush=True)
            continue
        for wdir in sorted(p for p in rt.iterdir() if p.is_dir()):
            if wins and wdir.name not in wins:
                continue
            clip = wdir / "clip.mp4"
            if not clip.is_file():
                continue
            g_all = sorted(wdir.glob("guide*.mp4"))
            t_all = sorted(wdir.glob("tela*.mp4"))
            guide = [p for p in g_all if not p.stem.endswith("_v1")] or g_all
            gen = [p for p in t_all if not p.stem.endswith("_v1")] or t_all
            out.append({"tag": rt.name, "win": wdir.name, "dir": wdir, "clip": clip,
                        "guide": guide[0] if guide else None,
                        "gen": gen[0] if gen else None})
    return out


def _camera_ready(w, lm, mp, force=False):
    """Make sure the per-role camera caches exist; returns (ok, info)."""
    info = {}
    for role in ("clip", "gen"):
        p = w.get(role)
        if p is None or not Path(p).is_file():
            info[role] = "missing video"
            continue
        npz = C.CACHE / f"{w['tag']}_{w['win']}_{role}.npz"
        if npz.is_file() and not force:
            info[role] = "cached"
            continue
        try:
            C.analyse(w, roles=(role,), force=force, lm=lm, mp=mp)
            info[role] = "computed"
        except Exception as exc:                     # keep the gate alive, report why
            info[role] = f"error: {exc}"
    return info


# --------------------------------------------------------------------------- per window
def gate_window(w, lm, mp, use_camera=True, force_camera=False):
    rng = np.random.default_rng(SEED)
    out = {"tag": w["tag"], "win": w["win"],
           "files": {"clip": str(w["clip"]) if w["clip"] else None,
                     "guide": str(w["guide"]) if w["guide"] else None,
                     "gen": str(w["gen"]) if w["gen"] else None},
           "g1": {"status": "missing"}, "g2": {"status": "missing"},
           "g3": {}, "verdicts": {}}
    t0 = time.time()

    # ---------------- G1: gen -> guide pose fidelity (primary)
    if w["gen"] is not None and w["guide"] is not None:
        try:
            cg = R.load_clip_robust((lm, mp), w["gen"], retry=False)
            cq = R.load_clip_robust((lm, mp), w["guide"], retry=True)
            pair = R.pose_pair(cg, cq, "gen_vs_guide", R.UPPER_IDX, cq, rng, freeze="auto")
            jd = pair["joint_err_torso_units"]
            nl = pair["null_block_median"]
            med = jd.get("median")
            z = (nl or {}).get("z")
            passed = (med is not None and np.isfinite(med) and med <= G1_MED
                      and z is not None and z >= G1_Z)
            out["g1"] = {"status": "ok", "median_torso": med, "p95_torso": jd.get("p95"),
                         "angle_median_deg": pair["angle_err_deg"].get("median"),
                         "null_median": (nl or {}).get("median"),
                         "null_z": z, "null_p": (nl or {}).get("p_perm"),
                         "handedness": pair.get("handedness"),
                         "n_frames": pair.get("n_frames"),
                         "frames_gen": cg.get("F"), "frames_guide": cq.get("F"),
                         "det_gen": cg.get("det"), "det_guide": cq.get("det"),
                         "pass": bool(passed),
                         "thresholds": {"median_torso_max": G1_MED, "null_z_min": G1_Z}}
        except Exception as exc:
            out["g1"] = {"status": f"error: {exc}", "pass": None}
    else:
        out["g1"] = {"status": "missing gen or guide", "pass": None}

    if use_camera:
        out["g2"]["camera"] = _camera_ready(w, lm, mp, force=force_camera)
        A = S.load_role(w["tag"], w["win"], "clip")
        B = S.load_role(w["tag"], w["win"], "gen")
        if A is not None and B is not None:
            out["frames"] = {"clip": A["F"], "gen": B["F"]}
            # ---------------- G2: camera-compensated motion energy (null recomputed here)
            en = S.energy_block(A, B, rng)
            st = en.get("stab", {})
            r = st.get("r")
            z = (st.get("null") or {}).get("z")
            passed = (r is not None and np.isfinite(r) and r >= G2_R
                      and z is not None and z >= G2_Z)
            out["g2"] = {"status": "ok", "metric": "camera-compensated motion energy",
                         "r": r, "lag_frames": st.get("lag"), "n": st.get("n"),
                         "null": st.get("null"), "null_z": z,
                         "screen_r": (en.get("screen") or {}).get("r"),
                         "body_r": (en.get("body") or {}).get("r"),
                         "pass": bool(passed),
                         "thresholds": {"r_min": G2_R, "null_z_min": G2_Z}}
            # ---------------- G3: diagnostics (never gated)
            try:
                q = A.get("q") or {}
                cuts = list(q.get("cuts") or [])
                if not cuts:
                    sc = scene_scores(w["clip"])
                    cuts, _ = merge_cuts(sc, C.CUT_SCENE_T)
                segs = S.seg_bounds(A["F"], cuts)
                root = S.root_block(A, B, segs, rng)
                feet = S.foot_block(A, B)
                out["g3"]["root"] = {
                    "clip_path_torso": root.get("clip_path_torso"),
                    "gen_path_torso": root.get("gen_path_torso"),
                    "travel_ratio_gen_over_clip": root.get("travel_ratio_gen_over_clip"),
                    "dtw_norm": root.get("dtw_norm"),
                    "n_usable_frames": root.get("n_usable_frames"),
                    "segments": len(segs),
                }
                fg = feet.get("aggregate", {})
                out["g3"]["footwork"] = {"ankle_coverage": fg.get("coverage"),
                                         "clip_step_events": fg.get("clip_step_events"),
                                         "gen_step_events": fg.get("gen_step_events")}
            except Exception as exc:
                out["g3"]["root_error"] = str(exc)
            try:
                F = int(B["F"])
                idxs = sorted(set(np.linspace(0, F - 1, 6).round().astype(int).tolist()))
                frames = R.read_frames(w["gen"], idxs)
                cb = R.costume_block(frames, B["lms"], B["W"], B["H"], idxs=idxs)
                out["g3"]["costume"] = {"tier": cb.get("tier"), "pass": cb.get("pass"),
                                        "waist_red_median": cb.get("waist_red_median"),
                                        "waist_skin_median": cb.get("waist_skin_median"),
                                        "waist_red_min_frame": cb.get("waist_red_min_frame"),
                                        "waist_skin_p75": cb.get("waist_skin_p75"),
                                        "n_valid_frames": cb.get("n_valid_frames"),
                                        "invalid_frames": cb.get("invalid_frames")}
            except Exception as exc:
                out["g3"]["costume_error"] = str(exc)
        else:
            out["g2"] = {"status": "missing camera cache", "pass": None}

    g1p, g2p = out["g1"].get("pass"), out["g2"].get("pass")
    ok = bool(g1p) and bool(g2p)
    out["verdicts"] = {
        "g1": "PASS" if g1p else ("FAIL" if g1p is False else "INCONCLUSIVE"),
        "g2": "PASS" if g2p else ("FAIL" if g2p is False else "INCONCLUSIVE"),
        "g3": "diagnostic only",
        "overall": "PASS" if ok else "FAIL",
        "note": GATE_NOTE,
    }
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="R15 acceptance gate (G1 gen->guide pose, G2 camera-compensated motion energy, "
                    "G3 diagnostics). Frame counts are read from the files, never hard-coded.",
        epilog="Example: python r15_gate.py --tag wA,wB,wC --out-json r13/qc/r15_gate_all.json")
    ap.add_argument("--tag", default=None,
                    help="batch tag(s) under rd/r14/windows, comma separated (wA | wA,wB,wC | w6)")
    ap.add_argument("--dir", default=None,
                    help="explicit window root dir (overrides --tag), e.g. rd/r14/windows/w6")
    ap.add_argument("--tag-name", default=None,
                    help="name used for the cache/key/JSON when --dir is given (default: dir name)")
    ap.add_argument("--win", default=None, help="only these window dirs (comma separated)")
    ap.add_argument("--out-json", default=None, help="output JSON (default r13/qc/r15_gate_<name>.json)")
    ap.add_argument("--no-camera", action="store_true",
                    help="skip G2 (pose-only smoke test); G2 becomes INCONCLUSIVE")
    ap.add_argument("--force-camera", action="store_true",
                    help="recompute the per-role camera model even if a cache exists")
    ap.add_argument("--quiet", action="store_true", help="only the summary table")
    a = ap.parse_args(argv)

    tags = [t.strip() for t in a.tag.split(",") if t.strip()] if a.tag else None
    wins = [x.strip() for x in a.win.split(",") if x.strip()] if a.win else None
    ws = discover(tags, a.dir, wins)
    if not ws:
        print("[error] no windows found (need clip.mp4)", flush=True)
        return 2
    name = a.tag_name or (Path(a.dir).name if a.dir else ("_".join(tags) if tags else "all"))
    out_json = Path(a.out_json) if a.out_json else QC / f"r15_gate_{name}.json"

    lm, mp = M.make_landmarker()
    payload = {"gate": {"version": "R15-G1G2G3",
                        "G1": {"metric": "gen->guide pose median joint error (torso units)",
                               "median_max": G1_MED, "null_z_min": G1_Z, "role": "primary"},
                        "G2": {"metric": "camera-compensated motion energy gen vs clip",
                               "r_min": G2_R, "null_z_min": G2_Z, "role": "necessary, not sufficient"},
                        "G3": {"metrics": ["root travel ratio gen/clip", "costume tier",
                                           "ankle coverage"], "role": "diagnostic only"},
                        "not_gated": ["clip-side pose", "clip-side joint angle",
                                      "root DTW", "beat onset match"],
                        "not_gated_reason": ("real pairings are not separable from "
                                             "gen(i)-vs-clip(j) controls; see R15_SYNC.md")},
               "nulls": {"scheme": "8-frame block shuffle x30 on the compared series",
                         "seed": SEED, "replicates": N_NULL},
               "windows": []}

    print(f"[r15_gate] {len(ws)} window(s), name={name}", flush=True)
    for w in ws:
        if not a.quiet:
            print(f"[gate] {w['tag']}/{w['win']} ...", flush=True)
        res = gate_window(w, lm, mp, use_camera=not a.no_camera,
                          force_camera=a.force_camera)
        payload["windows"].append(res)
        v = res["verdicts"]
        g1, g2 = res["g1"], res["g2"]
        print(f"  {res['tag']}/{res['win']:<6} frames={res.get('frames', {}).get('gen', '?')} "
              f"G1 {v['g1']:<12} med={_f(g1.get('median_torso'))} z={_f(g1.get('null_z'), 2)} | "
              f"G2 {v['g2']:<12} r={_f(g2.get('r'))} z={_f(g2.get('null_z'), 2)} | "
              f"G3 root={_f((res.get('g3', {}).get('root') or {}).get('travel_ratio_gen_over_clip'))} "
              f"costume={(res.get('g3', {}).get('costume') or {}).get('tier')} "
              f"| overall {v['overall']}", flush=True)

    n_g1 = sum(1 for r in payload["windows"] if r["verdicts"]["g1"] == "PASS")
    n_g2 = sum(1 for r in payload["windows"] if r["verdicts"]["g2"] == "PASS")
    n_ok = sum(1 for r in payload["windows"] if r["verdicts"]["overall"] == "PASS")
    payload["summary"] = {"n_windows": len(payload["windows"]),
                          "g1_pass": n_g1, "g2_pass": n_g2, "overall_pass": n_ok,
                          "verdict": "PASS" if n_ok == len(payload["windows"]) else "FAIL"}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"[r15_gate] G1 {n_g1}/{len(payload['windows'])} PASS, "
          f"G2 {n_g2}/{len(payload['windows'])} PASS, "
          f"overall {n_ok}/{len(payload['windows'])} -> {payload['summary']['verdict']}", flush=True)
    print(f"[json] {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
