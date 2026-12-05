"""Early check on a w04 window before the tela render exists: does the GVHMR->guide
retarget reproduce the original clip's motion? Reuses the r04_w04_qc.py metric code,
so the numbers are directly comparable with the final report."""
import sys, pathlib, json, time
import numpy as np

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
sys.path.insert(0, str(RD / "r13" / "qc"))
import motion_qc as M          # noqa: E402
import r04_w04_qc as Q         # noqa: E402


def main():
    idx = sys.argv[1] if len(sys.argv) > 1 else "201"
    d = RD / "r14" / "windows" / "w04" / f"w{idx}"
    clip_p, guide_p = d / "clip.mp4", d / f"guide_shot{idx}_w04.mp4"
    for p in (clip_p, guide_p):
        if not p.exists():
            print(f"MISSING {p}")
            return 1
    lm_mp = M.make_landmarker()
    rng = np.random.default_rng(1234)
    t0 = time.time()
    C = M.load_clip(lm_mp[0], lm_mp[1], clip_p)
    DG = Q.load_clip_robust(lm_mp, guide_p, retry=True)
    print(f"clip {C['F']}f {C['W']}x{C['H']} det={C['det']:.2f} | guide {DG['F']}f {DG['W']}x{DG['H']} "
          f"det={DG['det']:.2f} (orig {DG['det_orig']:.2f}, +{DG['n_retry_recovered']} recovered)")
    pc = Q.pose_pair(C, DG, "clip vs guide", Q.UPPER_IDX, DG, rng, freeze=Q.GUIDE_HANDEDNESS_FROZEN)
    rh = Q.rhythm_pair(DG, C, rng)
    out = {"window": f"w{idx}", "pose_clip_vs_guide": pc, "rhythm_guide_vs_clip": rh,
           "clip_meta": {"frames": C["F"], "w": C["W"], "h": C["H"], "det": round(float(C["det"]), 3)},
           "guide_meta": {"frames": DG["F"], "w": DG["W"], "h": DG["H"], "det": round(float(DG["det"]), 3)}}
    p = RD / "r13" / "qc" / f"_p07" / f"probe_w{idx}_guide.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{time.time()-t0:.1f}s] -> {p}")
    print(json.dumps({"joint": pc["joint_err_torso_units"], "rigid": pc["joint_err_torso_units_rigid"]["median"],
                      "angle": pc["angle_err_deg"], "null": pc["null_block_median"],
                      "framing": pc["framing_component_torso"]}, ensure_ascii=False))
    print(json.dumps(rh, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
