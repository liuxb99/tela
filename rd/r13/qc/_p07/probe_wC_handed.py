"""Is w501's gen-vs-guide failure a handedness / framing artefact or a real mismatch?"""
import sys
import pathlib
import numpy as np

QC = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc")
sys.path.insert(0, str(QC))
import motion_qc as M          # noqa: E402
import r04_w04_qc as W         # noqa: E402

ROOT = pathlib.Path(r"D:\AI-Design\tela-native\rd\r14\windows\wC")


def pick(d, pat):
    return sorted(d.glob(pat))[0] if sorted(d.glob(pat)) else None


for win in ("w501",):
    d = ROOT / win
    gen_p = pick(d, "tela*.mp4")
    gd_p = pick(d, "guide*.mp4")
    clip_p = d / "clip.mp4"
    lm, mp = M.make_landmarker()
    G = W.load_clip_robust((lm, mp), gd_p, retry=True)
    T = W.load_clip_robust((lm, mp), gen_p, retry=False)
    C = M.load_clip(lm, mp, clip_p)
    print(win, "gen det", round(float(np.mean(T["det"])), 3),
          "guide det", round(float(np.mean(G["det"])), 3),
          "guide det_orig", round(float(np.mean(G.get("det_orig", G["det"]))), 3),
          "retry", G.get("n_retry_recovered"))
    Gsw = W.swapn(G)
    for name, GG in (("raw", G), ("swapped", Gsw)):
        e, _ = W.frame_joint_err(GG, T, W.UPPER_IDX)
        er = W.frame_joint_err_rigid(GG, T, W.UPPER_IDX)
        print(f"  gen vs guide {name}: n={int(np.isfinite(e).sum())} "
              f"med={np.nanmedian(e):.4f} med_rigid={np.nanmedian(er):.4f} "
              f"mean={np.nanmean(e):.4f}")
    for name, GG in (("raw", G), ("swapped", Gsw)):
        e, _ = W.frame_joint_err(GG, C, W.UPPER_IDX)
        print(f"  clip vs guide {name}: n={int(np.isfinite(e).sum())} med={np.nanmedian(e):.4f}")
    for sh in (-5, -2, 0, 2, 5):
        idx = np.clip(np.arange(len(T["ang"])) + sh, 0, len(T["ang"]) - 1)
        Ts = W.sel_frames(T, idx)
        e, _ = W.frame_joint_err(Gsw, Ts, W.UPPER_IDX)
        print(f"  shift {sh:+d}: med={np.nanmedian(e):.4f}")
