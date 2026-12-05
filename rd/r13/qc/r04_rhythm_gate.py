"""Rhythm gate v3 — cut-free segment correlation across the render / guide / clip chain.

Why: a 5.1667 s window can contain hard cuts (camera / performer / framing changes). On such
a window a whole-window energy correlation is meaningless, because the original footage switches
subject at the cut while the guide stays one continuous mannequin. This script therefore

  1. detects cuts inside each window from the clip itself (ffmpeg `scene` score per frame,
     local maxima above 0.25, detections closer than 6 frames merge; 0.20 and 0.30 are reported
     as a sensitivity check — the grey-histogram detector used by `r03_window_scan.py` proved
     blind on this red/dark footage: max L1/2 was 0.34 against a 0.45 threshold),
  2. splits the window into cut-free segments (>= 0.6 s = 15 frames), detrends each energy
     envelope inside the segment (linear fit removed) and correlates only inside segments,
     reporting the length-weighted mean r plus n_seg / longest segment,
  3. measures the *cut response*: for every cut, the mean energy 6 frames before vs 6 frames
     after, for gen and for clip, and how well the two jumps agree (this is the correct question:
     "does the render reproduce the amplitude change at the cut?").

Gate (applied per window, and summarised for the batch):
  R1  gen->clip cut-free weighted r / guide->clip cut-free weighted r >= 0.80   (renderer does
      not lose the rhythm it was given)
  R2  gen<->guide cut-free weighted r >= 0.50                                    (renderer follows
      its own condition)
Absolute gen->clip r >= 0.5 on cut-free segments is reported as an auxiliary reading.

Output: r04_<tag>_rhythm_gate.{json,md,png}
"""
import json
import pathlib
import re
import subprocess
import sys
import time

import cv2
import numpy as np

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
QC = RD / "r13" / "qc"
sys.path.insert(0, str(QC))
import motion_qc as M  # noqa: E402

DEFAULT_ROOT = RD / "r14" / "windows" / "wA"
FPS = 24
FFMPEG = r"C:\msys64\ucrt64\bin\ffmpeg.exe"
CUT_SCENE_T = 0.25         # ffmpeg scene score; 0.20/0.30 also reported for sensitivity
CUT_MERGE = 6              # detections within 6 frames collapse to one cut
MIN_SEG = 15               # 0.6 s
CUT_RESP = 6               # frames each side of a cut
R1_MIN = 0.80
R2_MIN = 0.50
ABS_R = 0.50


def _arg(name, default=None):
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def pick(dirpath, pattern):
    hits = sorted(dirpath.glob(pattern))
    hits = [p for p in hits if not p.stem.endswith("_v1")] or hits
    return hits[0] if hits else None


def scene_scores(path):
    """ffmpeg scene score per frame (0..1). Falls back to an empty list if ffmpeg is missing."""
    vf = "select='gte(scene,0)',metadata=print:file=-"
    try:
        p = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-vf", vf, "-an",
                            "-f", "null", "-"], capture_output=True, text=True,
                           encoding="utf-8", errors="ignore", timeout=180)
    except Exception as exc:
        print(f"[warn] ffmpeg scene detection failed: {exc}", flush=True)
        return np.zeros(0)
    return np.asarray([float(m) for m in re.findall(r"lavfi\.scene_score=([0-9.]+)", p.stdout)])


def merge_cuts(scores, thr, gap=CUT_MERGE, local=2):
    """local maxima of the scene score above `thr`; neighbours within `gap` frames merge."""
    s = np.asarray(scores, float)
    out = []
    for i in range(len(s)):
        if s[i] < thr:
            continue
        lo, hi = max(0, i - local), min(len(s), i + local + 1)
        if s[i] < s[lo:hi].max():
            continue
        if out and i - out[-1] <= gap:
            continue
        out.append(int(i))
    return out, [round(float(s[f]), 3) for f in out]


def segments(n, cuts):
    bounds = [0] + [c for c in cuts if 0 < c < n] + [n]
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a >= MIN_SEG:
            segs.append((int(a), int(b)))
    return segs


def detrend(x):
    x = np.asarray(x, float)
    if x.size < 3:
        return x - x.mean()
    t = np.arange(x.size, dtype=float)
    A = np.vstack([t, np.ones_like(t)]).T
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return x - A @ coef


def pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 5 or a.std() < 1e-9 or b.std() < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def seg_corr(x, y, segs, do_detrend=True):
    """length-weighted mean of the per-segment Pearson r (optionally detrended)."""
    rows, num, den = [], 0.0, 0.0
    for a, b in segs:
        xa, ya = x[a:b], y[a:b]
        r = pearson(detrend(xa) if do_detrend else xa,
                    detrend(ya) if do_detrend else ya)
        rows.append({"frames": [a, b - 1], "t0": round(a / FPS, 3),
                     "t1": round(b / FPS, 3), "n": b - a, "r": None if r is None else round(r, 4)})
        if r is not None:
            num += r * (b - a)
            den += (b - a)
    w = (num / den) if den else None
    return (None if w is None else round(w, 4)), rows


def zscore(x):
    x = np.asarray(x, float)
    s = np.nanstd(x)
    return (x - np.nanmean(x)) / s if s > 1e-9 else np.zeros_like(x)


def ang_energy(clip):
    """camera-translation-invariant motion energy: mean |frame-to-frame change| of joint angles."""
    ang = np.asarray(clip["ang"], float)
    ok = np.asarray(clip["aok"], bool)
    n = ang.shape[0]
    cols = np.nonzero(ok.mean(axis=0) >= 0.5)[0]
    if cols.size == 0:
        return np.zeros(n)
    P = ang[:, cols].astype(float)
    sd = np.nanstd(P, axis=0)
    sd[sd < 1e-9] = 1.0
    P = (P - np.nanmean(P, axis=0)) / sd
    d = np.abs(np.diff(P, axis=0))
    return np.concatenate([[0.0], np.nanmean(d, axis=1)])


def block_shuffle(x, rng, blk=8):
    """shuffle contiguous blocks (keeps local motion texture, destroys frame-to-frame pairing)."""
    x = np.asarray(x, float)
    nb = max(1, x.size // blk)
    idx = np.arange(nb)
    rng.shuffle(idx)
    out = np.concatenate([x[i * blk:(i + 1) * blk] for i in idx])
    if out.size < x.size:
        out = np.concatenate([out, x[out.size:]])
    return out


def seg_corr_null(x, y, segs, n=30, seed=1234):
    """block-shuffled null for the cut-free weighted r (higher-is-better statistic)."""
    rng = np.random.default_rng(seed)
    real, _ = seg_corr(x, y, segs)
    if real is None:
        return {"real": None}
    vals = []
    for _ in range(n):
        r, _ = seg_corr(x, block_shuffle(y, rng), segs)
        if r is not None:
            vals.append(r)
    if not vals:
        return {"real": real, "n": 0}
    mu, sd = float(np.mean(vals)), float(np.std(vals))
    return {"real": real, "n": len(vals), "mean": round(mu, 4), "std": round(sd, 4),
            "p95": round(float(np.percentile(vals, 95)), 4),
            "z": (round((real - mu) / sd, 2) if sd > 1e-9 else None),
            "p_perm": round(float(np.mean(np.asarray(vals) >= real)), 4)}


def cut_response(gen_e, clip_e, cuts):
    """mean energy jump across each cut; both envelopes are z-scored over the window first."""
    g = zscore(gen_e)
    c = zscore(clip_e)
    rows = []
    for f in cuts:
        a0, a1 = max(0, f - CUT_RESP), f
        b0, b1 = f, min(len(g), f + CUT_RESP)
        if a1 - a0 < 3 or b1 - b0 < 3:
            continue
        dg = float(np.nanmean(g[b0:b1]) - np.nanmean(g[a0:a1]))
        dc = float(np.nanmean(c[b0:b1]) - np.nanmean(c[a0:a1]))
        rows.append({"frame": int(f), "t": round(f / FPS, 3),
                     "gen_delta": round(dg, 3), "clip_delta": round(dc, 3),
                     "same_sign": bool(np.sign(dg) == np.sign(dc))})
    if not rows:
        return {"n": 0, "r": None, "sign_match": None, "rows": []}
    dg = [r["gen_delta"] for r in rows]
    dc = [r["clip_delta"] for r in rows]
    rr = pearson(dg, dc) if len(rows) >= 3 else None
    return {"n": len(rows), "r": (round(float(rr), 4) if rr is not None and np.isfinite(rr) else None),
            "sign_match": round(float(np.mean([r["same_sign"] for r in rows])), 3),
            "mean_abs_err": round(float(np.mean([abs(r["gen_delta"] - r["clip_delta"])
                                                 for r in rows])), 3),
            "rows": rows}


def main():
    root = pathlib.Path(_arg("--dir", str(DEFAULT_ROOT)))
    tag = _arg("--tag", root.name)
    out_json = QC / f"r04_{tag}_rhythm_gate.json"
    out_md = QC / f"r04_{tag}_rhythm_gate.md"
    out_png = QC / f"r04_{tag}_rhythm_gate.png"
    lm, mp = M.make_landmarker()
    res = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "root": str(root), "fps": FPS,
           "cut_detector": {"source": "ffmpeg scene score (select filter metadata)",
                            "threshold": CUT_SCENE_T,
                            "sensitivity_thresholds": [0.20, 0.25, 0.30],
                            "merge_gap": CUT_MERGE, "min_segment_frames": MIN_SEG,
                            "cut_response_frames": CUT_RESP},
           "gate": {"R1_gen_vs_clip_over_guide_vs_clip": R1_MIN,
                    "R2_gen_vs_guide": R2_MIN, "abs_r_aux": ABS_R},
           "windows": {}}

    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        gen_p, gd_p, clip_p = pick(d, "tela*.mp4"), pick(d, "guide*.mp4"), d / "clip.mp4"
        if gen_p is None or not clip_p.is_file():
            continue
        scene = scene_scores(clip_p)
        n_frames = int(scene.size)
        cuts, cut_vals = merge_cuts(scene, CUT_SCENE_T)
        cut_sens = {f"{t:.2f}": len(merge_cuts(scene, t)[0]) for t in (0.20, 0.25, 0.30)}
        gen = M.load_clip(lm, mp, gen_p)
        cli = M.load_clip(lm, mp, clip_p)
        gui = M.load_clip(lm, mp, gd_p) if gd_p is not None else None
        n = min(len(gen["env"]), len(cli["env"]), n_frames)
        ge = np.asarray(gen["env"][:n], float)
        ce = np.asarray(cli["env"][:n], float)
        ue = (np.asarray(gui["env"][:n], float)
              if gui is not None and len(gui["env"]) >= n else None)
        segs = segments(n, cuts)

        e = {"gen": str(gen_p), "guide": str(gd_p) if gd_p else None, "clip": str(clip_p),
             "frames": n, "n_segments": len(segs),
             "longest_segment_frames": max([b - a for a, b in segs], default=0),
             "cuts": cuts, "cut_scores": cut_vals,
             "cut_sensitivity_n": cut_sens,
             "cut_frames": len(cuts),
             "cut_per_s": round(len(cuts) / (n / FPS), 2) if n else None,
             "full_window": {}, "cut_free": {}}

        # ---- full-window (legacy) for reference
        e["full_window"] = {
            "gen_vs_clip": round(pearson(ge, ce), 4) if pearson(ge, ce) is not None else None,
            "gen_vs_guide": (round(pearson(ge, ue), 4)
                             if ue is not None and pearson(ge, ue) is not None else None),
            "guide_vs_clip": (round(pearson(ue, ce), 4)
                              if ue is not None and pearson(ue, ce) is not None else None),
        }

        # ---- cut-free segments
        r_gc, rows_gc = seg_corr(ge, ce, segs)
        r_gg, rows_gg = seg_corr(ge, ue, segs) if ue is not None else (None, [])
        r_uc, rows_uc = seg_corr(ue, ce, segs) if ue is not None else (None, [])
        raw_gc, _ = seg_corr(ge, ce, segs, do_detrend=False)
        raw_gg, _ = seg_corr(ge, ue, segs, do_detrend=False) if ue is not None else (None, [])
        raw_uc, _ = seg_corr(ue, ce, segs, do_detrend=False) if ue is not None else (None, [])
        e["cut_free"] = {
            "gen_vs_clip": r_gc, "gen_vs_guide": r_gg, "guide_vs_clip": r_uc,
            "gen_vs_clip_no_detrend": raw_gc,
            "gen_vs_guide_no_detrend": raw_gg,
            "guide_vs_clip_no_detrend": raw_uc,
            "segments": rows_gc, "segments_gen_guide": rows_gg,
            "weighted_by_frames": True,
        }

        cr = cut_response(ge, ce, cuts)
        e["cut_response"] = cr
        e["null"] = {
            "gen_vs_clip": seg_corr_null(ge, ce, segs),
            "gen_vs_guide": seg_corr_null(ge, ue, segs) if ue is not None else None,
        }
        # camera-invariant cross-check: joint-angle change energy instead of pose-position energy
        a_gen, a_cli = ang_energy(gen)[:n], ang_energy(cli)[:n]
        a_gui = ang_energy(gui)[:n] if gui is not None else None
        e["angle_energy"] = {
            "gen_vs_clip": seg_corr(a_gen, a_cli, segs)[0],
            "gen_vs_guide": seg_corr(a_gen, a_gui, segs)[0] if a_gui is not None else None,
            "guide_vs_clip": (seg_corr(a_gui, a_cli, segs)[0] if a_gui is not None else None),
            "full_window_gen_vs_clip": pearson(a_gen, a_cli),
            "null_gen_vs_clip": seg_corr_null(a_gen, a_cli, segs),
        }

        # ---- gate
        ratio = (round(r_gc / r_uc, 3) if (r_gc is not None and r_uc not in (None, 0)
                                           and r_uc > 0.05) else None)
        r1 = bool(ratio is not None and ratio >= R1_MIN)
        r2 = bool(r_gg is not None and r_gg >= R2_MIN)
        e["gate"] = {"ratio_gen_clip_over_guide_clip": ratio,
                     "R1_ratio_ge_0.80": "PASS" if r1 else ("FAIL" if ratio is not None
                                                           else "INCONCLUSIVE"),
                     "R2_gen_guide_ge_0.50": ("PASS" if r2 else
                                              ("FAIL" if r_gg is not None else "INCONCLUSIVE")),
                     "aux_abs_gen_clip_ge_0.50": ("PASS" if (r_gc is not None
                                                             and r_gc >= ABS_R) else "FAIL"),
                     "verdict": ("PASS" if (r1 and r2) else
                                 ("FAIL" if (ratio is not None and r_gg is not None)
                                  else "INCONCLUSIVE"))}
        res["windows"][d.name] = e
        print(f"[{d.name}] cuts={cuts} segs={len(segs)} longest={e['longest_segment_frames']} "
              f"cf gen/clip={r_gc} gen/guide={r_gg} guide/clip={r_uc} "
              f"ratio={ratio} gate={e['gate']['verdict']} cutresp_r={cr['r']} "
              f"sign={cr['sign_match']}", flush=True)

    res["batch_gate"] = {
        "windows_pass": sum(1 for w in res["windows"].values()
                            if w["gate"]["verdict"] == "PASS"),
        "windows_fail": sum(1 for w in res["windows"].values()
                            if w["gate"]["verdict"] == "FAIL"),
        "windows_inconclusive": sum(1 for w in res["windows"].values()
                                    if w["gate"]["verdict"] == "INCONCLUSIVE"),
    }
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# Rhythm gate v3 — cut-free segment correlation", "",
         f"- root `{root}`；fps {FPS}；切點偵測＝ffmpeg scene score 逐幀，門檻 {CUT_SCENE_T}"
         f"（局部極大、±2 幀內取最大、相鄰 {CUT_MERGE} 幀內合併）；敏感度門檻 0.20/0.25/0.30 見 JSON"
         "（灰階直方圖偵測器對此紅暗素材失效：最大值僅 0.34 < 0.45 門檻）",
         f"- 只保留 ≥{MIN_SEG} 幀（{MIN_SEG / FPS:.2f}s）的子段；段內能量先去線性趨勢再算 Pearson；"
         "跨窗 r 以「子段長度加權」平均",
         f"- 切點響應：切點前後各 {CUT_RESP} 幀的能量差（兩條包絡都先整窗 z-score）", "",
         "| 窗 | cuts | 子段數 | 最長子段 | 全窗 r gen/clip | cut-free r gen/clip | "
         "cut-free r gen/guide | cut-free r guide/clip | cut-free 不去趨勢 gen/clip | "
         "null z (gen/clip) | 比值 | 絕對 r | 角能量 r gen/clip | 切點響應 r | 切點同號比例 | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, w in res["windows"].items():
        fw, cf, g = w["full_window"], w["cut_free"], w["gate"]
        cr = w["cut_response"]
        nl = (w.get("null") or {}).get("gen_vs_clip") or {}
        ae = w.get("angle_energy") or {}
        L.append(f"| {k} | {w['cut_frames']} | {w['n_segments']} | "
                 f"{w['longest_segment_frames']}f ({w['longest_segment_frames'] / FPS:.2f}s) | "
                 f"{fw['gen_vs_clip']} | **{cf['gen_vs_clip']}** | **{cf['gen_vs_guide']}** | "
                 f"{cf['guide_vs_clip']} | {cf['gen_vs_clip_no_detrend']} | "
                 f"{nl.get('z')} (null {nl.get('mean')}±{nl.get('std')}) | "
                 f"{g['ratio_gen_clip_over_guide_clip']} | "
                 f"{g['aux_abs_gen_clip_ge_0.50']} | {ae.get('gen_vs_clip')} | {cr['r']} | "
                 f"{cr['sign_match']} | {g['verdict']} |")
    L += ["", f"批次：PASS {res['batch_gate']['windows_pass']} / FAIL "
              f"{res['batch_gate']['windows_fail']} / INCONCLUSIVE "
              f"{res['batch_gate']['windows_inconclusive']}", ""]
    L += ["## 判讀規則", "",
          f"- **R1** cut-free `gen→clip` ÷ cut-free `guide→clip` ≥ {R1_MIN}：渲染端沒有把拿到的節奏衰減掉",
          f"- **R2** cut-free `gen↔guide` ≥ {R2_MIN}：渲染端確實跟住它的條件",
          f"- 輔助：cut-free `gen→clip` ≥ {ABS_R}（絕對值；上游 guide↔clip 若低於此數，這個數不可達）",
          "- 切點響應 r：每個切點前後 6 幀的能量跳變，gen 與 clip 的跳變是否同向、幅度是否接近；"
          "r 高＝渲染也跟著原片在切點處換力道，sign_match 高＝至少方向一致", ""]
    for k, w in res["windows"].items():
        L.append(f"### {k} 子段明細")
        L.append("")
        L.append("| frames | t (s) | n | r gen/clip | r gen/guide |")
        L.append("|---|---|---|---|---|")
        for a, b, ra, rb in zip(w["cut_free"]["segments"], w["cut_free"]["segments_gen_guide"],
                                [s["r"] for s in w["cut_free"]["segments"]],
                                [s["r"] for s in w["cut_free"]["segments_gen_guide"]]):
            L.append(f"| {a['frames'][0]}–{a['frames'][1]} | {a['t0']}–{a['t1']} | {a['n']} | "
                     f"{ra} | {rb} |")
        L.append("")
    out_md.write_text("\n".join(L), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tags = list(res["windows"].keys())
        fig, axes = plt.subplots(len(tags), 1, figsize=(13, 3.3 * max(1, len(tags))), dpi=110)
        if len(tags) == 1:
            axes = [axes]
        for ax, k in zip(axes, tags):
            w = res["windows"][k]
            gen = M.load_clip(lm, mp, pathlib.Path(w["gen"]))
            cli = M.load_clip(lm, mp, pathlib.Path(w["clip"]))
            n = min(len(gen["env"]), len(cli["env"]))
            t = np.arange(n) / FPS
            ax.plot(t, zscore(cli["env"][:n]), color="tab:blue", lw=1.2, label="clip energy")
            ax.plot(t, zscore(gen["env"][:n]), color="tab:red", lw=1.2, label="render energy")
            for c in w["cuts"]:
                ax.axvline(c / FPS, color="k", ls="--", lw=1.0, alpha=0.7)
            for a, b in [(s["frames"][0], s["frames"][1] + 1) for s in w["cut_free"]["segments"]]:
                ax.axvspan(a / FPS, b / FPS, color="tab:green", alpha=0.07)
            ax.set_title(f"{k}: cuts={w['cut_frames']} segs={w['n_segments']} "
                         f"cut-free r(gen,clip)={w['cut_free']['gen_vs_clip']} "
                         f"r(gen,guide)={w['cut_free']['gen_vs_guide']} "
                         f"gate={w['gate']['verdict']}")
            ax.legend(loc="lower right", fontsize=8)
            ax.set_xlabel("t (s)")
        fig.tight_layout()
        fig.savefig(out_png)
        print(f"[png] {out_png}", flush=True)
    except Exception as exc:
        print(f"[warn] figure failed: {exc}", flush=True)

    print(f"[json] {out_json}\n[md] {out_md}", flush=True)


if __name__ == "__main__":
    main()
