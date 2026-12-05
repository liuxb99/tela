"""Segmented motion-energy diagnostic for the wA windows (CPU only).

Question it answers: the overall gen-vs-clip rhythm correlation fails, and the cause is
believed to be the motion cleaner interpolating 28-54 % of the frames (which flattens the
energy envelope). This script localises the loss in time:

  * pose-energy envelope of the render and of the clip (same definition as the QC harness,
    `motion_qc.pose_energy`: mean absolute frame-to-frame change of the torso-normalised
    joint features, each column z-scored over the clip),
  * Pearson r inside each 1 s block (24 frames @ 24 fps) and inside a 12-frame sliding step,
  * the same r recomputed with the cleaner-interpolated frames removed, so we can separate
    "the cleaner ate the motion" from "the render never had it",
  * the cleaner bad runs (`runs_final` of motion_clean_report.json) mapped onto the same
    timeline, so every low-r block can be attributed to a run.

Output: r04_wA_rhythm_diag.json + r04_wA_rhythm_diag.md + r04_wA_rhythm_diag.png
"""
import json
import pathlib
import sys

import numpy as np

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
QC = RD / "r13" / "qc"
sys.path.insert(0, str(QC))
import motion_qc as M  # noqa: E402

DEFAULT_ROOT = RD / "r14" / "windows" / "wA"
FRAMES_PER_SEC = 24
LOW_R = 0.30


def pick(dirpath, pattern):
    hits = sorted(dirpath.glob(pattern))
    hits = [p for p in hits if not p.stem.endswith("_v1")] or hits
    return hits[0] if hits else None


def cleaner_runs(dirpath):
    p = dirpath / "motion_clean_report.json"
    if not p.is_file():
        return [], None
    rep = json.loads(p.read_text(encoding="utf-8"))
    runs = rep.get("runs_final") or rep.get("bad_runs") or rep.get("yaw_runs") or []
    return [list(map(int, r)) for r in runs], rep


def interp_mask(n, runs):
    m = np.zeros(n, bool)
    for a, b in runs:
        m[max(0, a):min(n, b + 1)] = True
    return m


def pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 6 or a.std() < 1e-9 or b.std() < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def blocks(n, size, step):
    out = []
    for s in range(0, max(1, n - size + 1), step):
        e = min(n, s + size)
        out.append((s, e))
    if out and out[-1][1] < n:                     # keep the tail
        out.append((max(0, n - size), n))
    return out


def _arg(name, default=None):
    """tiny CLI: --name value / --name=value"""
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def main():
    root = pathlib.Path(_arg("--dir", str(DEFAULT_ROOT)))
    tag = _arg("--tag", root.name)
    out_json = QC / f"r04_{tag}_rhythm_diag.json"
    out_md = QC / f"r04_{tag}_rhythm_diag.md"
    out_png = QC / f"r04_{tag}_rhythm_diag.png"
    lm, mp = M.make_landmarker()
    res = {"generated_at": None, "root": str(root), "fps": M.FPS,
           "low_r_threshold": LOW_R, "windows": {}}

    import time
    res["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        clip_p, gen_p = d / "clip.mp4", pick(d, "tela*.mp4")
        if not clip_p.is_file() or gen_p is None:
            continue
        gen = M.load_clip(lm, mp, gen_p)
        cli = M.load_clip(lm, mp, clip_p)
        gd_p = pick(d, "guide*.mp4")
        gui = M.load_clip(lm, mp, gd_p) if gd_p is not None else None
        n = min(len(gen["env"]), len(cli["env"]))
        ge = np.asarray(gen["env"][:n], float)
        ce = np.asarray(cli["env"][:n], float)
        ue = (np.asarray(gui["env"][:n], float) if gui is not None
              and len(gui["env"]) >= n else None)
        runs, rep = cleaner_runs(d)
        imask = interp_mask(n, runs)
        keep = ~imask

        entry = {
            "gen": str(gen_p), "clip": str(clip_p), "guide": str(gd_p) if gd_p else None,
            "frames": n,
            "gen_det": round(float(gen["det"]), 3), "clip_det": round(float(cli["det"]), 3),
            "guide_det": round(float(gui["det"]), 3) if gui is not None else None,
            "cleaner_runs": runs,
            "cleaner_bad_frac": (round(len(np.nonzero(imask)[0]) / n, 4) if n else None),
            "r_all": round(pearson(ge, ce), 4) if pearson(ge, ce) is not None else None,
            "r_non_interp": (round(pearson(ge[keep], ce[keep]), 4)
                             if keep.sum() >= 8 else None),
            "n_non_interp": int(keep.sum()),
            "r_gen_guide": (round(pearson(ge, ue), 4)
                            if ue is not None and pearson(ge, ue) is not None else None),
            "r_guide_clip": (round(pearson(ue, ce), 4)
                             if ue is not None and pearson(ue, ce) is not None else None),
            "energy_ratio": (round(float(np.nanmean(ge) / max(1e-9, np.nanmean(ce))), 3)
                             if np.nanmean(ce) > 0 else None),
            "one_sec": [], "sliding": [],
        }

        for s, e in blocks(n, FRAMES_PER_SEC, FRAMES_PER_SEC):
            k = keep[s:e]
            entry["one_sec"].append({
                "t0": round(s / M.FPS, 3), "t1": round(e / M.FPS, 3),
                "frames": [s, e - 1],
                "r": (round(pearson(ge[s:e], ce[s:e]), 4)
                      if pearson(ge[s:e], ce[s:e]) is not None else None),
                "r_non_interp": (round(pearson(ge[s:e][k], ce[s:e][k]), 4)
                                 if k.sum() >= 8 else None),
                "r_gen_guide": (round(pearson(ge[s:e], ue[s:e]), 4)
                                if ue is not None and pearson(ge[s:e], ue[s:e]) is not None
                                else None),
                "interp_frac": round(float(1.0 - k.mean()), 3),
                "gen_energy": round(float(np.nanmean(ge[s:e])), 4),
                "clip_energy": round(float(np.nanmean(ce[s:e])), 4),
                "low": bool((pearson(ge[s:e], ce[s:e]) or 0.0) < LOW_R),
            })
            for a, b in blocks(e - s, 12, 6):
                aa, bb = s + a, s + b
                kk = keep[aa:bb]
                entry["sliding"].append({
                    "t": round(aa / M.FPS, 3),
                    "r": (round(pearson(ge[aa:bb], ce[aa:bb]), 4)
                          if pearson(ge[aa:bb], ce[aa:bb]) is not None else None),
                    "interp_frac": round(float(1.0 - kk.mean()), 3),
                })

        lows = [w for w in entry["one_sec"] if w["low"]]
        entry["n_low_blocks"] = len(lows)
        entry["low_blocks"] = [{"t": w["t0"], "r": w["r"], "interp_frac": w["interp_frac"]}
                               for w in lows]
        # how much of the low-r time is inside a cleaner run?
        low_frames = np.zeros(n, bool)
        for w in lows:
            a, b = w["frames"]
            low_frames[a:b + 1] = True
        entry["low_r_frames"] = int(low_frames.sum())
        entry["low_r_frames_in_cleaner"] = int((low_frames & imask).sum())
        entry["low_r_cleaner_share"] = (round(float((low_frames & imask).sum()
                                                    / max(1, low_frames.sum())), 3)
                                        if low_frames.any() else None)
        res["windows"][d.name] = entry
        print(f"[{d.name}] n={n} r_all={entry['r_all']} r_non_interp={entry['r_non_interp']} "
              f"low_blocks={entry['n_low_blocks']} cleaner={entry['cleaner_bad_frac']}", flush=True)

    QC.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- markdown
    L = ["# wA 分段動作能量診斷（gen vs clip）", "",
         f"- 資料：`{root}`；fps {M.FPS}；能量定義與 QC harness 相同"
         "（`motion_qc.pose_energy`：torso 正規化關節特徵的逐幀差分絕對值平均，各欄整段 z-score）",
         f"- 1 秒窗 = 24 幀、不重疊；另做 12 幀/步長 6 的滑動窗；低相關門檻 r < {LOW_R}",
         "- `r_non_interp` = 去掉 motion cleaner 插值幀後重算（n>=8 才算），"
         "用來分辨「能量是被 cleaner 抹掉」還是「渲染本來就沒有」", ""]
    for tag, e in res["windows"].items():
        L += [f"## {tag}", "",
              f"- frames {e['frames']}、gen det {e['gen_det']}、guide det {e['guide_det']}、"
              f"clip det {e['clip_det']}",
              f"- 全片 r = **{e['r_all']}**；去插值幀 r = **{e['r_non_interp']}** "
              f"（可用 {e['n_non_interp']} 幀）",
              f"- **gen vs guide r = {e['r_gen_guide']}**、guide vs clip r = {e['r_guide_clip']}"
              "（前者測「渲染是否跟上條件」，後者測「條件是否跟上原片」）",
              f"- 能量比 gen/clip = {e['energy_ratio']}",
              f"- cleaner 插值 {e['cleaner_bad_frac']}、runs {e['cleaner_runs']}",
              f"- 低相關 1s 窗 {e['n_low_blocks']} 個；低相關時間落在 cleaner run 的比例 "
              f"**{e['low_r_cleaner_share']}**（{e['low_r_frames_in_cleaner']}/{e['low_r_frames']} 幀）",
              "", "| t (s) | frames | r gen/clip | r no-interp | r gen/guide | interp frac | "
              "gen E | clip E |", "|---|---|---|---|---|---|---|---|"]
        for w in e["one_sec"]:
            L.append(f"| {w['t0']}–{w['t1']} | {w['frames'][0]}–{w['frames'][1]} | "
                     f"{w['r']} | {w['r_non_interp']} | {w['r_gen_guide']} | {w['interp_frac']} | "
                     f"{w['gen_energy']} | {w['clip_energy']} |")
        L.append("")
    out_md.write_text("\n".join(L), encoding="utf-8")

    # ---- figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tags = list(res["windows"].keys())
        fig, axes = plt.subplots(len(tags), 1, figsize=(13, 3.2 * len(tags)), dpi=110)
        if len(tags) == 1:
            axes = [axes]
        for ax, tag in zip(axes, tags):
            e = res["windows"][tag]
            gen = M.load_clip(lm, mp, pathlib.Path(e["gen"]))
            cli = M.load_clip(lm, mp, pathlib.Path(e["clip"]))
            n = min(len(gen["env"]), len(cli["env"]))
            t = np.arange(n) / M.FPS
            ge, ce = gen["env"][:n], cli["env"][:n]
            ge = ge / max(1e-9, np.nanmax(ge))
            ce = ce / max(1e-9, np.nanmax(ce))
            for a, b in e["cleaner_runs"]:
                ax.axvspan(a / M.FPS, (b + 1) / M.FPS, color="0.85", zorder=0)
            ax.plot(t, ce, color="tab:blue", lw=1.4, label="clip energy (norm)")
            ax.plot(t, ge, color="tab:red", lw=1.4, label="render energy (norm)")
            for w in e["one_sec"]:
                if w["r"] is not None:
                    ax.text((w["t0"] + w["t1"]) / 2, 1.02, f"r={w['r']:.2f}",
                            ha="center", fontsize=8,
                            color=("tab:red" if w["low"] else "tab:green"))
            ax.set_ylim(-0.05, 1.15)
            ax.set_title(f"{tag}: r_all={e['r_all']}, r(no-interp)={e['r_non_interp']}, "
                         f"grey = cleaner runs")
            ax.set_xlabel("t (s)")
            ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_png)
        print(f"[png] {out_png}", flush=True)
    except Exception as exc:                        # figure is a nicety, never fail the report
        print(f"[warn] figure failed: {exc}", flush=True)

    print(f"[json] {out_json}\n[md] {out_md}", flush=True)


if __name__ == "__main__":
    main()
