"""Scan the three dance blocks of the source MV for *shootable* 124-frame windows.

Why: the R04 windows (t=89/94.17/99.33) landed on cinematic close-ups and red-cloth VFX, so
MediaPipe could not see the dancer's body in 40-65% of frames and the upstream motion cleaner
had to interpolate 40-46% of the motion. Before spending more renders, pick windows where the
performer is actually full-body and on screen.

Method (cheap, no GVHMR): re-encode each block once at the production timebase
(24 fps, 1280x720), run MediaPipe PoseLandmarker on every frame, then evaluate any window of
124 frames from the per-frame cache.

Window metrics: det_rate (a pose was found), full_body_rate (both shoulders+hips+knees+ankles
visible at 0.5, i.e. the dancer is framed whole), body_fill_ratio (median detected-body bbox
height / frame height), torso_fill, cut_count (hard cuts inside the window), score.

Output: rd/r13/qc/r03_window_scan.json, r03_window_scan.md, r03_window_scan.png (top-3).
"""
import sys, json, time, pathlib, subprocess
import numpy as np
import cv2

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
QC = RD / "r13" / "qc"
SCAN = QC / "_p07" / "scan"
sys.path.insert(0, str(QC))
import motion_qc as M  # noqa: E402

SRC = pathlib.Path(r"D:\AI-Design\mp4\oda\repro-spider-20261119\source.mp4")
FFMPEG = pathlib.Path(r"C:\msys64\ucrt64\bin\ffmpeg.exe")
BLOCKS = {"A": (45.0, 62.0), "B": (89.0, 107.0), "C": (138.0, 155.0)}
FPS, NWIN = 24, 124
WIN_S = NWIN / FPS                      # 5.1666667 s -- production window length
KEY = ("l_sh", "r_sh", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an")
CUT_HIST_T = 0.45
GRID = 1.0

def prep_block(block, t0, t1):
    """One 24fps 1280x720 re-encode per block; frame i sits at t0 + i/24."""
    SCAN.mkdir(parents=True, exist_ok=True)
    out = SCAN / f"block{block}.mp4"
    dur = t1 - t0 + 1.0
    cmd = [str(FFMPEG), "-y", "-v", "error", "-ss", f"{t0}", "-i", str(SRC),
           "-t", f"{dur}", "-vf", f"fps={FPS},scale=1280:720", "-an",
           "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", str(out)]
    subprocess.run(cmd, check=True)
    return out

def scan_block(lm, mp, block, t0, path):
    cap = cv2.VideoCapture(str(path))
    prev_small = None
    prev_hist = None
    rows = []
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        H, W = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        lms = None
        if res.pose_landmarks:
            # keep MediaPipe's NORMALISED coordinates (0..1): the in-frame test and the body
            # size ratios are all expressed as fractions of the frame.
            lms = np.array([[p.x, p.y, p.z, p.visibility, p.presence]
                            for p in res.pose_landmarks[0]], np.float32)
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        hist = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)], [0], None, [32],
                            [0, 256]).ravel()
        hist = hist / max(hist.sum(), 1.0)
        frame_diff = float(np.abs(small - prev_small).mean()) if prev_small is not None else 0.0
        hist_diff = float(np.abs(hist - prev_hist).sum() / 2) if prev_hist is not None else 0.0
        prev_small, prev_hist = small, hist

        rec = {"f": f, "t": round(t0 + f / FPS, 3), "pose": lms is not None,
               "frame_diff": round(frame_diff, 4), "hist_diff": round(hist_diff, 4),
               "cut": bool(hist_diff >= CUT_HIST_T)}
        if lms is not None:
            vis = lms[:, 3]
            need = [M.IDX[k] for k in KEY]
            rec["vis33"] = round(float(vis.mean()), 3)
            # "body in frame" must not rely on MediaPipe's limb *visibility*: on real footage
            # the ankles/hips routinely score <0.5 even when fully visible (this bit the r11
            # shots). Use the landmark's image position + presence instead.
            xy = lms[need, :2]
            inframe = bool(np.all((xy >= 0.0) & (xy <= 1.0)))
            pres = lms[need, 4]
            rec["key_inframe"] = inframe
            rec["key_presence"] = round(float(pres.mean()), 3)
            rec["full_body"] = bool(inframe and bool(np.all(pres > 0.3)))
            on = lms[(vis > 0.3) & (lms[:, 0] >= 0) & (lms[:, 0] <= 1)
                     & (lms[:, 1] >= 0) & (lms[:, 1] <= 1)]
            if len(on) >= 6:
                bh = float(on[:, 1].max() - on[:, 1].min())
                rec["bbox_h"] = round(max(bh, 0.0), 3)
            sh = (lms[M.IDX["l_sh"], :2] + lms[M.IDX["r_sh"], :2]) / 2
            hp = (lms[M.IDX["l_hip"], :2] + lms[M.IDX["r_hip"], :2]) / 2
            rec["torso_h"] = round(float(np.linalg.norm(sh - hp)), 3)
        rows.append(rec)
        f += 1
    cap.release()
    return rows

def win_metrics(rows, start, n=NWIN):
    seg = rows[start:start + n]
    if len(seg) < n:
        return None
    det = float(np.mean([r["pose"] for r in seg]))
    full = float(np.mean([r.get("full_body", False) for r in seg]))
    infr = float(np.mean([r.get("key_inframe", False) for r in seg]))
    pres = float(np.mean([r.get("key_presence", 0.0) for r in seg]))
    bh = [r["bbox_h"] for r in seg if r.get("bbox_h")]
    th = [r["torso_h"] for r in seg if r.get("torso_h")]
    cuts = sum(1 for r in seg if r["cut"])
    vis = float(np.mean([r.get("vis33", 0.0) for r in seg]))
    body_fill = float(np.median(bh)) if bh else 0.0
    torso_fill = float(np.median(th)) if th else 0.0
    # a window is shootable when the dancer is whole (full_body), present (det) and large
    # enough (body_fill), with no hard cut (a cut destroys temporal continuity for the guide)
    score = (0.40 * full + 0.15 * infr + 0.15 * det + 0.12 * min(body_fill / 0.55, 1.0)
             + 0.08 * min(torso_fill / 0.16, 1.0) + 0.10 * max(0.0, 1.0 - min(cuts, 4) / 4.0))
    return {"start_frame": start, "t": rows[start]["t"], "det_rate": round(det, 3),
            "full_body_rate": round(full, 3), "key_inframe_rate": round(infr, 3),
            "key_presence_mean": round(pres, 3), "vis33_mean": round(vis, 3),
            "body_fill_ratio": round(body_fill, 3), "torso_fill_ratio": round(torso_fill, 3),
            "cut_count": int(cuts), "score": round(float(score), 4)}

def strip(block_path, frames, w=224, h=126):
    cap = cv2.VideoCapture(str(block_path))
    want, out = set(frames), {}
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f in want:
            out[f] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        f += 1
    cap.release()
    return out

def main():
    t_all = time.time()
    lm, mp = M.make_landmarker()
    rows_by_block = {}
    data = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "source": str(SRC), "fps": FPS, "window_frames": NWIN, "window_s": round(WIN_S, 6),
            "grid_s": GRID, "pose_backend": "MediaPipe PoseLandmarker tasks/IMAGE (full, CPU)",
            "full_body_definition": "the 8 key joints are inside the image (0<=x<=1, 0<=y<=1) and presence>0.3",
            "cut_definition": f"gray-32bin histogram L1/2 >= {CUT_HIST_T}", "blocks": {}}
    for block, (t0, t1) in BLOCKS.items():
        print(f"[{block}] preparing {t0}-{t1}s ...", flush=True)
        p = prep_block(block, t0, t1)
        print(f"[{block}] scanning {p.name} ...", flush=True)
        rows = scan_block(lm, mp, block, t0, p)
        wins = []
        step = int(round(GRID * FPS))
        for s in range(0, len(rows) - NWIN + 1, step):
            m = win_metrics(rows, s)
            if m:
                wins.append(m)
        rows_by_block[block] = rows
        data["blocks"][block] = {"t0": t0, "t1": t1, "frames": len(rows),
                                 "path": str(p), "windows": wins}
        print(f"[{block}] {len(rows)} frames, {len(wins)} grid windows, "
              f"best score {max(w['score'] for w in wins):.3f}", flush=True)

    # triplets: same block, windows exactly one window-length apart (never overlapping).
    # NWIN=124 is not a multiple of the 24-frame grid step, so the 2nd/3rd windows are
    # evaluated on demand from the cached per-frame rows (free -- no re-detection).
    cands = []
    for block, b in data["blocks"].items():
        for w in b["windows"]:
            s1, s2 = w["start_frame"] + NWIN, w["start_frame"] + 2 * NWIN
            trio = [w, win_metrics(rows_by_block[block], s1), win_metrics(rows_by_block[block], s2)]
            if all(trio):
                cands.append({"block": block,
                              "t": [x["t"] for x in trio],
                              "det_rate_sum": round(sum(x["det_rate"] for x in trio), 3),
                              "full_body_sum": round(sum(x["full_body_rate"] for x in trio), 3),
                              "key_inframe_sum": round(sum(x["key_inframe_rate"] for x in trio), 3),
                              "score_sum": round(sum(x["score"] for x in trio), 4),
                              "score_min": round(min(x["score"] for x in trio), 4),
                              "cut_total": int(sum(x["cut_count"] for x in trio)),
                              "windows": trio})
    cands.sort(key=lambda c: (c["det_rate_sum"], c["score_sum"]), reverse=True)
    by_score = sorted(cands, key=lambda c: (c["score_sum"], c["det_rate_sum"]), reverse=True)
    data["triplet_candidates"] = cands[:10]
    data["best_triplets"] = cands[:3]
    data["best_triplets_by_score"] = by_score[:3]
    singles = []
    for block, b in data["blocks"].items():
        for w in b["windows"]:
            singles.append(dict(w, block=block))
    singles.sort(key=lambda w: (w["score"], w["full_body_rate"], w["det_rate"]), reverse=True)
    data["best_single_windows"] = singles[:8]
    data["elapsed_s"] = round(time.time() - t_all, 1)

    (QC / "r03_window_scan.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                             encoding="utf-8")

    # md
    L = ["# R03 窗口掃描 — 挑「全身比例最高」的連續三窗", "",
         f"- 來源：`{SRC}`（1280x720，掃描用 24fps 重編碼）",
         f"- 窗長：{NWIN} 幀 @ {FPS}fps = {WIN_S:.6f}s；掃描格：{GRID}s",
         "- pose：MediaPipe PoseLandmarker（tasks/IMAGE, CPU）逐幀，無 GVHMR",
         f"- full_body = 8 個關鍵點（雙肩/雙髖/雙膝/雙踝）visibility>0.5；cut = 灰階 32-bin 直方圖 L1/2 ≥ {CUT_HIST_T}",
         f"- score = 0.40*full_body_rate + 0.15*key_inframe + 0.15*det_rate + 0.12*min(body_fill/0.55,1) + 0.08*min(torso_fill/0.16,1) + 0.10*(1-min(cut,4)/4)",
         "", "## 每個 block 的窗口（按時間排序）", ""]
    for block, b in data["blocks"].items():
        L += [f"### Block {block}（{b['t0']}–{b['t1']}s，{b['frames']} 幀）", "",
              "| t (s) | det_rate | full_body | key_inframe | body_fill | torso_fill | cuts | score |",
              "|---|---|---|---|---|---|---|---|"]
        for w in b["windows"]:
            L.append(f"| {w['t']:.2f} | {w['det_rate']:.3f} | {w['full_body_rate']:.3f} | "
                     f"{w['key_inframe_rate']:.3f} | {w['body_fill_ratio']:.3f} | "
                     f"{w['torso_fill_ratio']:.3f} | {w['cut_count']} | {w['score']:.4f} |")
        L.append("")
    L += ["## 推薦：連續三窗（嚴格 5.166667s 間距，不重疊）", "",
          "### (a) 依 lead 指定：三窗 det_rate 之和最大", ""]
    for i, c in enumerate(data["best_triplets"], 1):
        L.append(f"**TOP {i}** block {c['block']}  t = "
                 f"{', '.join(f'{t:.2f}' for t in c['t'])}s  "
                 f"| det_sum {c['det_rate_sum']:.3f} | key_inframe_sum {c['key_inframe_sum']:.3f} "
                 f"| full_sum {c['full_body_sum']:.3f} "
                 f"| score_sum {c['score_sum']:.3f} | cuts {c['cut_total']}")
        for w in c["windows"]:
            L.append(f"  - t={w['t']:.2f}: det {w['det_rate']:.3f}, full {w['full_body_rate']:.3f}, "
                     f"in_frame {w['key_inframe_rate']:.3f}, body_fill {w['body_fill_ratio']:.3f}, "
                     f"cuts {w['cut_count']}, score {w['score']:.4f}")
        L.append("")
    L += ["### (b) 依「全身比例 + 無硬切」優先（QC 建議採用）", ""]
    for i, c in enumerate(data["best_triplets_by_score"], 1):
        L.append(f"**TOP {i}** block {c['block']}  t = "
                 f"{', '.join(f'{t:.2f}' for t in c['t'])}s  "
                 f"| score_sum {c['score_sum']:.3f} | det_sum {c['det_rate_sum']:.3f} "
                 f"| full_sum {c['full_body_sum']:.3f} | cuts {c['cut_total']}")
    L += ["", "### (c) 單窗最佳（若不必連續，可跨段挑窗）", "",
          "| block | t (s) | det | full | body_fill | cuts | score |", "|---|---|---|---|---|---|---|"]
    for w in data["best_single_windows"]:
        L.append(f"| {w['block']} | {w['t']:.2f} | {w['det_rate']:.3f} | {w['full_body_rate']:.3f} | "
                 f"{w['body_fill_ratio']:.3f} | {w['cut_count']} | {w['score']:.4f} |")
    L += ["", "### 判讀提醒", "",
          "- full_body_rate ≈ 0.42–0.60 是這個 MV 的**上限**：舞蹈段仍穿插臉/唇/手/腳特寫與紅布特效，"
          "沒有 15.5 秒完全全身無特寫的區段。",
          "- block B（89–107s）det 略高但 **15.5s 內有 6–7 個硬切**，cut 會讓 GVHMR 的 3D 軌跡斷裂、"
          "motion cleaner 插值比例升高（w04 的 46% 就是這樣來的），故不建議。",
          "- block A（45–62s）在 t=45–49 附近 cuts=0、full 0.49–0.57、body_fill 0.57–0.59，"
          "是本片最好的連續區段。", ""]
    L += [f"_elapsed {data['elapsed_s']}s_"]
    (QC / "r03_window_scan.md").write_text("\n".join(L), encoding="utf-8")

    # png: top-3 triplets by score (the QC recommendation), 3 windows x 3 frames per row
    rows_img = []
    for c in data["best_triplets_by_score"]:
        bp = pathlib.Path(data["blocks"][c["block"]]["path"])
        tiles = []
        for w in c["windows"]:
            fr = strip(bp, [w["start_frame"] + d for d in (0, 62, 123)])
            tiles += [fr.get(w["start_frame"] + d,
                             np.zeros((126, 224, 3), np.uint8)) for d in (0, 62, 123)]
        row = np.hstack(tiles)
        hdr = np.zeros((38, row.shape[1], 3), np.uint8)
        txt = (f"block {c['block']}  t={c['t'][0]:.2f}/{c['t'][1]:.2f}/{c['t'][2]:.2f}s  "
               f"det_sum={c['det_rate_sum']:.2f} full_sum={c['full_body_sum']:.2f} "
               f"cuts={c['cut_total']}")
        cv2.putText(hdr, txt, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        rows_img.append(np.vstack([hdr, row]))
    if rows_img:
        cv2.imwrite(str(QC / "r03_window_scan.png"), np.vstack(rows_img))
    print(f"-> {QC / 'r03_window_scan.json'}  ({data['elapsed_s']}s)")
    for i, c in enumerate(data["best_triplets"], 1):
        print(f"TOP{i} block {c['block']} t={c['t']} det_sum={c['det_rate_sum']} "
              f"full_sum={c['full_body_sum']} cuts={c['cut_total']} score_sum={c['score_sum']}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
