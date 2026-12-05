# -*- coding: utf-8 -*-
"""mvpipe.py -- R07 单一入口：舞蹈窗口 MV 产线（doctor / run / assemble / qc / all）。

设计原则
  * 纯 CLI 薄封装：不 import r14_window_batch.py / mv_assemble_windows.py / qc 脚本的内部函数，
    一律用 subprocess 调用，各脚本仍可独立演进。
  * 只写 rd/mvpipe/ 下的运行产物（runs/<tag>/：日志、windows_build.json、报告/清单副本）；
    成片默认写到 rd/r14/mv_<tag>.mp4（Lead 指定的交付路径），其余既有文件一律只读。
  * 失败保留已完成阶段：run 直接调用 r14_window_batch.py（它把每窗 5 阶段 flag 写在
    rd/r14/windows_<tag>.json，可 --from-stage 续跑）；mvpipe 失败时打印续跑命令。
  * --json 输出机器可读摘要（stdout 只有一个 JSON；子进程输出转 stderr）。

子命令
  doctor    环境自检：python/blender/ffmpeg/ffprobe/gvhmr/h3 serve/GPU 锁/角色图/manifest
  run       按 t0 起连续窗口调用 r14_window_batch.py（每窗 124f@24fps/1344x768/cfg1.0/steps6）
  assemble  读 windows state，拼窗口 + 原片音轨（mv_assemble_windows.py）+ 21 项 verify
  qc        调用 tag 对应的 QC harness（当前 r04_w04_qc.py 支持 --mode windows），打印报告路径
  all       run -> assemble -> qc 一条龙

用法示例
  python mvpipe.py doctor
  python mvpipe.py run --source D:/AI-Design/mp4/oda/repro-spider-20261119/source.mp4 \
      --sheet r11/shots/01_job-1795756465806436/ref.jpg --t0 89.0 --windows 3 --tag w04
  python mvpipe.py assemble --tag w04 --out r14/mv_w04.mp4
  python mvpipe.py qc --tag w04
  python mvpipe.py all --source <source.mp4> --sheet <sheet.jpg> --t0 89.0 --windows 3 --tag w04
  python mvpipe.py doctor --json

退出码：0 成功（qc 无渲染可跑时也算 SKIP/成功），2 任一阶段失败（doctor 有 FAIL / run 失败 /
assemble 缺 clip 或 verify FAIL / qc 失败）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ------------------------------------------------------------------ paths
RD = Path(__file__).resolve().parent.parent                     # D:/AI-Design/tela-native/rd
MV = RD / "mvpipe"
RUNS = MV / "runs"
PY = Path(r"D:\AI-Design\mocap\env\Scripts\python.exe")
GVHMR = Path(r"D:\AI-Design\mocap\env\Scripts\gvhmr.exe")
BLENDER_DEFAULT = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
BATCH = RD / "mocap" / "r14_window_batch.py"
ASSEMBLE = RD / "r13" / "mv" / "mv_assemble_windows.py"
QC_DIR = RD / "r13" / "qc"
SCHED = RD / "gpu_sched" / "sched.py"
MANIFEST = RD / "r11" / "manifest.json"
SHEET_DEFAULT = RD / "r11" / "shots" / "01_job-1795756465806436" / "ref.jpg"
SRC_DEFAULT = Path(r"D:\AI-Design\mp4\oda\repro-spider-20261119\source.mp4")
SERVE = "http://127.0.0.1:8765"
WINDOWS_ROOT = RD / "r14" / "windows"
STATE_DIR = RD / "r14"

FPS = 24.0
FRAMES = 124
WIDTH, HEIGHT = 1344, 768
STAGE_ORDER = ["cut", "mocap", "json", "guide", "tela"]

RC_OK = 0
RC_FAIL = 2

JSON_MODE = False


# ------------------------------------------------------------------ small utils
def out(msg: str = "") -> None:
    """human 输出；--json 时丢弃（stdout 必须只有 JSON）。"""
    if not JSON_MODE:
        print(msg, flush=True)


def err(msg: str = "") -> None:
    print(msg, file=sys.stderr, flush=True)


def which(name: str, fallback: Path | None = None) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    if fallback is not None and Path(fallback).exists():
        return str(fallback)
    return None


def ffmpeg() -> str:
    p = which("ffmpeg")
    if not p:
        raise RuntimeError("找不到 ffmpeg（請加 PATH）")
    return p


def ffprobe() -> str:
    p = which("ffprobe")
    if not p:
        raise RuntimeError("找不到 ffprobe（請加 PATH）")
    return p


def blender_bin() -> str:
    p = which("blender", BLENDER_DEFAULT)
    if not p:
        raise RuntimeError("找不到 blender（PATH 或 %s）" % BLENDER_DEFAULT)
    return p


def json_load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def probe_video(path: Path, count_frames: bool = False) -> dict:
    """ffprobe 一个媒体文件，返回 frames/w/h/dur/has_audio/fps。"""
    cmd = [ffprobe(), "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams"]
    if count_frames:
        cmd.insert(3, "-count_frames")
    cmd.append(str(path))
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if r.returncode != 0:
        raise RuntimeError("ffprobe 失败: %s\n%s" % (path, (r.stderr or "")[-1200:]))
    d = json.loads(r.stdout or "{}")
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), None)
    if count_frames:
        nf = v.get("nb_read_frames") or v.get("nb_frames")
    else:
        nf = v.get("nb_frames")
    try:
        n = int(nf) if nf is not None else None
    except (TypeError, ValueError):
        n = None
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or ""
    return {
        "path": str(path),
        "frames": n,
        "w": v.get("width"),
        "h": v.get("height"),
        "dur": round(float(d.get("format", {}).get("duration", 0) or 0), 6),
        "has_audio": a is not None,
        "fps": rate,
        "size": Path(path).stat().st_size if Path(path).exists() else None,
    }


def run_capture(cmd: list[str], cwd: Path | None = None, timeout: float = 7200,
                log_path: Path | None = None, stream: bool = True) -> tuple[int, str]:
    """跑子进程；human 模式逐行转发输出，并把完整输出写入 log_path。返回 (rc, text)。"""
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = open(log_path, "w", encoding="utf-8", errors="replace")
    else:
        log_f = None
    lines: list[str] = []
    t0 = time.time()
    rc = -1
    try:
        proc = subprocess.Popen(
            [str(c) for c in cmd], cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                lines.append(line)
                if log_f:
                    log_f.write(line)
                if stream and not JSON_MODE:
                    sys.stdout.write(line)
                    sys.stdout.flush()
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = -9
            lines.append("\n[mvpipe] TIMEOUT %.0fs: %s\n" % (timeout, " ".join(str(c) for c in cmd)))
    finally:
        if log_f:
            log_f.write("\n[mvpipe] rc=%s elapsed=%.1fs cmd=%s\n"
                        % (rc, time.time() - t0, " ".join(str(c) for c in cmd)))
            log_f.close()
    return rc, "".join(lines)


def tail(text: str, n: int = 40) -> str:
    return "\n".join(text.splitlines()[-n:])


# ------------------------------------------------------------------ state / clips
def state_path(tag: str) -> Path:
    return STATE_DIR / ("windows_%s.json" % tag)


def load_state(tag: str) -> dict:
    p = state_path(tag)
    if not p.exists():
        raise RuntimeError("找不到窗口状态 %s（先用 mvpipe run --tag %s 生成）" % (p, tag))
    return json_load(p)


def tela_path(tag: str, w: dict) -> Path:
    return WINDOWS_ROOT / tag / w["name"] / ("tela_%s_%s.mp4" % (w["name"], tag))


def expected_times(t0: float, n: int, frames: int = FRAMES) -> list[float]:
    step = frames / FPS
    return [round(t0 + k * step, 6) for k in range(n)]


def default_start_idx(tag: str) -> int:
    p = state_path(tag)
    if p.exists():
        try:
            st = json_load(p)
            ws = st.get("windows") or []
            if ws:
                return int(ws[0]["idx"])
        except Exception:
            pass
    return 101


# ------------------------------------------------------------------ doctor
def _http_json(url: str, timeout: float = 4.0) -> tuple[int, dict | None, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
            try:
                return r.status, json.loads(body), body
            except json.JSONDecodeError:
                return r.status, None, body
    except urllib.error.HTTPError as e:
        return e.code, None, str(e)
    except Exception as e:  # noqa: BLE001
        return -1, None, str(e)


def cmd_doctor(args) -> tuple[int, dict]:
    checks: list[dict] = []
    info: dict = {}

    def add(name: str, ok: bool, detail: str, fix: str = "") -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail,
                       **({"fix": fix} if fix and not ok else {})})

    # 1. 产线 python
    py_ok, py_detail, py_fix = False, "", "安装/修复产线环境：%s" % PY
    if PY.exists():
        r = subprocess.run([str(PY), "-c", "import sys,numpy;print(sys.version.split()[0],numpy.__version__)"],
                           capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            py_ok = True
            py_detail = "%s (python %s)" % (PY, r.stdout.strip())
        else:
            py_detail = "%s 存在但不可用: %s" % (PY, (r.stderr or "")[-300:])
    else:
        py_detail = "不存在: %s" % PY
    add("python (产线 env)", py_ok, py_detail, py_fix)

    # 2. 当前解释器（信息项）
    add("python (当前进程)", sys.version_info >= (3, 10),
        "%s %s（mvpipe 只用标准库，可用任一 python 3.10+；产线脚本用上面的 env）"
        % (sys.executable, ".".join(map(str, sys.version_info[:3]))),
        "建议用 %s 运行" % PY)

    # 3. blender
    b = which("blender", BLENDER_DEFAULT)
    b_detail, b_ok = "未找到（PATH 或 %s）" % BLENDER_DEFAULT, False
    if b:
        try:
            r = subprocess.run([b, "--version"], capture_output=True, text=True, timeout=90)
            first = (r.stdout or r.stderr or "").strip().splitlines()
            b_ok = r.returncode == 0
            b_detail = "%s -> %s" % (b, first[0] if first else "version ?")
        except Exception as e:  # noqa: BLE001
            b_detail = "%s 无法执行: %s" % (b, e)
    add("blender", b_ok, b_detail, "安装 Blender 5.2 或把 blender.exe 加进 PATH")

    # 4/5. ffmpeg/ffprobe
    for name, fn in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)):
        try:
            p = fn()
            r = subprocess.run([p, "-version"], capture_output=True, text=True, timeout=60)
            line = (r.stdout or "").splitlines()[0] if r.stdout else ""
            add(name, r.returncode == 0, "%s -> %s" % (p, line), "把 %s 加进 PATH（ffmpeg 8.x）" % name)
        except Exception as e:  # noqa: BLE001
            add(name, False, str(e), "把 %s 加进 PATH（ffmpeg 8.x）" % name)

    # 6. gvhmr
    add("gvhmr", GVHMR.exists() and GVHMR.stat().st_size > 0,
        "%s%s" % (GVHMR, "" if GVHMR.exists() else "（不存在）"),
        "产线 mocap env 应带 gvhmr.exe：%s" % GVHMR)

    # 7. h3 serve /health
    code, h, body = _http_json(SERVE + "/health")
    if code == 200 and isinstance(h, dict) and h.get("ok"):
        add("h3 serve /health", True,
            "ok=%s ready=%s gpu=%s renders=%s vram_free=%s/%s MB (HTTP %d)"
            % (h.get("ok"), h.get("ready"), h.get("gpu"), h.get("renders"),
               h.get("vram_free_mb"), h.get("vram_total_mb"), code))
    else:
        add("h3 serve /health", False,
            "HTTP %s: %s" % (code, (body or "")[:300]),
            "启动 tela serve 后重试（/health 要求 ok=true；ready=false 也算 PASS，仅表示未预载权重）")
    info["h3_health"] = h

    # 8. GPU 锁
    if SCHED.exists():
        r = subprocess.run([str(PY), str(SCHED), "status"], capture_output=True, text=True, timeout=120)
        txt = (r.stdout or "") + (r.stderr or "")
        m = re.search(r"lock held by task\s+(\d+)\s+age_s=(\d+)", txt)
        vram = re.search(r"vram_free_gb=([\d.]+).*?ram_free_gb=([\d.]+)", txt)
        ok = r.returncode == 0
        detail = txt.strip().replace("\n", " | ")[:400]
        if vram:
            detail = "vram_free=%sGB ram_free=%sGB; %s" % (vram.group(1), vram.group(2),
                                                          ("held by task %s age %ss" % m.groups()) if m else "lock free")
        add("GPU 锁 (gpu_sched)", ok, detail,
            "检查 %s 是否可运行；如损坏可重建 rd/gpu_sched/locks.json" % SCHED)
        info["gpu_lock"] = {"held": bool(m), "task": int(m.group(1)) if m else None,
                            "age_s": int(m.group(2)) if m else None}
    else:
        add("GPU 锁 (gpu_sched)", False, "不存在 %s" % SCHED, "恢复 gpu_sched/sched.py")

    # 9. 角色设定图 / source / manifest / 工具
    add("角色设定图 (sheet)", SHEET_DEFAULT.exists(),
        str(SHEET_DEFAULT) + ("" if SHEET_DEFAULT.exists() else "（不存在）"),
        "把三视图角色图放到该路径，或 run 时用 --sheet 指定（注意 r14_window_batch 目前硬编码此图）")
    src_ok = SRC_DEFAULT.exists()
    src_detail = str(SRC_DEFAULT)
    if src_ok:
        try:
            p = probe_video(SRC_DEFAULT)
            src_detail += " -> %sx%s, %sf, %.3fs, audio=%s" % (p["w"], p["h"], p["frames"], p["dur"], p["has_audio"])
            src_ok = bool(p["frames"]) and p["has_audio"]
        except Exception as e:  # noqa: BLE001
            src_ok, src_detail = False, "%s 探测失败: %s" % (SRC_DEFAULT, e)
    else:
        src_detail += "（不存在）"
    add("原片 source.mp4", src_ok, src_detail, "确认原版 MV 路径；run/assemble 可用 --source 覆盖")

    man_ok, man_detail = False, str(MANIFEST)
    try:
        d = json_load(MANIFEST)
        man_ok = isinstance(d, list) and len(d) > 0
        man_detail = "%s -> %d shots, fps=%s" % (MANIFEST, len(d), d[0].get("fps"))
    except Exception as e:  # noqa: BLE001
        man_detail = "%s 不可读: %s" % (MANIFEST, e)
    add("r11/manifest.json", man_ok, man_detail, "恢复 rd/r11/manifest.json（10 镜元数据）")

    for name, p in (("mv_assemble_windows.py", ASSEMBLE), ("r14_window_batch.py", BATCH)):
        add(name, p.exists(), str(p) + ("" if p.exists() else "（不存在）"), "恢复产线脚本 %s" % p)

    qc_scripts = sorted(QC_DIR.glob("*.py")) if QC_DIR.exists() else []
    add("QC 脚本", bool(qc_scripts),
        "r13/qc 下 %d 个 .py（tag 专用入口按 *_<tag>_qc.py / qc_<tag>.py 查找）" % len(qc_scripts),
        "恢复 r13/qc 下的 QC harness")

    try:
        du = shutil.disk_usage(str(RD))
        free_gb = du.free / 1e9
        add("磁盘可用空间 (rd)", free_gb >= 5.0, "free=%.1f GB / total=%.1f GB" % (free_gb, du.total / 1e9),
            "清理 rd 下临时文件（至少留 5GB）")
    except Exception as e:  # noqa: BLE001
        add("磁盘可用空间 (rd)", False, str(e), "检查磁盘")

    nfail = sum(1 for c in checks if not c["pass"])
    ok = nfail == 0
    if not JSON_MODE:
        out("== mvpipe doctor ==")
        for c in checks:
            out("[%s] %-26s %s" % ("PASS" if c["pass"] else "FAIL", c["name"], c["detail"]))
            if not c["pass"] and c.get("fix"):
                out("       修法: %s" % c["fix"])
        out("")
        out("%s  %d/%d PASS" % ("OK" if ok else "FAIL", len(checks) - nfail, len(checks)))
    return (RC_OK if ok else RC_FAIL), {"cmd": "doctor", "ok": ok, "checks": checks,
                                        "failed": [c["name"] for c in checks if not c["pass"]]}


# ------------------------------------------------------------------ run
def _batch_hardcoded() -> tuple[Path | None, Path | None]:
    """从 r14_window_batch.py 源码解析硬编码 SRC / SHEET（脚本目前不接受 --source/--sheet）。"""
    try:
        txt = BATCH.read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return SRC_DEFAULT, SHEET_DEFAULT
    src = re.search(r"^SRC\s*=\s*pathlib\.Path\(\s*r?['\"]([^'\"]+)['\"]", txt, re.M)
    sheet = re.search(r"^SHEET\s*=\s*str\(\s*RD\s*/\s*['\"]([^'\"]+)['\"]", txt, re.M)
    return (Path(src.group(1)) if src else SRC_DEFAULT,
            (RD / sheet.group(1)) if sheet else SHEET_DEFAULT)


def cmd_run(args) -> tuple[int, dict]:
    tag = args.tag
    source = Path(args.source).resolve() if args.source else SRC_DEFAULT
    sheet = Path(args.sheet).resolve() if args.sheet else SHEET_DEFAULT
    if not source.exists():
        raise RuntimeError("--source 不存在: %s" % source)
    if not sheet.exists():
        raise RuntimeError("--sheet 不存在: %s" % sheet)
    if not PY.exists():
        raise RuntimeError("产线 python 不存在: %s" % PY)
    if not BATCH.exists():
        raise RuntimeError("找不到 %s" % BATCH)

    hard_src, hard_sheet = _batch_hardcoded()
    if hard_src and source.resolve() != hard_src.resolve():
        raise RuntimeError(
            "r14_window_batch.py 目前把原片硬编码为 %s（不接受 --source），"
            "无法改用 %s。\n  处理：用该原片重跑，或先在 mocap/r14_window_batch.py 里加 --source 参数"
            "（该文件不在 mvpipe 的写权限内）。" % (hard_src, source))
    if hard_sheet and sheet.resolve() != hard_sheet.resolve():
        raise RuntimeError(
            "r14_window_batch.py 目前把角色图硬编码为 %s（不接受 --sheet），无法改用 %s。\n"
            "  处理：把三视图放到该路径后再跑，或先给 mocap/r14_window_batch.py 加 --sheet 参数。"
            % (hard_sheet, sheet))

    frames = int(args.frames)
    st_prev = None
    if args.t0 is None:
        try:
            st_prev = load_state(tag)
        except Exception:  # noqa: BLE001
            st_prev = None
        prev_ws = (st_prev or {}).get("windows") or []
        if not prev_ws:
            raise RuntimeError("--t0 未给，且找不到已有 state（%s）；续跑请先有该 tag 的批次或显式给 --t0"
                               % state_path(tag))
        t0v = float(prev_ws[0]["t"])
        nwin = len(prev_ws)
    else:
        t0v = float(args.t0)
        nwin = int(args.windows)
    times = expected_times(t0v, nwin, frames)
    start_idx = int(args.start_idx) if args.start_idx is not None else default_start_idx(tag)

    # 越界预检（原片时长）
    try:
        src_probe = probe_video(source)
        need = times[-1] + frames / FPS
        if src_probe["dur"] and need > src_probe["dur"] + 0.05:
            raise RuntimeError("窗口越界：最后窗口到 %.3fs > 原片 %.3fs" % (need, src_probe["dur"]))
    except RuntimeError:
        raise
    except Exception:  # noqa: BLE001
        src_probe = {}

    run_dir = RUNS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = run_dir / ("run_%s.log" % stamp)

    cmd = [str(PY), str(BATCH), "--times", ",".join("%.6f" % t for t in times),
           "--tag", tag, "--start-idx", str(start_idx),
           "--frames", str(frames), "--size", args.size,
           "--out-dir", "r14/windows",
           "--from-stage", args.from_stage, "--until-stage", args.until_stage]
    if args.no_lock:
        cmd.append("--no-lock")
    if args.dry_run:
        cmd.append("--dry-run")

    out("== mvpipe run: tag=%s t0=%.6f windows=%d ==" % (tag, t0v, nwin))
    out("窗口 t: %s" % ", ".join("%.6f" % t for t in times))
    out("start-idx=%d  from=%s until=%s%s" % (start_idx, args.from_stage, args.until_stage,
                                              "  (dry-run)" if args.dry_run else ""))
    out("log: %s" % log_path)
    t0 = time.time()
    rc, text = run_capture(cmd, cwd=RD, timeout=float(args.timeout), log_path=log_path)
    wall = round(time.time() - t0, 1)

    result: dict = {"cmd": "run", "ok": rc == 0, "tag": tag, "times": times,
                    "start_idx": start_idx, "exit_code": rc, "wall_s": wall,
                    "log": str(log_path), "windows": [], "source": str(source)}
    if rc != 0:
        # 保留已完成阶段，给出续跑命令
        st = None
        try:
            st = load_state(tag)
        except Exception:  # noqa: BLE001
            pass
        done_stages = {}
        if st:
            for w in st.get("windows", []):
                done_stages[w["name"]] = list(w.get("stages", {}).keys())
        result["completed_stages"] = done_stages
        nxt = "tela"
        for s in STAGE_ORDER:
            if not all(s in v for v in done_stages.values()) if done_stages else False:
                nxt = s
                break
        result["resume_command"] = (
            "python mvpipe.py run --source %s --sheet %s --t0 %s --windows %d --tag %s --from-stage %s"
            % (source, sheet, t0v, nwin, tag, nxt))
        if not JSON_MODE:
            err("")
            err("[mvpipe][run] FAIL rc=%s（阶段已保留在 %s）" % (rc, state_path(tag)))
            err("  已完成阶段: %s" % (json.dumps(done_stages, ensure_ascii=False) if done_stages else "(state 尚未写入)"))
            err("  续跑: %s" % result["resume_command"])
            if rc != 0:
                err(tail(text, 30))
        return RC_FAIL, result

    # 成功：读 state 汇报每窗耗时 + probe
    st = None
    try:
        st = load_state(tag)
    except Exception:  # noqa: BLE001
        pass
    if st:
        for w in st.get("windows", []):
            tp = tela_path(tag, w)
            prob = None
            if tp.exists():
                try:
                    prob = probe_video(tp, count_frames=True)
                except Exception as e:  # noqa: BLE001
                    prob = {"error": str(e)}
            stage = w.get("stages", {})
            result["windows"].append({
                "name": w["name"], "idx": w["idx"], "t": w["t"],
                "stages": list(stage.keys()),
                "mocap_s": w.get("mocap_s"), "tela_s": w.get("tela_s"),
                "tela": str(tp) if tp.exists() else None,
                "probe": prob,
            })
    else:
        for i, t in enumerate(times):
            result["windows"].append({"name": "w%03d" % (start_idx + i), "idx": start_idx + i, "t": t,
                                      "stages": [], "tela": None, "probe": None})

    if not JSON_MODE:
        out("")
        out("%-6s %10s  %-26s %8s %8s  %s" % ("window", "t", "stages", "mocap_s", "tela_s", "tela probe"))
        for w in result["windows"]:
            p = w.get("probe") or {}
            pstr = "(no tela file)" if not w.get("tela") else (
                "%sx%s %sf %.3fs" % (p.get("w"), p.get("h"), p.get("frames"), p.get("dur", 0)))
            out("%-6s %10.6f  %-26s %8s %8s  %s"
                % (w["name"], w["t"], ",".join(w["stages"]), w.get("mocap_s"), w.get("tela_s"), pstr))
        out("")
        out("OK  run 完成，用时 %.1fs；state=%s" % (wall, state_path(tag)))
        if any(not w.get("tela") for w in result["windows"]):
            out("注意：有窗口没有 tela 输出（看 log 或 state 的 errors），assemble 会报缺 clip。")
    return RC_OK, result


# ------------------------------------------------------------------ assemble
def _resolve_out(out_arg: str | None, tag: str) -> Path:
    if not out_arg:
        return RD / "r14" / ("mv_%s.mp4" % tag)
    p = Path(out_arg)
    return p if p.is_absolute() else (RD / p)


def _find_qc_script(tag: str, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_absolute() else (RD / p)
    cands = [QC_DIR / ("qc_%s.py" % tag), QC_DIR / ("r04_%s_qc.py" % tag)]
    cands += sorted(QC_DIR.glob("*_%s_qc.py" % tag))
    cands += sorted(QC_DIR.glob("qc_*%s*.py" % tag))
    seen = set()
    for c in cands:
        if c.exists() and c not in seen:
            return c
        seen.add(c)
    return None


def _supports_mode(script: Path) -> bool:
    try:
        return "--mode" in script.read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return False


def cmd_assemble(args) -> tuple[int, dict]:
    tag = args.tag
    frames = int(args.frames)
    width, height = int(args.width), int(args.height)
    out_path = _resolve_out(args.out, tag)
    run_dir = RUNS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"cmd": "assemble", "tag": tag, "out": str(out_path), "ok": False,
                    "missing_clips": [], "windows": [], "report": None}

    windows_arg = args.windows if isinstance(args.windows, str) else None
    if windows_arg:
        wj = Path(windows_arg)
        if not wj.is_absolute():
            wj = RD / wj
        wj_data = json_load(wj)
        clips = [{"t": float(c["t"]), "clip": str(Path(c["clip"]))} for c in wj_data["clips"]]
        src = Path(args.source).resolve() if args.source else Path(wj_data["src"])
        result["windows_json"] = str(wj)
        for c in clips:
            result["windows"].append({"t": c["t"], "clip": c["clip"], "tela": c["clip"],
                                      "name": Path(c["clip"]).parent.name, "stages": []})
    else:
        st = load_state(tag)
        src = Path(args.source).resolve() if args.source else Path(st.get("src", SRC_DEFAULT))
        wins = st.get("windows") or []
        if not wins:
            raise RuntimeError("state %s 里没有窗口" % state_path(tag))
        for w in wins:
            tp = tela_path(tag, w)
            result["windows"].append({"name": w["name"], "idx": w["idx"], "t": w["t"],
                                      "stages": list(w.get("stages", {}).keys()),
                                      "tela": str(tp), "exists": tp.exists()})
        if not src.exists():
            raise RuntimeError("原片不存在: %s" % src)

    # 1) 缺 clip / 几何检查（不崩，逐条报）
    missing = []
    bad_geom = []
    for w in result["windows"]:
        p = Path(w["tela"])
        if not p.exists():
            missing.append({**w, "reason": "文件不存在"})
            continue
        try:
            pr = probe_video(p, count_frames=True)
        except Exception as e:  # noqa: BLE001
            bad_geom.append({**w, "reason": "ffprobe 失败: %s" % e})
            continue
        w["probe"] = pr
        if pr["frames"] != frames:
            bad_geom.append({**w, "reason": "帧数 %s != %d" % (pr["frames"], frames)})
        elif (pr["w"], pr["h"]) != (width, height):
            bad_geom.append({**w, "reason": "尺寸 %sx%s != %dx%d" % (pr["w"], pr["h"], width, height)})
        elif pr["fps"] and abs(float(pr["fps"].split("/")[0]) / max(1, int(pr["fps"].split("/")[1]))
                               - FPS) > 0.01:
            bad_geom.append({**w, "reason": "帧率 %s != 24" % pr["fps"]})
    if missing or bad_geom:
        result["missing_clips"] = missing
        result["bad_geometry"] = bad_geom
        if not JSON_MODE:
            out("== mvpipe assemble: tag=%s ==" % tag)
            if missing:
                out("缺 %d 个 clip（共 %d 个窗口）——尚未生成 tela 输出：" % (len(missing), len(result["windows"])))
                for m in missing:
                    out("  - %-6s t=%10.6f  stages=[%s]  期望 %s"
                        % (m.get("name", "?"), m["t"], ",".join(m.get("stages", [])), m["tela"]))
                out("  修法: 先把 tela 跑完 -> python mvpipe.py run --source ... --tag %s --from-stage tela" % tag)
            for b in bad_geom:
                out("  [几何不符] %s: %s" % (b.get("name", b.get("tela")), b["reason"]))
            out("")
            out("FAIL  assemble 未执行（缺 %d / 几何不符 %d）" % (len(missing), len(bad_geom)))
        return RC_FAIL, result

    # 2) 窗口间距检查（正式 MV 必须精确连续；有意跳跃显式放行）
    ts = [w["t"] for w in result["windows"]]
    gaps = [round(ts[i + 1] - ts[i] - frames / FPS, 6) for i in range(len(ts) - 1)]
    bad_gaps = [(i, g) for i, g in enumerate(gaps) if abs(g) > 0.5 / FPS]
    result["t_gaps_sec"] = gaps
    if bad_gaps and not args.allow_gaps:
        if not JSON_MODE:
            out("== mvpipe assemble: tag=%s ==" % tag)
            out("窗口间距不是精确 %.6fs（±%.6fs）：" % (frames / FPS, 0.5 / FPS))
            for i, g in bad_gaps:
                out("  - clips[%d] t=%.6f -> clips[%d] t=%.6f  gap=%+.6fs (%+.1f 帧)"
                    % (i, ts[i], i + 1, ts[i + 1], g, g * FPS))
            out("  正式 MV 应使用 t_k=t0+k*%.6f；若确为有意跳跃，加 --allow-gaps（并用 --mark-gaps-cut 标记）"
                % (frames / FPS))
        result["error"] = "窗口间距不连续"
        return RC_FAIL, result

    # 3) 生成 windows json（放 mvpipe/runs/<tag>/，不污染输入）
    wj_path = run_dir / ("windows_%s_build.json" % tag)
    build = {"src": str(src), "fps": FPS, "clips": []}
    for i, w in enumerate(result["windows"]):
        c = {"t": w["t"], "clip": w["tela"]}
        if args.mark_gaps_cut and i > 0 and abs(gaps[i - 1]) > 0.5 / FPS:
            c["cut"] = True
        build["clips"].append(c)
    write_json(wj_path, build)

    report_path = run_dir / ("assemble_report.json")
    manifest_path = run_dir / ("assemble_manifest.json")
    cmd = [str(PY), str(ASSEMBLE), "--windows", str(wj_path), "--out", str(out_path),
           "--fps", "24", "--frames", str(frames), "--width", str(width), "--height", str(height),
           "--manifest", str(manifest_path), "--report", str(report_path)]
    if not args.no_verify:
        cmd += ["--verify", "--strict"]
    if args.require_contiguous:
        cmd.append("--require-contiguous")

    if not JSON_MODE:
        out("== mvpipe assemble: tag=%s ==" % tag)
        out("窗口: %d 个，t = %s" % (len(ts), ", ".join("%.6f" % t for t in ts)))
        out("原片音轨: %s" % src)
        out("windows json -> %s" % wj_path)
        out("输出: %s" % out_path)
        out("")
    rc, text = run_capture(cmd, cwd=RD, timeout=float(args.timeout),
                           log_path=run_dir / "assemble.log")
    result["exit_code"] = rc
    result["windows_json"] = str(wj_path)
    result["manifest"] = str(manifest_path)
    result["report"] = str(report_path)
    result["log"] = str(run_dir / "assemble.log")

    if rc != 0 and not report_path.exists():
        if not JSON_MODE:
            err("[mvpipe][assemble] 失败 rc=%s" % rc)
            err(tail(text, 30))
        result["error"] = tail(text, 12)
        return RC_FAIL, result

    rep = {}
    if report_path.exists():
        rep = json_load(report_path)
        m = rep.get("measured") or {}
        win = rep.get("windows") or {}
        corr = (win.get("audio") or {}) if isinstance(win.get("audio"), dict) else {}
        checks = rep.get("checks") or []
        result.update({
            "ok": bool(rep.get("pass")) and rc == 0,
            "pass": bool(rep.get("pass")),
            "checks": len(checks),
            "checks_pass": sum(1 for c in checks if c.get("pass")),
            "failed_checks": [c.get("name") for c in checks if not c.get("pass")],
            "total_frames": win.get("total_frames", m.get("decoded_frame_pts_count")),
            "video_duration_sec": m.get("video_duration_sec"),
            "audio_duration_sec": (m.get("audio") or {}).get("duration_sec"),
            "av_delta_sec": m.get("av_delta_sec"),
            "av_delta_frames": m.get("av_delta_frames"),
            "audio_source_corr": corr.get("corr"),
            "audio_delay_frames": corr.get("delay_frames"),
            "splice_count": win.get("audio_splice_count"),
            "t_contiguous": win.get("t_contiguous"),
            "warnings": rep.get("warnings") or [],
        })
        if out_path.exists():
            result["out_size"] = out_path.stat().st_size
        if not JSON_MODE:
            out("")
            out("verify: %s   %d/%d checks" % ("PASS" if result.get("pass") else "FAIL",
                                               result.get("checks_pass", 0), result.get("checks", 0)))
            out("  总帧数: %s  视频 %.6fs  音频 %ss  A/V %+.6fs (%+.3f 帧)"
                % (result.get("total_frames"), result.get("video_duration_sec") or 0,
                   result.get("audio_duration_sec"), result.get("av_delta_sec") or 0,
                   result.get("av_delta_frames") or 0))
            out("  音源相关: corr=%s delay=%s 帧  剪接点=%s  t_contiguous=%s"
                % (result.get("audio_source_corr"), result.get("audio_delay_frames"),
                   result.get("splice_count"), result.get("t_contiguous")))
            if result.get("warnings"):
                for w in result["warnings"]:
                    out("  [warn] %s" % w)
            if result.get("failed_checks"):
                for n in result["failed_checks"]:
                    out("  [FAIL] %s" % n)
            out("")
            out("%s  -> %s (%s B)" % ("OK" if result["ok"] else "FAIL", out_path,
                                      result.get("out_size")))
            out("报告: %s" % report_path)
        return (RC_OK if result["ok"] else RC_FAIL), result

    result["error"] = "报告未生成"
    return RC_FAIL, result


# ------------------------------------------------------------------ qc
def _snapshot(dirpath: Path) -> dict:
    snap = {}
    if not dirpath.exists():
        return snap
    for p in dirpath.rglob("*"):
        if p.is_file():
            try:
                st = p.stat()
                snap[str(p)] = (st.st_mtime_ns, st.st_size)
            except OSError:
                pass
    return snap


def cmd_qc(args) -> tuple[int, dict]:
    tag = args.tag
    result: dict = {"cmd": "qc", "tag": tag, "ok": True, "skipped": False, "reports": []}
    script = _find_qc_script(tag, getattr(args, "script", None))
    if script is None:
        result["skipped"] = True
        result["reason"] = "找不到 tag 专用 QC 脚本（%s/qc_%s.py 或 *_%s_qc.py）" % (QC_DIR, tag, tag)
        if not JSON_MODE:
            out("== mvpipe qc: tag=%s ==" % tag)
            out("SKIP  没有 %s 的 QC 入口；现有 QC 见 %s" % (tag, QC_DIR))
        return RC_OK, result
    result["script"] = str(script)

    # 没有 tela 渲染可 QC 时跳过（避免生成空报告/覆盖别人的报告）
    st = None
    try:
        st = load_state(tag)
    except Exception:  # noqa: BLE001
        pass
    renders = []
    if st:
        renders = [tela_path(tag, w) for w in st.get("windows", []) if tela_path(tag, w).exists()]
    n_total = len(st.get("windows") or []) if st else 0
    result["renders"] = len(renders)
    result["windows"] = n_total
    if n_total and not renders:
        result["skipped"] = True
        result["reason"] = "缺 %d 个 tela 渲染，暂无可 QC 的成片" % n_total
        if not JSON_MODE:
            out("== mvpipe qc: tag=%s ==" % tag)
            out("SKIP  没有 tela 输出（0/%d），先跑 run 的 tela 阶段" % n_total)
        return RC_OK, result

    cmd = [str(PY), str(script)]
    if _supports_mode(script):
        cmd += ["--mode", getattr(args, "mode", None) or "windows"]
    if not JSON_MODE:
        out("== mvpipe qc: tag=%s ==" % tag)
        out("脚本: %s" % script)
        out("渲染: %d/%d windows  -> %s" % (len(renders), n_total,
                                            ", ".join(str(r.parent.name) for r in renders)))
        out("")
    before = _snapshot(QC_DIR)
    rc, text = run_capture(cmd, cwd=RD, timeout=float(args.timeout),
                           log_path=RUNS / tag / "qc.log")
    after = _snapshot(QC_DIR)
    changed = sorted(set(after) - set(before) | {k for k in before.keys() & after.keys()
                                                 if before[k] != after[k]})
    # 报告优先输出 json/md/csv；png 等也列出但置后
    rep_rank = lambda p: (0 if p.endswith(".json") else 1 if p.endswith(".md") else
                          2 if p.endswith(".csv") else 3, p)
    result["reports"] = sorted(changed, key=rep_rank)[:40]
    result["exit_code"] = rc
    result["log"] = str(RUNS / tag / "qc.log")
    result["ok"] = rc == 0
    if not JSON_MODE:
        out("")
        if result["reports"]:
            out("QC 产出/更新（%d 个）：" % len(result["reports"]))
            for p in result["reports"]:
                out("  %s" % p)
        else:
            out("QC 没有写出文件（rc=%s）" % rc)
        out("")
        out("%s  qc rc=%s" % ("OK" if rc == 0 else "FAIL", rc))
        if rc != 0:
            err(tail(text, 25))
    return (RC_OK if rc == 0 else RC_FAIL), result


# ------------------------------------------------------------------ all
def cmd_all(args) -> tuple[int, dict]:
    agg: dict = {"cmd": "all", "ok": False, "tag": args.tag, "timings": {}}
    t0 = time.time()
    rc, run_res = cmd_run(args)
    agg["run"] = run_res
    agg["timings"]["run_s"] = round(time.time() - t0, 1)
    if rc != RC_OK:
        agg["failed_stage"] = "run"
        return RC_FAIL, agg

    t1 = time.time()
    rc, asm_res = cmd_assemble(args)
    agg["assemble"] = asm_res
    agg["timings"]["assemble_s"] = round(time.time() - t1, 1)
    if rc != RC_OK:
        agg["failed_stage"] = "assemble"
        return RC_FAIL, agg

    if getattr(args, "no_qc", False):
        agg["qc"] = {"skipped": True, "reason": "--no-qc"}
    else:
        t2 = time.time()
        rc, qc_res = cmd_qc(args)
        agg["qc"] = qc_res
        agg["timings"]["qc_s"] = round(time.time() - t2, 1)
        if rc != RC_OK:
            agg["failed_stage"] = "qc"
            return RC_FAIL, agg

    agg["ok"] = True
    agg["total_s"] = round(time.time() - t0, 1)
    return RC_OK, agg


# ------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mvpipe.py",
        description="R07 舞蹈窗口 MV 单一入口（doctor / run / assemble / qc / all）。"
                    "各阶段用 subprocess 调用既有脚本；产物写 rd/mvpipe/runs/<tag>/。",
        epilog="典型用法：\n"
               "  python mvpipe.py doctor\n"
               "  python mvpipe.py run --source <source.mp4> --sheet <ref.jpg> --t0 89.0 --windows 3 --tag w04\n"
               "  python mvpipe.py assemble --tag w04 --out r14/mv_w04.mp4\n"
               "  python mvpipe.py qc --tag w04\n"
               "  python mvpipe.py all --source <...> --sheet <...> --t0 89.0 --windows 3 --tag w04\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON（stdout 只有 JSON）")
    ap.add_argument("--version", action="version", version="mvpipe 1.0 (R07)")

    sub = ap.add_subparsers(dest="command", required=True, metavar="{doctor,run,assemble,qc,all}")

    def common(sp):
        sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="输出机器可读 JSON 摘要")
        return sp

    p = common(sub.add_parser("doctor", help="环境自检（python/blender/ffmpeg/gvhmr/serve/GPU 锁/角色图/manifest）",
                              description="逐项检查产线依赖，FAIL 时给修法。"))
    p.set_defaults(func=cmd_doctor)

    p = common(sub.add_parser("run", help="按 t0 起连续窗口调用 r14_window_batch.py（124f/24fps/1344x768）",
                              description="调用 mocap/r14_window_batch.py 跑 cut->mocap->json->guide->tela。"
                                          "窗口 t_k = t0 + k*124/24（精确连续）。失败保留阶段，可 --from-stage 续跑。",
                              formatter_class=argparse.RawDescriptionHelpFormatter,
                              epilog="示例：\n"
                                     "  python mvpipe.py run --source D:/.../source.mp4 --sheet r11/shots/01_.../ref.jpg "
                                     "--t0 89.0 --windows 3 --tag w04\n"
                                     "  python mvpipe.py run ... --from-stage tela   # 只重跑 tela\n"))
    p.add_argument("--source", help="原版舞蹈影片（默认 %s）" % SRC_DEFAULT)
    p.add_argument("--sheet", help="三视图角色图（默认 %s）" % SHEET_DEFAULT)
    p.add_argument("--t0", type=float, default=None,
                   help="第一个窗口在原片时间轴上的秒数（如 89.0）；续跑可省略，沿用已有 state 的首窗 t")
    p.add_argument("--windows", type=int, default=3, help="窗口数量（默认 3）")
    p.add_argument("--tag", required=True, help="批次标签（如 w04；state=rd/r14/windows_<tag>.json）")
    p.add_argument("--start-idx", type=int, default=None,
                   help="窗口编号起始（默认：已有 state 则沿用其首个 idx，否则 101）")
    p.add_argument("--frames", type=int, default=FRAMES, help="每窗帧数（默认 124）")
    p.add_argument("--size", default="%dx%d" % (WIDTH, HEIGHT), help="输出尺寸（默认 1344x768）")
    p.add_argument("--from-stage", choices=STAGE_ORDER, default="cut", help="从哪个阶段开始（默认 cut）")
    p.add_argument("--until-stage", choices=STAGE_ORDER, default="tela", help="到哪个阶段结束（默认 tela）")
    p.add_argument("--no-lock", action="store_true", help="不接管 gpu_sched 锁（外部已持有）")
    p.add_argument("--dry-run", action="store_true", help="只打印各窗文件存在情况，不实际渲染")
    p.add_argument("--timeout", type=float, default=14400, help="整批超时秒数（默认 4h）")
    p.set_defaults(func=cmd_run)

    p = common(sub.add_parser("assemble", help="拼窗口+原片音轨并跑 21 项 verify（缺 clip 时清楚报缺）",
                              description="读 rd/r14/windows_<tag>.json，调用 r13/mv/mv_assemble_windows.py；"
                                          "缺 tela clip 时不崩溃，逐条报告并 exit 2。",
                              formatter_class=argparse.RawDescriptionHelpFormatter,
                              epilog="示例：\n"
                                     "  python mvpipe.py assemble --tag w04 --out r14/mv_w04.mp4\n"
                                     "  python mvpipe.py assemble --tag w04 --allow-gaps --mark-gaps-cut\n"))
    p.add_argument("--tag", required=True, help="批次标签")
    p.add_argument("--out", help="输出 mp4（默认 r14/mv_<tag>.mp4）")
    p.add_argument("--windows", help="可选：直接给 windows json（跳过 state）")
    p.add_argument("--source", help="原片（默认 state.src，即 r14_window_batch 的 SRC）")
    p.add_argument("--frames", type=int, default=FRAMES)
    p.add_argument("--fps", type=float, default=FPS)
    p.add_argument("--width", type=int, default=WIDTH)
    p.add_argument("--height", type=int, default=HEIGHT)
    p.add_argument("--require-contiguous", action="store_true",
                   help="要求窗口精确连续（5.166667s±0.5 帧），否则 exit 2")
    p.add_argument("--allow-gaps", action="store_true", help="允许窗口间距不等（有意跳跃）")
    p.add_argument("--mark-gaps-cut", action="store_true", help="把有 gap 的段在 windows json 标 cut=true（有意跳跃）")
    p.add_argument("--no-verify", action="store_true", help="只拼片，不跑 verify")
    p.add_argument("--timeout", type=float, default=3600)
    p.set_defaults(func=cmd_assemble)

    p = common(sub.add_parser("qc", help="调用 tag 对应的 QC 脚本并打印报告路径",
                              description="按 qc_<tag>.py / *_<tag>_qc.py 找 QC 入口；无 tela 渲染时 SKIP。"
                                          "当前 w04 对应 r13/qc/r04_w04_qc.py（--mode windows）。"))
    p.add_argument("--tag", required=True, help="批次标签（如 w04）")
    p.add_argument("--script", help="可选：显式指定 QC 脚本（相对 rd 或绝对路径）")
    p.add_argument("--mode", default="windows", help="传给支持 --mode 的脚本（默认 windows）")
    p.add_argument("--timeout", type=float, default=3600)
    p.set_defaults(func=cmd_qc)

    p = common(sub.add_parser("all", help="run + assemble + qc 一条龙（失败即停，保留已完成阶段）",
                              description="依次跑 run -> assemble -> qc；任一阶段失败即停并返回 exit 2，"
                                          "已完成阶段与 state 保留。"))
    p.add_argument("--source")
    p.add_argument("--sheet")
    p.add_argument("--t0", type=float, default=None,
                   help="首个窗口秒数；已有 state 的续跑可省略")
    p.add_argument("--windows", type=int, default=3)
    p.add_argument("--tag", required=True)
    p.add_argument("--start-idx", type=int, default=None)
    p.add_argument("--frames", type=int, default=FRAMES)
    p.add_argument("--size", default="%dx%d" % (WIDTH, HEIGHT))
    p.add_argument("--from-stage", choices=STAGE_ORDER, default="cut")
    p.add_argument("--until-stage", choices=STAGE_ORDER, default="tela")
    p.add_argument("--no-lock", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out")
    p.add_argument("--require-contiguous", action="store_true")
    p.add_argument("--allow-gaps", action="store_true")
    p.add_argument("--mark-gaps-cut", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--no-qc", action="store_true")
    p.add_argument("--timeout", type=float, default=14400)
    p.set_defaults(func=cmd_all)
    return ap


def main(argv=None) -> int:
    global JSON_MODE
    ap = build_parser()
    args = ap.parse_args(argv)
    JSON_MODE = bool(getattr(args, "json", False))
    try:
        rc, result = args.func(args)
    except KeyboardInterrupt:
        err("[mvpipe] interrupted")
        return 130
    except Exception as e:  # noqa: BLE001
        if JSON_MODE:
            print(json.dumps({"ok": False, "cmd": getattr(args, "command", None),
                              "error": str(e)}, ensure_ascii=False, indent=2))
        else:
            err("[mvpipe][ERROR] %s" % e)
        return RC_FAIL
    if JSON_MODE:
        result = dict(result or {})
        result.setdefault("ok", rc == 0)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
