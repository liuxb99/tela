# -*- coding: utf-8 -*-
"""mvpipe.py -- R15 单一入口：舞蹈窗口 MV 产线（guide / run / assemble / qc / all）。

设计原则
  * 纯 CLI 薄封装：不 import r14_window_batch.py / mv_assemble_windows.py / qc 脚本的内部函数，
    一律用 subprocess 调用，各脚本仍可独立演进。
  * 角色配置全部来自 rd/mvpipe/profiles/<name>.json（sheet / costume_anchor / prompt /
    prompt_neg / seed 策略 / 几何 / source / guide backend / 舞蹈段落）；本文件不含任何
    角色专属字符串。默认 profile = profiles/ 下唯一 *.json（当前 baosi_r14），R11 加第二
    角色后必须用 --profile 指定。
  * guide backend 两种：
      mannequin  Blender 程序化刚性人体（rd/mocap/r14_mannequin_guide.py），不依赖 GLB
                 skinning，是 R15 fast mode（workbench 需 GPU；纯 CPU 用 --engine cycles）。
      glb        正式 GLB 蒙皮：先过 glb_validate.py（skins/joints>=20/JOINTS_0+WEIGHTS_0），
                 当前盘上没有可用 rig 且渲染器待接，所以只做校验 + 明确 gate，不静默退化。
  * 只写 rd/mvpipe/ 下的运行产物（runs/<tag>/：日志、windows_build.json、报告/清单副本）；
    成片默认写到 rd/r14/mv_<tag>.mp4（Lead 指定的交付路径），其余既有文件一律只读。
  * 失败保留已完成阶段：run 直接调用 r14_window_batch.py（它把每窗 5 阶段 flag 写在
    rd/r14/windows_<tag>.json，可 --from-stage 续跑）；mvpipe 失败时打印续跑命令。
  * --json 输出机器可读摘要（stdout 只有一个 JSON；子进程输出转 stderr）。

子命令
  doctor    环境自检：python/blender/ffmpeg/ffprobe/gvhmr/h3 serve/GPU 锁/guide backend/manifest
  guide     生成 guide（--backend mannequin 现场渲染；--backend glb 校验后 gate），写 guide manifest
  run       按 t0 起连续窗口调用 r14_window_batch.py；可用 --guide-dir 注入外部已渲染 guide
  assemble  读 windows state，拼窗口 + 原片音轨（mv_assemble_windows.py）+ 21 项 verify
  qc        调用 tag 对应的 QC harness（当前 r04_w04_qc.py 支持 --mode windows），打印报告路径
  all       run -> assemble -> qc 一条龙

用法示例
  python mvpipe.py doctor
  python mvpipe.py guide --motion r14/windows/wA/w301/motion.json --tag probe_301 --engine cycles
  python mvpipe.py guide --backend glb --glb h3d/output/baosi_hull3.glb
  python mvpipe.py run --t0 89.0 --windows 3 --tag w04
  python mvpipe.py run --backend glb --guide-dir mvpipe/runs/guides_w04 --tag w04
  python mvpipe.py assemble --tag w04 --out r14/mv_w04.mp4
  python mvpipe.py qc --tag w04
  python mvpipe.py all --t0 89.0 --windows 3 --tag w04
  python mvpipe.py doctor --json

退出码：0 成功（qc 无渲染可跑时也算 SKIP/成功），2 任一阶段失败（doctor 有 FAIL / guide
失败或 gate / run 失败 / assemble 缺 clip 或 verify FAIL / qc 失败）。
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide_backends as gb  # noqa: E402  （同目录自有模块，仅标准库）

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
MOCAP = RD / "mocap"
PROFILES = MV / "profiles"
MANNEQUIN = MOCAP / "r14_mannequin_guide.py"
GLB_RENDER = MV / "glb_guide_render.py"
RIG_BLEND = MOCAP / "r09" / "rigged_fast.blend"
GUIDE_RUNS = RUNS / "guide"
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

    # 9. profile（角色配置）+ 其路径 + guide backend
    rt = None
    try:
        rt = gb.profile_runtime(getattr(args, "profile", None))
        info["profile"] = {"name": rt["name"], "path": str(rt["profile_path"])}
        miss = [k for k, p in (("sheet", rt["sheet"]), ("source", rt["source"]),
                               ("costume_anchor", rt["costume_anchor"])) if p is not None and not p.exists()]
        add("profile (角色配置)", not miss,
            "%s -> %s" % (rt["profile_path"], rt["name"]) +
            ("；缺文件: %s" % ", ".join(miss) if miss else
             ("；sheet/source 齐全；anchor=null（允许）" if rt["costume_anchor"] is None
              else "；sheet/source/anchor 齐全")),
            "修 profile 里的路径，或把文件放回 rd/ 对应位置；R11 多角色用 --profile 指定")
    except Exception as e:  # noqa: BLE001
        msg = "%s" % e
        if "profiles/ 下有" in msg and "必须用 --profile" in msg:
            # R11 多角色：默认解析本来就该报歧义，不算 doctor FAIL；给 --profile 可细查
            names = ", ".join(p.stem for p in sorted(gb.PROFILES.glob("*.json"))) \
                if gb.PROFILES.exists() else ""
            add("profile (角色配置)", True,
                "%s（多角色为 R11 正常状态；可选: %s）" % (msg, names or "无"),
                "doctor --profile <name> 可检查某个角色；profile --check <name> 看字段级结果")
        else:
            add("profile (角色配置)", False, msg,
                "创建 rd/mvpipe/profiles/<name>.json（参考 baosi_r14.json）")

    if rt is not None:
        add("sheet (profile)", rt["sheet"].exists(), str(rt["sheet"]),
            "把三视图角色图放到 profile.sheet 指定路径")
        anchor_ok = rt["costume_anchor"] is None or rt["costume_anchor"].exists()
        add("costume anchor (profile)", anchor_ok,
            ("null（允许：无 anchor 时只传 sheet）" if rt["costume_anchor"] is None
             else "%s%s" % (rt["costume_anchor"], "" if anchor_ok else "（不存在；tela 会少一张服装参考）")),
            "把服装锚点图放到 profile.costume_anchor，或写 null（可选；R14 正式任务用了它）")

        src_ok = rt["source"].exists()
        src_detail = str(rt["source"])
        if src_ok:
            try:
                p = probe_video(rt["source"])
                src_detail += " -> %sx%s, %sf, %.3fs, audio=%s" % (
                    p["w"], p["h"], p["frames"], p["dur"], p["has_audio"])
                src_ok = bool(p["frames"]) and p["has_audio"]
            except Exception as e:  # noqa: BLE001
                src_ok, src_detail = False, "%s 探测失败: %s" % (rt["source"], e)
        else:
            src_detail += "（不存在）"
        add("source.mp4 (profile)", src_ok, src_detail,
            "确认原版 MV 路径；run/assemble 可用 --source 覆盖")

        # guide backend: mannequin（fast mode，不依赖 GLB skinning）
        man = rt["guide"]["mannequin"]
        man_ok = (which("blender", BLENDER_DEFAULT) is not None and man["script"].exists()
                  and man["rig_blend"].exists())
        man_detail = "blender=%s; 脚本=%s; rig=%s; %df@%s" % (
            which("blender", BLENDER_DEFAULT) or "缺", man["script"].name,
            man["rig_blend"].name, rt["frames"], man["engine"])
        add("guide backend: mannequin", man_ok, man_detail,
            "安装 Blender 5.2 / 恢复 r14_mannequin_guide.py 与 r09/rigged_fast.blend")

        # guide backend: glb（validator 可用 + 盘上候选统计；渲染器待接）
        try:
            rows = gb.scan_glbs(rt)
            n_ok = sum(1 for r in rows if r.get("ok"))
            best = next((r for r in rows if r.get("ok")), None)
            detail = ("validator 可用；扫描 %d 个 GLB，已绑定 %d 个" % (len(rows), n_ok))
            if best:
                detail += "（最佳: %s joints=%s）" % (Path(best["path"]).name, best.get("joints"))
            detail += "；渲染器 in=%s（未接时 --backend glb 会 gate）" % (
                rt["guide"]["glb"].get("renderer") or "未配置")
            add("guide backend: glb", True, detail,
                "R06/R07 接入正式 GLB 蒙皮渲染器后，把 profile.guide.glb.renderer 指向它；"
                "未绑定 GLB 会被 glb_validate 拒绝")
            info["glb_scan"] = {"scanned": len(rows), "rigged": n_ok,
                                "best": best["path"] if best else None}
        except Exception as e:  # noqa: BLE001
            add("guide backend: glb", False, "validator 不可用: %s" % e,
                "恢复 rd/mvpipe/glb_validate.py")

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
        return None, None
    src = re.search(r"^SRC\s*=\s*pathlib\.Path\(\s*r?['\"]([^'\"]+)['\"]", txt, re.M)
    sheet = re.search(r"^SHEET\s*=\s*str\(\s*RD\s*/\s*['\"]([^'\"]+)['\"]", txt, re.M)
    return (Path(src.group(1)) if src else None,
            (RD / sheet.group(1)) if sheet else None)


def _probe_guide(path: Path, frames: int) -> dict:
    p = gb.probe_media(path, count_frames=True)
    if p["frames"] != frames:
        raise RuntimeError("guide 帧数不符: %s -> %d 帧（要求 %d）" % (path, p["frames"], frames))
    if p["w"] != WIDTH or p["h"] != HEIGHT:
        raise RuntimeError("guide 分辨率不符: %s -> %dx%d（要求 %dx%d）"
                           % (path, p["w"], p["h"], WIDTH, HEIGHT))
    if abs(p["fps"] - FPS) > 0.01:
        raise RuntimeError("guide 帧率不符: %s -> %.3f（要求 %.0f）" % (path, p["fps"], FPS))
    return p


def _select_guides(guide_dir: Path, tag: str, start_idx: int, nwin: int, frames: int) -> list[dict]:
    """预检 --guide-dir：每窗一个 guide mp4，帧数/分辨率/帧率必须精确匹配。"""
    if not guide_dir.exists():
        raise RuntimeError("--guide-dir 不存在: %s" % guide_dir)
    files: list[dict] = []
    missing: list[str] = []
    for i in range(nwin):
        idx = start_idx + i
        cands = [guide_dir / ("guide_shot%02d_%s.mp4" % (idx, tag)),
                 guide_dir / ("guide_shot%02d.mp4" % idx),
                 guide_dir / ("w%03d.mp4" % idx)]
        found = next((c for c in cands if c.exists()), None)
        if found is None:
            wild = sorted(guide_dir.glob("*%03d*.mp4" % idx)) or sorted(guide_dir.glob("*%02d*.mp4" % idx))
            if len(wild) == 1:
                found = wild[0]
        if found is None:
            missing.append("guide_shot%02d_%s.mp4" % (idx, tag))
            continue
        files.append({"idx": idx, "path": found, "probe": _probe_guide(found, frames)})
    if missing:
        raise RuntimeError("--guide-dir 缺 %d/%d 段 guide：%s\n  目录: %s"
                           % (len(missing), nwin, ", ".join(missing), guide_dir))
    return files


def _inject_guides(files: list[dict], tag: str, start_idx: int) -> list[dict]:
    """把外部 guide 放到 batch 期望路径 OUTROOT/<tag>/wNNN/guide_shot<idx:02d>_<tag>.mp4。

    目标已存在且 hash 不同 => 拒绝覆盖（保护 r14 冻结产物）；相同则跳过复制。
    """
    rows: list[dict] = []
    for f in files:
        wname = "w%03d" % f["idx"]
        dest_dir = WINDOWS_ROOT / tag / wname
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / ("guide_shot%02d_%s.mp4" % (f["idx"], tag))
        src = f["path"]
        sha = gb.sha256_file(src)
        copied = False
        if dest.exists():
            if gb.sha256_file(dest) != sha:
                raise RuntimeError("目标已存在不同内容的 guide，拒绝覆盖（r14 冻结产物）: %s" % dest)
        else:
            shutil.copy2(src, dest)
            copied = True
        rows.append({"idx": f["idx"], "src": str(src), "dest": str(dest),
                     "src_sha256": sha, "dest_sha256": gb.sha256_file(dest),
                     "size": dest.stat().st_size, "copied": copied, "probe": f["probe"]})
    return rows


def cmd_run(args) -> tuple[int, dict]:
    tag = args.tag
    rt = gb.profile_runtime(getattr(args, "profile", None))
    backend = getattr(args, "backend", None) or rt["guide"]["default_backend"]
    guide_dir_arg = getattr(args, "guide_dir", None)
    guide_dir = Path(guide_dir_arg) if guide_dir_arg else None
    if guide_dir is not None and not guide_dir.is_absolute():
        guide_dir = RD / guide_dir
    source = Path(args.source).resolve() if args.source else rt["source"]
    sheet = Path(args.sheet).resolve() if args.sheet else rt["sheet"]
    if not source.exists():
        raise RuntimeError("--source 不存在: %s" % source)
    if not sheet.exists():
        raise RuntimeError("--sheet 不存在: %s" % sheet)
    if not PY.exists():
        raise RuntimeError("产线 python 不存在: %s" % PY)
    if not BATCH.exists():
        raise RuntimeError("找不到 %s" % BATCH)

    # R15: r14_window_batch.py 已接受 --profile（source/sheet/anchor/prompt/geometry/seed 全部来自 profile），
    # 所以有 profile 时不再需要拦「硬编码」；没有 profile 时仍按旧规则早失败。
    _batch_has_profile = "--profile" in BATCH.read_text(encoding="utf-8", errors="replace")
    _profile_arg = None
    if _batch_has_profile and getattr(args, "profile", None):
        _profile_arg = str(rt["profile_path"])
    if _profile_arg is None:
        hard_src, hard_sheet = _batch_hardcoded()
    else:
        hard_src, hard_sheet = None, None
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

    if backend not in ("mannequin", "glb"):
        raise RuntimeError("--backend 只支持 mannequin|glb（收到 %r）" % backend)
    if backend == "glb" and guide_dir is None:
        raise RuntimeError(
            "backend=glb 需要 --guide-dir：mvpipe 目前只接 mannequin 现场渲染器；GLB 蒙皮渲染器\n"
            "  （r13_guide_render.py 是已知损坏的旧路径）R06/R07 待接。\n"
            "  处理：① --backend mannequin 现场渲染；或 ② 把别处渲染好的 guide mp4 放进一个目录，\n"
            "  用 --backend glb --guide-dir <dir> 注入（仍用原片音轨 + 同一套 assemble/verify）。")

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

    # 外部 guide 预检（在渲染任何东西之前失败，避免白跑）
    guide_files: list[dict] = []
    if guide_dir is not None:
        guide_files = _select_guides(guide_dir, tag, start_idx, nwin, frames)

    run_dir = RUNS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = run_dir / ("run_%s.log" % stamp)

    base_cmd = [str(PY), str(BATCH), "--times", ",".join("%.6f" % t for t in times),
                "--tag", tag, "--start-idx", str(start_idx),
                "--frames", str(frames), "--size", args.size,
                "--out-dir", "r14/windows"]
    if _profile_arg:
        base_cmd += ["--profile", _profile_arg]
    if args.no_lock:
        base_cmd.append("--no-lock")
    if args.dry_run:
        base_cmd.append("--dry-run")

    out("== mvpipe run: tag=%s t0=%.6f windows=%d ==" % (tag, t0v, nwin))
    out("窗口 t: %s" % ", ".join("%.6f" % t for t in times))
    out("profile=%s  backend=%s  start-idx=%d  from=%s until=%s%s"
        % (rt["name"], backend, start_idx, args.from_stage, args.until_stage,
           "  (dry-run)" if args.dry_run else ""))
    if guide_dir is not None:
        out("guide-dir=%s（%d 段外部 guide%s）"
            % (guide_dir, len(guide_files),
               "；两段式 json -> 注入 -> tela" if args.from_stage == "cut" else "；续跑，不再注入"))
    out("log: %s" % log_path)
    t0 = time.time()
    texts: list[str] = []
    injection: list[dict] = []
    rc, text = 0, ""

    if guide_dir is not None and args.from_stage == "cut" and not args.dry_run:
        phase1 = list(base_cmd) + ["--from-stage", "cut", "--until-stage", "json"]
        rc, text = run_capture(phase1, cwd=RD, timeout=float(args.timeout), log_path=log_path)
        texts.append(text)
        if rc == 0:
            injection = _inject_guides(guide_files, tag, start_idx)
            write_json(run_dir / "guide_injection.json",
                       {"tag": tag, "backend": backend, "guide_dir": str(guide_dir),
                        "profile": rt["name"], "injected": injection,
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%S")})
            phase2 = list(base_cmd) + ["--from-stage", "tela", "--until-stage", args.until_stage]
            log2 = run_dir / ("run_%s_inject.log" % stamp)
            rc, text2 = run_capture(phase2, cwd=RD, timeout=float(args.timeout), log_path=log2)
            texts.append(text2)
    else:
        cmd = list(base_cmd) + ["--from-stage", args.from_stage, "--until-stage", args.until_stage]
        rc, text = run_capture(cmd, cwd=RD, timeout=float(args.timeout), log_path=log_path)
        texts.append(text)
    wall = round(time.time() - t0, 1)
    text = "\n".join(x for x in texts if x)

    result: dict = {"cmd": "run", "ok": rc == 0, "tag": tag, "times": times,
                    "start_idx": start_idx, "exit_code": rc, "wall_s": wall,
                    "profile": rt["name"], "backend": backend,
                    "guide_dir": str(guide_dir) if guide_dir else None,
                    "guide_injection": injection,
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

    # 运行清单：记录 backend/profile/guide 注入（含 sha256），便于 R15 复盘
    run_manifest = run_dir / ("run_%s.json" % stamp)
    write_json(run_manifest, {
        "tag": tag, "profile": rt["name"], "profile_path": str(rt["profile_path"]),
        "backend": backend,
        "guide_dir": str(guide_dir) if guide_dir else None,
        "guide_injection": injection,
        "times": times, "start_idx": start_idx, "frames": frames, "size": args.size,
        "from_stage": args.from_stage, "until_stage": args.until_stage,
        "wall_s": wall, "utc": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "windows": [{k: w.get(k) for k in ("name", "idx", "t", "stages", "mocap_s", "tela_s", "tela")}
                    for w in result["windows"]],
    })
    result["run_manifest"] = str(run_manifest)
    return RC_OK, result


# ------------------------------------------------------------------ guide
def _cmd_guide_glb(args, rt: dict, result: dict) -> tuple[int, dict]:
    """glb backend：先校验；未绑定 -> 明确拒绝；已绑定 -> 调 glb_guide_render.py 真渲染。"""
    try:
        w, h = [int(x) for x in str(result["res"]).lower().split("x")]
    except Exception:  # noqa: BLE001
        w, h = WIDTH, HEIGHT
    rows: list[dict] = []
    explicit = getattr(args, "glb", None)
    if explicit:
        glb_path = Path(explicit)
        if not glb_path.is_absolute():
            glb_path = RD / glb_path
        if not glb_path.exists():
            raise RuntimeError("--glb 不存在: %s" % glb_path)
        val = gb.validate_glb(glb_path, rt)
    else:
        rows = gb.scan_glbs(rt)
        candidates = [r for r in rows if r.get("ok")]
        if candidates:
            val = candidates[0]
        elif rows:
            val = rows[0]
        else:
            raise RuntimeError("候选目录没有 .glb：%s" % ", ".join(str(d) for d in rt["guide"]["glb"]["candidate_dirs"]))
    result.update({"glb": val.get("path"), "validation": val, "scanned": len(rows)})

    if not JSON_MODE:
        out("== mvpipe guide: backend=glb profile=%s ==" % rt["name"])
        out("glb: %s" % val.get("path"))
        out("校验: %s  skins=%s joints=%s skinned_meshes=%s animations=%s"
            % ("PASS" if val.get("ok") else "FAIL", val.get("skins"), val.get("joints"),
               val.get("skinned_meshes"), val.get("animations")))
        for r in val.get("reasons") or []:
            out("  - %s" % r)
        if rows and not explicit:
            out("候选目录共 %d 个 GLB，已绑定 %d 个" % (len(rows), sum(1 for r in rows if r.get("ok"))))

    if not val.get("ok"):
        result.update({"ok": False, "error_code": "glb_validation_failed",
                       "error": "GLB 未绑定（skins/关节/蒙皮权重不足），不能作为正式 guide 来源"})
        if not JSON_MODE:
            err("")
            err("[mvpipe][guide] FAIL: 该 GLB 未通过 rig 校验，拒绝进入 glb backend。")
            err("  快速替代: --backend mannequin（同样 124f/1344x768/24fps，不依赖 GLB skinning）")
            if explicit:
                err("  可先看: python mvpipe/glb_validate.py %s" % explicit)
        return RC_FAIL, result

    # 校验通过：有配置渲染器就真的渲染；否则保留 gate 并给出明确原因
    renderer_val = rt["guide"]["glb"].get("renderer")
    renderer = Path(renderer_val) if renderer_val else GLB_RENDER
    if not renderer.is_absolute():
        renderer = RD / renderer
    if not renderer.exists():
        result.update({"ok": False, "error_code": "glb_renderer_not_attached",
                       "error": "GLB rig 校验通过，但 GLB 蒙皮渲染器尚未配置/存在: %s" % renderer})
        if not JSON_MODE:
            err("")
            err("[mvpipe][guide] GATE: GLB rig 校验通过（skins=%s joints=%s skinned=%s），"
                "但渲染器不存在: %s" % (val.get("skins"), val.get("joints"),
                                     val.get("skinned_meshes"), renderer))
            err("  处理: 把 profile.guide.glb.renderer 指向 glb_guide_render.py，"
                "或恢复 mvpipe/glb_guide_render.py")
            err("  当前可用: --backend mannequin（fast mode），或 --guide-dir 注入外部已渲染 guide。")
        return RC_FAIL, result

    if not args.motion:
        raise RuntimeError("--backend glb 需要 --motion <motion.json>（GLB 渲染器需要动作数据）")
    motion = Path(args.motion)
    if not motion.is_absolute():
        motion = RD / motion
    if not motion.exists():
        raise RuntimeError("--motion 不存在: %s" % motion)

    idx = args.shot
    if idx is None:
        m = re.search(r"(?:^|[\\/])w(\d+)|shot_?(\d+)", str(motion))
        if not m:
            raise RuntimeError("无法从 --motion 路径推断窗口编号，请给 --shot")
        idx = int(next(g for g in m.groups() if g))
    tag = args.tag or "glb"
    out_arg = args.out or ("mvpipe/runs/guide/" + tag)
    out_dir = Path(out_arg)
    if not out_dir.is_absolute():
        out_dir = RD / out_dir
    try:
        rel_out = out_dir.resolve().relative_to(RD.resolve()).as_posix()
    except ValueError as e:
        raise RuntimeError("--out 必须在 rd 内（相对路径以 rd 为根）: %s" % out_dir) from e
    mode = getattr(args, "mode", None) or "retarget"
    samples = int(getattr(args, "samples", None) or rt["guide"]["glb"].get("samples") or 12)
    engine = args.engine or "cycles"
    result["engine"] = engine
    cmd = [str(blender_bin()), "-b", "-P", str(renderer), "--",
           "--glb", str(glb_path), "--motion", str(motion), "--shot", str(idx),
           "--out", rel_out, "--tag", tag, "--engine", engine,
           "--samples", str(samples), "--mode", mode]
    only = getattr(args, "only", None)
    if only:
        cmd += ["--frames", str(only)]

    run_dir = RUNS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / ("guide_%03d_glb.log" % idx)
    guide_path = out_dir / ("guide_shot%02d_glb_%s.mp4" % (idx, tag))
    metrics_path = out_dir / ("mvpipe_glb_metrics_shot%02d_glb_%s.json" % (idx, tag))
    result.update({"shot": idx, "motion": str(motion), "command": cmd,
                   "guide": str(guide_path), "metrics": str(metrics_path),
                   "mode": mode, "samples": samples, "log": str(log_path),
                   "joints": val.get("joints"), "skins": val.get("skins"),
                   "weights_source": "rd/mocap/out_shot01/hull_weights.json (r09 fallback)",
                   "verdict_hint": "GLB guide quality is expected to be poor: r09 bone-heat failed;"
                                   " see rd/mvpipe/R15_GLB.md"})
    if not JSON_MODE:
        out("glb: %s（joints=%s skins=%s）" % (glb_path, val.get("joints"), val.get("skins")))
        out("motion: %s（shot=%d）" % (motion, idx))
        out("mode: %s  engine: %s  samples: %d（GPU 生产任务期间请保持 cycles/CPU）"
            % (mode, engine, samples))
        out("命令: %s" % subprocess.list2cmdline(cmd))
        out("输出: %s" % guide_path)
    t0 = time.time()
    wall = 0.0
    skip_render = False
    if getattr(args, "reuse", False) and guide_path.exists():
        try:
            p0 = _probe_guide(guide_path, int(args.frames or FRAMES))
        except Exception:  # noqa: BLE001
            p0 = None
        if p0 and p0["w"] == w and p0["h"] == h and p0["frames"] == int(args.frames or FRAMES):
            skip_render = True
            result["reuse"] = True
            if not JSON_MODE:
                out("复用已存在 guide（--reuse）: %s" % guide_path)
    if not skip_render:
        rc, text = run_capture(cmd, cwd=RD, timeout=float(args.timeout), log_path=log_path)
        wall = round(time.time() - t0, 2)
    else:
        rc, text = 0, ""
    result["wall_s"] = wall
    if rc != 0:
        result.update({"exit_code": rc, "error": "GLB guide 渲染失败（rc=%s）" % rc})
        if not JSON_MODE:
            err("[mvpipe][guide] FAIL rc=%s；log=%s" % (rc, log_path))
            err(tail(text, 30))
        return RC_FAIL, result

    if only:
        montage = out_dir / ("montage_shot%02d_glb_%s.png" % (idx, tag))
        subset = [int(x) for x in str(only).split(",") if x.strip()]
        manifest = {
            "schema": "mvpipe-guide-manifest/2", "backend": "glb", "profile": rt["name"],
            "profile_path": str(rt["profile_path"]), "frozen": rt.get("frozen"),
            "subset_frames": subset, "montage": str(montage) if montage.exists() else None,
            "shot": idx, "motion": str(motion), "motion_sha256": gb.sha256_file(motion),
            "glb": str(glb_path), "glb_sha256": gb.sha256_file(glb_path),
            "validation": {k: val.get(k) for k in ("ok", "skins", "joints", "skinned_meshes",
                                                   "animations", "reasons")},
            "weights_source": result["weights_source"], "mode": mode, "engine": engine,
            "samples": samples, "command": cmd, "wall_s": wall,
            "s_per_frame": round(wall / float(len(subset)), 3) if subset else None,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": "subset debug render (--only)；不是 124f 正式 guide，不要拿去 tela",
        }
        manifest_path = run_dir / ("guide_%03d_glb_subset.json" % idx)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
        result.update({"ok": True, "subset": True, "manifest": str(manifest_path),
                       "montage": manifest["montage"], "s_per_frame": manifest["s_per_frame"]})
        if not JSON_MODE:
            out("子集渲染完成（%d 帧）：%s" % (len(subset), manifest["montage"]))
            out("耗时 %.1fs（%.2f s/frame，仅调试；正式 guide 不要带 --only）"
                % (wall, manifest["s_per_frame"] or 0))
            out("manifest: %s" % manifest_path)
        return RC_OK, result

    if not guide_path.exists():
        cands = sorted(out_dir.glob("guide_shot*_glb*.mp4"))
        raise RuntimeError("渲染返回 0 但找不到 %s；目录下: %s"
                          % (guide_path, [c.name for c in cands]))
    frames = int(args.frames or FRAMES)
    probe = _probe_guide(guide_path, frames)
    if probe["w"] != w or probe["h"] != h:
        raise RuntimeError("glb guide 分辨率 %dx%d != 请求 %dx%d: %s"
                          % (probe["w"], probe["h"], w, h, guide_path))
    metrics = {}
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            metrics = {}
    manifest = {
        "schema": "mvpipe-guide-manifest/2", "backend": "glb", "profile": rt["name"],
        "profile_path": str(rt["profile_path"]), "frozen": rt.get("frozen"),
        "guide": str(guide_path), "out": str(out_dir), "shot": idx,
        "motion": str(motion), "motion_sha256": gb.sha256_file(motion),
        "glb": str(glb_path), "glb_sha256": gb.sha256_file(glb_path),
        "validation": {k: val.get(k) for k in ("ok", "skins", "joints", "skinned_meshes",
                                               "animations", "reasons")},
        "weights_source": result["weights_source"],
        "mode": mode, "engine": engine, "samples": samples,
        "params": {"res": str(result["res"]), "frames": frames, "engine": engine, "samples": samples},
        "command": cmd, "wall_s": wall,
        "s_per_frame": (round(wall / float(frames), 3) if wall
                        else (metrics.get("s_per_frame") if metrics else None)),
        "metrics": metrics, "probe": probe,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": "EXPECTED_UNUSABLE: r09 fallback weights; quantify in R15_GLB.md",
    }
    manifest_path = run_dir / ("guide_%03d_glb.json" % idx)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result.update({"ok": True, "manifest": str(manifest_path), "probe": probe,
                   "s_per_frame": manifest["s_per_frame"]})
    if not JSON_MODE:
        out("完成: %s（%d 帧 %.3fs @%.2ffps，%.1f KB）"
            % (guide_path, probe["frames"], probe.get("dur") or 0.0, probe["fps"],
               guide_path.stat().st_size / 1024.0))
        out("耗时: %.1fs（%.2f s/frame）" % (wall, manifest["s_per_frame"] or 0))
        out("manifest: %s" % manifest_path)
        out("诚实结论: r09 fallback 权重 → GLB guide 预期不可用；见 R15_GLB.md")
    return RC_OK, result


def cmd_guide(args) -> tuple[int, dict]:
    rt = gb.profile_runtime(getattr(args, "profile", None))
    backend = args.backend or rt["guide"]["default_backend"]
    if backend not in ("mannequin", "glb"):
        raise RuntimeError("--backend 只支持 mannequin|glb（收到 %r）" % backend)
    tag = args.tag or "guide"
    frames = int(args.frames or rt["frames"])
    res = args.res or ("%dx%d" % (rt["width"], rt["height"]))
    try:
        w, h = [int(x) for x in res.lower().split("x")]
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("--res 格式应为 WxH（如 1344x768），收到 %r" % res) from e
    engine = args.engine or rt["guide"]["mannequin"]["engine"]
    result: dict = {"cmd": "guide", "ok": False, "backend": backend, "profile": rt["name"],
                    "profile_path": str(rt["profile_path"]), "frames": frames, "res": res,
                    "engine": engine, "tag": tag}

    if backend == "glb":
        return _cmd_guide_glb(args, rt, result)

    if not args.motion:
        raise RuntimeError("--backend mannequin 需要 --motion <motion.json>"
                           "（每窗产出 rd/r14/windows/<tag>/wNNN/motion.json）")
    motion = Path(args.motion)
    if not motion.is_absolute():
        motion = RD / motion
    out_arg = args.out or ("mvpipe/runs/guide/" + tag)
    plan = gb.mannequin_plan(rt, motion, out_arg, idx=args.shot, tag=args.tag or "",
                             engine=engine, frames=frames, res=res)
    if plan["expected"]["w"] != w or plan["expected"]["h"] != h:
        raise RuntimeError("--res 与 plan 不一致: %s vs %dx%d" % (res, w, h))
    run_dir = RUNS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / ("guide_%03d_mannequin.log" % plan["idx"])

    result.update({"shot": plan["idx"], "motion": plan["motion"], "command": plan["cmd"],
                   "guide": str(plan["guide_path"]), "log": str(log_path)})
    if not JSON_MODE:
        out("== mvpipe guide: backend=mannequin profile=%s ==" % rt["name"])
        out("motion: %s（shot=%d）" % (plan["motion"], plan["idx"]))
        out("命令: %s" % subprocess.list2cmdline(plan["cmd"]))
        out("输出: %s" % plan["guide_path"])
        out("引擎: %s（workbench 需 GPU；纯 CPU 自测用 --engine cycles）" % engine)
    t0 = time.time()
    rc, text = run_capture(plan["cmd"], cwd=RD, timeout=float(args.timeout), log_path=log_path)
    wall = round(time.time() - t0, 2)
    result["wall_s"] = wall
    if rc != 0:
        result.update({"exit_code": rc, "error": "blender 渲染失败（rc=%s）" % rc})
        if not JSON_MODE:
            err("[mvpipe][guide] FAIL rc=%s；log=%s" % (rc, log_path))
            err(tail(text, 30))
        return RC_FAIL, result

    guide = plan["guide_path"]
    if not guide.exists():
        cands = sorted(plan["out_dir"].glob("guide_shot*.mp4"))
        raise RuntimeError("blender 返回 0 但找不到 guide 输出 %s；目录下有: %s"
                          % (guide, [c.name for c in cands]))
    probe = _probe_guide(guide, frames)
    if probe["w"] != w or probe["h"] != h:
        raise RuntimeError("guide 分辨率 %dx%d != 请求 %dx%d: %s" % (probe["w"], probe["h"], w, h, guide))
    suffix = ("_" + args.tag) if args.tag else ""
    metrics_path = plan["out_dir"] / ("r14_guide_metrics_shot%02d%s.json" % (plan["idx"], suffix))
    metrics = json_load(metrics_path) if metrics_path.exists() else None
    manifest = {
        "schema": "mvpipe-guide-manifest/1",
        "backend": "mannequin", "profile": rt["name"], "profile_path": str(rt["profile_path"]),
        "frozen": rt["data"].get("frozen"),
        "motion": plan["motion"], "motion_sha256": gb.sha256_file(plan["motion"]),
        "guide": str(guide), "guide_sha256": gb.sha256_file(guide),
        "probe": probe,
        "params": {"shot": plan["idx"], "res": res, "frames": frames, "fps": rt["fps"],
                   "engine": engine, "crf": rt["guide"]["mannequin"]["crf"]},
        "command": plan["cmd"], "wall_s": wall, "log": str(log_path),
        "metrics": metrics, "utc": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    mpath = run_dir / ("guide_%03d_%s.json" % (plan["idx"], backend))
    write_json(mpath, manifest)
    result.update({"ok": True, "guide": str(guide), "guide_probe": probe,
                   "guide_sha256": manifest["guide_sha256"],
                   "motion_sha256": manifest["motion_sha256"],
                   "manifest": str(mpath), "metrics": metrics})
    if not JSON_MODE:
        out("")
        out("PASS  guide=%s  %dx%d %df %.3fs @%.2ffps  %.1f B  %.1fs"
            % (guide.name, probe["w"], probe["h"], probe["frames"], probe["dur"],
               probe["fps"], guide.stat().st_size, wall))
        out("sha256=%s" % manifest["guide_sha256"][:16])
        out("manifest: %s" % mpath)
        if metrics:
            out("metrics: engine=%s render_s=%s dzf=%s cam_dist=%s"
                % (metrics.get("engine"), metrics.get("render_s"), metrics.get("dzf"), metrics.get("cam_dist")))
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


def cmd_profile(args) -> tuple[int, dict]:
    """校验一个 profile（R15/R11）：schema/路径/PROMPT/几何/seed/source 时长/guide backend/run 兼容性。

    只读：探测文件与时长，不渲染、不调用 batch/GVHMR/tela。exit 0 = 无 FAIL（WARN 允许）。
    """
    name = getattr(args, "name", None)
    target = getattr(args, "profile", None) or name
    checks: list[dict] = []
    result = {"cmd": "profile", "ok": False, "target": target, "checks": checks,
              "verified": [], "gpu_required": []}

    def add(field, status, detail, fix=""):
        checks.append({"field": field, "status": status, "pass": status == "PASS",
                       "detail": detail, "fix": fix})
        result["verified"].append(field)

    def _print(header=None):
        if JSON_MODE:
            return
        if header:
            out(header)
        for c in checks:
            out("[%s] %-22s %s" % (c["status"], c["field"], c["detail"]))
            if c["fix"] and c["status"] != "PASS":
                out("       ↳ %s" % c["fix"])
        nf = sum(1 for c in checks if c["status"] == "FAIL")
        nw = sum(1 for c in checks if c["status"] == "WARN")
        out("\n%d PASS, %d WARN, %d FAIL" % (len(checks) - nf - nw, nw, nf))
        out("本命令只验证文件/schema/时长；mocap、tela、workbench 需要 GPU，未启动。")

    if not target:
        profs = sorted(gb.PROFILES.glob("*.json")) if gb.PROFILES.exists() else []
        result["profiles"] = [p.stem for p in profs]
        result["ok"] = bool(profs)
        if not JSON_MODE:
            out("可用 profile: %s" % (", ".join(p.stem for p in profs) or "(无)"))
        return (RC_OK if profs else RC_FAIL, result)

    try:
        rt = gb.profile_runtime(target)
    except Exception as e:  # noqa: BLE001
        add("profile 解析", "FAIL", str(e),
            "修 JSON 语法/字段/路径；参考 profiles/baosi_r14.json")
        _print("== mvpipe profile --check %s ==" % target)
        return (RC_FAIL, result)

    d = rt["data"]
    pth = rt["profile_path"]
    add("schema", "PASS" if d.get("schema") == "mvpipe-profile/1" else "FAIL",
        "%s -> %s" % (pth.name, d.get("schema")),
        '写 "schema": "mvpipe-profile/1"')
    add("name", "PASS" if d.get("name") == pth.stem else "WARN",
        "name=%s / file=%s" % (d.get("name"), pth.stem),
        "name 与文件名一致，才能用 --profile 名字解析")

    add("sheet", "PASS" if rt["sheet"].exists() else "FAIL", str(rt["sheet"]),
        "把三视图角色图放到 profile.sheet 指定路径")
    if rt["costume_anchor"] is None:
        add("costume_anchor", "PASS", "null（允许：无 anchor 时 tela 只传 sheet）")
    elif rt["costume_anchor"].exists():
        add("costume_anchor", "PASS", str(rt["costume_anchor"]))
    else:
        add("costume_anchor", "FAIL", "%s（不存在）" % rt["costume_anchor"],
            "补文件，或改成 null（允许）")

    plen = len((rt["prompt"] or "").strip())
    add("prompt", "PASS" if plen >= 40 else "FAIL",
        "%d 字符%s" % (plen, "（含锁定服装/角色）" if plen >= 40 else "（太短）"),
        "写完整的锁定角色/服装 prompt")
    neg = rt["prompt_neg"] or ""
    need_neg = ["比基尼", "泳装", "裸露", "两件式", "短上衣", "肚兜", "脐", "腰腹裸露"]
    missing_neg = [t for t in need_neg if t not in neg]
    add("prompt_neg", "PASS" if neg.strip() and not missing_neg else "FAIL",
        "%d 字符；缺失: %s" % (len(neg.strip()), "、".join(missing_neg) or "无"),
        "负向词至少含 比基尼/泳装/裸露/两件式/短上衣/肚兜/脐/腰腹裸露")

    g_ok = (rt["width"] == WIDTH and rt["height"] == HEIGHT and rt["frames"] == FRAMES
            and abs(rt["fps"] - FPS) < 1e-6)
    add("geometry", "PASS" if g_ok else "FAIL",
        "%dx%d / %df / %gfps / cfg=%g / steps=%d / audio=%s" % (
            rt["width"], rt["height"], rt["frames"], rt["fps"], rt["cfg"], rt["steps"],
            (d.get("geometry") or {}).get("audio", "?")),
        "窗口契约固定 %dx%d / %df / %gfps" % (WIDTH, HEIGHT, FRAMES, FPS))
    add("sampling (cfg/steps)", "PASS" if (abs(rt["cfg"] - 1.0) < 1e-9 and rt["steps"] == 6) else "WARN",
        "cfg=%g steps=%d（R14/R15 冻结值 1.0/6）" % (rt["cfg"], rt["steps"]),
        "除非有意偏离 R14，否则保持 cfg 1.0 / steps 6")

    base, step = rt["seed_base"], rt["seed_step"]
    add("seed_policy", "PASS" if isinstance(base, int) and base > 0 else "FAIL",
        "seed(idx)=%d+idx*%d -> idx300=%d" % (base, step, gb.seed_for(rt, 300)),
        "seed_policy.base/step 必须是非负整数")

    src = rt["source"]
    probe = None
    if not src.exists():
        add("source", "FAIL", "%s（不存在）" % src, "修 profile.source（可写绝对路径）")
    else:
        try:
            probe = gb.probe_media(src)
            add("source", "PASS" if probe["has_audio"] else "WARN",
                "%s -> %dx%d, %d 帧, %.3fs, %.2ffps, audio=%s" % (
                    src.name, probe["w"], probe["h"], probe["frames"], probe["dur"],
                    probe["fps"], probe["has_audio"]),
                "source 无音轨时 assemble 会失败")
        except Exception as e:  # noqa: BLE001
            add("source", "FAIL", "%s 探测失败: %s" % (src, e), "检查文件/ffprobe")

    win_dur = rt["frames"] / rt["fps"]
    blocks = (d.get("dance_blocks") or rt["guide"].get("dance_blocks") or [])
    cov = []
    for i, b in enumerate(blocks):
        t0 = b.get("suggested_t0", b.get("start"))
        if t0 is None:
            continue
        t0 = float(t0)
        end = t0 + win_dur
        ok = probe is not None and end <= probe["dur"] + 1e-6
        cov.append((i, b.get("name") or ("block%d" % i), t0, end, ok))
    if cov:
        bad = [c for c in cov if not c[4]]
        add("dance_blocks 覆盖", "PASS" if not bad else "FAIL",
            "；".join("%s t0=%.3f -> %.3f" % (c[1], c[2], c[3]) for c in cov) +
            ("" if not bad else "；超出 source 时长 %.3fs" % probe["dur"]),
            "t0 必须在 [0, source_dur-%.6fs] 内（窗口=%.6fs）" % (win_dur, win_dur))
    else:
        add("dance_blocks 覆盖", "WARN", "profile 未填 dance_blocks",
            "填推荐窗口 t0，run --t0 可直接用")

    man = rt["guide"]["mannequin"]
    man_ok = man["script"].exists() and man["rig_blend"].exists()
    add("guide.mannequin", "PASS" if man_ok else "FAIL",
        "script=%s; rig=%s; engine=%s" % (man["script"].name, man["rig_blend"].name, man["engine"]),
        "恢复 mocap/r14_mannequin_guide.py 与 r09/rigged_fast.blend")
    glbv = rt["guide"]["glb"]["validator"]
    add("guide.glb", "PASS" if glbv.exists() else "FAIL",
        "validator=%s; renderer=%s（null 时会 gate）" % (
            glbv.name, rt["guide"]["glb"].get("renderer")),
        "恢复 mvpipe/glb_validate.py；接真渲染器后填 guide.glb.renderer")

    bsrc, bsheet = _batch_hardcoded()
    if bsrc is None and bsheet is None:
        add("run 兼容 (batch)", "WARN", "无法解析 r14_window_batch.py 的硬编码 SRC/SHEET",
            "batch 可能被改动；人工确认 run 参数")
    else:
        diffs = []
        try:
            if bsrc is not None and Path(str(src)).resolve() != bsrc.resolve():
                diffs.append("source")
            if bsheet is not None and rt["sheet"].resolve() != bsheet.resolve():
                diffs.append("sheet")
        except Exception:  # noqa: BLE001
            diffs.append("路径解析失败")
        if diffs:
            add("run 兼容 (batch)", "WARN",
                "与冻结 batch 不同: %s；run 的 guide/tela 仍按 R14 硬编码传参考 "
                "→ 本 profile 的 run 需 batch 接 profile（GPU 验证，未跑）" % ", ".join(diffs),
                "给 batch 加 --source/--sheet/--prompt/--anchor（Lead 在改 mocap，勿自行改）")
        else:
            add("run 兼容 (batch)", "PASS", "source/sheet 与 batch 硬编码一致（run 仍需 GPU）")

    result["gpu_required"] = [
        "GVHMR mocap（json 阶段，需 GPU/长时 CPU）",
        "tela 渲染（h3 serve + GPU；本命令不启动）",
        "Blender workbench guide（若不用 cycles）",
    ]
    nfail = sum(1 for c in checks if c["status"] == "FAIL")
    nwarn = sum(1 for c in checks if c["status"] == "WARN")
    result["ok"] = nfail == 0
    result["counts"] = {"pass": len(checks) - nfail - nwarn, "warn": nwarn, "fail": nfail}

    _print("== mvpipe profile --check %s ==" % rt["name"])
    return (RC_OK if nfail == 0 else RC_FAIL, result)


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
        if args.source:
            src = Path(args.source).resolve()
        elif st.get("src"):
            src = Path(st["src"])
        else:
            src = gb.profile_runtime(getattr(args, "profile", None))["source"]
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
        description="R15 舞蹈窗口 MV 单一入口（doctor / guide / run / assemble / qc / all）。"
                    "角色由 rd/mvpipe/profiles/<name>.json 驱动；各阶段用 subprocess 调用既有脚本；"
                    "产物写 rd/mvpipe/runs/<tag>/。",
        epilog="典型用法：\n"
               "  python mvpipe.py doctor\n"
               "  python mvpipe.py guide --motion r14/windows/wA/w301/motion.json --tag probe_301 --engine cycles\n"
               "  python mvpipe.py guide --backend glb --glb h3d/output/baosi_hull3.glb\n"
               "  python mvpipe.py run --t0 89.0 --windows 3 --tag w04\n"
               "  python mvpipe.py run --backend glb --guide-dir <dir> --t0 89.0 --windows 3 --tag w04\n"
               "  python mvpipe.py assemble --tag w04 --out r14/mv_w04.mp4\n"
               "  python mvpipe.py qc --tag w04\n"
               "  python mvpipe.py all --t0 89.0 --windows 3 --tag w04\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON（stdout 只有 JSON）")
    ap.add_argument("--version", action="version", version="mvpipe 1.2 (R15/R11)")

    sub = ap.add_subparsers(dest="command", required=True,
                            metavar="{doctor,profile,guide,run,assemble,qc,all}")

    def common(sp):
        sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="输出机器可读 JSON 摘要")
        return sp

    def add_profile(sp, help_txt="角色 profile（名字或路径；默认 profiles/ 下唯一 *.json）"):
        sp.add_argument("--profile", default=None, help=help_txt)
        return sp

    p = common(sub.add_parser("doctor", help="环境自检（python/blender/ffmpeg/gvhmr/serve/GPU 锁/profile/guide backend/manifest）",
                              description="逐项检查产线依赖，FAIL 时给修法。含 profile 解析与两种 guide backend 的可用性。"))
    add_profile(p)
    p.set_defaults(func=cmd_doctor)

    p = common(sub.add_parser("profile", help="校验 profile（schema/路径/PROMPT/几何/seed/source 时长/guide/run 兼容）",
                              description="只读校验一个角色 profile：必填字段、sheet/anchor（允许 null）、"
                                          "prompt/prompt_neg（含锁定服装负向词）、几何（1344x768/124f/24fps）、"
                                          "seed、source 探测与 dance_blocks 窗口覆盖、两种 guide backend、"
                                          "以及与冻结 batch 硬编码的 run 兼容性。exit 0 = 无 FAIL（WARN 允许）。",
                              epilog="示例：\n"
                                     "  python mvpipe.py profile --check jiuwei_r15\n"
                                     "  python mvpipe.py profile baosi_r14 --json\n"))
    p.add_argument("name", nargs="?", help="profile 名字（如 jiuwei_r15）或路径")
    add_profile(p)
    p.add_argument("--check", action="store_true", help="校验（默认行为；显式写出便于脚本/文档）")
    p.set_defaults(func=cmd_profile)

    p = common(sub.add_parser("guide", help="生成 guide：mannequin 现场渲染（fast mode）/ glb 校验+gate",
                              description="--backend mannequin: 调 Blender 程序化刚性人体渲染 124f/24fps guide；"
                                          "--backend glb: 先用 glb_validate.py 校验骨架/蒙皮权重，未绑定拒绝、"
                                          "已绑定但渲染器未接则明确 gate（不静默退化）。"
                                          "每次写 runs/<tag>/guide_<idx>_<backend>.json（含 sha256/probe/metrics）。",
                              formatter_class=argparse.RawDescriptionHelpFormatter,
                              epilog="示例：\n"
                                     "  python mvpipe.py guide --motion r14/windows/wA/w301/motion.json --tag probe_301 --engine cycles\n"
                                     "  python mvpipe.py guide --motion ... --engine workbench --tag probe_gpu\n"
                                     "  python mvpipe.py guide --backend glb --glb h3d/output/baosi_hull3.glb\n"))
    add_profile(p)
    p.add_argument("--backend", choices=["mannequin", "glb"], default=None,
                   help="guide backend（默认取 profile.guide.default_backend=mannequin）")
    p.add_argument("--motion", help="motion.json（mannequin 必填；默认自动推断 shot 编号）")
    p.add_argument("--shot", type=int, default=None, help="镜头/窗口编号（默认从 motion 路径推断，如 w301 -> 301）")
    p.add_argument("--out", help="输出目录（相对 rd；默认 mvpipe/runs/guide/<tag>）")
    p.add_argument("--tag", default=None, help="命名后缀/清单目录（默认 guide）")
    p.add_argument("--res", help="分辨率 WxH（默认 profile 几何 1344x768）")
    p.add_argument("--frames", type=int, default=None, help="帧数（默认 profile 124）")
    p.add_argument("--engine", choices=["workbench", "cycles"], default=None,
                   help="Blender 引擎（默认 profile workbench；workbench 用 GPU，纯 CPU 用 cycles）")
    p.add_argument("--glb", help="glb backend 指定 GLB（默认扫描 profile 候选目录）")
    p.add_argument("--samples", type=int, default=None,
                   help="glb backend cycles 采样数（默认 profile guide.glb.samples=12；R07 对比请固定 12）")
    p.add_argument("--mode", choices=["retarget", "baked"], default=None,
                   help="glb backend 模式：retarget=用目标 motion 套 GLB rest（默认）；baked=播放 GLB 自带动画")
    p.add_argument("--only", default=None,
                   help="glb backend 只渲部分帧（逗号分隔，1-based；如 1,20,40）——调试用，不影响正式 124f")
    p.add_argument("--reuse", action="store_true",
                   help="glb backend：目标 mp4 已存在且 probe 符合 124f/尺寸时跳过渲染（省 CPU，便于复验）")
    p.add_argument("--timeout", type=float, default=3600, help="单次渲染超时秒数（默认 1h）")
    p.set_defaults(func=cmd_guide)

    p = common(sub.add_parser("run", help="按 t0 起连续窗口调用 r14_window_batch.py（124f/24fps/1344x768）",
                              description="调用 mocap/r14_window_batch.py 跑 cut->mocap->json->guide->tela。"
                                          "窗口 t_k = t0 + k*124/24（精确连续）。失败保留阶段，可 --from-stage 续跑。"
                                          "--backend glb --guide-dir <dir> 时跳过 guide 渲染：两段式 json -> 注入 -> tela。",
                              formatter_class=argparse.RawDescriptionHelpFormatter,
                              epilog="示例：\n"
                                     "  python mvpipe.py run --t0 89.0 --windows 3 --tag w04\n"
                                     "  python mvpipe.py run ... --from-stage tela   # 只重跑 tela\n"
                                     "  python mvpipe.py run --backend glb --guide-dir mvpipe/runs/guides_w04 --t0 89.0 --windows 3 --tag w04\n"))
    add_profile(p)
    p.add_argument("--source", help="原版舞蹈影片（默认 profile.source；batch 硬编码校验仍生效）")
    p.add_argument("--sheet", help="三视图角色图（默认 profile.sheet；batch 硬编码校验仍生效）")
    p.add_argument("--backend", choices=["mannequin", "glb"], default=None,
                   help="guide 来源（默认 mannequin；glb 必须配 --guide-dir，因 GLB 渲染器待接）")
    p.add_argument("--guide-dir", default=None,
                   help="外部已渲染 guide 目录（每窗一个 124f/1344x768/24fps mp4；注入后照常 tela）")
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
    add_profile(p, "角色 profile（state 里没有 src 时的兜底；一般不需要）")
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
    add_profile(p)
    p.add_argument("--backend", choices=["mannequin", "glb"], default=None,
                   help="guide 来源（默认 mannequin；glb 必须配 --guide-dir）")
    p.add_argument("--guide-dir", default=None, help="外部已渲染 guide 目录（glb backend 用）")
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
