# -*- coding: utf-8 -*-
"""guide_backends.py -- mvpipe 的角色 profile 与 guide backend 公共逻辑（R15/R01+R10）。

设计原则
  * 代码里不出现任何角色专属字符串：角色名、服装、prompt、sheet、source、几何、
    舞蹈段落全部来自 rd/mvpipe/profiles/<name>.json。
  * profile 解析顺序：显式 --profile（名字或路径）> 环境变量 MVPIPE_PROFILE >
    profiles/ 下唯一 *.json；多于一个且未指定就报错并列出可选（R11 加第二角色时
    必须显式 --profile）。
  * guide backend：
      - mannequin：Blender 程序化刚性人体（rd/mocap/r14_mannequin_guide.py），
        不依赖 GLB skinning，是 R15 的 fast mode。
      - glb：先用 glb_validate.validate_glb() 校验骨架/蒙皮权重；当前盘上没有
        可用 rig（且渲染器待接），所以 mvpipe 只做校验 + gate，不会静默退化。
  * 本模块只被 mvpipe.py 使用，不 import 产线脚本内部函数；需要调用的一律由
    mvpipe 用 subprocess 执行。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

RD = Path(__file__).resolve().parent.parent          # D:/AI-Design/tela-native/rd
MV = RD / "mvpipe"
RUNS = MV / "runs"
PROFILES = MV / "profiles"
MOCAP = RD / "mocap"
WINDOWS_ROOT = RD / "r14" / "windows"
BLENDER_DEFAULT = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
MANNEQUIN = MOCAP / "r14_mannequin_guide.py"
RIG_BLEND = MOCAP / "r09" / "rigged_fast.blend"
MIN_JOINTS = 20


# ------------------------------------------------------------------ profile
def _profile_candidates() -> list[Path]:
    return sorted(PROFILES.glob("*.json")) if PROFILES.exists() else []


def resolve_profile_path(profile: str | None = None) -> Path:
    """--profile 可以给名字（profiles/<name>.json）、相对 rd 的路径或绝对路径。"""
    if profile:
        p = Path(profile)
        if p.is_absolute():
            if p.exists():
                return p
            raise FileNotFoundError("profile 不存在: %s" % p)
        for cand in (PROFILES / profile, PROFILES / (profile + ".json"), RD / profile,
                     RD / (profile + ".json")):
            if cand.exists():
                return cand.resolve()
        raise FileNotFoundError(
            "找不到 profile %r；可选: %s" % (profile, ", ".join(x.stem for x in _profile_candidates()) or "(无)"))
    env = os.environ.get("MVPIPE_PROFILE")
    if env:
        return resolve_profile_path(env)
    cands = _profile_candidates()
    if len(cands) == 1:
        return cands[0].resolve()
    if not cands:
        raise FileNotFoundError("profiles/ 下没有 *.json；创建 rd/mvpipe/profiles/<name>.json")
    raise RuntimeError(
        "profiles/ 下有 %d 个 profile，必须用 --profile 指定（或设 MVPIPE_PROFILE）：%s"
        % (len(cands), ", ".join(x.stem for x in cands)))


def load_profile(profile: str | None = None) -> tuple[dict, Path]:
    path = resolve_profile_path(profile)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        raise ValueError("profile JSON 解析失败 %s: %s" % (path, e)) from e
    if not isinstance(data, dict):
        raise ValueError("profile 顶层必须是 object: %s" % path)
    for k in ("name", "sheet", "prompt", "prompt_neg", "geometry", "source", "guide"):
        if k not in data:
            raise ValueError("profile 缺字段 %r: %s" % (k, path))
    g = data["geometry"]
    for k in ("width", "height", "frames", "fps"):
        if k not in g:
            raise ValueError("profile.geometry 缺字段 %r: %s" % (k, path))
    return data, path


def rd_path(value: str | Path) -> Path:
    """把 profile 里的路径规范成绝对路径：绝对路径原样；'rd/...' 去掉前缀；其余相对 rd。"""
    p = Path(str(value))
    if p.is_absolute():
        return p
    s = str(value).replace("\\", "/")
    if s.startswith("rd/"):
        s = s[3:]
    return (RD / s)


def profile_runtime(profile: str | None = None) -> dict:
    """加载 profile 并补齐默认值/解析路径。mvpipe 的 doctor/run/guide 都从这里取配置。"""
    data, path = load_profile(profile)
    g = data["geometry"]
    guide = data.get("guide") or {}
    man = guide.get("mannequin") or {}
    glb = guide.get("glb") or {}
    seed = data.get("seed_policy") or {}
    rt = {
        "name": data.get("name", path.stem),
        "profile_path": path,
        "data": data,
        "prompt": data["prompt"],
        "prompt_neg": data["prompt_neg"],
        "sheet": rd_path(data["sheet"]),
        "costume_anchor": rd_path(data["costume_anchor"]) if data.get("costume_anchor") else None,
        "source": rd_path(data["source"]),
        "width": int(g["width"]),
        "height": int(g["height"]),
        "frames": int(g["frames"]),
        "fps": float(g["fps"]),
        "cfg": float(g.get("cfg", 1.0)),
        "steps": int(g.get("steps", 6)),
        "seed_base": int(seed.get("base", 0)),
        "seed_step": int(seed.get("step", 1)),
        "guide": {
            "default_backend": guide.get("default_backend", "mannequin"),
            "mannequin": {
                "script": rd_path(man.get("script", "mocap/r14_mannequin_guide.py")),
                "rig_blend": rd_path(man.get("rig_blend", "mocap/r09/rigged_fast.blend")),
                "engine": man.get("engine", "workbench"),
                "engine_cpu": man.get("engine_cpu", "cycles"),
                "cpu_samples": int(man.get("cpu_samples", 12)),
                "crf": int(man.get("crf", 16)),
            },
            "glb": {
                "validator": rd_path(glb.get("validator", "mvpipe/glb_validate.py")),
                "min_joints": int(glb.get("min_joints", MIN_JOINTS)),
                "candidate_dirs": [rd_path(d) for d in (glb.get("candidate_dirs") or [
                    "h3d/output", "mocap/hull3_baosi/output", "mocap/out_shot01"])],
                "renderer": glb.get("renderer"),
            },
            "dance_blocks": data.get("dance_blocks") or [],
        },
    }
    return rt


def seed_for(rt: dict, idx: int) -> int:
    return int(rt["seed_base"]) + int(idx) * int(rt["seed_step"])


# ------------------------------------------------------------------ media probe
def _which(name: str, fallback: Path | None = None) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    if fallback and fallback.exists():
        return str(fallback)
    return None


def probe_media(path: str | Path, count_frames: bool = True) -> dict:
    """ffprobe 探测（mvpipe 自用；与产线脚本无 import 关系）。"""
    ff = _which("ffprobe")
    if not ff:
        raise RuntimeError("找不到 ffprobe（PATH）")
    p = Path(path)
    cmd = [ff, "-v", "error", "-print_format", "json", "-show_streams", "-show_format"]
    if count_frames:
        cmd.append("-count_frames")
    cmd.append(str(p))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError("ffprobe 失败: %s" % (r.stderr or "")[-300:])
    d = json.loads(r.stdout)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v is None:
        raise RuntimeError("没有视频流: %s" % p)

    def _rate(s: str) -> float:
        if not s or "/" not in s:
            return float(s or 0)
        n, dd = s.split("/", 1)
        try:
            return float(n) / float(dd) if float(dd) else 0.0
        except ValueError:
            return 0.0

    if count_frames:
        frames = int(v.get("nb_read_frames") or v.get("nb_frames") or 0)
    else:
        frames = int(v.get("nb_frames") or 0)
    dur = float(v.get("duration") or 0) or float(d.get("format", {}).get("duration") or 0)
    return {
        "path": str(p),
        "w": int(v.get("width") or 0),
        "h": int(v.get("height") or 0),
        "fps": _rate(v.get("avg_frame_rate")) or _rate(v.get("r_frame_rate")),
        "frames": frames,
        "dur": round(dur, 6),
        "has_audio": a is not None,
        "codec": v.get("codec_name"),
    }


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ glb
def _load_validator():
    """延迟导入 glb_validate（同目录脚本，无需包）。"""
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import glb_validate  # noqa: PLC0415
    return glb_validate


def scan_glbs(rt: dict | None = None, extra_dirs: list[Path] | None = None) -> list[dict]:
    """扫描候选目录，返回按「可用性/关节数/体积」排序的 GLB 校验结果。"""
    gv = _load_validator()
    dirs: list[Path] = []
    if rt is not None:
        dirs.extend(rt["guide"]["glb"]["candidate_dirs"])
    if extra_dirs:
        dirs.extend(extra_dirs)
    seen: set[str] = set()
    rows: list[dict] = []
    min_joints = (rt or {}).get("guide", {}).get("glb", {}).get("min_joints", MIN_JOINTS)
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.glb")):
            key = str(p.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                rows.append(gv.validate_glb(p, min_joints))
            except Exception as e:  # noqa: BLE001
                rows.append({"path": str(p), "ok": False, "reasons": ["校验异常: %s" % e],
                             "skins": 0, "animations": 0, "joints": 0,
                             "skinned_meshes": 0, "size": None})
    rows.sort(key=lambda r: (1 if r.get("ok") else 0, r.get("joints", 0), r.get("size") or 0), reverse=True)
    return rows


def pick_glb(rows: list[dict]) -> dict | None:
    for r in rows:
        if r.get("ok"):
            return r
    return None


def validate_glb(path: str | Path, rt: dict | None = None) -> dict:
    """便捷入口：用 profile 的 min_joints 调用 glb_validate.validate_glb。"""
    gv = _load_validator()
    min_joints = (rt or {}).get("guide", {}).get("glb", {}).get("min_joints", MIN_JOINTS)
    return gv.validate_glb(path, int(min_joints))


# ------------------------------------------------------------------ mannequin
def mannequin_plan(rt: dict, motion: str | Path, out_dir: str | Path,
                   idx: int | None = None, tag: str = "", engine: str | None = None,
                   frames: int | None = None, res: str | None = None) -> dict:
    """组装 blender 命令（不执行）。out_dir 统一转成相对 rd 的 posix 路径。"""
    man = rt["guide"]["mannequin"]
    mpath = Path(motion).resolve()
    if not mpath.exists():
        raise FileNotFoundError("motion.json 不存在: %s" % mpath)
    if not man["script"].exists():
        raise FileNotFoundError("mannequin 脚本不存在: %s" % man["script"])
    if not man["rig_blend"].exists():
        raise FileNotFoundError("mannequin 依赖的 rig blend 不存在: %s" % man["rig_blend"])
    blender = _which("blender", BLENDER_DEFAULT)
    if not blender:
        raise FileNotFoundError("找不到 blender（PATH 或 %s）" % BLENDER_DEFAULT)

    if idx is None:
        m = re.search(r"(?:^|[\\/])w(\d{3})(?:[\\/]|$)", str(mpath))
        if m:
            idx = int(m.group(1))
        else:
            m = re.search(r"(\d{3})", mpath.parent.name)
            idx = int(m.group(1)) if m else 1
    w = int(res.split("x")[0]) if res else int(rt["width"])
    h = int(res.split("x")[1]) if res else int(rt["height"])
    nframes = int(frames or rt["frames"])

    od = Path(out_dir)
    if od.is_absolute():
        try:
            rel = od.resolve().relative_to(RD.resolve())
        except ValueError:
            raise ValueError("--out 必须在 rd/ 内（blender 参数是相对 rd 的路径）: %s" % od)
    else:
        rel = od
    out_rel = rel.as_posix()
    suffix = ("_" + tag) if tag else ""
    guide_name = "guide_shot%02d%s.mp4" % (idx, suffix)
    cmd = [str(blender), "-b", "-P", str(man["script"]), "--",
           "--shot", str(idx), "--motion", str(mpath),
           "--res", "%dx%d" % (w, h), "--out", out_rel]
    if tag:
        cmd += ["--tag", tag]
    if engine:
        cmd += ["--engine", engine]
    return {
        "backend": "mannequin",
        "cmd": cmd,
        "motion": str(mpath),
        "idx": int(idx),
        "out_dir": (RD / rel) if not od.is_absolute() else od,
        "out_rel": out_rel,
        "guide_path": (RD / rel) / guide_name,
        "expected": {"w": w, "h": h, "frames": nframes, "fps": float(rt["fps"])},
        "engine": engine or man["engine"],
        "tag": tag,
        "blender": blender,
    }
