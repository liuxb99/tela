#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
o87_bench.py — O87 QA harness (Agent D deliverable).

Runs `tela render` shots from a shot-list JSON with:
  * GPU mutex (reuse gpu_mutex.py from Agent E) — one render at a time machine-wide
  * per-stage timing parsed from engine log:
      - "ready in X s"                 -> model load / cold start (load_s)
      - "stages prompt_ms=..."         -> TE (prompt_ms), sound (sound_ms), pack/restore
      - "[tela:perf] enc=..s dit=..s vae=..s total=..s peak_mib=N"
      - "clip i=.. encode_ms=.. sample_ms=.. decode_ms=.. s=.."
    NOTE: per-step DiT timings are only exposed via the C API progress callback
    (TELA_STAGE_STEP_X0); the CLI does not log them -> dit_steps stays [] and
    the DiT mean/total is recorded in notes (BENCH_SPEC: no estimation冒充).
  * VRAM sampler thread (peak + mean GPU util via nvidia-smi)
  * ffprobe verification: video stream (w/h/frames), audio stream presence,
    audio/video duration alignment within +/-0.15 s
  * seed determinism check: same shot+seed run twice -> per-frame md5 list
    (ffmpeg -f framemd5) must match exactly
  * results appended to RESULTS/o87.jsonl (BENCH_SPEC v1 schema, agent="d")

Usage:
  python o87_bench.py run --shots bench_shots.json --only t3 [--determinism]
                          [--out-dir DIR] [--no-mutex] [--results PATH]
                          [--repeat N]

Exit codes: 0 all requested runs ok | 1 some failed | 2 config error
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpu_mutex import GpuMutex, nvidia_smi_sample, strata_probe  # noqa: E402

DEFAULT_RESULTS = r"D:\AI-Work\h3-speed-o87\RESULTS\o87.jsonl"
DEFAULT_OUT_ROOT = r"D:\AI-Work\h3-speed-o87\agent-d\bench_runs"
GIT_EXE_CANDIDATES = ["git", r"C:\Program Files\Git\cmd\git.exe"]
SYNC_TOL_S = 0.15  # BENCH_SPEC audio/video duration alignment tolerance


def log(msg: str) -> None:
    print("[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def git_sha(workdir: str) -> str:
    for exe in GIT_EXE_CANDIDATES:
        try:
            out = subprocess.run([exe, "-C", workdir, "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True, timeout=15)
            if out.returncode == 0:
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
    return ""


# --------------------------------------------------------------------------
# VRAM / utilization sampler
# --------------------------------------------------------------------------
class GpuSampler:
    def __init__(self, interval_s: float = 2.0):
        self.interval = interval_s
        self.peak_vram_mb = 0
        self.start_vram_mb = None
        self.util_samples: list[int] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        first = True
        while not self._stop.is_set():
            s = nvidia_smi_sample()
            if s:
                if first:
                    self.start_vram_mb = s.get("vram_used_mb")
                    first = False
                self.peak_vram_mb = max(self.peak_vram_mb, s.get("vram_used_mb") or 0)
                if s.get("util_gpu_pct") is not None:
                    self.util_samples.append(s["util_gpu_pct"])
            self._stop.wait(self.interval)

    def start(self):
        self._th.start()

    def stop(self):
        self._stop.set()
        self._th.join(timeout=10)

    def summary(self) -> dict:
        u = self.util_samples
        return {"peak_vram_mb": self.peak_vram_mb,
                "start_vram_mb": self.start_vram_mb,
                "util_mean_pct": round(sum(u) / len(u), 1) if u else None,
                "util_peak_pct": max(u) if u else None,
                "util_samples": len(u)}


# --------------------------------------------------------------------------
# host RAM / swap sampling (best effort, one PowerShell call each)
# --------------------------------------------------------------------------
def host_mem() -> dict:
    ps = ("(Get-CimInstance Win32_OperatingSystem | "
          "Select-Object FreePhysicalMemory,TotalVisibleMemorySize | ConvertTo-Json)")
    out = {}
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            d = json.loads(r.stdout)
            total_kb = d.get("TotalVisibleMemorySize")
            free_kb = d.get("FreePhysicalMemory")
            if total_kb:
                out["ram_total_gb"] = round(total_kb / 1048576.0, 1)
                out["ram_used_gb"] = round((total_kb - free_kb) / 1048576.0, 1) if free_kb else None
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_PageFileUsage | "
                            "Select-Object AllocatedBaseSize,CurrentUsage | ConvertTo-Json)"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            d = json.loads(r.stdout)
            if isinstance(d, list):
                d = d[0] if d else {}
            if d.get("CurrentUsage") is not None:
                out["swap_used_gb"] = round(d["CurrentUsage"] / 1048576.0, 1)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return out


# --------------------------------------------------------------------------
# command building (mirrors Agent E's o87_batch.build_cmd)
# --------------------------------------------------------------------------
def build_cmd(engine: dict, defaults: dict, shot: dict, ref: str | None,
              out_path: str) -> list[str]:
    size = shot.get("size", defaults.get("size", "960x544"))
    m = re.fullmatch(r"(\d+)x(\d+)", str(size))
    if not m:
        raise ValueError("shot %s: bad size %r" % (shot.get("id"), size))
    w, h = int(m.group(1)), int(m.group(2))
    if w % 32 or h % 32:
        raise ValueError("shot %s: size %dx%d not multiples of 32" % (shot.get("id"), w, h))
    frames = int(shot.get("frames", defaults.get("frames", 124)))
    seed = shot.get("seed", defaults.get("seed"))

    cmd = [engine["tela_bin"], "render"]
    preset = shot.get("preset", defaults.get("preset"))
    if preset:
        cmd += ["--preset", str(preset)]
    for q in shot.get("quant", defaults.get("quant", [])):
        cmd += ["--quant", str(q)]
    lora = shot.get("lora", defaults.get("lora"))
    if lora:
        cmd += ["--lora", str(lora)]
    for flag, key in [("--sampler", "sampler"), ("--steps", "steps"), ("--knots", "knots"),
                      ("--shift", "shift"), ("--cfg", "cfg")]:
        v = shot.get(key, defaults.get(key))
        if v is not None:
            cmd += [flag, str(v)]
    if shot.get("spark", defaults.get("spark", "on")) not in (None, "", "off"):
        cmd += ["--spark", "on"]
    if ref:
        cmd += ["--ref", "%s:%dx%d" % (ref, w, h)]
    cmd += ["--size", "%dx%d" % (w, h), "--frames", str(frames)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    audio = shot.get("audio", defaults.get("audio", "generate"))
    if audio and audio != "none":
        cmd += ["--audio", str(audio)]
    for flag, key in [("--vram-budget", "vram_budget"), ("--ram-budget", "ram_budget"),
                      ("--spill-dir", "spill_dir")]:
        v = shot.get(key, defaults.get(key))
        if v:
            cmd += [flag, str(v)]
    for extra in list(defaults.get("extra_args", [])) + list(shot.get("extra_args", [])):
        cmd.append(str(extra))
    cmd += ["--prompt", str(shot["prompt"]), "-o", out_path]
    return cmd


# --------------------------------------------------------------------------
# run one render; collect timings + VRAM
# --------------------------------------------------------------------------
def run_shot(cmd: list[str], log_path: str, timeout_s: float, env: dict) -> dict:
    sampler = GpuSampler()
    sampler.start()
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        lf.write("$ %s\n\n" % " ".join(cmd))
        lf.flush()
        try:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                    env=env, cwd=os.path.dirname(cmd[0]) or None)
        except OSError as exc:
            sampler.stop()
            return {"rc": -1, "e2e_s": time.time() - t0, "sampler": sampler.summary(),
                    "error": "spawn failed: %s" % exc}
        try:
            rc = proc.wait(timeout=timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           capture_output=True, timeout=30)
            try:
                rc = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                rc = -9
    e2e = time.time() - t0
    sampler.stop()
    return {"rc": rc, "e2e_s": e2e, "sampler": sampler.summary(),
            "timed_out": timed_out,
            "error": ("timeout after %.0fs" % timeout_s) if timed_out else None}


# --------------------------------------------------------------------------
# log parsing -> per-stage timings
# --------------------------------------------------------------------------
def parse_log(log_path: str) -> dict:
    txt = ""
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            txt = fh.read()
    except OSError:
        return {}
    out: dict = {}
    m = re.search(r"ready in ([\d.]+) s", txt)
    if m:
        out["load_s"] = float(m.group(1))
    m = re.search(r"stages prompt_ms=([\d.]+) sheet_ms=([\d.]+) keyframe_ms=([\d.]+) "
                  r"guide_ms=([\d.]+) sound_ms=([\d.]+) pack_ms=([\d.]+) "
                  r"restore_ms=([\d.]+)(?: upscale_ms=([\d.]+))? "
                  r"sample_ms=([\d.]+) decode_ms=([\d.]+)", txt)
    if m:
        g = [float(x) if x else 0.0 for x in m.groups()]
        out["te_s"] = round(g[0] / 1000.0, 2)
        out["sound_s"] = round(g[4] / 1000.0, 2)
        out["pack_s"] = round(g[5] / 1000.0, 2)
        out["restore_s"] = round(g[6] / 1000.0, 2)
        out["upscale_s"] = round(g[7] / 1000.0, 2) if g[7] else None
        out["dit_total_s"] = round(g[8] / 1000.0, 2)
        out["vae_decode_s"] = round(g[9] / 1000.0, 2)
    m = re.search(r"\[tela:perf\][^\n]*?enc=([\d.]+)s dit=([\d.]+)s vae=([\d.]+)s "
                  r"total=([\d.]+)s[^\n]*?peak_mib=(\d+)", txt)
    if m:
        out["enc_s"] = round(float(m.group(1)), 2)
        out["dit_s"] = round(float(m.group(2)), 2)
        out["vae_s_perf"] = round(float(m.group(3)), 2)
        out["engine_total_s"] = round(float(m.group(4)), 2)
        out["engine_peak_mib"] = int(m.group(5))
    m = re.search(r"clip i=\d+/\d+[^\n]*?encode_ms=([\d.]+) sample_ms=([\d.]+) "
                  r"decode_ms=([\d.]+) s=([\d.]+)", txt)
    if m:
        out["encode_s"] = round(float(m.group(1)) / 1000.0, 2)
        out["sample_ms_clip"] = round(float(m.group(2)) / 1000.0, 2)
        out["decode_s_clip"] = round(float(m.group(3)) / 1000.0, 2)
        out["clip_s"] = round(float(m.group(4)), 2)
    m = re.search(r"streamed_blocks=(\d+)/(\d+)", txt)
    if m:
        out["streamed_blocks"] = "%s/%s" % (m.group(1), m.group(2))
    return out


# --------------------------------------------------------------------------
# ffprobe verification + audio sync + frame hashing
# --------------------------------------------------------------------------
def ffprobe_video(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height,nb_frames,duration:format=duration",
         "-of", "json", path],
        capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError("ffprobe failed: %s" % out.stderr[-300:])
    data = json.loads(out.stdout)
    info: dict = {"format_duration": None, "video": None, "audio": None}
    if data.get("format", {}).get("duration"):
        try:
            info["format_duration"] = float(data["format"]["duration"])
        except ValueError:
            pass
    for st in data.get("streams", []):
        if st.get("codec_type") == "video" and info["video"] is None:
            info["video"] = {"codec": st.get("codec_name"), "width": st.get("width"),
                             "height": st.get("height"), "nb_frames": st.get("nb_frames"),
                             "duration": st.get("duration")}
        if st.get("codec_type") == "audio" and info["audio"] is None:
            info["audio"] = {"codec": st.get("codec_name"),
                             "sample_rate": st.get("sample_rate"),
                             "duration": st.get("duration")}
    return info


def verify_shot(out_path: str, expect_size: str, expect_frames: int) -> tuple[bool, list[str], dict]:
    problems: list[str] = []
    info = ffprobe_video(out_path)
    v, a = info["video"], info["audio"]
    exp_w, exp_h = (int(x) for x in expect_size.split("x"))
    if not v:
        problems.append("no video stream")
        return False, problems, info
    if v["width"] != exp_w or v["height"] != exp_h:
        problems.append("size %sx%s != expected %s" % (v["width"], v["height"], expect_size))
    nb = v.get("nb_frames")
    warnings: list[str] = []
    if nb and int(nb) != expect_frames:
        warnings.append("frames %s != requested %d (audio-driven alignment?)" % (nb, expect_frames))
    # audio sync: stream present + duration alignment
    sync = {"audio_present": a is not None, "delta_s": None, "ok": False}
    if a is None:
        problems.append("no audio stream")
    else:
        vd = None
        for cand in (v.get("duration"), info["format_duration"], a.get("duration")):
            try:
                if cand:
                    vd = float(cand)
                    break
            except (TypeError, ValueError):
                pass
        ad = None
        try:
            ad = float(a.get("duration")) if a.get("duration") else None
        except (TypeError, ValueError):
            pass
        if vd is not None and ad is not None:
            sync["delta_s"] = round(abs(ad - vd), 3)
            sync["ok"] = sync["delta_s"] <= SYNC_TOL_S
            if not sync["ok"]:
                problems.append("audio/video duration misalign %.3fs > %.2fs"
                                % (sync["delta_s"], SYNC_TOL_S))
        else:
            problems.append("duration metadata missing — sync check inconclusive")
    info["sync"] = sync
    info["warnings"] = warnings
    return (not problems), problems, info


def frame_md5_list(path: str) -> list[str]:
    """Per-frame md5 list via ffmpeg framemd5 muxer (video stream only)."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
                          "-f", "framemd5", "-"],
                         capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise RuntimeError("framemd5 failed: %s" % out.stderr[-300:])
    hashes = []
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and re.fullmatch(r"[0-9a-f]{32}", parts[-1]):
            hashes.append(parts[-1])
    return hashes


def frames_digest(hashes: list[str]) -> str:
    return hashlib.sha256("\n".join(hashes).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# results registration (BENCH_SPEC schema)
# --------------------------------------------------------------------------
def append_result(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# one full shot run (render + verify + optional determinism pairing)
# --------------------------------------------------------------------------
def do_run(shots_spec: dict, shot: dict, out_dir: str, results_path: str,
           mutex: GpuMutex | None, determinism: bool, engine_git: str) -> dict:
    engine = shots_spec["engine"]
    defaults = shots_spec["defaults"]
    sid = shot["id"]
    prompts = shots_spec.get("prompts", {})
    prompt_text = prompts.get(shot.get("prompt"), shot.get("prompt_text"))
    if not prompt_text:
        raise ValueError("shot %s: no prompt" % sid)
    prompt_label = "standard" if shot.get("prompt") == "standard" else "custom"
    shot["prompt"] = prompt_text  # build_cmd passes shot["prompt"] verbatim to --prompt

    ref = shot.get("ref")
    if ref and not os.path.exists(ref):
        if shot.get("ref_optional"):
            log("%s: ref %s missing (ref_optional) — running text-only" % (sid, ref))
            ref = None
        else:
            raise ValueError("shot %s: ref missing %s" % (sid, ref))

    runs = 2 if determinism else max(1, int(shot.get("_repeat", 1)))
    results = []
    for i in range(runs):
        tag = sid if runs == 1 else "%s_run%d" % (sid, i + 1)
        out_path = os.path.join(out_dir, "%s.mp4" % tag)
        log_path = os.path.join(out_dir, "logs", "%s.log" % tag)
        cmd = build_cmd(engine, defaults, shot, ref, out_path)
        env = dict(os.environ)
        env.update(engine.get("env", {}))
        env.setdefault("TELA_MODELS", engine.get("models_dir", ""))
        env["TELA_OVERWRITE"] = "1"
        env["TELA_PREVIEW"] = "off"

        if mutex:
            mutex.mark(tag)
            log("%s: running (attempt %d/%d) ..." % (tag, i + 1, runs))
        else:
            log("%s: running (no mutex) ..." % tag)
        res = run_shot(cmd, log_path, float(defaults.get("timeout_s", 3600)), env)
        stages = parse_log(log_path)
        mem_before = host_mem() if i == 0 else {}

        ok, problems, probe = (False, ["not run"], {})
        if res["rc"] == 0 and os.path.exists(out_path):
            try:
                ok, problems, probe = verify_shot(out_path, shot.get("size", "960x544"),
                                                  int(shot.get("frames", 124)))
            except (RuntimeError, ValueError) as exc:
                problems.append("verify error: %s" % exc)
        else:
            problems.append("render rc=%s%s" % (res["rc"],
                              " (timeout)" if res.get("timed_out") else ""))

        fm5 = None
        if ok:
            try:
                hashes = frame_md5_list(out_path)
                fm5 = {"count": len(hashes), "sha256_16": frames_digest(hashes)}
            except RuntimeError as exc:
                log("%s: framemd5 failed: %s" % (tag, exc))

        verdict = "PASS" if (ok and res["rc"] == 0) else "FAIL"
        sampler = res["sampler"]
        notes = []
        if stages.get("engine_total_s") is not None:
            notes.append("engine_total=%.1fs" % stages["engine_total_s"])
        if stages.get("dit_s") is not None:
            notes.append("dit=%.1fs" % stages["dit_s"])
        if stages.get("enc_s") is not None:
            notes.append("encode=%.1fs" % stages["enc_s"])
        if sampler.get("peak_vram_mb"):
            notes.append("vram_peak=%dMiB" % sampler["peak_vram_mb"])
        if stages.get("streamed_blocks"):
            notes.append("streamed_blocks=%s" % stages["streamed_blocks"])
        if problems:
            notes.append("; ".join(problems))
        if probe.get("warnings"):
            notes.append("WARN: " + "; ".join(probe["warnings"]))
        if fm5:
            notes.append("frames=%d md5sha=%s" % (fm5["count"], fm5["sha256_16"]))

        gpu_urls = (shots_spec.get("gpu", {}) or {}).get(
            "strata_urls", ["http://127.0.0.1:8080/health"])
        strata_b = strata_probe(list(gpu_urls))
        rec = {
            "ts": now_iso(), "agent": "d", "engine": "tela", "git": engine_git,
            "tier": shot.get("tier", "?"), "prompt": prompt_label,
            "seed": shot.get("seed", defaults.get("seed")),
            "cold_s": round(res["e2e_s"], 1), "warm_s": None,
            "load_s": stages.get("load_s"), "te_s": stages.get("te_s"),
            "dit_steps": [], "attn_s": "UNKNOWN",
            "vae_s": stages.get("vae_decode_s"),
            "audio_s": stages.get("sound_s"), "encode_s": stages.get("encode_s"),
            "e2e_s": round(res["e2e_s"], 1),
            "gpu_util": sampler.get("util_mean_pct") if sampler.get("util_mean_pct") is not None else "UNKNOWN",
            "ram_gb": mem_before.get("ram_used_gb"),
            "swap_gb": mem_before.get("swap_used_gb"),
            "strata_before": "ok" if not any(r.get("busy") for r in strata_b) else "busy",
            "strata_after": None,
            "verdict": verdict,
            "notes": " | ".join(notes) if notes else "",
            "run_tag": tag, "shot": sid, "out": out_path, "log": log_path,
            "stages": stages, "vram_peak_mb": sampler.get("peak_vram_mb"),
            "vram_start_mb": sampler.get("start_vram_mb"),
            "util_peak_pct": sampler.get("util_peak_pct"),
            "frames": fm5, "verify": {"ok": ok, "problems": problems,
                                       "sync": probe.get("sync")},
        }
        append_result(results_path, rec)
        results.append(rec)
        log("%s: verdict=%s e2e=%.1fs vram_peak=%sMiB %s"
            % (tag, verdict, res["e2e_s"], sampler.get("peak_vram_mb"),
               ("| " + "; ".join(problems)) if problems else ""))

    # determinism comparison
    if determinism and len(results) == 2:
        a, b = results
        fa = a.get("frames") or {}
        fb = b.get("frames") or {}
        same = bool(fa) and fa.get("sha256_16") == fb.get("sha256_16") and \
            fa.get("count") == fb.get("count")
        det = {"deterministic": same,
               "run_a": {"tag": a["run_tag"], "frames": fa},
               "run_b": {"tag": b["run_tag"], "frames": fb}}
        log("determinism %s: %s (A=%s B=%s)" % (sid, "MATCH" if same else "DIFFER",
                                                 fa.get("sha256_16"), fb.get("sha256_16")))
        # append an extra summary record
        append_result(results_path, {
            "ts": now_iso(), "agent": "d", "engine": "tela", "git": engine_git,
            "tier": shot.get("tier", "?"), "prompt": prompt_label,
            "seed": shot.get("seed"), "cold_s": None, "warm_s": None,
            "load_s": None, "te_s": None, "dit_steps": [], "attn_s": "UNKNOWN",
            "vae_s": None, "audio_s": None, "encode_s": None,
            "e2e_s": None, "gpu_util": "UNKNOWN", "ram_gb": None, "swap_gb": None,
            "strata_before": None, "strata_after": None,
            "verdict": "PASS" if same else "FAIL",
            "notes": "determinism check seed=%s: %s" % (
                shot.get("seed"), "frame hashes MATCH" if same else "frame hashes DIFFER"),
            "run_tag": "%s_determinism" % sid, "shot": sid, "determinism": det,
        })
        return {"determinism": det, "results": results}
    return {"results": results}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="O87 QA bench harness")
    ap.add_argument("action", choices=["run"], default="run", nargs="?")
    ap.add_argument("--shots", default=os.path.join(HERE, "bench_shots.json"))
    ap.add_argument("--only", default=None, help="comma-separated shot ids")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--results", default=DEFAULT_RESULTS)
    ap.add_argument("--determinism", action="store_true",
                    help="run each selected shot twice; compare per-frame md5")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--no-mutex", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    with open(args.shots, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    engine = spec.get("engine", {})
    if not engine.get("tela_bin") or not os.path.exists(engine["tela_bin"]):
        log("FATAL: engine.tela_bin missing/not found: %s" % engine.get("tela_bin"))
        return 2
    shots = spec.get("shots", [])
    only = set(x.strip() for x in args.only.split(",")) if args.only else None
    shots = [s for s in shots if not only or s.get("id") in only]
    if not shots:
        log("FATAL: no shots selected")
        return 2

    batch = spec.get("batch", "o87-bench")
    out_dir = args.out_dir or os.path.join(DEFAULT_OUT_ROOT, batch)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)

    engine_git = git_sha(os.path.join(HERE, "..", ".."))

    mutex = None
    gpu_cfg = spec.get("gpu", {})
    if not args.no_mutex and not args.dry_run:
        mutex = GpuMutex(
            lock_file=gpu_cfg.get("lock_file", r"D:\AI-Work\tela\.gpu.lock"),
            strata_urls=gpu_cfg.get("strata_urls", ["http://127.0.0.1:8080/health"]),
            busy_util_pct=int(gpu_cfg.get("busy_util_pct", 20)),
            busy_vram_mb=int(gpu_cfg.get("busy_vram_mb", 1500)),
            poll_s=float(gpu_cfg.get("poll_s", 10)),
            stale_lock_s=int(gpu_cfg.get("stale_lock_s", 7200)),
            label="o87-bench:%s" % batch)
        log("acquiring GPU mutex ...")
        if not mutex.acquire(timeout_s=float(gpu_cfg.get("acquire_timeout_s", 14400))):
            log("FATAL: could not acquire GPU mutex within timeout")
            return 2

    exit_code = 0
    try:
        for shot in shots:
            shot = dict(shot)
            shot["_repeat"] = args.repeat
            if args.dry_run:
                prompts = spec.get("prompts", {})
                pt = prompts.get(shot.get("prompt"), shot.get("prompt_text")) or "?"
                shot["prompt"] = pt
                cmd = build_cmd(engine, spec["defaults"], shot,
                                shot.get("ref") if os.path.exists(shot.get("ref") or "") else None,
                                os.path.join(out_dir, "%s.mp4" % shot["id"]))
                log("DRY %s [%s] %s\n  prompt=%r" % (shot["id"], shot.get("tier"),
                                                     " ".join(cmd[:1]), pt[:60]))
                log("  full cmd: %s" % " ".join(cmd))
                continue
            try:
                res = do_run(spec, shot, out_dir, args.results, mutex,
                             args.determinism, engine_git)
                if any(r["verdict"] == "FAIL" for r in res["results"]):
                    exit_code = 1
                det = res.get("determinism")
                if det and not det["deterministic"]:
                    exit_code = 1
            except (ValueError, RuntimeError) as exc:
                log("shot %s: ERROR %s" % (shot.get("id"), exc))
                append_result(args.results, {
                    "ts": now_iso(), "agent": "d", "engine": "tela", "git": engine_git,
                    "tier": shot.get("tier", "?"), "prompt": "custom",
                    "seed": shot.get("seed"), "cold_s": None, "warm_s": None,
                    "load_s": None, "te_s": None, "dit_steps": [], "attn_s": "UNKNOWN",
                    "vae_s": None, "audio_s": None, "encode_s": None, "e2e_s": None,
                    "gpu_util": "UNKNOWN", "ram_gb": None, "swap_gb": None,
                    "strata_before": None, "strata_after": None, "verdict": "FAIL",
                    "notes": "harness error: %s" % exc, "run_tag": shot.get("id"),
                    "shot": shot.get("id")})
                exit_code = 1
    finally:
        if mutex:
            mutex.release()
            log("GPU mutex released")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
