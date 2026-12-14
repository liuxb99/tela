#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
o87_batch.py — O87 batch production orchestrator (Agent E deliverable).

Shot-list JSON in -> sequential per-shot `tela render` with:
  * tail-frame chaining: shot N+1 gets --ref <tail of shot N>:WxH
    (tail extracted with ffmpeg -sseof -0.1 -frames:v 1 -q:v 2)
  * ffprobe verification (size / frame count / audio stream)
  * retry x2 with exponential backoff (configurable)
  * resume: state.json skips shots already done (out + tail exist)
  * metrics.jsonl (one record per attempt) + REPORT.md (rewritten after each shot)
  * GPU mutex with Strata (:8080) — see gpu_mutex.py

Usage:
  python o87_batch.py --shots shots_10.json [options]

Options (abridged):
  --out-dir DIR      run dir (state/metrics/logs/shots/report). Default:
                     D:/AI-Work/h3-speed-o87/agent-e/batch_runs/<batch>
  --only s01,s02     run only these shot ids
  --skip s03         skip these shot ids
  --force            re-render even if state says done
  --no-mutex         skip GPU mutex waiting
  --mutex-mode shot  release/reacquire the lock between shots (default: batch)
  --max-retries N    default 2 (=> up to 3 attempts per shot)
  --dry-run          print commands without running
Exit codes: 0 all requested shots ok | 1 some failed/blocked | 2 config error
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_mutex import GpuMutex, nvidia_smi_sample, strata_probe  # noqa: E402

VALID_FRAMES = {5, 22, 39, 56, 73, 90, 107, 124, 141, 192, 243, 362, 651}
DEFAULT_OUT_ROOT = r"D:\AI-Work\h3-speed-o87\agent-e\batch_runs"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log(msg: str) -> None:
    print("[o87_batch %s] %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def sha256_file(path: str) -> str:
    """R08: SHA256 of a file's bytes (streamed, 1 MiB chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tail_text(path: str, n: int = 40) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return ""


# --------------------------------------------------------------------------
# render command construction
# --------------------------------------------------------------------------
def resolve_ref(shot: dict, defaults: dict, shots_dir: str, prev_tail: str | None) -> str | None:
    """Return the --ref argument value for a shot, or None for text-only."""
    ref = shot.get("ref", defaults.get("ref"))
    if ref is None:
        # chained default: previous shot's tail frame
        if prev_tail:
            if not os.path.exists(prev_tail):
                raise ConfigError("chained shot: previous tail missing: %s" % prev_tail)
            return prev_tail
        return None
    if isinstance(ref, str) and ref.lower() in ("none", "null", ""):
        return None
    if not os.path.isabs(ref):
        ref = os.path.normpath(os.path.join(shots_dir, ref))
    if not os.path.exists(ref):
        raise ConfigError("shot %s: ref file not found: %s" % (shot.get("id"), ref))
    return ref


class ConfigError(Exception):
    pass


def build_cmd(engine: dict, defaults: dict, shot: dict, ref: str | None,
              out_path: str) -> list[str]:
    size = shot.get("size", defaults.get("size", "960x544"))
    m = re.fullmatch(r"(\d+)x(\d+)", str(size))
    if not m:
        raise ConfigError("shot %s: bad size %r (want WxH)" % (shot.get("id"), size))
    w, h = int(m.group(1)), int(m.group(2))
    if w % 32 or h % 32:
        raise ConfigError("shot %s: size %dx%d — both must be multiples of 32" % (shot.get("id"), w, h))
    # R07: recipe selection — "two-stage" renders at half size and upscales
    # with RelayVSR x2 (R06 winner: 67.9s vs 166.1s direct, quality production-OK).
    # Output file remains the full target size, so verify_shot is unchanged.
    recipe = str(shot.get("recipe", defaults.get("recipe", "direct"))).lower()
    upscaler = None
    if recipe == "two-stage":
        if w % 64 or h % 64:
            raise ConfigError("shot %s: two-stage recipe needs W,H multiples of 64 "
                              "(half-size must stay 32-aligned), got %dx%d" % (shot.get("id"), w, h))
        w, h = w // 2, h // 2
        upscaler = str(shot.get("upscaler", defaults.get("upscaler", "relayvsr")))
    elif recipe != "direct":
        raise ConfigError("shot %s: unknown recipe %r (want 'direct' or 'two-stage')"
                          % (shot.get("id"), recipe))
    frames = int(shot.get("frames", defaults.get("frames", 124)))
    if frames not in VALID_FRAMES:
        log("WARNING shot %s: frames=%d not in 17k+5 cadence %s (engine may round)"
            % (shot.get("id"), frames, sorted(VALID_FRAMES)))
    seed = shot.get("seed", defaults.get("seed"))
    if seed is None:
        seed = int(defaults.get("seed_base", 42124))

    cmd = [engine["tela_bin"], "render"]
    preset = shot.get("preset", defaults.get("preset"))
    if preset:
        cmd += ["--preset", str(preset)]
    ckpt = shot.get("checkpoint", defaults.get("checkpoint"))
    if ckpt:
        cmd += ["--checkpoint", str(ckpt)]
    for q in shot.get("quant", defaults.get("quant", [])):
        cmd += ["--quant", str(q)]
    lora = shot.get("lora", defaults.get("lora"))
    if lora:
        cmd += ["--lora", str(lora)]
    sampler = shot.get("sampler", defaults.get("sampler"))
    if sampler:
        cmd += ["--sampler", str(sampler)]
    steps = shot.get("steps", defaults.get("steps"))
    if steps:
        cmd += ["--steps", str(steps)]
    knots = shot.get("knots", defaults.get("knots"))
    if knots:
        cmd += ["--knots", str(knots)]
    shift = shot.get("shift", defaults.get("shift"))
    if shift:
        cmd += ["--shift", str(shift)]
    cfg = shot.get("cfg", defaults.get("cfg"))
    if cfg is not None:
        cmd += ["--cfg", str(cfg)]
    if shot.get("spark", defaults.get("spark", "on")) not in (None, "", "off"):
        cmd += ["--spark", "on"]
    if ref:
        cmd += ["--ref", "%s:%dx%d" % (ref, w, h)]
    cmd += ["--size", "%dx%d" % (w, h), "--frames", str(frames)]
    if upscaler:
        cmd += ["--upscaler", upscaler]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    audio = shot.get("audio", defaults.get("audio", "generate"))
    if audio and audio != "none":
        cmd += ["--audio", str(audio)]
    vb = shot.get("vram_budget", defaults.get("vram_budget"))
    if vb:
        cmd += ["--vram-budget", str(vb)]
    rb = shot.get("ram_budget", defaults.get("ram_budget"))
    if rb:
        cmd += ["--ram-budget", str(rb)]
    spill = shot.get("spill_dir", defaults.get("spill_dir"))
    if spill:
        cmd += ["--spill-dir", str(spill)]
    for extra in list(defaults.get("extra_args", [])) + list(shot.get("extra_args", [])):
        cmd.append(str(extra))
    cmd += ["--prompt", str(shot["prompt"]), "-o", out_path]
    return cmd


# --------------------------------------------------------------------------
# verification / tail extraction
# --------------------------------------------------------------------------
def ffprobe_video(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height,nb_frames,sample_rate,duration:format=duration",
         "-of", "json", path],
        capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError("ffprobe failed: %s" % out.stderr[-300:])
    data = json.loads(out.stdout)
    info: dict = {"duration": None, "video": None, "audio": None}
    if data.get("format", {}).get("duration"):
        try:
            info["duration"] = float(data["format"]["duration"])
        except ValueError:
            pass
    for st in data.get("streams", []):
        if st.get("codec_type") == "video" and info["video"] is None:
            info["video"] = {"codec": st.get("codec_name"),
                             "width": st.get("width"), "height": st.get("height"),
                             "nb_frames": st.get("nb_frames"),
                             "duration": st.get("duration")}
        if st.get("codec_type") == "audio" and info["audio"] is None:
            info["audio"] = {"codec": st.get("codec_name"),
                             "sample_rate": st.get("sample_rate"),
                             "duration": st.get("duration")}
    if info["video"] and not info["video"].get("nb_frames"):
        # count packets when nb_frames metadata is missing
        cnt = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-count_packets", "-show_entries", "stream=nb_read_packets",
                              "-of", "csv=p=0", path],
                             capture_output=True, text=True, timeout=300)
        try:
            info["video"]["nb_frames"] = int(cnt.stdout.strip())
        except ValueError:
            pass
    return info


def verify_shot(out_path: str, expect: dict) -> tuple[bool, list[str], dict]:
    problems = []
    probe = ffprobe_video(out_path)
    w, h = expect["size"]
    v = probe.get("video")
    if not v:
        problems.append("no video stream")
    else:
        if v["width"] != w or v["height"] != h:
            problems.append("size %sx%s != expected %dx%d" % (v["width"], v["height"], w, h))
        nf = v.get("nb_frames")
        if nf is not None:
            exp = expect["frames"]
            # Audio alignment: generated audio can extend the video beyond the
            # requested frame count (tela pads to the audio duration). Accept
            # frames >= expected-2 and video duration close to audio duration.
            if int(nf) < exp - 2:
                problems.append("frames %s < expected %d" % (nf, exp))
            elif expect.get("audio") and probe.get("audio"):
                vd = v.get("duration")
                ad = probe["audio"].get("duration")
                try:
                    if vd and ad and abs(float(vd) - float(ad)) > 0.35:
                        problems.append("av duration mismatch video=%ss audio=%ss" % (vd, ad))
                except ValueError:
                    pass
            elif abs(int(nf) - exp) > 2:
                problems.append("frames %s != expected %d" % (nf, exp))
    if expect["audio"] and not probe.get("audio"):
        problems.append("audio stream missing (expected %s)" % expect["audio"])
    return (not problems), problems, probe


def extract_tail(mp4: str, png: str) -> bool:
    """ffmpeg -sseof -0.1 -i in.mp4 -frames:v 1 -q:v 2 tail.png (per spec)."""
    if os.path.exists(png):
        os.unlink(png)
    out = subprocess.run(["ffmpeg", "-y", "-sseof", "-0.1", "-i", mp4,
                          "-frames:v", "1", "-q:v", "2", png],
                         capture_output=True, text=True, timeout=120)
    ok = out.returncode == 0 and os.path.exists(png) and os.path.getsize(png) > 0
    if not ok:
        log("tail extraction failed rc=%s: %s" % (out.returncode, out.stderr[-300:]))
    return ok


def concat_shots(out_dir: str, batch: str, state: dict, shots: list[dict]) -> str | None:
    """Concat all done shots (video+audio copy) into final_<batch>.mp4."""
    done = []
    for s in shots:
        sid = str(s.get("id"))
        stt = state.get("shots", {}).get(sid, {})
        if stt.get("status") == "done" and stt.get("out") and os.path.exists(stt["out"]):
            done.append(stt["out"])
    if len(done) < 2:
        return None
    list_path = os.path.join(out_dir, "concat_list.txt")
    with open(list_path, "w", encoding="utf-8") as fh:
        for p in done:
            fh.write("file '%s'\n" % p.replace("'", "'\\''"))
    final_path = os.path.join(out_dir, "final_%s.mp4" % batch)
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
           "-c", "copy", final_path]
    log("CONCAT %d shots -> %s" % (len(done), final_path))
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0 or not os.path.exists(final_path):
        log("concat failed rc=%s: %s" % (res.returncode, res.stderr[-300:]))
        return None
    log("concat done: %s (%d bytes)" % (final_path, os.path.getsize(final_path)))
    return final_path


# --------------------------------------------------------------------------
# VRAM sampler
# --------------------------------------------------------------------------
class VramSampler(threading.Thread):
    def __init__(self, interval_s: float = 2.0):
        super().__init__(daemon=True)
        self.interval = interval_s
        self._stop = threading.Event()
        self.peak_mb = 0
        self.start_mb = None
        self.samples = []

    def run(self):
        first = nvidia_smi_sample()
        if first:
            self.start_mb = first["vram_used_mb"]
        while not self._stop.is_set():
            s = nvidia_smi_sample()
            if s:
                self.peak_mb = max(self.peak_mb, s["vram_used_mb"])
                self.samples.append((round(time.time(), 1), s["vram_used_mb"], s["util_gpu_pct"]))
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self.join(timeout=5)


# --------------------------------------------------------------------------
# state / metrics
# --------------------------------------------------------------------------
def load_state(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {"shots": {}}


def save_state(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def append_metric(path: str, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def chain_audit_rows(spec: dict, state: dict):
    """R08: SHA256 I2V verification-chain audit.

    Walks the spec's shots in order; links each shot's recorded ref_sha256
    to the previous shot's tail_sha256. Returns (rows, links_ok, links_broken)."""
    shots_state = state.get("shots", {})
    rows = []
    ok = broken = 0
    prev_tail_sha = None
    prev_sid = None
    for s in spec.get("shots", []):
        sid = str(s.get("id") or "")
        stt = shots_state.get(sid)
        if stt is None:
            prev_tail_sha = None
            prev_sid = None
            continue
        ref_sha = stt.get("ref_sha256")
        out_sha = stt.get("out_sha256")
        tail_sha = stt.get("tail_sha256")
        link = ""
        if ref_sha and prev_tail_sha:
            if ref_sha == prev_tail_sha:
                link = "ok (from %s)" % prev_sid
                ok += 1
            else:
                link = "BROKEN (vs %s)" % prev_sid
                broken += 1
        rows.append({"id": sid, "status": stt.get("status", "?"),
                     "ref_sha256": ref_sha, "out_sha256": out_sha,
                     "tail_sha256": tail_sha, "chain_link": link})
        prev_tail_sha = tail_sha
        prev_sid = sid
    return rows, ok, broken


def check_chain_hash(sid: str, ref: str, prev_sid: str, prev_rec: dict, st: dict):
    """R08: SHA256 chain verification for a consumed tail frame.

    When the previous shot's tail frame has a recorded SHA256 and this shot
    consumes exactly that frame, the file must byte-hash to the recorded
    value; the chain is broken otherwise. Returns (ok, cur_sha). Records
    st["ref_sha256"] whenever a comparison was performed."""
    if not (prev_rec.get("tail_sha256")
            and os.path.basename(ref) == "%s_tail.png" % prev_sid):
        return True, None
    cur = sha256_file(ref)
    st["ref_sha256"] = cur
    if cur != prev_rec["tail_sha256"]:
        log("CHAIN HASH MISMATCH %s: %s_tail.png %s.. != recorded %s.."
            % (sid, prev_sid, cur[:12], prev_rec["tail_sha256"][:12]))
        return False, cur
    return True, cur


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def write_report(out_dir: str, batch: str, spec: dict, state: dict, metrics: list[dict]) -> str:
    shots = state.get("shots", {})
    engine = spec.get("engine", {})
    lines = []
    lines.append("# O87 Batch Report — %s" % batch)
    lines.append("")
    lines.append("- generated: %s" % now_iso())
    lines.append("- engine: `%s`" % engine.get("tela_bin", "?"))
    lines.append("- models: `%s`" % engine.get("models_dir", "?"))
    lines.append("- shot list: `%s`" % spec.get("_path", "?"))
    lines.append("")
    done = [s for s in shots.values() if s.get("status") == "done"]
    failed = [s for s in shots.values() if s.get("status") == "failed"]
    blocked = [s for s in shots.values() if s.get("status") == "blocked"]
    pending = [s for s in shots.values() if s.get("status") == "pending"]
    e2es = sorted(s["e2e_s"] for s in done if s.get("e2e_s"))
    lines.append("## Summary")
    lines.append("")
    lines.append("- done: **%d** / failed: %d / blocked: %d / pending: %d"
                 % (len(done), len(failed), len(blocked), len(pending)))
    if e2es:
        mean = sum(e2es) / len(e2es)
        med = e2es[len(e2es) // 2]
        lines.append("- e2e per shot: mean %.1fs / median %.1fs / min %.1fs / max %.1fs"
                     % (mean, med, e2es[0], e2es[-1]))
    peaks = [s.get("vram_peak_mb") for s in done if s.get("vram_peak_mb")]
    if peaks:
        lines.append("- VRAM peak (max over shots): %d MiB" % max(peaks))
    retries = sum(max(0, s.get("attempts", 1) - 1) for s in shots.values())
    lines.append("- retry attempts total: %d" % retries)
    if state.get("final"):
        lines.append("- final concat: `%s`" % state["final"])
    lines.append("")
    lines.append("## Shots")
    lines.append("")
    lines.append("| id | status | attempts | e2e (s) | VRAM peak (MiB) | verify | out |")
    lines.append("|---|---|---:|---:|---:|---|---|")
    for sid, st in shots.items():
        v = st.get("verify") or {}
        vstr = ("%sx%s %sf%s" % (v.get("width"), v.get("height"), v.get("nb_frames"),
                                 "+a" if v.get("audio") else "-a")) if v.get("width") else "-"
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            sid, st.get("status", "?"), st.get("attempts", "-"),
            ("%.1f" % st["e2e_s"]) if st.get("e2e_s") else "-",
            st.get("vram_peak_mb", "-"), vstr,
            ("`%s`" % st["out"]) if st.get("out") else "-"))

    audit_rows, links_ok, links_broken = chain_audit_rows(spec, state)

    def _fmt(h):
        return ("`%s…`" % h[:12]) if h else "-"

    lines.append("")
    lines.append("## SHA256 chain audit (R08)")
    lines.append("")
    lines.append("- verified links: **%d** | broken: %d" % (links_ok, links_broken))
    lines.append("")
    lines.append("| id | status | ref sha256 | out sha256 | tail sha256 | chain link |")
    lines.append("|---|---|---|---|---|---|")
    for r in audit_rows:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            r["id"], r["status"], _fmt(r["ref_sha256"]), _fmt(r["out_sha256"]),
            _fmt(r["tail_sha256"]), r["chain_link"] or "-"))

    if failed or blocked:
        lines.append("")
        lines.append("## Failures / notes")
        lines.append("")
        for sid, st in list(shots.items()):
            if st.get("status") in ("failed", "blocked") and st.get("error"):
                lines.append("- **%s** (%s): %s" % (sid, st["status"], st["error"]))
    lines.append("")
    path = os.path.join(out_dir, "REPORT.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def run_shot(cmd: list[str], log_path: str, timeout_s: float, env: dict,
             kill_switch: str | None = None) -> dict:
    """Run one render; return {rc, e2e_s, vram_peak_mb, vram_start_mb, log}.

    kill_switch: optional file path; when it appears while tela is running,
    the batch terminates the child (external interruption signal)."""
    sampler = VramSampler()
    sampler.start()
    t0 = time.time()
    killed = False
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        lf.write("$ %s\n\n" % " ".join(cmd))
        lf.flush()
        try:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                    env=env, cwd=os.path.dirname(cmd[0]) or None)
        except OSError as exc:
            sampler.stop()
            return {"rc": -1, "e2e_s": time.time() - t0, "vram_peak_mb": 0,
                    "vram_start_mb": None, "error": "spawn failed: %s" % exc}
        timed_out = False
        deadline = time.time() + timeout_s
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if kill_switch and os.path.exists(kill_switch):
                    log("KILL SWITCH present — terminating tela pid=%s" % proc.pid)
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                                   capture_output=True, timeout=60)
                    rc = proc.wait(timeout=120)
                    killed = True
                    break
                if time.time() > deadline:
                    timed_out = True
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                                   capture_output=True, timeout=30)
                    rc = proc.wait(timeout=60)
                    break
                time.sleep(2)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           capture_output=True, timeout=30)
            rc = proc.wait(timeout=60)
            timed_out = True
    e2e = time.time() - t0
    sampler.stop()
    err = None
    if killed:
        err = "killed by kill-switch file: %s" % kill_switch
    elif timed_out:
        err = "timeout after %.0fs" % timeout_s
    return {"rc": rc, "e2e_s": e2e, "vram_peak_mb": sampler.peak_mb,
            "vram_start_mb": sampler.start_mb, "timed_out": timed_out,
            "killed": killed, "error": err}


def _ensure_ffmpeg_path() -> None:
    """R06: DirectWork service sessions may not carry ffmpeg on PATH.
    Guarantee the known-good ffmpeg dir is resolvable so tela (mux) and
    ffprobe/ffmpeg (verify + tail extraction) all work. Additive only."""
    cand = os.environ.get("TELA_FFMPEG_DIR") or \
        r"C:\Users\cyliu99\AppData\Local\hermes\tools\ffmpeg-9.0.1-win32-x64\bin"
    if not os.path.isdir(cand):
        return
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    if any(p.rstrip("\\").lower() == cand.rstrip("\\").lower() for p in parts):
        return
    os.environ["PATH"] = cand + os.pathsep + os.environ.get("PATH", "")
    log("[o87_batch] prepended ffmpeg dir to PATH: %s" % cand)


def main(argv=None) -> int:
    _ensure_ffmpeg_path()
    ap = argparse.ArgumentParser(description="O87 batch production orchestrator")
    ap.add_argument("--shots", required=True, help="shot-list JSON path")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--only", default=None, help="comma-separated shot ids")
    ap.add_argument("--skip", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-mutex", action="store_true")
    ap.add_argument("--engine-bin", default=None,
                    help="override engine.tela_bin (e.g. a borrowed build)")
    ap.add_argument("--mutex-mode", choices=["batch", "shot"], default="batch")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--backoff-base-s", type=float, default=30.0)
    ap.add_argument("--keep-going", action="store_true",
                    help="run downstream chained shots text-only instead of blocking them")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--kill-switch", default=None,
                    help="file path; when it appears while a shot runs, the batch "
                         "terminates the child, consumes the file and aborts the "
                         "batch (exit 1) so a re-dispatch resumes cleanly")
    args = ap.parse_args(argv)

    shots_path = os.path.abspath(args.shots)
    shots_dir = os.path.dirname(shots_path)
    with open(shots_path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    spec["_path"] = shots_path
    batch = spec.get("batch") or os.path.splitext(os.path.basename(shots_path))[0]
    engine = spec.get("engine", {})
    defaults = spec.get("defaults", {})
    shots = spec.get("shots", [])
    gpu_cfg = spec.get("gpu", {})
    kill_switch = args.kill_switch or os.environ.get("O87_KILL_SWITCH") or None

    # R08: multi-shot engine supports 3..60 shots per batch
    if len(shots) > 60:
        log("FATAL: batch defines %d shots; multi-shot engine supports up to 60 per batch" % len(shots))
        return 2
    if len(shots) < 3:
        log("NOTE: batch defines %d shot(s); multi-shot chain mode targets 3..60" % len(shots))

    if not engine.get("tela_bin"):
        log("FATAL: engine.tela_bin missing in shot list")
        return 2
    if args.engine_bin:
        engine["tela_bin"] = os.path.abspath(args.engine_bin)
    if not os.path.exists(engine["tela_bin"]):
        log("FATAL: engine binary not found: %s" % engine["tela_bin"])
        return 2

    only = set(x.strip() for x in args.only.split(",")) if args.only else None
    skip = set(x.strip() for x in args.skip.split(",")) if args.skip else None
    shots = [s for s in shots
             if (not only or s.get("id") in only) and (not skip or s.get("id") not in skip)]
    if not shots:
        log("FATAL: no shots selected")
        return 2

    out_dir = args.out_dir or os.path.join(DEFAULT_OUT_ROOT, batch)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    state_path = os.path.join(out_dir, "state.json")
    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    state = load_state(state_path)
    state.setdefault("batch", batch)
    state.setdefault("shots", {})

    env = dict(os.environ)
    env.update(engine.get("env", {}))
    env.setdefault("TELA_MODELS", engine.get("models_dir", ""))
    env["TELA_OVERWRITE"] = "1"  # retries must overwrite, not name-bump

    mutex = None
    if not args.no_mutex:
        mutex = GpuMutex(
            lock_file=gpu_cfg.get("lock_file", r"D:\AI-Work\tela\.gpu.lock"),
            strata_urls=gpu_cfg.get("strata_urls", ["http://127.0.0.1:8080/health"]),
            busy_util_pct=int(gpu_cfg.get("busy_util_pct", 20)),
            busy_vram_mb=int(gpu_cfg.get("busy_vram_mb", 1500)),
            poll_s=float(gpu_cfg.get("poll_s", 10)),
            stale_lock_s=int(gpu_cfg.get("stale_lock_s", 7200)),
            label="o87-batch:%s" % batch,
            use_named_mutex=bool(gpu_cfg.get("named_mutex", False)))
        if args.dry_run:
            log("dry-run: mutex probe ->")
            log(json.dumps(mutex.probe(), indent=1))
        else:
            log("acquiring GPU mutex (%s)..." % mutex.lock.path)
            if not mutex.acquire(timeout_s=float(gpu_cfg.get("acquire_timeout_s", 14400))):
                log("FATAL: could not acquire GPU mutex within timeout")
                return 2

    retries = max(0, args.max_retries)
    backoff = float(args.backoff_base_s)
    chain_broken = False
    killed_abort = False
    exit_code = 0
    all_metrics = []
    try:
        for idx, shot in enumerate(shots):
            sid = str(shot.get("id") or ("shot_%02d" % (idx + 1)))
            st = state["shots"].setdefault(sid, {"status": "pending"})
            out_path = os.path.join(out_dir, "%s.mp4" % sid)
            tail_path = os.path.join(out_dir, "%s_tail.png" % sid)

            # resume: skip completed shots whose artifacts exist
            if (st.get("status") == "done" and not args.force
                    and os.path.exists(out_path)
                    and (not shot.get("chain", True) or os.path.exists(tail_path))):
                # R08: verify recorded SHA256 integrity of the resumed artifacts
                mismatch = None
                if st.get("out_sha256") and sha256_file(out_path) != st["out_sha256"]:
                    mismatch = "out"
                elif (st.get("tail_sha256") and os.path.exists(tail_path)
                        and sha256_file(tail_path) != st["tail_sha256"]):
                    mismatch = "tail"
                if mismatch == "tail" and st.get("out_sha256") \
                        and sha256_file(out_path) == st["out_sha256"]:
                    # mp4 intact, tail PNG damaged: re-extract instead of re-render
                    if extract_tail(out_path, tail_path):
                        st["tail_sha256"] = sha256_file(tail_path)
                        save_state(state_path, state)
                        log("SKIP %s (tail re-extracted + re-hashed)" % sid)
                        continue
                if mismatch:
                    log("SKIP %s DOWNGRADED: %s sha256 mismatch — re-rendering" % (sid, mismatch))
                    st.update({"status": "pending",
                               "error": "%s sha256 mismatch on resume" % mismatch})
                    save_state(state_path, state)
                else:
                    log("SKIP %s (already done, resume; sha256 verified)" % sid)
                    continue
            # chain semantics: a chained shot after a failure has no tail to build on
            needs_prev_tail = shot.get("chain", defaults.get("chain", True))
            if chain_broken and needs_prev_tail and not shot.get("ref"):
                st.update({"status": "blocked",
                           "error": "upstream chain shot failed; no tail frame"})
                save_state(state_path, state)
                write_report(out_dir, batch, spec, state, all_metrics)
                log("BLOCKED %s (chain broken)" % sid)
                exit_code = 1
                continue
            # kill-switch abort: mark remaining shots failed so a re-dispatch retries them
            if killed_abort:
                st.update({"status": "failed",
                           "error": "batch aborted by kill-switch"})
                save_state(state_path, state)
                write_report(out_dir, batch, spec, state, all_metrics)
                log("ABORTED %s (kill-switch)" % sid)
                continue

            # R08: chain integrity — a done previous shot must present a tail
            # frame hashing to its recorded value; re-extract from its mp4
            # when the tail is missing or corrupted.
            if idx > 0 and needs_prev_tail:
                prev_sid = _prev_id(shots, idx)
                prev_rec = state["shots"].get(prev_sid, {})
                prev_tail_c = os.path.join(out_dir, "%s_tail.png" % prev_sid)
                prev_mp4 = prev_rec.get("out")
                if prev_rec.get("status") == "done" and prev_mp4 and os.path.exists(prev_mp4):
                    need = not os.path.exists(prev_tail_c)
                    if not need and prev_rec.get("tail_sha256"):
                        need = sha256_file(prev_tail_c) != prev_rec["tail_sha256"]
                    if need:
                        if extract_tail(prev_mp4, prev_tail_c):
                            prev_rec["tail_sha256"] = sha256_file(prev_tail_c)
                            save_state(state_path, state)
                            log("re-extracted %s tail frame (missing/hash-mismatch)" % prev_sid)
                        else:
                            log("WARNING: could not re-extract %s tail frame" % prev_sid)

            size_re = re.fullmatch(
                r"(\d+)x(\d+)", str(shot.get("size", defaults.get("size", "960x544"))))
            if not size_re:
                log("FATAL shot %s: bad size %r" % (sid, shot.get("size")))
                return 2
            expect = {
                "size": (int(size_re.group(1)), int(size_re.group(2))),
                "frames": int(shot.get("frames", defaults.get("frames", 124))),
                "audio": shot.get("audio", defaults.get("audio", "generate")),
            }
            try:
                ref = resolve_ref(shot, defaults, shots_dir,
                                  os.path.join(out_dir, "%s_tail.png" % _prev_id(shots, idx))
                                  if needs_prev_tail and idx > 0 and
                                  state["shots"].get(_prev_id(shots, idx), {}).get("status") == "done"
                                  else None)
            except ConfigError as exc:
                log("FATAL shot %s: %s" % (sid, exc))
                return 2

            # R08: SHA256 chain verification — when this shot consumes the
            # previous shot's tail frame, the file must byte-hash to the
            # recorded value; otherwise the chain is broken.
            if ref and idx > 0 and needs_prev_tail:
                prev_sid_v = _prev_id(shots, idx)
                prev_rec_v = state["shots"].get(prev_sid_v, {})
                chain_ok, _ = check_chain_hash(sid, ref, prev_sid_v, prev_rec_v, st)
                if not chain_ok:
                    st.update({"status": "failed",
                               "error": "chain sha256 mismatch vs recorded previous tail"})
                    save_state(state_path, state)
                    write_report(out_dir, batch, spec, state, all_metrics)
                    exit_code = 1
                    chain_broken = True
                    log("CHAIN BROKEN at %s — downstream shots blocked" % sid)
                    continue
            elif ref:
                st["ref_sha256"] = sha256_file(ref)
            save_state(state_path, state)

            if args.dry_run:
                cmd = build_cmd(engine, defaults, shot, ref, out_path)
                log("DRY-RUN %s:\n  %s" % (sid, " ".join(cmd)))
                st.update({"status": "dry-run"})
                continue

            shot_status = "failed"
            attempts_used = 0
            last_err = None
            for attempt in range(1, retries + 2):
                attempts_used = attempt
                if mutex and args.mutex_mode == "shot":
                    mutex.mark(sid)
                strata_before = strata_probe(mutex.strata_urls) if mutex else []
                log("SHOT %s attempt %d/%d ref=%s" % (sid, attempt, retries + 1, ref or "-"))
                cmd = build_cmd(engine, defaults, shot, ref, out_path)
                log_path = os.path.join(out_dir, "logs", "%s.attempt%d.log" % (sid, attempt))
                timeout_s = float(shot.get("timeout_s", defaults.get("timeout_s", 3600)))
                res = run_shot(cmd, log_path, timeout_s, env,
                               kill_switch=kill_switch)
                strata_after = strata_probe(mutex.strata_urls) if mutex else []

                ok, problems, probe = (False, ["process not run"], {})
                if res["rc"] == 0 and os.path.exists(out_path):
                    try:
                        ok, problems, probe = verify_shot(out_path, expect)
                    except Exception as exc:
                        problems = ["verify error: %s" % exc]
                v = (probe.get("video") or {})
                metric = {
                    "ts": now_iso(), "batch": batch, "shot_id": sid, "attempt": attempt,
                    "status": "ok" if (res["rc"] == 0 and ok) else "fail",
                    "e2e_s": round(res["e2e_s"], 1),
                    "rc": res["rc"], "timeout": res.get("timed_out", False),
                    "vram_peak_mb": res["vram_peak_mb"],
                    "vram_start_mb": res["vram_start_mb"],
                    "strata_before": strata_before, "strata_after": strata_after,
                    "out": out_path if os.path.exists(out_path) else None,
                    "verify": {"width": v.get("width"), "height": v.get("height"),
                               "nb_frames": v.get("nb_frames"),
                               "audio": bool(probe.get("audio"))} if v else None,
                    "log": log_path,
                    "error": res.get("error") or ("; ".join(problems) if problems else None),
                    "log_tail": tail_text(log_path, 25) if (res["rc"] != 0 or problems) else None,
                }
                append_metric(metrics_path, metric)
                all_metrics.append(metric)
                st.update({"status": "failed" if metric["status"] == "fail" else "done",
                           "attempts": attempts_used, "e2e_s": metric["e2e_s"],
                           "vram_peak_mb": metric["vram_peak_mb"],
                           "verify": metric["verify"], "error": metric["error"]})

                if metric["status"] == "ok":
                    st["out"] = out_path
                    st["out_sha256"] = sha256_file(out_path)
                    # tail frame for the next shot
                    if extract_tail(out_path, tail_path):
                        st["tail"] = tail_path
                        st["tail_sha256"] = sha256_file(tail_path)
                        shot_status = "done"
                    else:
                        st.update({"status": "failed", "error": "tail extraction failed"})
                        shot_status = "failed"
                    break

                last_err = metric["error"]
                if res.get("killed"):
                    # one-shot semantics: consume the kill file so a re-dispatch
                    # (resume) is not killed again immediately
                    if kill_switch:
                        try:
                            os.remove(kill_switch)
                            log("kill-switch consumed: %s" % kill_switch)
                        except OSError:
                            pass
                    killed_abort = True
                    log("SHOT %s killed by external signal — no retry, aborting batch" % sid)
                    break
                if attempt <= retries:
                    wait = backoff * (2 ** (attempt - 1))
                    log("SHOT %s failed (%s) — retry in %.0fs" % (sid, last_err, wait))
                    time.sleep(wait)
                    # re-check GPU quiet before retrying
                    if mutex:
                        mutex.acquire(timeout_s=float(gpu_cfg.get("acquire_timeout_s", 14400)))

            st["attempts"] = attempts_used
            st["ts"] = now_iso()
            save_state(state_path, state)
            write_report(out_dir, batch, spec, state, all_metrics)

            if shot_status != "done":
                log("SHOT %s FAILED after %d attempt(s): %s" % (sid, attempts_used, last_err))
                exit_code = 1
                if needs_prev_tail and not args.keep_going:
                    chain_broken = True
            else:
                log("SHOT %s done in %.1fs (vram peak %s MiB)"
                    % (sid, st.get("e2e_s", 0), st.get("vram_peak_mb", "?")))
    finally:
        if mutex:
            mutex.release()
            log("GPU mutex released")

    final_mp4 = concat_shots(out_dir, batch, state, shots)
    if final_mp4:
        state["final"] = final_mp4
        save_state(state_path, state)
    write_report(out_dir, batch, spec, state, all_metrics)
    log("batch %s finished — report: %s" % (batch, os.path.join(out_dir, "REPORT.md")))
    return exit_code


def _prev_id(shots: list[dict], idx: int) -> str:
    if idx <= 0:
        return ""
    return str(shots[idx - 1].get("id") or ("shot_%02d" % idx))


if __name__ == "__main__":
    sys.exit(main())