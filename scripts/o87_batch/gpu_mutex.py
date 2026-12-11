#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gpu_mutex.py — O87 GPU mutual-exclusion helpers (Agent E deliverable).

Prevents the tela batch engine and Strata (PolyStrata LLM service, :8080)
or other agents' render jobs from fighting over the single RTX 4060 8 GB.

Three cooperating signals:
  1. nvidia-smi probe   — GPU util / VRAM-used thresholds => "busy".
  2. Strata HTTP probe  — GET health endpoints (default 127.0.0.1:8080);
                          liveness is logged; a body that reports active
                          work (busy/generating/queue fields) marks busy.
  3. Lock file          — atomic O_CREAT|O_EXCL lock (default
                          D:/AI-Work/tela/.gpu.lock) held by one batch at a
                          time; stale locks (dead pid or age > stale_lock_s)
                          are broken automatically.

An optional Windows named mutex (Global\\tela.gpu.o87) is available via
--named-mutex for cross-session kernel-level exclusion; the lock file is the
default because it is visible, language-agnostic and survives reboots.

CLI:
  python gpu_mutex.py probe                  # print current GPU/Strata/lock state
  python gpu_mutex.py lock   [--label X]    # acquire (block until free)
  python gpu_mutex.py unlock                # release our lock
  python gpu_mutex.py wait   [--timeout S]  # wait until GPU quiet + lock free
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import time

DEFAULT_LOCK = r"D:\AI-Work\tela\.gpu.lock"
DEFAULT_STRATA_URLS = ["http://127.0.0.1:8080/health"]
NAMED_MUTEX_NAME = "Global\\tela.gpu.o87"


def _log(msg: str) -> None:
    print("[gpu-mutex] %s" % msg, flush=True)


def nvidia_smi_sample() -> dict | None:
    """Return {vram_used_mb, vram_total_mb, util_gpu_pct} or None if nvidia-smi fails."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
        if out.returncode != 0:
            return None
        used, total, util = (x.strip() for x in out.stdout.strip().splitlines()[0].split(","))
        return {"vram_used_mb": int(used), "vram_total_mb": int(total), "util_gpu_pct": int(util)}
    except Exception:
        return None


def strata_probe(urls: list[str], timeout_s: float = 4.0) -> list[dict]:
    """GET each Strata health URL; record liveness and any busy-ish signal."""
    import urllib.request
    results = []
    for url in urls:
        rec = {"url": url, "ok": False, "status": None, "body": "", "busy": False}
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "o87-gpu-mutex/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                rec["ok"] = True
                rec["status"] = resp.status
                body = resp.read(4096).decode("utf-8", "replace")
                rec["body"] = body[:512]
                try:
                    data = json.loads(body)
                    for key in ("busy", "generating", "active", "in_progress"):
                        if data.get(key) is True:
                            rec["busy"] = True
                    q = data.get("queue")
                    if isinstance(q, dict) and (q.get("pending", 0) or q.get("running", 0)):
                        rec["busy"] = True
                    elif isinstance(q, int) and q > 0:
                        rec["busy"] = True
                except Exception:
                    pass
        except Exception as exc:
            rec["error"] = str(exc)[:200]
        results.append(rec)
    return results


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class LockFile:
    """Atomic lock file with owner metadata and stale-lock breaking."""

    def __init__(self, path: str, stale_lock_s: int = 7200):
        self.path = path
        self.stale_lock_s = stale_lock_s
        self.host = socket.gethostname()
        self.user = os.environ.get("USERNAME") or os.environ.get("USER") or "?"
        self.pid = os.getpid()

    def _read(self) -> dict | None:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def _age_s(self, data: dict) -> float:
        try:
            return max(0.0, time.time() - float(data.get("ts", 0)))
        except (TypeError, ValueError):
            return float("inf")

    def state(self) -> dict:
        data = self._read()
        if data is None:
            return {"held": False}
        alive = _pid_alive(int(data.get("pid", -1)))
        age = self._age_s(data)
        stale = (not alive) or age > self.stale_lock_s
        return {"held": True, "stale": stale, "age_s": round(age, 1),
                "owner": {k: data.get(k) for k in ("pid", "host", "user", "label", "shot")}}

    def acquire(self, label: str = "", shot: str = "") -> bool:
        """Create the lock atomically; break stale locks. Returns True when held."""
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        deadline = time.time() + 3600  # hard safety net; callers pass their own waits
        while time.time() < deadline:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                payload = {"pid": self.pid, "host": self.host, "user": self.user,
                           "label": label, "shot": shot, "ts": time.time()}
                os.write(fd, (json.dumps(payload, indent=1)).encode("utf-8"))
                os.close(fd)
                return True
            except FileExistsError:
                st = self.state()
                if st.get("owner", {}).get("pid") == self.pid:
                    # re-entrant: we already hold this lock (retry path re-acquires)
                    try:
                        os.unlink(self.path)
                        continue
                    except OSError:
                        pass
                if st.get("stale"):
                    _log("breaking stale lock: %s" % json.dumps(st.get("owner", {})))
                    try:
                        os.unlink(self.path)
                        continue
                    except OSError:
                        pass
                time.sleep(2)
            except OSError:
                time.sleep(2)
        return False

    def update(self, label: str = "", shot: str = "") -> None:
        """Rewrite owner metadata (same holder); best-effort."""
        st = self.state()
        if st.get("held") and st.get("owner", {}).get("pid") == self.pid:
            try:
                payload = {"pid": self.pid, "host": self.host, "user": self.user,
                           "label": label, "shot": shot, "ts": time.time()}
                tmp = self.path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=1)
                os.replace(tmp, self.path)
            except OSError:
                pass

    def release(self) -> None:
        st = self.state()
        if st.get("held") and st.get("owner", {}).get("pid") == self.pid:
            try:
                os.unlink(self.path)
            except OSError:
                pass


class NamedMutex:
    """Windows named mutex alternative (Global\\...). Blocking acquire with timeout."""

    def __init__(self, name: str = NAMED_MUTEX_NAME):
        self.name = name
        self.kernel32 = ctypes.windll.kernel32
        self.handle = None

    def acquire(self, wait_ms: int = 10000) -> bool:
        # CreateMutexW returns ERROR_ALREADY_EXISTS if another holder exists;
        # we still "acquire" by waiting on it, so semantics = exclusive hold.
        self.handle = self.kernel32.CreateMutexW(None, False, self.name)
        if not self.handle:
            return False
        INFINITE = 0xFFFFFFFF
        wait = self.kernel32.WaitForSingleObject(self.handle, INFINITE if wait_ms < 0 else wait_ms)
        return wait in (0, 0x00000000)  # WAIT_OBJECT_0

    def release(self) -> None:
        if self.handle:
            self.kernel32.ReleaseMutex(self.handle)
            self.kernel32.CloseHandle(self.handle)
            self.handle = None


class GpuMutex:
    """Composite: wait until (GPU quiet) AND (Strata idle) AND (lock acquired)."""

    def __init__(self, lock_file: str = DEFAULT_LOCK,
                 strata_urls: list[str] | None = None,
                 busy_util_pct: int = 20, busy_vram_mb: int = 1500,
                 poll_s: float = 10.0, stale_lock_s: int = 7200,
                 label: str = "o87-batch", use_named_mutex: bool = False):
        self.lock = LockFile(lock_file, stale_lock_s)
        self.strata_urls = strata_urls if strata_urls is not None else list(DEFAULT_STRATA_URLS)
        self.busy_util_pct = busy_util_pct
        self.busy_vram_mb = busy_vram_mb
        self.poll_s = poll_s
        self.label = label
        self.use_named_mutex = use_named_mutex
        self._named = NamedMutex() if use_named_mutex else None
        self.held = False

    def probe(self) -> dict:
        gpu = nvidia_smi_sample()
        strata = strata_probe(self.strata_urls)
        lock_state = self.lock.state()
        gpu_busy = False
        if gpu is not None:
            gpu_busy = (gpu["util_gpu_pct"] >= self.busy_util_pct
                        or gpu["vram_used_mb"] >= self.busy_vram_mb)
        strata_busy = any(r.get("busy") for r in strata)
        return {"gpu": gpu, "gpu_busy": gpu_busy, "strata": strata,
                "strata_busy": strata_busy, "lock": lock_state}

    def acquire(self, timeout_s: float | None = None, shot: str = "") -> bool:
        deadline = None if timeout_s is None else time.time() + timeout_s
        first = True
        while True:
            st = self.probe()
            lock_free = (not st["lock"].get("held")) or st["lock"].get("stale") \
                or st["lock"].get("owner", {}).get("pid") == self.lock.pid
            quiet = (not st["gpu_busy"]) and (not st["strata_busy"])
            if first:
                first = False
            if quiet and lock_free:
                ok = self.lock.acquire(label=self.label, shot=shot)
                if ok and self._named:
                    ok = self._named.acquire(wait_ms=-1)
                if ok:
                    self.held = True
                    return True
                _log("lock busy, retrying...")
            elif not quiet:
                _log("GPU/Strata busy (gpu_busy=%s strata_busy=%s lock=%s) — waiting %.0fs"
                     % (st["gpu_busy"], st["strata_busy"],
                        st["lock"].get("owner", {}).get("label", "?"), self.poll_s))
            else:
                _log("lock held by %s — waiting %.0fs"
                     % (st["lock"].get("owner", {}).get("label", "?"), self.poll_s))
            if deadline is not None and time.time() >= deadline:
                return False
            time.sleep(self.poll_s)

    def mark(self, shot: str) -> None:
        if self.held:
            self.lock.update(label=self.label, shot=shot)

    def release(self) -> None:
        if self._named:
            self._named.release()
        self.lock.release()
        self.held = False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="O87 GPU mutex probe/lock helper")
    ap.add_argument("action", choices=["probe", "lock", "unlock", "wait"])
    ap.add_argument("--lock-file", default=DEFAULT_LOCK)
    ap.add_argument("--strata-url", action="append", default=None)
    ap.add_argument("--busy-util-pct", type=int, default=20)
    ap.add_argument("--busy-vram-mb", type=int, default=1500)
    ap.add_argument("--poll-s", type=float, default=10.0)
    ap.add_argument("--stale-lock-s", type=int, default=7200)
    ap.add_argument("--label", default="o87-manual")
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--named-mutex", action="store_true")
    args = ap.parse_args(argv)

    urls = args.strata_url if args.strata_url else list(DEFAULT_STRATA_URLS)
    if args.action == "probe":
        m = GpuMutex(args.lock_file, urls, args.busy_util_pct, args.busy_vram_mb,
                     args.poll_s, args.stale_lock_s, args.label, args.named_mutex)
        print(json.dumps(m.probe(), indent=1))
        return 0

    m = GpuMutex(args.lock_file, urls, args.busy_util_pct, args.busy_vram_mb,
                 args.poll_s, args.stale_lock_s, args.label, args.named_mutex)
    if args.action == "lock":
        ok = m.acquire(timeout_s=args.timeout)
        print("acquired" if ok else "FAILED to acquire")
        return 0 if ok else 1
    if args.action == "wait":
        ok = m.acquire(timeout_s=args.timeout)
        print("gpu quiet" if ok else "still busy after timeout")
        m.release()
        return 0 if ok else 1
    if args.action == "unlock":
        m.release()
        print("released")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())