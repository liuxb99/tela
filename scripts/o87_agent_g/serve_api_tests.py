#!/usr/bin/env python3
"""Agent G — tela serve HTTP API live tests (port 18765, wt-b binary)."""
import json, time, urllib.request, urllib.error, sys, os, mimetypes, uuid

BASE = "http://127.0.0.1:18765"
OUT = os.path.dirname(os.path.abspath(__file__))
RESULTS = []

def req(method, path, body=None, headers=None, timeout=30, raw=False):
    url = BASE + path
    h = {"User-Agent": "o87-agent-g/1.0"}
    if headers: h.update(headers)
    data = None
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode()
            h.setdefault("Content-Type", "application/json")
        else:
            data = body if isinstance(body, bytes) else str(body).encode()
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            payload = resp.read()
            return resp.status, dict(resp.headers), (payload if raw else _maybe_json(payload))
    except urllib.error.HTTPError as e:
        payload = e.read()
        return e.code, dict(e.headers), (payload if raw else _maybe_json(payload))

def _maybe_json(b):
    try: return json.loads(b.decode("utf-8", "replace"))
    except Exception: return b.decode("utf-8", "replace")[:500]

def rec(ep, method, status, summary, note=""):
    RESULTS.append({"endpoint": ep, "method": method, "http": status,
                    "summary": summary, "note": note, "ts": time.strftime("%H:%M:%S")})
    print("[%s] %s %s -> %s %s" % (RESULTS[-1]["ts"], method, ep, status, note), flush=True)

def main():
    # 1. sync endpoints
    for ep in ("/livez", "/readyz", "/health", "/metrics", "/v1/models"):
        t0 = time.time()
        st, hd, body = req("GET", ep, timeout=15)
        rec(ep, "GET", st, json.dumps(body)[:300] if not isinstance(body, str) else body[:300],
            "%.0fms" % ((time.time()-t0)*1000))

    # 2. GET /v1/videos (empty queue list)
    st, hd, body = req("GET", "/v1/videos", timeout=10)
    rec("/v1/videos", "GET", st, json.dumps(body)[:300])

    # 3. submit lightweight job 480x256x33f + audio
    job = {"prompt": "A red fox trots through a forest clearing, golden morning light",
           "size": "480x256", "frames": 33, "seed": 42124, "audio": "generate"}
    t0 = time.time()
    st, hd, body = req("POST", "/v1/videos", body=job, timeout=30)
    rec("/v1/videos", "POST", st, json.dumps(body)[:400], "submit 480x256x33f+audio")
    vid = body.get("id") if isinstance(body, dict) else None
    if not vid:
        print("FATAL: no job id", file=sys.stderr); dump(); return 1

    # 4. poll progress until done (or fail), sampling
    samples = []
    deadline = time.time() + 600
    last = None
    while time.time() < deadline:
        st, hd, body = req("GET", "/v1/videos/" + vid, timeout=15)
        samples.append((round(time.time()-t0, 1), body.get("status"), body.get("progress")))
        if body.get("status") in ("completed", "failed"):
            break
        time.sleep(3)
    rec("/v1/videos/{id}", "GET", st, json.dumps(body)[:400],
        "poll %d samples: %s" % (len(samples), samples[::max(1,len(samples)//6)]))

    # 5. download content
    if body.get("status") == "completed":
        t0 = time.time()
        st, hd, payload = req("GET", "/v1/videos/%s/content" % vid, timeout=60, raw=True)
        p = os.path.join(OUT, "g_serve_job1.mp4")
        with open(p, "wb") as f: f.write(payload)
        rec("/v1/videos/{id}/content", "GET", st,
            "%d bytes, content-type=%s" % (len(payload), hd.get("Content-Type", "?")),
            "%.1fs, saved g_serve_job1.mp4" % (time.time()-t0))

    # 6. multipart ref chaining: tail frame of job1 -> job2
    try:
        tail = os.path.join(OUT, "g_job1_tail.png")
        if os.path.exists(os.path.join(OUT, "g_serve_job1.mp4")):
            import subprocess
            subprocess.run(["ffmpeg", "-y", "-sseof", "-0.1", "-i", os.path.join(OUT, "g_serve_job1.mp4"),
                            "-frames:v", "1", tail], capture_output=True, timeout=30)
        if os.path.exists(tail):
            st, hd, body = post_multipart(
                {"prompt": "Continuation: the same red fox keeps trotting through the forest",
                 "size": "480x256", "frames": 33, "seed": 42125,
                 "options[]": "preset=anyflow2-ref2va"},
                {"input_reference": tail})
            rec("/v1/videos (multipart)", "POST", st, json.dumps(body)[:400] if isinstance(body, dict) else str(body)[:300],
                "ref chaining from job1 tail")
            vid2 = body.get("id") if isinstance(body, dict) else None
            if vid2:
                deadline = time.time() + 600
                while time.time() < deadline:
                    st, hd, body = req("GET", "/v1/videos/" + vid2, timeout=15)
                    if body.get("status") in ("completed", "failed"): break
                    time.sleep(3)
                rec("/v1/videos/{id2}", "GET", st, json.dumps(body)[:300], "chained job final status")
                if body.get("status") == "completed":
                    st, hd, payload = req("GET", "/v1/videos/%s/content" % vid2, timeout=60, raw=True)
                    p = os.path.join(OUT, "g_serve_job2.mp4")
                    with open(p, "wb") as f: f.write(payload)
                    rec("/v1/videos/{id2}/content", "GET", st, "%d bytes" % len(payload), "saved g_serve_job2.mp4")
    except Exception as e:
        rec("/v1/videos (multipart)", "POST", -1, "EXCEPTION: %s: %s" % (type(e).__name__, str(e)[:250]))

    # 7. cancel test: submit a longer job, cancel while queued/running
    try:
        job3 = {"prompt": "Slow drifting clouds over a calm ocean at dusk",
                "size": "480x256", "frames": 65, "seed": 999, "audio": "generate"}
        st, hd, body = req("POST", "/v1/videos", body=job3, timeout=30)
        vid3 = body.get("id") if isinstance(body, dict) else None
        rec("/v1/videos", "POST", st, json.dumps(body)[:200], "cancel-test job")
        if vid3:
            time.sleep(2)
            st, hd, body = req("DELETE", "/v1/videos/" + vid3, timeout=15)
            rec("/v1/videos/{id}", "DELETE", st, json.dumps(body)[:300], "cancel")
            time.sleep(2)
            st, hd, body = req("GET", "/v1/videos/" + vid3, timeout=15)
            rec("/v1/videos/{id} (post-cancel)", "GET", st, json.dumps(body)[:300])
    except Exception as e:
        rec("/v1/videos (cancel-test)", "POST", -1, "EXCEPTION: %s: %s" % (type(e).__name__, str(e)[:250]))

    # 8. SSE events on a fresh job (best effort, 20s window)
    try:
        job4 = {"prompt": "Neon city rain, reflections on wet asphalt", "size": "480x256",
                "frames": 65, "seed": 777, "audio": "generate"}
        st, hd, body = req("POST", "/v1/videos", body=job4, timeout=30)
        vid4 = body.get("id") if isinstance(body, dict) else None
        if vid4:
            sse_events = []
            try:
                r = urllib.request.Request(BASE + "/v1/videos/%s/events" % vid4,
                                           headers={"Accept": "text/event-stream", "User-Agent": "o87-agent-g/1.0"})
                with urllib.request.urlopen(r, timeout=25) as resp:
                    t0 = time.time()
                    buf = b""
                    while time.time() - t0 < 20:
                        chunk = resp.read(1)
                        if not chunk: break
                        buf += chunk
                        if buf.endswith(b"\n\n") or buf.endswith(b"\n"):
                            line = buf.decode("utf-8", "replace").strip()
                            if line: sse_events.append(line[:200])
                            buf = b""
                        if len(sse_events) >= 8: break
            except Exception as e:
                sse_events.append("SSE-ERROR: %s" % str(e)[:150])
            rec("/v1/videos/{id}/events", "GET(SSE)", 200, " | ".join(sse_events[:8]) or "(no events)",
                "%d events in 20s" % len(sse_events))
    except Exception as e:
        rec("/v1/videos/{id}/events", "GET(SSE)", -1, "EXCEPTION: %s: %s" % (type(e).__name__, str(e)[:250]))

    # 9. POST /free then /health again (VRAM park + restore probe)
    try:
        r = urllib.request.Request(BASE + "/free", data=b"", method="POST",
                                   headers={"Content-Length": "0", "User-Agent": "o87-agent-g/1.0"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            rec("/free", "POST", resp.status, resp.read()[:200].decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        rec("/free", "POST", e.code, e.read()[:200].decode("utf-8", "replace"))
    st, hd, body = req("GET", "/health", timeout=15)
    rec("/health (post-free)", "GET", st, json.dumps(body)[:300],
        "vram_free_mb=%s" % (body.get("vram_free_mb") if isinstance(body, dict) else "?"))

    dump()
    return 0

def post_multipart(fields, files):
    """files: name -> path. fields: name -> value (list values repeated with [])."""
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (boundary, k, v)).encode())
    for k, v in files.items():
        ct = mimetypes.guess_type(v)[0] or "application/octet-stream"
        parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"; filename=\"%s\"\r\nContent-Type: %s\r\n\r\n" % (boundary, k, os.path.basename(v), ct)).encode())
        with open(v, "rb") as f: parts.append(f.read())
        parts.append(b"\r\n")
    parts.append(("--%s--\r\n" % boundary).encode())
    body = b"".join(parts)
    return req("POST", "/v1/videos", body=body,
               headers={"Content-Type": "multipart/form-data; boundary=%s" % boundary}, timeout=30)

def dump():
    p = os.path.join(OUT, "serve_api_results.json")
    with open(p, "w", encoding="utf-8") as f: json.dump(RESULTS, f, indent=1, ensure_ascii=False)
    print("saved", p)

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        dump()  # never lose partial results
        sys.exit(1)
