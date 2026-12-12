#!/usr/bin/env python3
"""Agent G — multipart ref-chaining retest (fixes the options[] file-path bug)."""
import json, os, subprocess, sys, time, mimetypes, uuid, urllib.request, urllib.error

BASE = "http://127.0.0.1:18765"
OUT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(OUT, "serve_api_results.json")
results = json.load(open(RES, encoding="utf-8")) if os.path.exists(RES) else []

def req(method, path, body=None, headers=None, timeout=30, raw=False):
    h = {"User-Agent": "o87-agent-g/1.0"}
    if headers: h.update(headers)
    data = None
    if body is not None:
        data = json.dumps(body).encode() if isinstance(body, (dict, list)) else (
            body if isinstance(body, bytes) else str(body).encode())
    r = urllib.request.Request(BASE + path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            payload = resp.read()
            return resp.status, dict(resp.headers), (payload if raw else json.loads(payload.decode("utf-8", "replace")))
    except urllib.error.HTTPError as e:
        payload = e.read()
        return e.code, dict(e.headers), (payload if raw else payload.decode("utf-8", "replace")[:500])

def rec(ep, method, status, summary, note=""):
    results.append({"endpoint": ep, "method": method, "http": status,
                    "summary": summary, "note": note, "ts": time.strftime("%H:%M:%S")})
    print("[%s] %s %s -> %s %s" % (results[-1]["ts"], method, ep, status, note), flush=True)

# health gate
st, hd, body = req("GET", "/health", timeout=15)
if st != 200 or not body.get("ok"):
    print("serve not healthy:", st, body); sys.exit(1)

tail = os.path.join(OUT, "g_job1_tail.png")
mp4 = os.path.join(OUT, "g_serve_job1.mp4")
if os.path.exists(mp4) and not os.path.exists(tail):
    subprocess.run(["ffmpeg", "-y", "-sseof", "-0.1", "-i", mp4, "-frames:v", "1", tail],
                   capture_output=True, timeout=30)

# multipart with options[] as a FORM FIELD (not a file)
boundary = uuid.uuid4().hex
fields = {"prompt": "Continuation: the same red fox keeps trotting through the forest",
          "size": "480x256", "frames": 33, "seed": 42125}
# NOTE: options[]=preset=... is rejected over HTTP by wt-b ("option 'preset' is
# not allowed over HTTP"); the preset is applied server-side via --preset at launch.
files = {"input_reference": tail}
parts = []
for k, v in fields.items():
    parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (boundary, k, v)).encode())
ct = mimetypes.guess_type(files["input_reference"])[0] or "application/octet-stream"
parts.append(("--%s\r\nContent-Disposition: form-data; name=\"input_reference\"; filename=\"%s\"\r\nContent-Type: %s\r\n\r\n"
              % (boundary, os.path.basename(files["input_reference"]), ct)).encode())
with open(files["input_reference"], "rb") as f: parts.append(f.read())
parts.append(b"\r\n")
parts.append(("--%s--\r\n" % boundary).encode())
body = b"".join(parts)

t0 = time.time()
st, hd, body = req("POST", "/v1/videos", body=body,
                   headers={"Content-Type": "multipart/form-data; boundary=%s" % boundary}, timeout=30)
rec("/v1/videos (multipart ref chaining)", "POST", st,
    json.dumps(body)[:400] if isinstance(body, dict) else str(body)[:300],
    "input_reference=job1 tail frame; options[]=preset=anyflow2-ref2va; %.1fs" % (time.time() - t0))

vid2 = body.get("id") if isinstance(body, dict) else None
if vid2:
    samples = []
    deadline = time.time() + 600
    while time.time() < deadline:
        st, hd, body = req("GET", "/v1/videos/" + vid2, timeout=15)
        samples.append((round(time.time() - t0, 1), body.get("status"), body.get("progress")))
        if body.get("status") in ("completed", "failed"): break
        time.sleep(3)
    rec("/v1/videos/{id2}", "GET", st, json.dumps(body)[:300],
        "poll: %s" % samples[::max(1, len(samples) // 5)])
    if isinstance(body, dict) and body.get("status") == "completed":
        st, hd, payload = req("GET", "/v1/videos/%s/content" % vid2, timeout=60, raw=True)
        p = os.path.join(OUT, "g_serve_job2.mp4")
        with open(p, "wb") as f: f.write(payload)
        rec("/v1/videos/{id2}/content", "GET", st, "%d bytes" % len(payload), "saved g_serve_job2.mp4")

with open(RES, "w", encoding="utf-8") as f: json.dump(results, f, indent=1, ensure_ascii=False)
print("saved", RES, "total records:", len(results))