#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_shotlists.py — generate O87 batch shot lists (deterministic).

Writes shots_10.json (continuity protocol) and shots_40.json (stress test)
next to this script. Subject follows BENCH_SPEC.md: red fox, forest clearing,
golden morning light (comparable to the T2 benchmark).

Usage:  python gen_shotlists.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Engine binary: borrowed read-only build from worktree A (identical native/
# source: wt-a HEAD = wt-e HEAD 857a995 + docs-only commit). Override with
# o87_batch.py --engine-bin, or rebuild in place with scripts/o87_build.bat
# and switch tela_bin to native/build/sm89/tela.exe.
ENGINE = {
    "tela_bin": "D:/AI-Work/tela-wt-a/native/build/sm89/tela.exe",
    "models_dir": "D:/AI-Work/tela/models",
    "env": {"TELA_MODELS": "D:/AI-Work/tela/models"},
}
DEFAULTS = {
    "size": "960x544",
    "frames": 124,
    "seed_base": 42124,
    "preset": "anyflow2-ref2va",
    "quant": ["dit=int8", "text=int8"],
    "audio": "generate",
    "vram_budget": "auto",
    "timeout_s": 3600,
}
GPU = {
    "lock_file": "D:/AI-Work/tela/.gpu.lock",
    "strata_urls": ["http://127.0.0.1:8080/health"],
    "busy_util_pct": 20,
    "busy_vram_mb": 1500,
    "poll_s": 10,
    "stale_lock_s": 7200,
}

# Shot 1 seeds the scene (text-only ref2va: no reference image yet).
# Shots 2..N chain on the previous tail frame automatically (chain=true default).
SHOT1_PROMPT = (
    "Cinematic wildlife documentary shot. A red fox walks through a forest clearing "
    "in golden morning light, low camera tracking alongside it, shallow depth of field, "
    "natural color grade, photorealistic fur detail, soft ambient forest sound."
)

# Continuation beats: each keeps subject (red fox), location (forest clearing) and
# light (golden morning) fixed; only camera move / action advances the story.
BEATS = [
    "Continuation: the same red fox keeps trotting through the forest clearing in golden "
    "morning light. Low tracking camera keeps pace alongside it, shallow depth of field, "
    "natural color grade, photorealistic fur detail, soft ambient forest sound.",
    "Continuation: the same red fox slows to a stop in the clearing and lifts its head, "
    "ears twitching, looking alertly toward camera. Golden morning light, shallow depth "
    "of field, photorealistic fur detail, soft ambient forest sound.",
    "Continuation: close-up of the same red fox's face, golden rim light on its fur; it "
    "blinks slowly and breathes calmly. Shallow depth of field, photorealistic fur detail, "
    "quiet forest ambience.",
    "Continuation: the same red fox lowers its head, sniffs the ground, then starts "
    "trotting forward again. Golden morning light, low tracking camera, photorealistic "
    "fur detail, soft ambient forest sound.",
    "Continuation: the same red fox weaves between tree trunks at the edge of the "
    "clearing while the camera tracks smoothly after it. Dappled golden morning light, "
    "shallow depth of field, photorealistic fur detail, soft ambient forest sound.",
    "Continuation: the same red fox steps through a shallow forest stream, water droplets "
    "flicking off its fur in golden light. Slow-motion feel, shallow depth of field, "
    "photorealistic fur detail, gentle water and forest sounds.",
    "Continuation: the same red fox climbs a small grassy embankment, briefly silhouetted "
    "against the golden morning sun, then steps onto flat ground. Backlit rim light, "
    "shallow depth of field, photorealistic fur detail, soft ambient forest sound.",
    "Continuation: the same red fox pauses at the edge of the clearing and looks back over "
    "its shoulder one last time. Golden morning light, shallow depth of field, "
    "photorealistic fur detail, soft ambient forest sound.",
    "Continuation: the same red fox trots away along a forest path into the distance while "
    "the camera holds on the empty sunlit clearing. Golden morning light, natural color "
    "grade, photorealistic detail, fading forest ambience.",
]


def make_shots(n: int) -> list:
    shots = [{"id": "s01", "prompt": SHOT1_PROMPT, "seed": 42124, "ref": None,
              "note": "scene seed (text-only ref2va)"}]
    for i in range(2, n + 1):
        beat = BEATS[(i - 2) % len(BEATS)]
        if i > 10:
            # later acts: vary framing verbosely but keep subject/scene/light identical
            beat = beat.replace("Continuation:", "Continuation (act %d):" % ((i - 1) // 10 + 1))
        shots.append({"id": "s%02d" % i, "prompt": beat, "seed": 42124 + (i - 1),
                      "chain": True})
    return shots


def write(name: str, batch: str, notes: str, shots: list) -> None:
    spec = {"batch": batch, "notes": notes, "engine": ENGINE, "defaults": DEFAULTS,
            "gpu": GPU, "shots": shots}
    path = os.path.join(HERE, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print("wrote %s (%d shots)" % (path, len(shots)))


def main() -> None:
    write("shots_10.json", "o87-10shot-continuity",
          "10-shot tail-frame continuity protocol: shot 1 seeds the scene, every later "
          "shot renders with --ref <previous tail>:960x544. AnyFlow2 4-step Ref2VA INT8, "
          "960x544x124f, audio on, deterministic seeds.",
          make_shots(10))
    write("shots_40.json", "o87-40shot-stress",
          "40-shot stress test: same continuity chain extended to 4 acts (40 x 5.2 s). "
          "Exercises retry/resume/mutex under sustained GPU load.",
          make_shots(40))


if __name__ == "__main__":
    main()