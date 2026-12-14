#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r11_gen_specs.py — generate R11 long-batch acceptance specs.

Phase A: 10 consecutive shots (production chained mode, ref-anchored s01).
Phase B: 40-shot stress (text-only, 10 unique (prompt,seed) pairs x 4 cycles;
         cycles 1+2 share seeds -> SHA256 determinism pairs under sustained load).

Outputs: D:/AI-Work/o87-dw/inbox/o87-tela-r11-10shot.json
         D:/AI-Work/o87-dw/inbox/o87-tela-r11-40shot.json
"""
import json, os

INBOX = r"D:\AI-Work\o87-dw\inbox"
REF = r"D:\AI-Work\o87-dw\mv_nangong\ref_nangong_672x384.png"

ENGINE = {
    "tela_bin": "D:\\AI-Work\\tela-wt-upm\\native\\build\\sm89\\tela.exe",
    "models_dir": "D:\\AI-Work\\tela\\models",
    "env": {"TELA_MODELS": "D:\\AI-Work\\tela\\models"},
}
DEFAULTS = {
    "size": "1344x768",
    "frames": 124,
    "recipe": "two-stage",
    "preset": "anyflow2-ref2va",
    "quant": ["dit=int8", "text=int8"],
    "audio": "generate",
    "vram_budget": "auto",
    "timeout_s": 3600,
}
GPU = {"lock_file": "D:\\AI-Work\\tela\\.gpu.lock",
       "acquire_timeout_s": 14400, "stale_lock_s": 14400}

# 10 distinct xianxia scene prompts (no reuse of MV s01-s10 to test generality)
PROMPTS_10 = [
    "cinematic wide shot, a xianxia dancer in crimson hanfu with long silver hair ornaments dances on a bamboo scaffold above a misty valley at dawn, red silk ribbons trailing, petals and mist swirling, volumetric golden light, filmic 24fps look",
    "medium tracking shot, the same crimson-hanfu dancer performs a rapid fan dance, folding fans opening and closing like bird wings, silver hairpins glinting, bamboo forest bokeh background, shallow depth of field, cinematic",
    "close-up portrait, the dancer's face illuminated by lantern light, delicate makeup with gold leaf, she smiles and turns her head, hair ornaments swaying, warm amber rim light against cool blue night, filmic skin texture",
    "low-angle shot, the dancer leaps between bamboo scaffolds, crimson sleeves spreading like wings, lanterns swinging, sparks of golden embers rising, mist parting, dynamic motion blur, cinematic night scene",
    "overhead crane shot looking down, the dancer dances in a circle of lanterns on a wooden platform over water, reflections rippling, red fabric swirling on the dark water, symmetrical composition, cinematic",
    "side dolly shot along a corridor of red lanterns, the dancer glides beside the camera, her reflection in polished wood panels, lantern light streaking past, rhythmic pacing, cinematic night interior",
    "wide shot, the dancer stands on a stone bridge over a koi pond, giant koi fish leaping through moonlight, she extends her arms and the water freezes into crystalline petals, ethereal blue-silver palette, cinematic",
    "medium shot, the dancer performs with a long silk ribbon dance under falling cherry blossoms, the ribbon forming mandala patterns in the air, soft pink and gold palette, dreamy bokeh, cinematic",
    "close tracking shot of hands and sleeves, intricate finger mudras, golden bangles, silk fabric flowing in slow motion, detailed textile texture, shallow focus, cinematic",
    "final wide shot, the dancer bows as thousands of lanterns rise into the night sky over the valley, crimson hanfu silhouette against the lantern glow, serene ending composition, cinematic",
]

def spec_phase_a():
    shots = []
    for i, p in enumerate(PROMPTS_10, 1):
        s = {"id": "s%02d" % i, "prompt": p, "seed": 51000 + i}
        if i == 1:
            s["ref"] = REF
            s["note"] = "R11 phase A opening — ref-anchored"
        shots.append(s)
    return {
        "batch": "o87-tela-r11-10shot",
        "notes": "R11 long-batch acceptance Phase A: 10 consecutive shots, production chained two-stage recipe. s01 ref-anchored, s02-s10 tail-chained. Cold/hot/P95/VRAM/failure-rate/SHA256 measured.",
        "engine": ENGINE, "defaults": DEFAULTS, "gpu": GPU, "shots": shots,
    }

def spec_phase_b():
    shots = []
    for cycle in range(4):
        for i, p in enumerate(PROMPTS_10, 1):
            seed = 52000 + i if cycle < 2 else 53000 + (cycle - 2) * 100 + i
            shots.append({
                "id": "c%d_s%02d" % (cycle + 1, i),
                "prompt": p,
                "seed": seed,
                "ref": "none",
                "note": "cycle %d %s" % (cycle + 1, "determinism-pair" if cycle < 2 else "fresh-seed"),
            })
    return {
        "batch": "o87-tela-r11-40shot",
        "notes": "R11 long-batch acceptance Phase B: 40-shot stress, text-only (ref=none), two-stage recipe. Cycles 1+2 identical (prompt,seed) -> SHA256 determinism pairs; cycles 3+4 fresh seeds. Sustained VRAM/thermal/failure-rate stress.",
        "engine": ENGINE, "defaults": DEFAULTS, "gpu": GPU, "shots": shots,
    }

for name, spec in (("o87-tela-r11-10shot.json", spec_phase_a()),
                   ("o87-tela-r11-40shot.json", spec_phase_b())):
    path = os.path.join(INBOX, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=1)
    print("wrote %s (%d shots)" % (path, len(spec["shots"])))