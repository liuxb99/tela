"""Convert lightx2v RelayVSR_X2 wan_x2.safetensors (diffusers keys, BF16/F32)
to tela relayvsr-wan-x2-v1 format (self_attn/cross_attn keys, pure BF16).

BF16 tensors are copied byte-exact; F32 tensors are rounded to BF16
(round-to-nearest-even on the top 16 bits). No numpy dtype support needed.
"""
import json, struct, sys
from pathlib import Path
import numpy as np

SRC = Path(r"D:\AI-Work\tela\models\upscale_models\relayvsr_x2_lightx2v_wan_bf16.safetensors")
REF = Path(r"D:\AI-Work\tela\models\upscale_models\relayvsr_x2_lightx2v_int8_convrot.safetensors")
DST = Path(r"D:\AI-Work\tela\models\upscale_models\relayvsr_x2_lightx2v_bf16.safetensors")

def read_header(f):
    f.seek(0)
    n = struct.unpack("<Q", f.read(8))[0]
    return json.loads(f.read(n)), 8 + n

def remap(k):
    # blocks.N.attn1/attn2 -> self_attn/cross_attn
    if k.startswith("blocks."):
        parts = k.split(".")
        i = parts[1]
        rest = ".".join(parts[2:])
        if rest.startswith("attn1."):
            sub = rest[len("attn1."):]
            pre = "self_attn."
        elif rest.startswith("attn2."):
            sub = rest[len("attn2."):]
            pre = "cross_attn."
        elif rest.startswith("ffn.net.0.proj."):
            return f"blocks.{i}.ffn.0." + rest[len("ffn.net.0.proj."):]
        elif rest.startswith("ffn.net.2."):
            return f"blocks.{i}.ffn.2." + rest[len("ffn.net.2."):]
        elif rest.startswith("norm2."):
            return f"blocks.{i}.norm3." + rest[len("norm2."):]
        elif rest == "scale_shift_table":
            return f"blocks.{i}.modulation"
        else:
            return None  # unexpected
        for a, b in [("to_q.", "q."), ("to_k.", "k."), ("to_v.", "v."),
                     ("to_out.0.", "o."), ("norm_q.", "norm_q."), ("norm_k.", "norm_k.")]:
            if sub.startswith(a):
                return f"blocks.{i}.{pre}{b}{sub[len(a):]}"
        return None
    m = {
        "lq_proj.conv1.": "lq_proj_in.conv1.",
        "lq_proj.conv2.": "lq_proj_in.conv2.",
        "lq_proj.norm1.": "lq_proj_in.norm1.",
        "lq_proj.norm2.": "lq_proj_in.norm2.",
        "lq_proj.out_proj.": "lq_proj_in.linear.",
        "proj_out.": "head.head.",
        "scale_shift_table": "head.modulation",
        "condition_embedder.text_embedder.linear_1.": "text_embedding.0.",
        "condition_embedder.text_embedder.linear_2.": "text_embedding.2.",
        "condition_embedder.time_embedder.linear_1.": "time_embedding.0.",
        "condition_embedder.time_embedder.linear_2.": "time_embedding.2.",
        "condition_embedder.time_proj.": "time_projection.1.",
    }
    for a, b in m.items():
        if k == a or k.startswith(a):
            return b + k[len(a):]
    if k == "prompt_embeds":
        return "positive_conditioning"
    return None

def f32_to_bf16_bytes(buf):
    u32 = np.frombuffer(buf, dtype="<f4").view("<u4")
    r = (u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16
    return r.astype("<u2").tobytes()

def main():
    assert SRC.exists(), f"missing {SRC}"
    with open(SRC, "rb") as f:
        hdr, data_off = read_header(f)
        meta_ref, _ = read_header(open(REF, "rb"))
    metadata = meta_ref.get("__metadata__", {"format": "relayvsr-wan-x2-v1"})
    out = {}          # dst_key -> (dtype, shape, bytes)
    unmapped = []
    for k, t in hdr.items():
        if k == "__metadata__":
            continue
        dk = remap(k)
        if dk is None:
            unmapped.append(k)
            continue
        f.seek(data_off + t["data_offsets"][0])
        raw = f.read(t["data_offsets"][1] - t["data_offsets"][0])
        shape = t["shape"]
        if k == "prompt_embeds":
            assert shape[0] == 1, shape
            shape = shape[1:]
        if t["dtype"] == "BF16":
            assert len(raw) == 2 * int(np.prod(shape)), (k, len(raw), shape)
            out[dk] = ("BF16", shape, raw)
        elif t["dtype"] == "F32":
            out[dk] = ("BF16", shape, f32_to_bf16_bytes(raw))
        else:
            raise SystemExit(f"unexpected dtype {t['dtype']} for {k}")
    if unmapped:
        print("UNMAPPED:", unmapped)
        sys.exit(2)
    # expected key set = REF keys minus quant extras (_scale/comfy_quant)
    ref_keys = {k for k in meta_ref if k != "__metadata__"
                and not k.endswith(("_scale", ".comfy_quant"))}
    missing = ref_keys - set(out)
    extra = set(out) - ref_keys
    print(f"converted {len(out)} tensors | missing vs ref: {sorted(missing)[:10]} | extra: {sorted(extra)[:10]}")
    if missing:
        sys.exit(3)
    # write output
    body = b"".join(v[2] for v in out.values())
    new_hdr = {}
    off = 0
    for k in sorted(out):
        dt, shape, raw = out[k]
        new_hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    new_hdr["__metadata__"] = metadata
    hbytes = json.dumps(new_hdr, separators=(",", ":")).encode()
    pad = (8 - len(hbytes) % 8) % 8
    hbytes += b" " * pad
    tmp = DST.with_suffix(".part")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(body)
    tmp.rename(DST)
    print("DONE", DST, DST.stat().st_size, "bytes")

if __name__ == "__main__":
    main()