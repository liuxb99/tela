# -*- coding: utf-8 -*-
"""glb_validate.py -- GLB 骨架/蒙皮校验（R15/R01；供 mvpipe guide --backend glb 与 R06/R07 复用）。

用途
  * 判定一个 .glb 是否是「可用于正式 GLB guide 渲染的已绑定角色」：
      - 有 skins（>=1）
      - 骨架关节总数 >= --min-joints（默认 20）
      - 至少一个 mesh primitive 同时含 JOINTS_0 与 WEIGHTS_0（蒙皮权重）
      - 至少一个 node 引用 skin（armature/skinned node 结构）
  * 只读 GLB 容器（12 字节头 + JSON/BIN chunk），不做任何渲染、不依赖 Blender。
  * 当前盘上角色 GLB 全部 skins=0/animations=0（上游 GLB 蒙皮路径损坏），所以
    mvpipe 的 glb backend 会先过这个 validator，再 gate 渲染器；Debian 交付真正
    rig 后，R06/R07 用同一函数判定即可。

CLI
  python glb_validate.py <file.glb> [--min-joints 20] [--json]
  退出码：0 = 可用的已绑定角色；2 = 未绑定/文件损坏/参数错误。
  也支持 --scan <dir> [<dir> ...]，逐个输出并汇总。
  相对路径按 rd（本文件所在目录的父目录）解析，如 h3d/output/baosi_hull3.glb。

Python
  from glb_validate import validate_glb
  r = validate_glb(path)     # {ok, reasons[], skins, animations, joints, skinned_meshes, ...}
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

GLB_MAGIC = b"glTF"

# 相对路径按 rd（仓库根）解析，与 mvpipe 的 --glb/--scan 行为一致
RD = Path(__file__).resolve().parent.parent


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (RD / path)
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
MIN_JOINTS_DEFAULT = 20


def read_glb_json(path: str | Path) -> dict:
    """读 GLB 的 JSON chunk（只读，不解析 BIN）。抛 ValueError 说明具体损坏点。"""
    p = Path(path)
    if not p.exists():
        raise ValueError("文件不存在: %s" % p)
    size = p.stat().st_size
    if size < 20:
        raise ValueError("文件太小（%d B），不是合法 GLB: %s" % (size, p))
    with p.open("rb") as f:
        head = f.read(12)
        magic, version, length = struct.unpack("<4sII", head)
        if magic != GLB_MAGIC:
            raise ValueError("magic=%r != b'glTF'，不是 GLB: %s" % (magic, p))
        if version != 2:
            raise ValueError("glTF 版本 %d != 2: %s" % (version, p))
        if length > size:
            raise ValueError("头部声明长度 %d > 实际 %d: %s" % (length, size, p))
        offset = 12
        js = None
        while offset + 8 <= min(length, size):
            f.seek(offset)
            clen, ctype = struct.unpack("<II", f.read(8))
            offset += 8
            if ctype == CHUNK_JSON:
                raw = f.read(clen)
                try:
                    js = json.loads(raw.decode("utf-8"))
                except Exception as e:  # noqa: BLE001
                    raise ValueError("JSON chunk 解析失败: %s" % e) from e
            elif ctype == CHUNK_BIN:
                pass
            else:
                pass
            offset += clen
    if js is None:
        raise ValueError("没有 JSON chunk: %s" % p)
    return js


def validate_glb(path: str | Path, min_joints: int = MIN_JOINTS_DEFAULT) -> dict:
    """返回 {ok, reasons, ...stats}。ok=True 才允许进入 GLB guide 渲染。"""
    res: dict = {
        "path": str(Path(path)),
        "size": None,
        "ok": False,
        "reasons": [],
        "skins": 0,
        "animations": 0,
        "joints": 0,
        "skinned_meshes": 0,
        "skinned_nodes": 0,
        "meshes": 0,
        "nodes": 0,
        "min_joints": int(min_joints),
        "notes": [],
    }
    try:
        p = Path(path)
        res["size"] = p.stat().st_size if p.exists() else None
        js = read_glb_json(p)
    except Exception as e:  # noqa: BLE001
        res["reasons"].append("GLB 读取失败: %s" % e)
        return res

    skins = js.get("skins") or []
    animations = js.get("animations") or []
    nodes = js.get("nodes") or []
    meshes = js.get("meshes") or []

    joints = 0
    for s in skins:
        joints += len(s.get("joints") or [])

    prims = []
    for m in meshes:
        for pr in (m.get("primitives") or []):
            prims.append(pr.get("attributes") or {})
    skinned_meshes = sum(1 for a in prims if ("JOINTS_0" in a and "WEIGHTS_0" in a))
    skinned_nodes = sum(1 for n in nodes if "skin" in n)
    has_armature_node = any(str(n.get("name", "")).lower() in ("armature", "rig", "skeleton") for n in nodes)

    res.update({
        "skins": len(skins),
        "animations": len(animations),
        "joints": joints,
        "skinned_meshes": skinned_meshes,
        "skinned_nodes": skinned_nodes,
        "meshes": len(meshes),
        "nodes": len(nodes),
        "has_armature_node": has_armature_node,
    })

    r = res["reasons"]
    if len(skins) < 1:
        r.append("skins=0：没有骨架绑定（GLB 是未蒙皮的静态网格/场景）")
    if joints < int(min_joints):
        r.append("关节总数=%d < %d：骨架关节不足（人体至少 %d）" % (joints, int(min_joints), int(min_joints)))
    if skinned_meshes < 1:
        r.append("没有任何 mesh primitive 同时含 JOINTS_0 与 WEIGHTS_0：缺少蒙皮权重（skin weights）")
    if skinned_nodes < 1:
        r.append("没有 node 引用 skin：缺少 skinned node / armature 结构")
    if len(animations) < 1:
        res["notes"].append("animations=0（guide 渲染可由 motion.json 驱动，缺内嵌动画不阻断）")
    if not has_armature_node and skinned_nodes >= 1:
        res["notes"].append("未命名为 Armature 的节点，但有 node 引用 skin（可接受）")

    res["ok"] = len(r) == 0
    return res


def _fmt(res: dict) -> str:
    head = "%s  %s  (%s B, skins=%d, joints=%d, skinned_meshes=%d, animations=%d)" % (
        "PASS" if res["ok"] else "FAIL", res["path"], res["size"], res["skins"],
        res["joints"], res["skinned_meshes"], res["animations"])
    lines = [head]
    for x in res["reasons"]:
        lines.append("  - %s" % x)
    for x in res.get("notes") or []:
        lines.append("  · %s" % x)
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="glb_validate.py",
                                 description="校验 GLB 是否有可用的骨架绑定/蒙皮权重（不渲染）。")
    ap.add_argument("glb", nargs="?", help="要校验的 .glb")
    ap.add_argument("--min-joints", type=int, default=MIN_JOINTS_DEFAULT,
                    help="骨架关节数下限（默认 %d）" % MIN_JOINTS_DEFAULT)
    ap.add_argument("--scan", nargs="+", metavar="DIR", help="扫描目录下所有 .glb 并汇总（与位置参数二选一）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args(argv)

    if args.scan:
        rows = []
        for d in args.scan:
            root = _resolve(d)
            for p in sorted(root.rglob("*.glb")) if root.exists() else []:
                rows.append(validate_glb(p, args.min_joints))
        ok = [r for r in rows if r["ok"]]
        payload = {"scan": args.scan, "total": len(rows), "rigged": len(ok),
                   "results": rows, "best": ok[0] if ok else None}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            for r in rows:
                print(_fmt(r).splitlines()[0])
            print("\n扫描 %d 个 GLB，已绑定(pass)=%d，未绑定=%d" % (len(rows), len(ok), len(rows) - len(ok)))
            if ok:
                print("最佳候选: %s" % ok[0]["path"])
        return 0 if ok else 2

    if not args.glb:
        ap.error("需要 <file.glb> 或 --scan DIR")
    res = validate_glb(_resolve(args.glb), args.min_joints)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(_fmt(res))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
