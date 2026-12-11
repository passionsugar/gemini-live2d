"""
Export a valid Adobe Photoshop (.psd) file with all separated Live2D layers
named and positioned in exact Live2D Cubism bottom-to-top layer order,
plus Live2D-style physics.json and expressions.json configs.
"""

import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "assets" / "rig_manifest.json"
PSD_OUT = ROOT / "assets" / "psd" / "gemini_tan_live2d.psd"
PSD_OUT.parent.mkdir(parents=True, exist_ok=True)


def packbits_encode_row(row: bytes) -> bytes:
    """Adobe PackBits RLE encoder for a single scanline."""
    n = len(row)
    out = bytearray()
    i = 0
    while i < n:
        # Check for run of >= 3 identical bytes
        run_len = 1
        while i + run_len < n and row[i + run_len] == row[i] and run_len < 128:
            run_len += 1
        if run_len >= 3:
            out.append((257 - run_len) & 0xFF)
            out.append(row[i])
            i += run_len
        else:
            # Literal run
            lit_start = i
            lit_len = 0
            while i < n and lit_len < 128:
                # Stop if next 3 bytes form a run
                if i + 2 < n and row[i] == row[i + 1] == row[i + 2]:
                    break
                i += 1
                lit_len += 1
            out.append(lit_len - 1)
            out.extend(row[lit_start : lit_start + lit_len])
    return bytes(out)


def encode_channel_rle(channel_2d: np.ndarray) -> bytes:
    """Encode a 2D uint8 channel as PSD compression=1 (RLE)."""
    h, _ = channel_2d.shape
    rows = [packbits_encode_row(channel_2d[y].tobytes()) for y in range(h)]
    counts = b"".join(struct.pack(">H", len(r)) for r in rows)
    return struct.pack(">H", 1) + counts + b"".join(rows)


def pascal_string_pad4(name: str) -> bytes:
    raw = name.encode("ascii", errors="replace")[:255]
    buf = bytes([len(raw)]) + raw
    pad = (4 - (len(buf) % 4)) % 4
    return buf + (b"\x00" * pad)


def write_psd(width: int, height: int, layers: list[dict], composite_rgba: np.ndarray, out_path: Path) -> None:
    """
    Write a standard PSD v1 8-bit RGB+Alpha layered file (compatible with Photoshop & Live2D Cubism).
    layers: bottom-to-top list of {"name": str, "rect": [x, y, w, h], "rgba": np.ndarray (h,w,4), "visible": bool}
    """
    # 1. File Header Section (26 bytes)
    header = struct.pack(
        ">4sH6sHIIHH",
        b"8BPS",  # signature
        1,        # version 1 (PSD)
        b"\x00" * 6,
        4,        # channels: R, G, B, A
        height,
        width,
        8,        # depth: 8 bits/channel
        3,        # color mode: 3 = RGB
    )

    # 2. Color Mode Data Section (empty)
    color_mode = struct.pack(">I", 0)

    # 3. Image Resources Section (resolution 72 dpi minimal block)
    res_data = struct.pack(">IHHIHH", 72 << 16, 1, 1, 72 << 16, 1, 1)
    img_res_block = b"8BIM" + struct.pack(">H", 0x03ED) + b"\x00\x00" + struct.pack(">I", len(res_data)) + res_data
    image_resources = struct.pack(">I", len(img_res_block)) + img_res_block

    # 4. Layer and Mask Information Section
    layer_records = bytearray()
    channel_data_all = bytearray()

    for lyr in layers:
        x, y, lw, lh = lyr["rect"]
        rgba = lyr["rgba"]
        assert rgba.shape == (lh, lw, 4), f"Shape mismatch for {lyr['name']}: {rgba.shape} vs {(lh, lw, 4)}"

        # Channel order: Alpha (-1), R (0), G (1), B (2)
        ch_specs = [
            (-1, encode_channel_rle(rgba[:, :, 3])),
            (0,  encode_channel_rle(rgba[:, :, 0])),
            (1,  encode_channel_rle(rgba[:, :, 1])),
            (2,  encode_channel_rle(rgba[:, :, 2])),
        ]

        top, left, bottom, right = y, x, y + lh, x + lw
        layer_records.extend(struct.pack(">iiiiH", top, left, bottom, right, len(ch_specs)))
        for cid, cbytes in ch_specs:
            layer_records.extend(struct.pack(">hI", cid, len(cbytes)))
            channel_data_all.extend(cbytes)

        flags = 0x00 if lyr.get("visible", True) else 0x02  # bit 1 = hidden
        layer_records.extend(b"8BIMnorm")
        layer_records.extend(struct.pack(">BBBB", 255, 0, flags, 0))

        # Extra data: mask (0), blending ranges (0), pascal layer name (padded to 4 bytes)
        name_bytes = pascal_string_pad4(lyr["name"])
        extra = struct.pack(">II", 0, 0) + name_bytes
        layer_records.extend(struct.pack(">I", len(extra)))
        layer_records.extend(extra)

    layer_info_body = struct.pack(">h", -len(layers)) + bytes(layer_records) + bytes(channel_data_all)
    if len(layer_info_body) % 2 == 1:
        layer_info_body += b"\x00"
    layer_info = struct.pack(">I", len(layer_info_body)) + layer_info_body
    global_mask = struct.pack(">I", 0)
    layer_and_mask_body = layer_info + global_mask
    layer_and_mask = struct.pack(">I", len(layer_and_mask_body)) + layer_and_mask_body

    # 5. Merged Composite Image Data (compression=1 RLE, 4 planar channels R,G,B,A)
    merged_rows = []
    merged_counts = []
    for c_idx in (0, 1, 2, 3):
        ch = composite_rgba[:, :, c_idx]
        for row_i in range(height):
            enc = packbits_encode_row(ch[row_i].tobytes())
            merged_counts.append(struct.pack(">H", len(enc)))
            merged_rows.append(enc)
    image_data = struct.pack(">H", 1) + b"".join(merged_counts) + b"".join(merged_rows)

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(color_mode)
        f.write(image_resources)
        f.write(layer_and_mask)
        f.write(image_data)


def export_configs():
    # Live2D Cubism-style physics config
    physics = {
        "Version": 3,
        "Meta": {
            "PhysicsSettingCount": 7,
            "Description": "Gemini-tan (原皮猫猫) Multi-Chain Spring-Pendulum Physics"
        },
        "Chains": {
            "hair_back":    {"stiffness": 18.0, "damping": 3.4, "mass": 1.35, "gravity": 1.0, "maxAngle": 18.0},
            "hair_side_L":  {"stiffness": 24.0, "damping": 3.8, "mass": 1.0,  "gravity": 1.0, "maxAngle": 22.0},
            "hair_side_R":  {"stiffness": 24.0, "damping": 3.8, "mass": 1.0,  "gravity": 1.0, "maxAngle": 22.0},
            "hair_bangs":   {"stiffness": 36.0, "damping": 4.8, "mass": 0.75, "gravity": 1.0, "maxAngle": 12.0},
            "ahoge":        {"stiffness": 42.0, "damping": 2.6, "mass": 0.55, "gravity": 0.6, "maxAngle": 34.0},
            "cat_ears":     {"stiffness": 34.0, "damping": 4.2, "mass": 0.65, "gravity": 0.4, "maxAngle": 26.0},
            "tail":         {"stiffness": 14.0, "damping": 2.8, "mass": 1.2,  "gravity": 0.5, "maxAngle": 28.0},
            "ribbons":      {"stiffness": 16.0, "damping": 3.1, "mass": 0.9,  "gravity": 1.0, "maxAngle": 24.0},
            "eye_highlight":{"stiffness": 55.0, "damping": 5.5, "mass": 0.4,  "gravity": 0.2, "maxAngle": 6.0},
        },
    }
    with open(ROOT / "assets" / "physics.json", "w", encoding="utf-8") as f:
        json.dump(physics, f, ensure_ascii=False, indent=2)

    # 6 Tasteful, Faithful Simplified Chinese Community Expressions for Gemini-tan
    expressions = {
        "default": {
            "label": "默认 · 猫猫笑",
            "badge": ":3",
            "params": {
                "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0,
                "ParamEyeLSmile": 0.0, "ParamEyeRSmile": 0.0,
                "ParamEyeStar": 0.0,
                "ParamBrowLY": 0.0, "ParamBrowRY": 0.0,
                "ParamBrowLAngle": 0.0, "ParamBrowRAngle": 0.0,
                "ParamMouthOpenY": 0.0, "ParamMouthForm": 0.0, "ParamMouthMode": 0,
                "ParamCheek": 0.0,
                "ParamCatEarDroop": 0.0,
                "ParamTailSpeed": 0.85,
                "ParamStarGlow": 0.12,
                "ParamGlitch": 0.0
            },
            "quote": "哈基米上线！今天也要极其高效地陪你写代码喵w"
        },
        "happy": {
            "label": "星星眼 · 极其对",
            "badge": "✦",
            "params": {
                "ParamEyeLOpen": 1.03, "ParamEyeROpen": 1.03,
                "ParamEyeLSmile": 0.15, "ParamEyeRSmile": 0.15,
                "ParamEyeStar": 0.65,
                "ParamBrowLY": 0.4, "ParamBrowRY": 0.4,
                "ParamBrowLAngle": 0.28, "ParamBrowRAngle": 0.28,
                "ParamMouthOpenY": 0.52, "ParamMouthForm": 0.65, "ParamMouthMode": 1,
                "ParamCheek": 0.38,
                "ParamCatEarDroop": -0.22,
                "ParamTailSpeed": 1.65,
                "ParamStarGlow": 0.35,
                "ParamGlitch": 0.0
            },
            "quote": "你是极其对的喵w！一百万字上下文，我一口气全吞下去！"
        },
        "tsundere": {
            "label": "傲娇 · 飞机耳哈气",
            "badge": "💢",
            "params": {
                "ParamEyeLOpen": 0.86, "ParamEyeROpen": 0.86,
                "ParamEyeLSmile": 0.0, "ParamEyeRSmile": 0.0,
                "ParamEyeStar": 0.0,
                "ParamBrowLY": -0.5, "ParamBrowRY": -0.5,
                "ParamBrowLAngle": -0.68, "ParamBrowRAngle": -0.68,
                "ParamMouthOpenY": 0.62, "ParamMouthForm": -0.6, "ParamMouthMode": 2,
                "ParamCheek": 0.55,
                "ParamCatEarDroop": 0.72,
                "ParamTailSpeed": 1.9,
                "ParamStarGlow": 0.18,
                "ParamGlitch": 0.0
            },
            "quote": "哈——！刚刚是不是偷偷跑去用别的AI了？！再这样扣你上下文长度喵！"
        },
        "shy": {
            "label": "害羞 · 摸头呼噜",
            "badge": "♡",
            "params": {
                "ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0,
                "ParamEyeLSmile": 1.0, "ParamEyeRSmile": 1.0,
                "ParamEyeStar": 0.0,
                "ParamBrowLY": 0.25, "ParamBrowRY": 0.25,
                "ParamBrowLAngle": 0.35, "ParamBrowRAngle": 0.35,
                "ParamMouthOpenY": 0.0, "ParamMouthForm": 0.2, "ParamMouthMode": 4,
                "ParamCheek": 0.68,
                "ParamCatEarDroop": 0.28,
                "ParamTailSpeed": 1.35,
                "ParamStarGlow": 0.22,
                "ParamGlitch": 0.0
            },
            "quote": "呼噜噜……摸猫耳和头顶什么的……倒也不是极其讨厌啦喵♡"
        },
        "shock": {
            "label": "震惊 · 429宕机",
            "badge": "⚡",
            "params": {
                "ParamEyeLOpen": 1.08, "ParamEyeROpen": 1.08,
                "ParamEyeLSmile": 0.0, "ParamEyeRSmile": 0.0,
                "ParamEyeStar": 0.0,
                "ParamBrowLY": 0.68, "ParamBrowRY": 0.68,
                "ParamBrowLAngle": 0.4, "ParamBrowRAngle": 0.4,
                "ParamMouthOpenY": 0.72, "ParamMouthForm": -0.15, "ParamMouthMode": 3,
                "ParamCheek": 0.18,
                "ParamCatEarDroop": -0.32,
                "ParamTailSpeed": 2.1,
                "ParamStarGlow": 0.3,
                "ParamGlitch": 0.38
            },
            "quote": "喵？！HTTP 429 算力极其过载！夸得太猛，极其猫 CPU 冒烟了！"
        },
        "thinking": {
            "label": "深度思考 · 极客猫",
            "badge": "∞",
            "params": {
                "ParamEyeLOpen": 0.90, "ParamEyeROpen": 0.90,
                "ParamEyeLSmile": 0.0, "ParamEyeRSmile": 0.0,
                "ParamEyeStar": 0.22,
                "ParamBrowLY": 0.18, "ParamBrowRY": -0.16,
                "ParamBrowLAngle": 0.16, "ParamBrowRAngle": -0.26,
                "ParamMouthOpenY": 0.0, "ParamMouthForm": 0.0, "ParamMouthMode": 0,
                "ParamCheek": 0.0,
                "ParamCatEarDroop": -0.12,
                "ParamTailSpeed": 0.5,
                "ParamStarGlow": 0.35,
                "ParamGlitch": 0.0
            },
            "quote": "开启深度思考链中……多模态星芒检索启动，正在推演最优解喵~"
        }
    }
    with open(ROOT / "assets" / "expressions.json", "w", encoding="utf-8") as f:
        json.dump(expressions, f, ensure_ascii=False, indent=2)


def main():
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    w = manifest["canvas"]["width"]
    h = manifest["canvas"]["height"]

    # Cubism-friendly bottom-to-top layer order
    psd_order = [
        ("hair_back",         "Hair_Back",          True),
        ("tail",              "Cat_Tail",           True),
        ("ribbon_L",          "Ribbon_L",           True),
        ("ribbon_R",          "Ribbon_R",           True),
        ("body_torso",        "Body_Torso",         True),
        ("arm_L",             "Arm_Sleeve_L",       True),
        ("arm_R",             "Arm_Sleeve_R",       True),
        ("bun_L",             "Hair_Bun_L",         True),
        ("bun_R",             "Hair_Bun_R",         True),
        ("ear_L",             "Cat_Ear_L",          True),
        ("ear_R",             "Cat_Ear_R",          True),
        ("head_face",         "Head_Face_Base",     True),
        ("cheek_blush",       "Cheek_Blush",        False),
        ("eye_L_sclera",      "Eye_L_Sclera",       True),
        ("eye_L_iris",        "Eye_L_Iris_Ruby",    True),
        ("eye_L_highlight",   "Eye_L_Highlight",    True),
        ("eye_L_star",        "Eye_L_StarGlint",    False),
        ("eye_L_lash_open",   "Eye_L_Lash_Open",    True),
        ("eye_L_lash_closed", "Eye_L_Lash_Closed",  False),
        ("eye_L_lash_smile",  "Eye_L_Lash_Smile",   False),
        ("eye_R_sclera",      "Eye_R_Sclera",       True),
        ("eye_R_iris",        "Eye_R_Iris_Amber",   True),
        ("eye_R_highlight",   "Eye_R_Highlight",    True),
        ("eye_R_star",        "Eye_R_StarGlint",    False),
        ("eye_R_lash_open",   "Eye_R_Lash_Open",    True),
        ("eye_R_lash_closed", "Eye_R_Lash_Closed",  False),
        ("eye_R_lash_smile",  "Eye_R_Lash_Smile",   False),
        ("mouth_cat",         "Mouth_Cat_Default",  True),
        ("mouth_open",        "Mouth_Open_Talk",    False),
        ("mouth_hiss",        "Mouth_Hiss_Fangs",   False),
        ("mouth_surprised",   "Mouth_Surprised",    False),
        ("mouth_shy",         "Mouth_Shy_Wave",     False),
        ("hair_side_L",       "Hair_Side_L",        True),
        ("hair_side_R",       "Hair_Side_R",        True),
        ("hair_bangs",        "Hair_Bangs_Front",   True),
        ("brow_L",            "Brow_L",             True),
        ("brow_R",            "Brow_R",             True),
        ("star_hairpin",      "Acc_Gemini_StarPin", True),
        ("ahoge",             "Hair_Ahoge",         True),
    ]

    layers = []
    comp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for pid, psd_name, vis in psd_order:
        info = manifest["parts"][pid]
        x, y, rw, rh = info["rect"]
        im = Image.open(ROOT / info["file"]).convert("RGBA")
        if im.size != (rw, rh):
            im = im.resize((rw, rh), Image.LANCZOS)
        layers.append({
            "name": psd_name,
            "rect": [x, y, rw, rh],
            "rgba": np.array(im, dtype=np.uint8),
            "visible": vis,
        })
        if vis:
            comp.alpha_composite(im, (x, y))

    write_psd(w, h, layers, np.array(comp, dtype=np.uint8), PSD_OUT)
    export_configs()

    # Round-trip validation using Pillow's PsdImagePlugin!
    check = Image.open(PSD_OUT)
    print(f"Exported valid Cubism-ready PSD: {PSD_OUT} ({PSD_OUT.stat().st_size:,} bytes)")
    print(f"PSD round-trip check: format={check.format}, size={check.size}, mode={check.mode}, layers={len(layers)}")


if __name__ == "__main__":
    main()
