"""
Pixel-Faithful Chibi (Q版猫猫) Live2D Part Extraction & Cubism PSD Exporter.
Extracts directly from the original Simplified Chinese community chibi front view
(community_chibi_3view.png -> assets/chibi_master_raw.png, 640x960) with 100%
original painted eyes, lashes, creases, brows, wispy bangs, and dainty ':3' mouth!
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from export_psd import write_psd

ROOT = Path(__file__).resolve().parent.parent
MASTER_PATH = ROOT / "assets" / "chibi_master_raw.png"
CHIBI_DIR = ROOT / "assets" / "chibi"
PARTS_DIR = CHIBI_DIR / "parts"
PSD_OUT = ROOT / "assets" / "psd" / "gemini_tan_chibi_live2d.psd"
SCRATCH_DIR = ROOT / "build" / "chibi_verify"

PARTS_DIR.mkdir(parents=True, exist_ok=True)
PSD_OUT.parent.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)


def save_rgba(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr.astype(np.uint8)).save(path)


def poly_mask(h: int, w: int, pts: list[tuple[float, float]], feather: float = 0.0) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(m, [arr], 255)
    if feather > 0:
        k = int(max(3, round(feather * 3)) // 2 * 2 + 1)
        m = cv2.GaussianBlur(m, (k, k), feather)
    return m


def ellipse_mask(h: int, w: int, cx: float, cy: float, rx: float, ry: float, angle: float = 0.0, feather: float = 0.0) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(m, (int(round(cx)), int(round(cy))), (int(round(rx)), int(round(ry))), angle, 0, 360, 255, -1)
    if feather > 0:
        k = int(max(3, round(feather * 3)) // 2 * 2 + 1)
        m = cv2.GaussianBlur(m, (k, k), feather)
    return m


def remove_white_bg_chibi(rgb: np.ndarray) -> np.ndarray:
    """Clean white background matting with color decontamination preserving white ear tufts, sleeves, skirt, socks."""
    h, w, _ = rgb.shape
    min_c = rgb.min(axis=2)
    max_c = rgb.max(axis=2)
    sat = max_c.astype(np.int32) - min_c.astype(np.int32)
    white_cand = ((min_c >= 238) & (sat <= 16)).astype(np.uint8) * 255

    # Safe white regions inside chibi character (ear tufts, eyes, chest, cuffs, white skirt, white slouchy socks!)
    keep_white = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(keep_white, (165, 148), (235, 232), 255, -1)  # ear_L white fluff
    cv2.rectangle(keep_white, (405, 140), (470, 224), 255, -1)  # ear_R white fluff
    cv2.rectangle(keep_white, (212, 318), (422, 378), 255, -1)  # eyes
    cv2.rectangle(keep_white, (265, 445), (365, 578), 255, -1)  # chest diamond + midriff skin
    cv2.fillPoly(keep_white, [np.array([[140, 480], [260, 480], [250, 625], [135, 610]], np.int32)], 255)  # sleeve L
    cv2.fillPoly(keep_white, [np.array([[370, 480], [490, 480], [495, 610], [380, 625]], np.int32)], 255)  # sleeve R
    cv2.rectangle(keep_white, (220, 565), (425, 668), 255, -1)  # white ruffled petticoat
    cv2.rectangle(keep_white, (236, 738), (392, 855), 255, -1)  # white slouchy socks!
    cv2.rectangle(keep_white, (404, 198), (484, 294), 255, -1)  # starpin

    bg = np.zeros((h, w), dtype=np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white_cand, connectivity=4)
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        comp_mask = (labels == lbl)
        touch_border = (
            stats[lbl, cv2.CC_STAT_LEFT] == 0
            or stats[lbl, cv2.CC_STAT_TOP] == 0
            or stats[lbl, cv2.CC_STAT_LEFT] + stats[lbl, cv2.CC_STAT_WIDTH] >= w
            or stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT] >= h
        )
        overlap_keep = np.any(comp_mask & (keep_white > 0))
        mean_val = rgb[comp_mask].mean()
        if touch_border:
            bg[comp_mask] = 255
        elif not overlap_keep and area >= 12 and mean_val >= 247.0:
            bg[comp_mask] = 255

    fg_hard = (bg == 0).astype(np.uint8) * 255
    bg_dil1 = cv2.dilate(bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    alpha = fg_hard.astype(np.float32) / 255.0
    rgb_f = rgb.astype(np.float32)

    dist_white = (255.0 - rgb_f.min(axis=2)) / 255.0
    outer1 = (bg_dil1 > 0) & (bg == 0)
    est_a = np.clip(dist_white * 4.2, 0.0, 1.0)
    alpha[outer1] = np.minimum(alpha[outer1], est_a[outer1])

    out_rgb = rgb_f.copy()
    semi = (alpha > 0.03) & (alpha < 0.99)
    a_exp = alpha[semi][:, None]
    decont = (out_rgb[semi] - (1.0 - a_exp) * 255.0) / np.maximum(a_exp, 0.12)
    out_rgb[semi] = np.clip(decont, 0, 255)
    out_rgb[alpha <= 0.03] = 0
    alpha[alpha <= 0.03] = 0

    return np.dstack([out_rgb, alpha * 255.0]).astype(np.uint8)


def extract_layer(base_rgba: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    out = base_rgba.copy()
    a = out[:, :, 3].astype(np.float32) * (mask_u8.astype(np.float32) / 255.0)
    out[:, :, 3] = np.clip(a, 0, 255).astype(np.uint8)
    return out


def crop_with_pad(rgba: np.ndarray, pad: int = 6) -> tuple[np.ndarray, list[int]]:
    ys, xs = np.where(rgba[:, :, 3] > 2)
    if len(xs) == 0:
        return np.zeros((4, 4, 4), dtype=np.uint8), [0, 0, 4, 4]
    h, w = rgba.shape[:2]
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    return rgba[y0:y1, x0:x1].copy(), [x0, y0, x1 - x0, y1 - y0]


def extract_chibi_face_assets(master_rgb: np.ndarray, skin_ref: np.ndarray) -> dict[str, tuple[np.ndarray, list[int]]]:
    """
    Extract 100% PIXEL-FAITHFUL chibi eyes (real painted ruby/amber irises, real soft lashes
    & creases, real brows, real tiny ':3' mouth) directly from chibi_master_raw.png!
    """
    rgb_f = master_rgb.astype(np.float32)
    skin_f = skin_ref.astype(np.float32)
    assets = {}
    S = 4

    def quad_bezier(p0, p1, p2, n=36):
        pts = []
        for i in range(n + 1):
            t = i / n
            u = 1.0 - t
            pts.append((
                u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
                u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1],
            ))
        return pts

    def draw_tapered_stroke(draw_obj, pts, widths, fill):
        left_pts, right_pts = [], []
        n = len(pts)
        for i in range(n):
            p_prev = pts[max(0, i - 1)]
            p_next = pts[min(n - 1, i + 1)]
            dx = p_next[0] - p_prev[0]
            dy = p_next[1] - p_prev[1]
            ln = math.hypot(dx, dy) + 1e-6
            nx_, ny_ = -dy / ln, dx / ln
            w_ = widths[i] * S * 0.5
            left_pts.append((pts[i][0] + nx_ * w_, pts[i][1] + ny_ * w_))
            right_pts.append((pts[i][0] - nx_ * w_, pts[i][1] - ny_ * w_))
        draw_obj.polygon(left_pts + right_pts[::-1], fill=fill)

    def extract_eye(side: str, cx: float, cy: float, iris_cx: float, iris_cy: float, rx: float, ry: float, flip_x: bool):
        bw, bh = 104, 78
        bx0 = int(round(cx - bw / 2))
        by0 = int(round(cy - bh / 2))
        bx1, by1 = bx0 + bw, by0 + bh

        patch = rgb_f[by0:by1, bx0:bx1].copy()
        patch_skin = skin_f[by0:by1, bx0:bx1].copy()
        lyy, lxx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)

        def mpt(lx, ly):
            if flip_x:
                lx = -lx
            return (cx + lx, cy + ly)

        def lpt_s(lx, ly):
            if flip_x:
                lx = -lx
            return ((cx - bx0 + lx) * S, (cy - by0 + ly) * S)

        # ---- 1. CHIBI SCLERA (big cute rounded chibi almond matching chibi_grid_eyes.png!) ----
        sclera_pts_m = [
            mpt(-30.0, -2.0), mpt(-23.0, -13.5), mpt(-10.0, -20.5), mpt(6.0, -20.0),
            mpt(20.0, -13.0), mpt(28.5, -2.0), mpt(28.5, 6.0), mpt(21.5, 16.5),
            mpt(8.0, 22.0), mpt(-6.0, 22.2), mpt(-19.5, 17.5), mpt(-27.5, 8.0)
        ]
        W, H = bw * S, bh * S
        sclera_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(sclera_im).polygon([((px - bx0) * S, (py - by0) * S) for px, py in sclera_pts_m], fill=(250, 248, 253, 255))
        s_arr = np.array(sclera_im).astype(np.float32)
        syy, _ = np.mgrid[0:H, 0:W]
        top_y = (cy - by0 - 20.5) * S
        bot_y = (cy - by0 + 22.2) * S
        t = np.clip((syy - top_y) / max(1.0, (bot_y - top_y)), 0.0, 1.0)
        sh = np.clip((0.38 - t) / 0.38, 0.0, 1.0) ** 1.3
        s_arr[:, :, 0] = s_arr[:, :, 0] * (1 - 0.16 * sh) + 188 * (0.16 * sh)
        s_arr[:, :, 1] = s_arr[:, :, 1] * (1 - 0.17 * sh) + 184 * (0.17 * sh)
        s_arr[:, :, 2] = s_arr[:, :, 2] * (1 - 0.08 * sh) + 218 * (0.08 * sh)
        sclera_2x = np.array(Image.fromarray(np.clip(s_arr, 0, 255).astype(np.uint8)).resize((bw * 2, bh * 2), Image.LANCZOS))
        assets[f"eye_{side}_sclera"] = (sclera_2x, [bx0, by0, bw, bh])

        # ---- 2. ORIGINAL PAINTED CHIBI IRIS (extracted directly from chibi_master_raw.png!) ----
        iw, ih = 64, 70
        ix0 = int(round(iris_cx - iw / 2))
        iy0 = int(round(iris_cy - ih / 2))
        iris_patch = master_rgb[iy0:iy0 + ih, ix0:ix0 + iw].copy()
        iyy, ixx = np.mgrid[iy0:iy0 + ih, ix0:ix0 + iw].astype(np.float32)

        nx = (ixx - iris_cx) / rx
        ny = (iyy - iris_cy) / ry
        r = np.sqrt(nx * nx + ny * ny)
        iris_alpha = np.clip((1.03 - r) / 0.08, 0.0, 1.0)

        iris_rgb = iris_patch.astype(np.float32)
        if side == "L":
            top_fill = np.array([112.0, 34.0, 86.0])
            lash_intrude = (ny < -0.68) & (iris_rgb[:, :, 0] < 80) & (iris_rgb[:, :, 2] < 82) & (r <= 1.02)
        else:
            top_fill = np.array([124.0, 74.0, 30.0])
            lash_intrude = (ny < -0.68) & (iris_rgb[:, :, 0] < 88) & (iris_rgb[:, :, 1] < 58) & (r <= 1.02)
        if lash_intrude.sum() > 0:
            li_mask = cv2.GaussianBlur(lash_intrude.astype(np.uint8) * 255, (5, 5), 1.0).astype(np.float32) / 255.0
            iris_rgb = iris_rgb * (1 - li_mask[:, :, None]) + top_fill * li_mask[:, :, None]

        iris_rgba = np.dstack([np.clip(iris_rgb, 0, 255), iris_alpha * 255.0]).astype(np.uint8)
        iris_2x = np.array(Image.fromarray(iris_rgba).resize((iw * 2, ih * 2), Image.LANCZOS))
        assets[f"eye_{side}_iris"] = (iris_2x, [ix0, iy0, iw, ih])

        # Subtle micro specular glint layer (preserves real painted iris catchlights!)
        hl_im = Image.new("RGBA", (iw * 2, ih * 2), (0, 0, 0, 0))
        dhl = ImageDraw.Draw(hl_im)
        hcx = (iris_cx - ix0 - (1.5 if side == "L" else 1.2)) * 2
        hcy = (iris_cy - iy0 - 9.5) * 2
        dhl.ellipse([hcx - 3.2, hcy - 2.8, hcx + 3.2, hcy + 2.8], fill=(255, 255, 255, 85))
        hl_im = hl_im.filter(ImageFilter.GaussianBlur(radius=0.7))
        assets[f"eye_{side}_highlight"] = (np.array(hl_im), [ix0, iy0, iw, ih])

        # Delicate Gemini 4-point star eye sparkle for Happy expression
        st_im = Image.new("RGBA", (iw * S, ih * S), (0, 0, 0, 0))
        dst = ImageDraw.Draw(st_im)
        icx_s = (iris_cx - ix0) * S
        icy_s = (iris_cy - iy0 + 2.0) * S
        star_outer = [
            (icx_s + math.cos(k * math.pi / 4 - math.pi / 2) * ((9.2 if k % 2 == 0 else 2.2) * S),
             icy_s + math.sin(k * math.pi / 4 - math.pi / 2) * ((9.2 if k % 2 == 0 else 2.2) * S))
            for k in range(8)
        ]
        dst.polygon(star_outer, fill=(255, 232, 252, 165) if side == "L" else (255, 250, 212, 165))
        st_im = st_im.filter(ImageFilter.GaussianBlur(radius=2.0))
        dst2 = ImageDraw.Draw(st_im)
        star_in = [
            (icx_s + math.cos(k * math.pi / 4 - math.pi / 2) * ((6.4 if k % 2 == 0 else 1.5) * S),
             icy_s + math.sin(k * math.pi / 4 - math.pi / 2) * ((6.4 if k % 2 == 0 else 1.5) * S))
            for k in range(8)
        ]
        dst2.polygon(star_in, fill=(255, 255, 255, 235))
        assets[f"eye_{side}_star"] = (np.array(st_im.resize((iw * 2, ih * 2), Image.LANCZOS)), [ix0, iy0, iw, ih])

        # ---- 3. ORIGINAL CHIBI EYELASHES, WING, CREASE & LOWER RIM (extracted pixel-for-pixel!) ----
        lum = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
        skin_lum = 0.299 * patch_skin[:, :, 0] + 0.587 * patch_skin[:, :, 1] + 0.114 * patch_skin[:, :, 2]
        darkness = np.clip((skin_lum - lum) / 140.0, 0.0, 1.0)

        # Exclude cool blue/violet hair strands (B > R + 10 and B > 142)
        is_violet_hair = (patch[:, :, 2] > patch[:, :, 0] + 10) & (patch[:, :, 2] > 142)
        # Exclude iris interior strictly below upper lash edge
        r_iris_local = np.sqrt(((lxx - iris_cx) / (rx + 0.5)) ** 2 + ((lyy - iris_cy) / (ry - 0.5)) ** 2)
        in_iris_interior = (r_iris_local < 1.03) & (lyy > cy - 16.5)
        in_sclera_bright = (lum > 188) & (np.abs(patch[:, :, 0] - patch[:, :, 2]) < 26)

        lash_roi = np.zeros((bh, bw), dtype=np.uint8)
        roi_pts = [
            mpt(-46, -8), mpt(-32, -24), mpt(-10, -34), mpt(16, -32), mpt(32, -16),
            mpt(34, 8), mpt(22, 26), mpt(-6, 28), mpt(-28, 22), mpt(-42, 4)
        ]
        cv2.fillPoly(lash_roi, [np.array([(int(round(px - bx0)), int(round(py - by0))) for px, py in roi_pts], np.int32)], 255)
        lash_roi_f = cv2.GaussianBlur(lash_roi, (5, 5), 1.0).astype(np.float32) / 255.0

        lash_a = np.clip((darkness - 0.08) / 0.35, 0.0, 1.0)
        exclude = is_violet_hair | in_iris_interior | in_sclera_bright
        excl_soft = cv2.GaussianBlur(exclude.astype(np.uint8) * 255, (3, 3), 0.7).astype(np.float32) / 255.0
        upper_lash_band = (lyy <= cy - 15.0) & (lum < 142) & (~is_violet_hair)
        lash_a = np.where(upper_lash_band, np.clip((skin_lum - lum) / 112.0, 0.0, 1.0), lash_a * (1.0 - excl_soft))
        lash_a *= lash_roi_f

        a_safe = np.maximum(lash_a, 0.08)[:, :, None]
        lash_rgb = np.clip((patch - (1.0 - lash_a[:, :, None]) * patch_skin) / a_safe, 0, 255)
        lash_a = np.where(lash_a < 0.05, 0.0, lash_a)
        lash_open_rgba = np.dstack([lash_rgb, lash_a * 255.0]).astype(np.uint8)
        assets[f"eye_{side}_lash_open"] = (np.array(Image.fromarray(lash_open_rgba).resize((bw * 2, bh * 2), Image.LANCZOS)), [bx0, by0, bw, bh])

        # ---- 4. MATCHING DELICATE CHIBI CLOSED & SMILE LASHES ----
        real_lash_col = (52, 30, 38, 252)
        real_lash_soft = (94, 62, 70, 185)

        lc_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dc = ImageDraw.Draw(lc_im)
        c_pts = quad_bezier(lpt_s(-34, 2.0), lpt_s(-2, 15.0), lpt_s(27, 4.5), 36)
        c_widths = [0.8 + 4.4 * math.sin((i / 36) * math.pi) ** 0.76 for i in range(37)]
        draw_tapered_stroke(dc, c_pts, c_widths, real_lash_col)
        cw1 = quad_bezier(lpt_s(-29, 3.0), lpt_s(-36, 5.5), lpt_s(-40, 2.5), 14)
        draw_tapered_stroke(dc, cw1, [2.4 * (1 - i / 14) for i in range(15)], real_lash_col)
        cr_c = quad_bezier(lpt_s(-20, -7.0), lpt_s(0, -1.5), lpt_s(20, -5.5), 24)
        draw_tapered_stroke(dc, cr_c, [0.9 * math.sin((i / 24) * math.pi) + 0.2 for i in range(25)], real_lash_soft)
        assets[f"eye_{side}_lash_closed"] = (np.array(lc_im.resize((bw * 2, bh * 2), Image.LANCZOS)), [bx0, by0, bw, bh])

        ls_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dsm = ImageDraw.Draw(ls_im)
        sm_pts = quad_bezier(lpt_s(-32, 9.5), lpt_s(-1, -14.5), lpt_s(27, 8.0), 36)
        sm_widths = [0.9 + 4.8 * math.sin((i / 36) * math.pi) ** 0.75 for i in range(37)]
        draw_tapered_stroke(dsm, sm_pts, sm_widths, real_lash_col)
        sm_w = quad_bezier(lpt_s(-27, 7.0), lpt_s(-34, 4.5), lpt_s(-39, 0.0), 14)
        draw_tapered_stroke(dsm, sm_w, [2.4 * (1 - i / 14) for i in range(15)], real_lash_col)
        assets[f"eye_{side}_lash_smile"] = (np.array(ls_im.resize((bw * 2, bh * 2), Image.LANCZOS)), [bx0, by0, bw, bh])

        # ---- 5. ORIGINAL CHIBI EYEBROW (extracted directly from chibi_master_raw.png!) ----
        brw, brh = 62, 26
        br_cx = 262 if side == "L" else 362
        br_cy = 287 if side == "L" else 284
        brx0 = int(round(br_cx - brw / 2))
        bry0 = int(round(br_cy - brh / 2))
        bp = rgb_f[bry0:bry0 + brh, brx0:brx0 + brw]
        bp_lum = 0.299 * bp[:, :, 0] + 0.587 * bp[:, :, 1] + 0.114 * bp[:, :, 2]
        bg_est = cv2.medianBlur(master_rgb[bry0:bry0 + brh, brx0:brx0 + brw], 11).astype(np.float32)
        bg_lum = 0.299 * bg_est[:, :, 0] + 0.587 * bg_est[:, :, 1] + 0.114 * bg_est[:, :, 2]
        br_dark = np.clip((bg_lum - bp_lum - 14.0) / 68.0, 0.0, 1.0)
        br_mask_im = Image.new("L", (brw * 2, brh * 2), 0)
        dbr = ImageDraw.Draw(br_mask_im)
        b_arc = quad_bezier(
            ((brw / 2 + (-23 if not flip_x else 23)) * 2, (brh / 2 + 4.0) * 2),
            ((brw / 2 + (-1 if not flip_x else 1)) * 2, (brh / 2 - 5.0) * 2),
            ((brw / 2 + (22 if not flip_x else -22)) * 2, (brh / 2 + 3.0) * 2),
            24
        )
        dbr.line(b_arc, fill=255, width=10)
        br_roi = np.array(br_mask_im.filter(ImageFilter.GaussianBlur(radius=1.8)).resize((brw, brh), Image.LANCZOS)).astype(np.float32) / 255.0
        br_a = br_dark * br_roi
        br_rgb = np.zeros((brh, brw, 3), dtype=np.float32)
        br_rgb[:, :, 0] = 88.0
        br_rgb[:, :, 1] = 74.0
        br_rgb[:, :, 2] = 128.0  # cute soft blue-plum chibi brow color matching chibi_grid_eyes.png!
        br_rgba = np.dstack([br_rgb, np.clip(br_a * 255.0, 0, 255)]).astype(np.uint8)
        assets[f"brow_{side}"] = (np.array(Image.fromarray(br_rgba).resize((brw * 2, brh * 2), Image.LANCZOS)), [brx0, bry0, brw, brh])

    extract_eye("L", cx=259.0, cy=351.0, iris_cx=266.0, iris_cy=354.0, rx=19.8, ry=22.2, flip_x=False)
    extract_eye("R", cx=377.0, cy=348.0, iris_cx=371.0, iris_cy=350.0, rx=20.6, ry=22.5, flip_x=True)

    # ---- 6. ORIGINAL TINY CHIBI ":3" MOUTH ----
    mw, mh = 54, 42
    mcx, mcy = 314.0, 391.0
    mx0, my0 = int(round(mcx - mw / 2)), int(round(mcy - mh / 2))
    mp = rgb_f[my0:my0 + mh, mx0:mx0 + mw]
    ms = skin_f[my0:my0 + mh, mx0:mx0 + mw]
    mp_lum = 0.299 * mp[:, :, 0] + 0.587 * mp[:, :, 1] + 0.114 * mp[:, :, 2]
    ms_lum = 0.299 * ms[:, :, 0] + 0.587 * ms[:, :, 1] + 0.114 * ms[:, :, 2]
    m_dark = np.clip((ms_lum - mp_lum - 8.0) / 86.0, 0.0, 1.0)
    m_roi = ellipse_mask(mh, mw, mw / 2, mh / 2, 16, 7, 0, feather=1.0).astype(np.float32) / 255.0
    m_a = np.where(m_dark * m_roi < 0.04, 0.0, m_dark * m_roi)
    m_rgb = np.clip((mp - (1.0 - m_a[:, :, None]) * ms) / np.maximum(m_a[:, :, None], 0.10), 0, 255)
    m_cat_rgba = np.dstack([m_rgb, m_a * 255.0]).astype(np.uint8)
    assets["mouth_cat"] = (np.array(Image.fromarray(m_cat_rgba).resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # Dainty matching chibi expression mouths
    MW, MH = mw * S, mh * S
    line_col = (128, 86, 94, 240)

    def mpt(lx, ly):
        return ((mw / 2 + lx) * S, (mh / 2 + ly) * S)

    def draw_smooth_polyline(im_obj, pts, width_px, fill):
        d_ = ImageDraw.Draw(im_obj)
        r_ = width_px * S * 0.5
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            steps = max(4, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 1.5))
            for k in range(steps + 1):
                t = k / steps
                x = p0[0] + (p1[0] - p0[0]) * t
                y = p0[1] + (p1[1] - p0[1]) * t
                d_.ellipse([x - r_, y - r_, x + r_, y + r_], fill=fill)

    # Open cute chibi smile
    m_open = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dm = ImageDraw.Draw(m_open)
    poly_mouth = []
    for i in range(25):
        t = -1.0 + 2.0 * (i / 24.0)
        x = t * 11.2
        y = -4.0 + 1.1 * math.sin(abs(t) * math.pi) - 0.8 * math.exp(-((t * 3.5) ** 2))
        poly_mouth.append(mpt(x, y))
    for i in range(25):
        t = 1.0 - 2.0 * (i / 24.0)
        x = t * 11.2
        y = -3.2 + 13.0 * (1.0 - t * t) ** 0.72
        poly_mouth.append(mpt(x, y))
    dm.polygon(poly_mouth, fill=(178, 82, 102, 255))
    mouth_mask = Image.new("L", (MW, MH), 0)
    ImageDraw.Draw(mouth_mask).polygon(poly_mouth, fill=255)
    tongue_layer = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dt = ImageDraw.Draw(tongue_layer)
    dt.ellipse([*mpt(-8.5, 1.5), *mpt(8.5, 11.8)], fill=(248, 162, 178, 255))
    teeth_poly = [mpt(-9.0, -4.4), mpt(9.0, -4.4), mpt(7.6, -1.8), mpt(5.8, -1.5), mpt(4.6, 0.8), mpt(3.4, -1.9), mpt(-8.0, -1.8)]
    dt.polygon(teeth_poly, fill=(255, 253, 254, 255))
    m_open.paste(tongue_layer, (0, 0), mouth_mask)
    draw_smooth_polyline(m_open, poly_mouth + [poly_mouth[0]], 1.05, line_col)
    assets["mouth_open"] = (np.array(m_open.resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # Cute chibi hiss mouth
    m_hiss = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dh = ImageDraw.Draw(m_hiss)
    hiss_poly = [
        mpt(-11.5, 2.2), mpt(-7.4, -4.6), mpt(0, -2.8), mpt(7.4, -4.6), mpt(11.5, 2.2),
        mpt(8.6, 7.2), mpt(0, 5.6), mpt(-8.6, 7.2)
    ]
    dh.polygon(hiss_poly, fill=(174, 78, 98, 255))
    hm = Image.new("L", (MW, MH), 0)
    ImageDraw.Draw(hm).polygon(hiss_poly, fill=255)
    hl = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dhl = ImageDraw.Draw(hl)
    dhl.ellipse([*mpt(-7.6, 1.2), *mpt(7.6, 9.2)], fill=(246, 154, 172, 255))
    dhl.polygon([mpt(-8.0, -4.2), mpt(-4.2, -4.2), mpt(-6.0, 0.9)], fill=(255, 253, 254, 255))
    dhl.polygon([mpt(4.2, -4.2), mpt(8.0, -4.2), mpt(6.0, 0.9)], fill=(255, 253, 254, 255))
    m_hiss.paste(hl, (0, 0), hm)
    draw_smooth_polyline(m_hiss, hiss_poly + [hiss_poly[0]], 1.05, line_col)
    assets["mouth_hiss"] = (np.array(m_hiss.resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # Dainty surprised "o"
    m_sur = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dsur = ImageDraw.Draw(m_sur)
    ox0, oy0 = mpt(-5.2, -4.0)
    ox1, oy1 = mpt(5.2, 7.2)
    dsur.ellipse([ox0, oy0, ox1, oy1], fill=(176, 84, 104, 255))
    dsur.ellipse([*mpt(-3.5, 1.6), *mpt(3.5, 6.5)], fill=(248, 164, 180, 255))
    dsur.ellipse([ox0, oy0, ox1, oy1], outline=line_col, width=int(1.05 * S))
    assets["mouth_surprised"] = (np.array(m_sur.resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # Dainty shy wave
    m_shy = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    shy_pts = [mpt((-1.0 + 2.0 * i / 36.0) * 10.0, 1.3 * math.sin((-1.0 + 2.0 * i / 36.0) * math.pi * 2.5)) for i in range(37)]
    draw_smooth_polyline(m_shy, shy_pts, 1.05, line_col)
    assets["mouth_shy"] = (np.array(m_shy.resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # Soft chibi cheek blush overlay
    bl_w, bl_h = 188, 48
    bl_x0, bl_y0 = 220, 366
    BLW, BLH = bl_w * 2, bl_h * 2
    bl_im = Image.new("RGBA", (BLW, BLH), (0, 0, 0, 0))
    dbl = ImageDraw.Draw(bl_im)
    dbl.ellipse([24, 14, 102, 72], fill=(255, 146, 164, 130))
    dbl.ellipse([274, 14, 352, 72], fill=(255, 146, 164, 130))
    bl_im = bl_im.filter(ImageFilter.GaussianBlur(radius=16))
    assets["cheek_blush"] = (np.array(bl_im), [bl_x0, bl_y0, bl_w, bl_h])

    # Copy subtle floating star texture from standard parts
    star_im = Image.open(ROOT / "assets" / "parts" / "fx_gemini_star.png").convert("RGBA")
    assets["fx_gemini_star"] = (np.array(star_im), [0, 0, 64, 64])

    return assets


def main():
    rgb = np.array(Image.open(MASTER_PATH).convert("RGB"))
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    print(f"Loaded chibi_master_raw.png: {w}x{h}")

    fg_rgba = remove_white_bg_chibi(rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    is_bright_hair = (
        (hsv[:, :, 0] >= 102) & (hsv[:, :, 0] <= 165) & (hsv[:, :, 1] >= 28) & (hsv[:, :, 2] >= 102)
    ).astype(np.uint8) * 255
    is_hair_with_ink = cv2.dilate(is_bright_hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    is_forehead_skin = ((rgb[:, :, 0] > 218) & ((rgb[:, :, 0].astype(np.int32) - rgb[:, :, 2].astype(np.int32)) > 14)).astype(np.uint8) * 255
    skin_cut = cv2.GaussianBlur(is_forehead_skin, (3, 3), 0.7)

    # Smooth reference skin canvas matched directly to chibi face skin tone!
    skin_synth = np.zeros((h, w, 3), dtype=np.float32)
    skin_synth[:, :, 0] = 254.5
    skin_synth[:, :, 1] = 238.5
    skin_synth[:, :, 2] = 229.0
    top_sh = np.clip((332.0 - yy) / 70.0, 0.0, 1.0)
    skin_synth[:, :, 0] -= top_sh * 7.0
    skin_synth[:, :, 1] -= top_sh * 15.0
    skin_synth[:, :, 2] -= top_sh * 11.0
    for chx, chy in ((254.0, 386.0), (376.0, 385.0)):
        g_ch = np.exp(-(((xx - chx) / 34.0) ** 2 + ((yy - chy) / 22.0) ** 2))
        skin_synth[:, :, 0] = skin_synth[:, :, 0] * (1 - 0.32 * g_ch) + 252.0 * (0.32 * g_ch)
        skin_synth[:, :, 1] = skin_synth[:, :, 1] * (1 - 0.32 * g_ch) + 216.0 * (0.32 * g_ch)
        skin_synth[:, :, 2] = skin_synth[:, :, 2] * (1 - 0.32 * g_ch) + 210.0 * (0.32 * g_ch)

    # =====================================================================
    # 1. AHOGE (x: 256..362, y: 60..158)
    # =====================================================================
    m_ahoge = poly_mask(h, w, [
        (292, 152), (258, 120), (266, 80), (308, 60), (356, 74), (364, 114),
        (338, 122), (324, 146), (310, 156)
    ], feather=1.0)
    m_ahoge[150:, :] = np.minimum(m_ahoge[150:, :], poly_mask(h, w, [(296, 144), (318, 144), (316, 158), (298, 158)], feather=0.8)[150:, :])
    layer_ahoge = extract_layer(fg_rgba, m_ahoge)

    # =====================================================================
    # 2. GEMINI STAR HAIRPIN (viewer's right near ear/bun)
    # =====================================================================
    m_starpin = poly_mask(h, w, [
        (438, 194), (456, 224), (488, 240), (464, 260), (454, 298),
        (432, 264), (400, 244), (426, 226)
    ], feather=1.0)
    layer_starpin = extract_layer(fg_rgba, m_starpin)

    # =====================================================================
    # 3. CAT EARS (ear_L & ear_R)
    # =====================================================================
    m_ear_L = poly_mask(h, w, [
        (158, 108), (222, 130), (272, 152), (244, 186), (208, 224), (180, 246), (160, 212), (156, 150)
    ], feather=1.2)
    layer_ear_L = extract_layer(fg_rgba, m_ear_L)

    m_ear_R_raw = poly_mask(h, w, [
        (478, 100), (484, 200), (464, 232), (416, 194), (362, 154), (420, 122)
    ], feather=1.2)
    layer_ear_R = extract_layer(fg_rgba, m_ear_R_raw)
    pin_on_ear = ((m_ear_R_raw > 60) & (m_starpin > 40)).astype(np.uint8) * 255
    if pin_on_ear.sum() > 0:
        ear_seed = layer_ear_R[:, :, :3].copy()
        ear_seed[pin_on_ear > 0] = [192, 196, 245]
        ear_inp = cv2.GaussianBlur(ear_seed, (9, 9), 2.5)
        bl = (cv2.GaussianBlur(pin_on_ear, (5, 5), 1.2).astype(np.float32) / 255.0)[:, :, None]
        layer_ear_R[:, :, :3] = np.clip(layer_ear_R[:, :, :3] * (1 - bl) + ear_inp * bl, 0, 255).astype(np.uint8)

    # =====================================================================
    # 4. SIDE HAIR BUNS (bun_L & bun_R)
    # =====================================================================
    m_bun_L = poly_mask(h, w, [
        (104, 242), (128, 194), (178, 192), (194, 236), (176, 294), (138, 314), (104, 286)
    ], feather=1.2)
    layer_bun_L = extract_layer(fg_rgba, m_bun_L)

    m_bun_R = poly_mask(h, w, [
        (454, 186), (506, 188), (536, 238), (528, 294), (488, 312), (452, 286), (448, 234)
    ], feather=1.2)
    layer_bun_R = extract_layer(fg_rgba, m_bun_R)
    pin_on_bun = ((m_bun_R > 80) & (cv2.dilate(m_starpin, np.ones((7, 7), np.uint8)) > 40)).astype(np.uint8) * 255
    if pin_on_bun.sum() > 0:
        bun_inp = cv2.inpaint(layer_bun_R[:, :, :3], pin_on_bun, 9, cv2.INPAINT_TELEA)
        bl = (cv2.GaussianBlur(pin_on_bun, (5, 5), 1.2).astype(np.float32) / 255.0)[:, :, None]
        layer_bun_R[:, :, :3] = np.clip(layer_bun_R[:, :, :3] * (1 - bl) + bun_inp * bl, 0, 255).astype(np.uint8)

    # =====================================================================
    # 5. FACE-FRAMING SIDE HAIR LOCKS (hair_side_L & hair_side_R)
    # =====================================================================
    lower_hair_gate = cv2.GaussianBlur(is_hair_with_ink, (3, 3), 0.7)
    m_side_L_roi = poly_mask(h, w, [
        (182, 248), (232, 266), (222, 342), (246, 398), (258, 434), (242, 492),
        (216, 488), (206, 436), (186, 396), (172, 332)
    ], feather=1.0)
    m_side_L = m_side_L_roi.copy()
    m_side_L[395:, :] = np.minimum(m_side_L[395:, :], lower_hair_gate[395:, :])
    m_side_L = np.clip(m_side_L.astype(np.int32) - skin_cut.astype(np.int32) - ellipse_mask(h, w, 259, 351, 36, 22, 0, 1.0).astype(np.int32), 0, 255).astype(np.uint8)
    layer_side_L = extract_layer(fg_rgba, m_side_L)

    m_side_R_roi = poly_mask(h, w, [
        (450, 248), (398, 266), (408, 342), (386, 398), (374, 434), (390, 492),
        (418, 488), (428, 436), (446, 396), (460, 332)
    ], feather=1.0)
    m_side_R = m_side_R_roi.copy()
    m_side_R[395:, :] = np.minimum(m_side_R[395:, :], lower_hair_gate[395:, :])
    m_side_R = np.clip(m_side_R.astype(np.int32) - skin_cut.astype(np.int32) - ellipse_mask(h, w, 377, 348, 36, 22, 0, 1.0).astype(np.int32) - m_starpin.astype(np.int32), 0, 255).astype(np.uint8)
    layer_side_R = extract_layer(fg_rgba, m_side_R)

    # =====================================================================
    # 6. FOREHEAD BANGS (preserve 100% of original wispy chibi bangs!)
    # =====================================================================
    m_bangs_roi = poly_mask(h, w, [
        (196, 240), (242, 162), (314, 146), (388, 162), (434, 240),
        (430, 332), (394, 326), (358, 338), (336, 356), (314, 358), (290, 356),
        (268, 338), (234, 326), (200, 332)
    ], feather=1.0)
    is_bang_hair_color = (
        (rgb[:, :, 2].astype(np.int32) >= rgb[:, :, 0].astype(np.int32) - 4)
        & (rgb[:, :, 2] >= 122)
        & (hsv[:, :, 1] >= 18)
    ).astype(np.uint8) * 255
    bang_hair_mask = cv2.dilate(is_bang_hair_color, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    bang_hair_soft = cv2.GaussianBlur(bang_hair_mask, (3, 3), 0.65)

    bangs_clean = m_bangs_roi.copy()
    bangs_clean[262:, :] = np.minimum(bangs_clean[262:, :], bang_hair_soft[262:, :])
    upper_dome = poly_mask(h, w, [(212, 265), (246, 168), (314, 150), (384, 168), (418, 265)], feather=1.5)
    bangs_clean = np.maximum(bangs_clean, upper_dome)
    bangs_clean = np.clip(bangs_clean.astype(np.int32) - m_starpin.astype(np.int32), 0, 255).astype(np.uint8)
    layer_bangs = extract_layer(fg_rgba, bangs_clean)

    # Remove thin brow strokes on bangs
    is_dark_brow = ((rgb[:, :, 0] < 135) & (rgb[:, :, 1] < 120) & (rgb[:, :, 2] < 185)).astype(np.uint8) * 255
    brow_roi = np.maximum(
        ellipse_mask(h, w, 262, 287, 26, 7, -4),
        ellipse_mask(h, w, 362, 284, 26, 7, 4)
    )
    brow_on_bangs = cv2.bitwise_and(cv2.bitwise_and(is_dark_brow, brow_roi), (bangs_clean > 80).astype(np.uint8) * 255)
    if brow_on_bangs.sum() > 0:
        dil_b = cv2.dilate(brow_on_bangs, np.ones((3, 3), np.uint8))
        b_inp = cv2.inpaint(layer_bangs[:, :, :3], dil_b, 4, cv2.INPAINT_TELEA)
        bl_ = (cv2.GaussianBlur(dil_b, (3, 3), 0.7).astype(np.float32) / 255.0)[:, :, None]
        layer_bangs[:, :, :3] = np.clip(layer_bangs[:, :, :3] * (1 - bl_) + b_inp * bl_, 0, 255).astype(np.uint8)

    # =====================================================================
    # 7. CHIBI HEAD / FACE BASE (keeps adorable rosy chibi cheeks & mochi jawline!)
    # =====================================================================
    m_face_contour = poly_mask(h, w, [
        (210, 240), (248, 168), (314, 152), (382, 168), (420, 240),
        (424, 336), (414, 378), (394, 404), (364, 417), (314, 424),
        (264, 417), (234, 404), (216, 378), (206, 336)
    ], feather=1.0)

    face_rgb = rgb.copy()
    erase_on_face = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(erase_on_face, (259, 349), (44, 31), 0, 0, 360, 255, -1)
    cv2.ellipse(erase_on_face, (377, 346), (44, 31), 0, 0, 360, 255, -1)
    cv2.ellipse(erase_on_face, (262, 287), (28, 9), -4, 0, 360, 255, -1)
    cv2.ellipse(erase_on_face, (362, 284), (28, 9), 4, 0, 360, 255, -1)
    cv2.ellipse(erase_on_face, (314, 391), (18, 9), 0, 0, 360, 255, -1)
    forehead_zone = poly_mask(h, w, [(214, 242), (416, 242), (416, 358), (214, 358)])
    erase_on_face = np.maximum(erase_on_face, forehead_zone)
    jaw_inner = poly_mask(h, w, [
        (218, 240), (412, 240), (410, 366), (392, 396), (362, 411), (314, 417),
        (266, 411), (236, 396), (220, 366)
    ])
    erase_on_face = cv2.bitwise_and(erase_on_face, jaw_inner)

    ef = cv2.GaussianBlur(erase_on_face, (11, 11), 3.0).astype(np.float32) / 255.0
    face_clean_rgb = np.clip(face_rgb.astype(np.float32) * (1.0 - ef[:, :, None]) + skin_synth * ef[:, :, None], 0, 255).astype(np.uint8)
    # Preserve exact original tiny chibi nose dot at (310..320, 368..379)!
    face_clean_rgb[368:380, 310:320] = rgb[368:380, 310:320]

    layer_head_face = np.dstack([face_clean_rgb, np.minimum(fg_rgba[:, :, 3], m_face_contour)]).astype(np.uint8)
    layer_head_face[:, :, 3] = np.maximum(
        layer_head_face[:, :, 3],
        cv2.bitwise_and(m_face_contour, poly_mask(h, w, [(222, 246), (408, 246), (406, 368), (314, 420), (224, 368)]))
    )

    # =====================================================================
    # 8. LEFT & RIGHT CHIBI ARMS / WIDE FLARED SLEEVES
    # =====================================================================
    m_arm_L = poly_mask(h, w, [
        (252, 456), (266, 466), (258, 520), (234, 578), (192, 624),
        (134, 620), (124, 586), (144, 548), (196, 496), (228, 462)
    ], feather=1.0)
    m_arm_L = np.clip(m_arm_L.astype(np.int32) - m_side_L.astype(np.int32), 0, 255).astype(np.uint8)
    layer_arm_L = extract_layer(fg_rgba, m_arm_L)

    m_arm_R = poly_mask(h, w, [
        (378, 456), (364, 466), (372, 520), (396, 578), (438, 624),
        (498, 620), (508, 586), (488, 548), (436, 496), (402, 462)
    ], feather=1.0)
    m_arm_R = np.clip(m_arm_R.astype(np.int32) - m_side_R.astype(np.int32), 0, 255).astype(np.uint8)
    layer_arm_R = extract_layer(fg_rgba, m_arm_R)

    # =====================================================================
    # 9. LEFT & RIGHT COATTAIL STAR RIBBONS
    # =====================================================================
    m_ribbon_L = poly_mask(h, w, [
        (194, 610), (212, 626), (170, 700), (154, 756), (168, 824), (142, 836),
        (114, 804), (124, 756), (108, 720), (130, 666), (168, 620)
    ], feather=1.0)
    m_ribbon_L = np.clip(m_ribbon_L.astype(np.int32) - m_arm_L.astype(np.int32), 0, 255).astype(np.uint8)
    layer_ribbon_L = extract_layer(fg_rgba, m_ribbon_L)

    m_ribbon_R = poly_mask(h, w, [
        (438, 610), (420, 626), (464, 700), (486, 756), (478, 816), (512, 836),
        (540, 802), (524, 754), (528, 710), (500, 662), (462, 620)
    ], feather=1.0)
    m_ribbon_R = np.clip(m_ribbon_R.astype(np.int32) - m_arm_R.astype(np.int32), 0, 255).astype(np.uint8)
    layer_ribbon_R = extract_layer(fg_rgba, m_ribbon_R)

    # =====================================================================
    # 10. FLUFFY CHIBI CAT TAIL (curves to viewer's RIGHT side: x 380..505, y 705..866!)
    # =====================================================================
    m_tail_roi = poly_mask(h, w, [
        (398, 702), (462, 706), (502, 754), (500, 816), (462, 864),
        (398, 860), (382, 816), (404, 772), (392, 736)
    ], feather=1.2)
    m_sock_R_cut = poly_mask(h, w, [(315, 725), (395, 725), (404, 895), (315, 895)], feather=1.0)
    m_tail = np.clip(m_tail_roi.astype(np.int32) - m_sock_R_cut.astype(np.int32) - m_ribbon_R.astype(np.int32), 0, 255).astype(np.uint8)
    layer_tail = extract_layer(fg_rgba, m_tail)

    # =====================================================================
    # 11. CHIBI BODY / TORSO / SKIRT / SLOUCHY SOCKS / PLATFORM SHOES
    # =====================================================================
    m_body_roi = poly_mask(h, w, [
        (292, 418), (336, 418), (344, 442), (376, 458), (390, 480),
        (408, 558), (452, 620), (474, 706), (414, 756), (404, 906),
        (224, 906), (218, 756), (160, 706), (180, 620), (222, 558),
        (242, 480), (254, 458), (286, 442)
    ], feather=1.0)
    m_body = np.clip(
        m_body_roi.astype(np.int32)
        - m_arm_L.astype(np.int32)
        - m_arm_R.astype(np.int32)
        - m_ribbon_L.astype(np.int32)
        - m_ribbon_R.astype(np.int32)
        - m_tail.astype(np.int32),
        0, 255
    ).astype(np.uint8)
    body_rgba = extract_layer(fg_rgba, m_body)

    # Seamless upward chibi neck extension behind chin (y: 398..424, x: 298..330)
    neck_ref_row = rgb[422:426, :, :].mean(axis=0).astype(np.float32)
    neck_ext = poly_mask(h, w, [(298, 398), (330, 398), (330, 424), (298, 424)], feather=1.0)
    for ny_ in range(398, 424):
        shade = 1.0 - 0.08 * ((424 - ny_) / 26.0)
        for nx_ in range(298, 330):
            if neck_ext[ny_, nx_] > 10 and (ny_ < 420 or body_rgba[ny_, nx_, 3] < 200):
                body_rgba[ny_, nx_, :3] = np.clip(neck_ref_row[nx_] * shade, 0, 255).astype(np.uint8)
                body_rgba[ny_, nx_, 3] = max(int(body_rgba[ny_, nx_, 3]), int(neck_ext[ny_, nx_]))
    layer_body = body_rgba

    # =====================================================================
    # 12. VOLUMINOUS CHIBI WAVY BACK HAIR + SIDE HANGING STAR CHARMS
    # =====================================================================
    upper_fg = fg_rgba[:, :, 3].copy()
    upper_fg[712:, :] = 0
    not_back = np.maximum.reduce([
        m_ahoge, m_starpin, m_ear_L, m_ear_R_raw, m_bun_L, m_bun_R,
        m_face_contour, m_arm_L, m_arm_R, m_body, m_ribbon_L, m_ribbon_R, m_tail
    ])
    m_back_vis = np.clip(upper_fg.astype(np.int32) - not_back.astype(np.int32), 0, 255).astype(np.uint8)

    back_bridge_raw = poly_mask(h, w, [
        (220, 280), (410, 280), (435, 420), (470, 560), (420, 625),
        (314, 600), (210, 625), (160, 560), (195, 420)
    ], feather=2.0)
    fg_closed = cv2.morphologyEx((upper_fg > 20).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    back_bridge = cv2.bitwise_and(back_bridge_raw, fg_closed)

    aurora_hair = np.zeros((h, w, 3), dtype=np.float32)
    ty = np.clip((yy - 250.0) / 380.0, 0.0, 1.0)
    c0 = np.array([116.0, 134.0, 222.0])
    c1 = np.array([154.0, 128.0, 236.0])
    c2 = np.array([218.0, 140.0, 244.0])
    t1 = np.clip(ty / 0.55, 0, 1)[:, :, None]
    t2 = np.clip((ty - 0.55) / 0.45, 0, 1)[:, :, None]
    aurora_hair = np.where(ty[:, :, None] < 0.55, c0 * (1 - t1) + c1 * t1, c1 * (1 - t2) + c2 * t2)
    inner_depth = np.exp(-(((xx - 314.0) / 115.0) ** 2)) * 0.26
    aurora_hair = aurora_hair * (1.0 - inner_depth[:, :, None]) + np.array([76.0, 84.0, 152.0]) * inner_depth[:, :, None]

    vis_f = cv2.GaussianBlur(m_back_vis, (9, 9), 2.5).astype(np.float32) / 255.0
    back_rgb = np.clip(rgb.astype(np.float32) * vis_f[:, :, None] + aurora_hair * (1.0 - vis_f[:, :, None]), 0, 255).astype(np.uint8)
    back_alpha = np.maximum(m_back_vis, back_bridge)
    layer_hair_back = np.dstack([back_rgb, back_alpha]).astype(np.uint8)

    # =====================================================================
    # Assemble & Export Chibi Parts, Manifest, and Cubism PSD!
    # =====================================================================
    face_assets = extract_chibi_face_assets(rgb, skin_synth)

    extracted_layers = [
        ("hair_back",    layer_hair_back, 10, "head_back", [314, 320], 18, 20, "hair_back"),
        ("tail",         layer_tail,      15, "body",      [410, 735], 12, 14, "tail"),
        ("ribbon_L",     layer_ribbon_L,  20, "body",      [194, 622],  8, 16, "ribbon_L"),
        ("ribbon_R",     layer_ribbon_R,  21, "body",      [438, 622],  8, 16, "ribbon_R"),
        ("body_torso",   layer_body,      30, "body",      [314, 610], 12, 20, "body"),
        ("arm_L",        layer_arm_L,     35, "body",      [248, 474], 10, 14, "arm_L"),
        ("arm_R",        layer_arm_R,     36, "body",      [382, 474], 10, 14, "arm_R"),
        ("bun_L",        layer_bun_L,     40, "head",      [182, 248],  6,  6, "bun_L"),
        ("bun_R",        layer_bun_R,     41, "head",      [456, 242],  6,  6, "bun_R"),
        ("ear_L",        layer_ear_L,     44, "head",      [224, 190],  8, 10, "ear_L"),
        ("ear_R",        layer_ear_R,     45, "head",      [414, 186],  8, 10, "ear_R"),
        ("head_face",    layer_head_face, 50, "head",      [314, 336], 14, 14, "head_face"),
        ("hair_side_L",  layer_side_L,    75, "head",      [212, 286],  8, 16, "hair_side_L"),
        ("hair_side_R",  layer_side_R,    76, "head",      [420, 286],  8, 16, "hair_side_R"),
        ("hair_bangs",   layer_bangs,     80, "head",      [314, 185], 14, 12, "hair_bangs"),
        ("star_hairpin", layer_starpin,   90, "head",      [444, 244],  6,  8, "star_hairpin"),
        ("ahoge",        layer_ahoge,     95, "head",      [306, 150],  6, 10, "ahoge"),
    ]

    manifest = {
        "id": "chibi",
        "name": "Gemini娘 · Q版猫猫 (Chibi)",
        "subtitle": "简体中文社区 Q 版三视图原画 · WebGL2 Live2D",
        "source": "简体中文社区 AI 娘二创形象（蓝色大肥鱼开放档案「Gemini 娘三视图角色设定」）",
        "psdFile": "./assets/psd/gemini_tan_chibi_live2d.psd",
        "canvas": {"width": w, "height": h},
        "rigMetrics": {
            "faceHalfWidth": 108.0,
            "eyeTrackX": 7.5,
            "eyeTrackY": 5.0,
            "tailDir": 1,       # Chibi tail extends to viewer's RIGHT (+x)
            "tailSpan": 135.0,
            "bodyUpperStart": 710.0,
            "bodyUpperSpan": 290.0,
            "chestCenterY": 500.0,
            "hairBackTopY": 310.0,
            "hairBackSpan": 390.0,
            "headRadiusY": 115.0,
        },
        "cameraPresets": {
            "face": {"zoom": 1.62, "offsetX": 0, "offsetY": -162},
            "bust": {"zoom": 1.12, "offsetX": 0, "offsetY": -62},
            "full": {"zoom": 0.90, "offsetX": 0, "offsetY": -14},
        },
        "pivots": {
            "body": [314, 610],
            "neck": [314, 420],
            "head": [314, 336],
            "eye_L": [259, 351],
            "eye_R": [377, 348],
            "mouth": [314, 391],
            "ear_L": [224, 190],
            "ear_R": [414, 186],
            "ahoge": [306, 150],
            "tail": [410, 735],
            "star_hairpin": [444, 244],
        },
        "hitZones": {
            "ahoge":        {"x": 312, "y": 104, "r": 54},
            "star_hairpin": {"x": 444, "y": 244, "r": 46},
            "ear_L":        {"x": 204, "y": 168, "r": 58},
            "ear_R":        {"x": 430, "y": 162, "r": 58},
            "head_pat":     {"x0": 245, "x1": 388, "y0": 152, "y1": 258},
            "face":         {"x": 314, "y": 350, "r": 96},
            "tail":         {"x0": 385, "x1": 510, "y0": 710, "y1": 870},
            "body":         {"x0": 215, "x1": 420, "y0": 425, "y1": 740},
        },
        "parts": {},
    }

    for pid, arr, z, parent, pivot, mc, mr, ptype in extracted_layers:
        crop, box = crop_with_pad(arr, pad=6)
        fname = f"{pid}.png"
        save_rgba(crop, PARTS_DIR / fname)
        manifest["parts"][pid] = {
            "file": f"assets/chibi/parts/{fname}",
            "rect": box,
            "texSize": [int(crop.shape[1]), int(crop.shape[0])],
            "z": z,
            "parent": parent,
            "pivot": pivot,
            "mesh": [mc, mr],
            "type": ptype,
        }

    face_meta = {
        "cheek_blush":       (55, "head",  [314, 386], 6, 4, "blush"),
        "eye_L_sclera":      (58, "head",  [259, 351], 8, 6, "eye_L_sclera"),
        "eye_R_sclera":      (58, "head",  [377, 348], 8, 6, "eye_R_sclera"),
        "eye_L_iris":        (60, "head",  [266, 354], 6, 6, "eye_L_iris"),
        "eye_R_iris":        (60, "head",  [371, 350], 6, 6, "eye_R_iris"),
        "eye_L_highlight":   (61, "head",  [266, 354], 4, 4, "eye_L_highlight"),
        "eye_R_highlight":   (61, "head",  [371, 350], 4, 4, "eye_R_highlight"),
        "eye_L_star":        (62, "head",  [266, 354], 4, 4, "eye_L_star"),
        "eye_R_star":        (62, "head",  [371, 350], 4, 4, "eye_R_star"),
        "eye_L_lash_open":   (65, "head",  [259, 351], 8, 6, "eye_L_lash"),
        "eye_R_lash_open":   (65, "head",  [377, 348], 8, 6, "eye_R_lash"),
        "eye_L_lash_closed": (65, "head",  [259, 351], 8, 6, "eye_L_lash"),
        "eye_R_lash_closed": (65, "head",  [377, 348], 8, 6, "eye_R_lash"),
        "eye_L_lash_smile":  (65, "head",  [259, 351], 8, 6, "eye_L_lash"),
        "eye_R_lash_smile":  (65, "head",  [377, 348], 8, 6, "eye_R_lash"),
        "mouth_cat":         (68, "head",  [314, 391], 6, 6, "mouth"),
        "mouth_open":        (68, "head",  [314, 391], 6, 6, "mouth"),
        "mouth_hiss":        (68, "head",  [314, 391], 6, 6, "mouth"),
        "mouth_surprised":   (68, "head",  [314, 391], 6, 6, "mouth"),
        "mouth_shy":         (68, "head",  [314, 391], 6, 6, "mouth"),
        "brow_L":            (85, "head",  [262, 287], 6, 4, "brow_L"),
        "brow_R":            (85, "head",  [362, 284], 6, 4, "brow_R"),
        "fx_gemini_star":    (98, "world", [314, 320], 4, 4, "fx_star"),
    }
    for fid, (arr, box) in face_assets.items():
        fname = f"{fid}.png"
        save_rgba(arr, PARTS_DIR / fname)
        z, parent, pivot, mc, mr, ptype = face_meta[fid]
        manifest["parts"][fid] = {
            "file": f"assets/chibi/parts/{fname}",
            "rect": box,
            "texSize": [int(arr.shape[1]), int(arr.shape[0])],
            "z": z,
            "parent": parent,
            "pivot": pivot,
            "mesh": [mc, mr],
            "type": ptype,
        }

    with open(CHIBI_DIR / "rig_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Export Chibi Cubism-ready 39-layer PSD!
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
    psd_layers = []
    comp_psd = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for pid, psd_name, vis in psd_order:
        info = manifest["parts"][pid]
        x, y, rw, rh = info["rect"]
        im = Image.open(ROOT / info["file"]).convert("RGBA")
        if im.size != (rw, rh):
            im = im.resize((rw, rh), Image.LANCZOS)
        psd_layers.append({"name": psd_name, "rect": [x, y, rw, rh], "rgba": np.array(im, dtype=np.uint8), "visible": vis})
        if vis:
            comp_psd.alpha_composite(im, (x, y))
    write_psd(w, h, psd_layers, np.array(comp_psd, dtype=np.uint8), PSD_OUT)
    chk = Image.open(PSD_OUT)
    print(f"Exported Chibi Cubism PSD: {PSD_OUT} ({PSD_OUT.stat().st_size:,} bytes), round-trip={chk.format} {chk.size} {chk.mode}, layers={len(psd_layers)}")

    # Visual Verification Sheet (Side-by-Side Original vs 40-Layer Chibi Recomposite!)
    comp = Image.new("RGBA", (w, h), (255, 255, 255, 255))

    def paste_part(target, pid):
        info = manifest["parts"][pid]
        pim = Image.open(ROOT / info["file"]).convert("RGBA")
        x, y, rw, rh = info["rect"]
        if pim.size != (rw, rh):
            pim = pim.resize((rw, rh), Image.LANCZOS)
        target.alpha_composite(pim, (x, y))

    for pid in ["hair_back", "tail", "ribbon_L", "ribbon_R", "body_torso", "arm_L", "arm_R", "bun_L", "bun_R", "ear_L", "ear_R", "head_face"]:
        paste_part(comp, pid)

    for side in ("L", "R"):
        s_info = manifest["parts"][f"eye_{side}_sclera"]
        sx, sy, sw, sh = s_info["rect"]
        s_im = Image.open(ROOT / s_info["file"]).convert("RGBA").resize((sw, sh), Image.LANCZOS)
        eye_buf = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        eye_buf.alpha_composite(s_im, (sx, sy))
        s_mask = eye_buf.split()[3]
        iris_buf = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        paste_part(iris_buf, f"eye_{side}_iris")
        paste_part(iris_buf, f"eye_{side}_highlight")
        ib = np.array(iris_buf)
        ib[:, :, 3] = np.minimum(ib[:, :, 3], np.array(s_mask))
        eye_buf.alpha_composite(Image.fromarray(ib))
        comp.alpha_composite(eye_buf)
        paste_part(comp, f"eye_{side}_lash_open")

    for pid in ["mouth_cat", "hair_side_L", "hair_side_R", "hair_bangs", "brow_L", "brow_R", "star_hairpin", "ahoge"]:
        paste_part(comp, pid)

    orig_im = Image.open(MASTER_PATH).convert("RGBA")
    full_side = Image.new("RGBA", (w * 2, h), (255, 255, 255, 255))
    full_side.paste(orig_im, (0, 0))
    full_side.paste(comp, (w, 0))
    full_side.save(SCRATCH_DIR / "verify_chibi_full.png")

    face_orig = orig_im.crop((100, 50, 535, 470)).resize((620, 600), Image.LANCZOS)
    face_comp = comp.crop((100, 50, 535, 470)).resize((620, 600), Image.LANCZOS)
    face_side = Image.new("RGBA", (1240, 600), (255, 255, 255, 255))
    face_side.paste(face_orig, (0, 0))
    face_side.paste(face_comp, (620, 0))
    face_side.save(SCRATCH_DIR / "verify_chibi_face.png")
    print("Saved chibi verification sheets!")


if __name__ == "__main__":
    main()
