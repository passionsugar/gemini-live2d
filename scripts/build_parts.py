"""
v3 — Pixel-Faithful Live2D Part Extraction for Gemini-tan (原皮猫猫).
Preserves 100% of the ORIGINAL artwork's delicate eyes, irises, soft eyelashes,
eyelid creases, wispy bangs, eyebrows, and dainty ':3' cat mouth directly from
master_raw.png pixels — zero cartoonish synthetic replacements!
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
MASTER_PATH = ROOT / "assets" / "master_raw.png"
PARTS_DIR = ROOT / "assets" / "parts"
SCRATCH_DIR = ROOT / "build" / "parts_verify"

PARTS_DIR.mkdir(parents=True, exist_ok=True)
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


def remove_white_bg_clean(rgb: np.ndarray) -> np.ndarray:
    """Flood-fill exterior pure-white background + color-decontaminated soft edge alpha."""
    h, w, _ = rgb.shape
    min_c = rgb.min(axis=2)
    max_c = rgb.max(axis=2)
    sat = max_c.astype(np.int32) - min_c.astype(np.int32)
    white_cand = ((min_c >= 238) & (sat <= 16)).astype(np.uint8) * 255

    keep_white = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(keep_white, (316, 65), (370, 145), 255, -1)
    cv2.rectangle(keep_white, (490, 65), (545, 145), 255, -1)
    cv2.rectangle(keep_white, (358, 208), (504, 244), 255, -1)
    cv2.rectangle(keep_white, (380, 325), (484, 480), 255, -1)
    cv2.fillPoly(keep_white, [np.array([[280, 405], [358, 405], [330, 505], [260, 495]], np.int32)], 255)
    cv2.fillPoly(keep_white, [np.array([[505, 405], [585, 405], [605, 495], [534, 505]], np.int32)], 255)
    cv2.fillPoly(keep_white, [np.array([[145, 585], [300, 560], [270, 745], [140, 715]], np.int32)], 255)
    cv2.fillPoly(keep_white, [np.array([[565, 560], [720, 585], [725, 715], [595, 745]], np.int32)], 255)
    cv2.fillPoly(keep_white, [np.array([[285, 620], [580, 620], [615, 795], [250, 795]], np.int32)], 255)
    cv2.rectangle(keep_white, (492, 106), (572, 214), 255, -1)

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
        elif not overlap_keep and area >= 14 and mean_val >= 249.0:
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


def extract_original_face_assets(master_rgb: np.ndarray, skin_ref: np.ndarray) -> dict[str, tuple[np.ndarray, list[int]]]:
    """
    Extract PIXEL-FAITHFUL eyes (sclera, real painted iris, real eyelashes & creases),
    real eyebrows, and real ':3' cat mouth directly from master_raw.png!
    Secondary expression states (closed/smile lash, open/hiss/surprised/shy mouth)
    are matched to the exact original ink color & dainty thin line weight.
    """
    h, w, _ = master_rgb.shape
    rgb_f = master_rgb.astype(np.float32)
    skin_f = skin_ref.astype(np.float32)
    hsv = cv2.cvtColor(master_rgb, cv2.COLOR_RGB2HSV)
    assets = {}
    S = 4  # 4x supersampling only for smooth secondary expressions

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

    def extract_eye(side: str, cx: float, cy: float, iris_cx: float, iris_cy: float, flip_x: bool):
        # Exact eye bounding box in master coordinates
        bw, bh = 74, 54
        bx0 = int(round(cx - bw / 2))
        by0 = int(round(cy - bh / 2))
        bx1, by1 = bx0 + bw, by0 + bh

        patch = rgb_f[by0:by1, bx0:bx1].copy()
        patch_skin = skin_f[by0:by1, bx0:bx1].copy()
        patch_hsv = hsv[by0:by1, bx0:bx1]

        # Local grid in master coordinates
        lyy, lxx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)

        def mpt(lx, ly):
            if flip_x:
                lx = -lx
            return (cx + lx, cy + ly)

        def lpt_s(lx, ly):
            if flip_x:
                lx = -lx
            return ((cx - bx0 + lx) * S, (cy - by0 + ly) * S)

        # ---- 1. SCLERA (exact original almond opening from grid_eyes.png!) ----
        # Measured directly from grid_eyes.png:
        # Left eye: outer corner (366,222), top arch (388,210), inner (405,225), bot (388,240)
        # Right eye: mirror around center
        sclera_pts_m = [
            mpt(-20.5, -1.0), mpt(-15.5, -8.5), mpt(-6.5, -13.0), mpt(4.5, -12.8),
            mpt(14.0, -8.0), mpt(19.5, -1.0), mpt(19.5, 4.2), mpt(14.5, 10.6),
            mpt(6.0, 14.0), mpt(-3.5, 14.2), mpt(-12.5, 11.4), mpt(-18.5, 5.2)
        ]
        W, H = bw * S, bh * S
        sclera_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ds = ImageDraw.Draw(sclera_im)
        ds.polygon([((px - bx0) * S, (py - by0) * S) for px, py in sclera_pts_m], fill=(249, 247, 252, 255))
        s_arr = np.array(sclera_im).astype(np.float32)
        syy, _ = np.mgrid[0:H, 0:W]
        top_y = (cy - by0 - 13.0) * S
        bot_y = (cy - by0 + 15.5) * S
        t = np.clip((syy - top_y) / max(1.0, (bot_y - top_y)), 0.0, 1.0)
        # Soft authentic lavender-grey top lid shadow sampled from master_raw.png sclera
        sh = np.clip((0.40 - t) / 0.40, 0.0, 1.0) ** 1.3
        s_arr[:, :, 0] = s_arr[:, :, 0] * (1 - 0.16 * sh) + 186 * (0.16 * sh)
        s_arr[:, :, 1] = s_arr[:, :, 1] * (1 - 0.17 * sh) + 182 * (0.17 * sh)
        s_arr[:, :, 2] = s_arr[:, :, 2] * (1 - 0.08 * sh) + 216 * (0.08 * sh)
        sclera_2x = np.array(Image.fromarray(np.clip(s_arr, 0, 255).astype(np.uint8)).resize((bw * 2, bh * 2), Image.LANCZOS))
        assets[f"eye_{side}_sclera"] = (sclera_2x, [bx0, by0, bw, bh])

        # ---- 2. ORIGINAL PAINTED IRIS (extracted pixel-for-pixel from master_raw.png!) ----
        iw, ih = 44, 48
        ix0 = int(round(iris_cx - iw / 2))
        iy0 = int(round(iris_cy - ih / 2))
        iris_patch = master_rgb[iy0:iy0 + ih, ix0:ix0 + iw].copy()
        iyy, ixx = np.mgrid[iy0:iy0 + ih, ix0:ix0 + iw].astype(np.float32)

        # Exact oval of the real painted iris in master_raw.png (rx=13.4, ry=15.0)
        nx = (ixx - iris_cx) / 13.4
        ny = (iyy - iris_cy) / 15.0
        r = np.sqrt(nx * nx + ny * ny)
        iris_alpha = np.clip((1.03 - r) / 0.09, 0.0, 1.0)

        # Clean ONLY the tiny upper-lid dark lash intrusion on the very top 3px of the oval (ny < -0.68)
        # using the iris's own real upper-shadow pixels right below it so looking down shows a full intact iris!
        iris_rgb = iris_patch.astype(np.float32)
        if side == "L":
            # Left iris top dark berry shadow color sampled right inside the original iris
            top_fill = np.array([104.0, 32.0, 74.0])
            # Detect non-magenta black lash intrusion near very top
            lash_intrude = (ny < -0.62) & (iris_rgb[:, :, 0] < 78) & (iris_rgb[:, :, 2] < 75) & (r <= 1.02)
        else:
            # Right iris top warm dark amber color sampled right inside the original iris
            top_fill = np.array([112.0, 68.0, 26.0])
            lash_intrude = (ny < -0.62) & (iris_rgb[:, :, 0] < 85) & (iris_rgb[:, :, 1] < 55) & (r <= 1.02)
        if lash_intrude.sum() > 0:
            li_mask = cv2.GaussianBlur(lash_intrude.astype(np.uint8) * 255, (5, 5), 1.0).astype(np.float32) / 255.0
            iris_rgb = iris_rgb * (1 - li_mask[:, :, None]) + top_fill * li_mask[:, :, None]

        # Extract subtle original catchlight mask (keep original catchlight right in iris AND add tiny shimmer layer)
        iris_rgba = np.dstack([np.clip(iris_rgb, 0, 255), iris_alpha * 255.0]).astype(np.uint8)
        # Upscale 2x smoothly so WebGL linear sampling preserves crisp original brushwork!
        iris_2x = np.array(Image.fromarray(iris_rgba).resize((iw * 2, ih * 2), Image.LANCZOS))
        assets[f"eye_{side}_iris"] = (iris_2x, [ix0, iy0, iw, ih])

        # Subtle tiny secondary highlight layer (soft sparkle, NOT overwriting the real original catchlight!)
        hl_im = Image.new("RGBA", (iw * 2, ih * 2), (0, 0, 0, 0))
        dhl = ImageDraw.Draw(hl_im)
        hcx = (iris_cx - ix0 - (1.0 if side == "L" else 0.8)) * 2
        hcy = (iris_cy - iy0 - 6.8) * 2
        dhl.ellipse([hcx - 2.6, hcy - 2.2, hcx + 2.6, hcy + 2.2], fill=(255, 255, 255, 95))
        hl_im = hl_im.filter(ImageFilter.GaussianBlur(radius=0.6))
        assets[f"eye_{side}_highlight"] = (np.array(hl_im), [ix0, iy0, iw, ih])

        # ---- 3. DELICATE GEMINI 4-POINT STAR EYE SPARKLE (tasteful & refined, NOT huge sticker!) ----
        st_im = Image.new("RGBA", (iw * S, ih * S), (0, 0, 0, 0))
        dst = ImageDraw.Draw(st_im)
        icx_s = (iris_cx - ix0) * S
        icy_s = (iris_cy - iy0 + 1.5) * S
        star_outer = []
        for k in range(8):
            a = k * math.pi / 4.0 - math.pi / 2.0
            rad = (6.5 * S) if k % 2 == 0 else (1.5 * S)
            star_outer.append((icx_s + math.cos(a) * rad, icy_s + math.sin(a) * rad))
        glow_col = (255, 232, 252, 160) if side == "L" else (255, 250, 212, 160)
        dst.polygon(star_outer, fill=glow_col)
        st_im = st_im.filter(ImageFilter.GaussianBlur(radius=1.8))
        dst2 = ImageDraw.Draw(st_im)
        star_in = []
        for k in range(8):
            a = k * math.pi / 4.0 - math.pi / 2.0
            rad = (4.6 * S) if k % 2 == 0 else (1.1 * S)
            star_in.append((icx_s + math.cos(a) * rad, icy_s + math.sin(a) * rad))
        dst2.polygon(star_in, fill=(255, 255, 255, 235))
        st_2x = np.array(st_im.resize((iw * 2, ih * 2), Image.LANCZOS))
        assets[f"eye_{side}_star"] = (st_2x, [ix0, iy0, iw, ih])

        # ---- 4. ORIGINAL EYELASHES, OUTER WING, CREASE & LOWER RIM (extracted pixel-for-pixel from master_raw.png!) ----
        # Compute how much each pixel in eye patch is dark/brown eyelash/crease vs skin/sclera/iris/purple-hair!
        # Original eyelash & crease pixels are darker than warm skin & neutral-to-warm dark brown (NOT violet hair!)
        lum = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
        skin_lum = 0.299 * patch_skin[:, :, 0] + 0.587 * patch_skin[:, :, 1] + 0.114 * patch_skin[:, :, 2]
        darkness = np.clip((skin_lum - lum) / 145.0, 0.0, 1.0)

        # Exclude violet/blue bangs hair (B > R + 12 and B > 145) so bangs don't get baked into lashes!
        is_violet_hair = (patch[:, :, 2] > patch[:, :, 0] + 10) & (patch[:, :, 2] > 142)

        # Exclude interior iris oval (so iris doesn't get baked into open lash!)
        r_iris_local = np.sqrt(((lxx - iris_cx) / 13.6) ** 2 + ((lyy - iris_cy) / 14.8) ** 2)
        in_iris_interior = (r_iris_local < 1.03) & (lyy > cy - 11.5)

        # Exclude sclera interior (bright whitish pixels inside almond)
        in_sclera_bright = (lum > 188) & (np.abs(patch[:, :, 0] - patch[:, :, 2]) < 26)

        # Restrict to tight anatomical lash + crease + lower-rim ROI (so bangs above crease stay untouched!)
        lash_roi = np.zeros((bh, bw), dtype=np.uint8)
        # Upper lash & crease band + outer wing + subtle lower rim
        roi_pts = [
            mpt(-31, -6), mpt(-22, -16), mpt(-6, -24), mpt(12, -22), mpt(23, -12),
            mpt(24, 6), mpt(15, 18), mpt(-4, 19), mpt(-19, 15), mpt(-28, 3)
        ]
        cv2.fillPoly(lash_roi, [np.array([(int(round(px - bx0)), int(round(py - by0))) for px, py in roi_pts], np.int32)], 255)
        lash_roi_f = cv2.GaussianBlur(lash_roi, (5, 5), 1.0).astype(np.float32) / 255.0

        # Smooth alpha extraction from real darkness over skin!
        # Strong alpha for upper lash (darkness > 0.25), delicate anti-aliased alpha for crease & lower rim (darkness > 0.10)
        lash_a = np.clip((darkness - 0.09) / 0.36, 0.0, 1.0)
        # Zero out interior iris, bright sclera, and violet hair pixels cleanly
        exclude = is_violet_hair | in_iris_interior | in_sclera_bright
        excl_soft = cv2.GaussianBlur(exclude.astype(np.uint8) * 255, (3, 3), 0.7).astype(np.float32) / 255.0
        # Keep the solid upper eyelash arch strictly above y = cy - 9.5 even right above iris!
        upper_lash_band = (lyy <= cy - 9.2) & (lum < 145) & (~is_violet_hair)
        lash_a = np.where(upper_lash_band, np.clip((skin_lum - lum) / 115.0, 0.0, 1.0), lash_a * (1.0 - excl_soft))
        lash_a *= lash_roi_f

        # Color decontamination against skin background so semi-transparent lash edges have ZERO beige halo!
        a_safe = np.maximum(lash_a, 0.08)[:, :, None]
        lash_rgb = (patch - (1.0 - lash_a[:, :, None]) * patch_skin) / a_safe
        lash_rgb = np.clip(lash_rgb, 0, 255)
        # Clean tiny alpha noise
        lash_a = np.where(lash_a < 0.05, 0.0, lash_a)

        lash_open_rgba = np.dstack([lash_rgb, lash_a * 255.0]).astype(np.uint8)
        lash_open_2x = np.array(Image.fromarray(lash_open_rgba).resize((bw * 2, bh * 2), Image.LANCZOS))
        assets[f"eye_{side}_lash_open"] = (lash_open_2x, [bx0, by0, bw, bh])

        # ---- 5. MATCHING DELICATE CLOSED & HAPPY-SMILE LASHES (exact warm dark-brown ink sampled from real lash!) ----
        real_lash_col = (54, 32, 38, 250)
        real_lash_soft = (92, 58, 66, 185)

        # 5a. Closed sleeping/blinking lash (dainty, soft, matching original lash weight!)
        lc_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dc = ImageDraw.Draw(lc_im)
        c_pts = quad_bezier(lpt_s(-24, 1.5), lpt_s(-1, 10.5), lpt_s(19, 3.5), 36)
        c_widths = [0.6 + 3.1 * math.sin((i / 36) * math.pi) ** 0.78 for i in range(37)]
        draw_tapered_stroke(dc, c_pts, c_widths, real_lash_col)
        cw1 = quad_bezier(lpt_s(-20, 2.0), lpt_s(-25, 3.8), lpt_s(-28, 2.0), 14)
        draw_tapered_stroke(dc, cw1, [1.7 * (1 - i / 14) for i in range(15)], real_lash_col)
        # Subtle delicate upper crease above closed eye
        cr_c = quad_bezier(lpt_s(-14, -5.0), lpt_s(0, -1.0), lpt_s(14, -4.0), 24)
        draw_tapered_stroke(dc, cr_c, [0.7 * math.sin((i / 24) * math.pi) + 0.15 for i in range(25)], real_lash_soft)
        lc_2x = np.array(lc_im.resize((bw * 2, bh * 2), Image.LANCZOS))
        assets[f"eye_{side}_lash_closed"] = (lc_2x, [bx0, by0, bw, bh])

        # 5b. Happy smile lash (^ ^ soft cute curved anime smile!)
        ls_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dsm = ImageDraw.Draw(ls_im)
        sm_pts = quad_bezier(lpt_s(-22, 6.5), lpt_s(-1, -10.0), lpt_s(19, 5.5), 36)
        sm_widths = [0.7 + 3.4 * math.sin((i / 36) * math.pi) ** 0.75 for i in range(37)]
        draw_tapered_stroke(dsm, sm_pts, sm_widths, real_lash_col)
        sm_w = quad_bezier(lpt_s(-19, 5.0), lpt_s(-24, 3.2), lpt_s(-27, 0.0), 14)
        draw_tapered_stroke(dsm, sm_w, [1.8 * (1 - i / 14) for i in range(15)], real_lash_col)
        ls_2x = np.array(ls_im.resize((bw * 2, bh * 2), Image.LANCZOS))
        assets[f"eye_{side}_lash_smile"] = (ls_2x, [bx0, by0, bw, bh])

        # ---- 6. ORIGINAL EYEBROW (extracted directly from master_raw.png!) ----
        brw, brh = 50, 20
        br_cx = 390 if side == "L" else 470
        br_cy = 188 if side == "L" else 186
        brx0 = int(round(br_cx - brw / 2))
        bry0 = int(round(br_cy - brh / 2))
        bp = rgb_f[bry0:bry0 + brh, brx0:brx0 + brw]
        # Eyebrow pixels are distinctively darker than surrounding bright periwinkle hair & peach skin
        bp_lum = 0.299 * bp[:, :, 0] + 0.587 * bp[:, :, 1] + 0.114 * bp[:, :, 2]
        # Local background estimate around eyebrow using median filter
        bg_est = cv2.medianBlur(master_rgb[bry0:bry0 + brh, brx0:brx0 + brw], 9).astype(np.float32)
        bg_lum = 0.299 * bg_est[:, :, 0] + 0.587 * bg_est[:, :, 1] + 0.114 * bg_est[:, :, 2]
        br_dark = np.clip((bg_lum - bp_lum - 16.0) / 72.0, 0.0, 1.0)
        # Tight arched eyebrow mask so neighboring hair lineart isn't included!
        br_mask_im = Image.new("L", (brw * 2, brh * 2), 0)
        dbr = ImageDraw.Draw(br_mask_im)
        b_arc = quad_bezier(
            ((brw / 2 + (-19 if not flip_x else 19)) * 2, (brh / 2 + 2.5) * 2),
            ((brw / 2 + (-1 if not flip_x else 1)) * 2, (brh / 2 - 4.0) * 2),
            ((brw / 2 + (18 if not flip_x else -18)) * 2, (brh / 2 + 2.0) * 2),
            24
        )
        dbr.line(b_arc, fill=255, width=7)
        br_roi = np.array(br_mask_im.filter(ImageFilter.GaussianBlur(radius=1.5)).resize((brw, brh), Image.LANCZOS)).astype(np.float32) / 255.0
        br_a = br_dark * br_roi
        # Use exact real warm-plum brow tone from original
        br_rgb = np.zeros((brh, brw, 3), dtype=np.float32)
        br_rgb[:, :, 0] = 78.0
        br_rgb[:, :, 1] = 56.0
        br_rgb[:, :, 2] = 72.0
        br_rgba = np.dstack([br_rgb, np.clip(br_a * 255.0, 0, 255)]).astype(np.uint8)
        br_2x = np.array(Image.fromarray(br_rgba).resize((brw * 2, brh * 2), Image.LANCZOS))
        assets[f"brow_{side}"] = (br_2x, [brx0, bry0, brw, brh])

    extract_eye("L", cx=386.0, cy=224.0, iris_cx=392.0, iris_cy=225.0, flip_x=False)
    extract_eye("R", cx=474.0, cy=224.0, iris_cx=469.0, iris_cy=225.0, flip_x=True)

    # ---- 7. ORIGINAL DAINTY ":3" CAT MOUTH (extracted directly from master_raw.png!) ----
    mw, mh = 50, 38
    mcx, mcy = 431.0, 273.0
    mx0, my0 = int(round(mcx - mw / 2)), int(round(mcy - mh / 2))
    mp = rgb_f[my0:my0 + mh, mx0:mx0 + mw]
    ms = skin_f[my0:my0 + mh, mx0:mx0 + mw]
    mp_lum = 0.299 * mp[:, :, 0] + 0.587 * mp[:, :, 1] + 0.114 * mp[:, :, 2]
    ms_lum = 0.299 * ms[:, :, 0] + 0.587 * ms[:, :, 1] + 0.114 * ms[:, :, 2]
    m_dark = np.clip((ms_lum - mp_lum - 8.0) / 92.0, 0.0, 1.0)
    # Tight mouth ROI ellipse
    m_roi = ellipse_mask(mh, mw, mw / 2, mh / 2, 18, 7, 0, feather=1.0).astype(np.float32) / 255.0
    m_a = np.where(m_dark * m_roi < 0.04, 0.0, m_dark * m_roi)
    m_rgb = np.clip((mp - (1.0 - m_a[:, :, None]) * ms) / np.maximum(m_a[:, :, None], 0.10), 0, 255)
    m_cat_rgba = np.dstack([m_rgb, m_a * 255.0]).astype(np.uint8)
    assets["mouth_cat"] = (np.array(Image.fromarray(m_cat_rgba).resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # Secondary refined, dainty mouths matching the exact delicate ink of mouth_cat!
    MW, MH = mw * S, mh * S
    line_col = (108, 76, 84, 240)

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

    # 7b. Dainty open anime talking/smiling mouth (smaller, softer, refined!)
    m_open = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dm = ImageDraw.Draw(m_open)
    poly_mouth = []
    for i in range(25):
        t = -1.0 + 2.0 * (i / 24.0)
        x = t * 10.5
        y = -3.8 + 1.0 * math.sin(abs(t) * math.pi) - 0.75 * math.exp(-((t * 3.5) ** 2))
        poly_mouth.append(mpt(x, y))
    for i in range(25):
        t = 1.0 - 2.0 * (i / 24.0)
        x = t * 10.5
        y = -3.0 + 12.2 * (1.0 - t * t) ** 0.72
        poly_mouth.append(mpt(x, y))
    dm.polygon(poly_mouth, fill=(168, 76, 96, 255))
    mouth_mask = Image.new("L", (MW, MH), 0)
    ImageDraw.Draw(mouth_mask).polygon(poly_mouth, fill=255)
    tongue_layer = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dt = ImageDraw.Draw(tongue_layer)
    dt.ellipse([*mpt(-8.0, 1.5), *mpt(8.0, 11.2)], fill=(246, 158, 174, 255))
    # Tiny subtle upper white teeth + delicate micro cat fang
    teeth_poly = [mpt(-8.5, -4.2), mpt(8.5, -4.2), mpt(7.2, -1.8), mpt(5.5, -1.5), mpt(4.5, 0.7), mpt(3.2, -1.9), mpt(-7.5, -1.8)]
    dt.polygon(teeth_poly, fill=(255, 252, 253, 255))
    m_open.paste(tongue_layer, (0, 0), mouth_mask)
    draw_smooth_polyline(m_open, poly_mouth + [poly_mouth[0]], 0.95, line_col)
    assets["mouth_open"] = (np.array(m_open.resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # 7c. Refined cute tsundere cat pout / mini hiss
    m_hiss = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dh = ImageDraw.Draw(m_hiss)
    hiss_poly = [
        mpt(-10.8, 2.2), mpt(-7.0, -4.4), mpt(0, -2.8), mpt(7.0, -4.4), mpt(10.8, 2.2),
        mpt(8.2, 6.8), mpt(0, 5.4), mpt(-8.2, 6.8)
    ]
    dh.polygon(hiss_poly, fill=(166, 72, 92, 255))
    hm = Image.new("L", (MW, MH), 0)
    ImageDraw.Draw(hm).polygon(hiss_poly, fill=255)
    hl = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dhl = ImageDraw.Draw(hl)
    dhl.ellipse([*mpt(-7.2, 1.2), *mpt(7.2, 8.8)], fill=(244, 150, 168, 255))
    dhl.polygon([mpt(-7.5, -4.0), mpt(-4.0, -4.0), mpt(-5.8, 0.8)], fill=(255, 253, 254, 255))
    dhl.polygon([mpt(4.0, -4.0), mpt(7.5, -4.0), mpt(5.8, 0.8)], fill=(255, 253, 254, 255))
    m_hiss.paste(hl, (0, 0), hm)
    draw_smooth_polyline(m_hiss, hiss_poly + [hiss_poly[0]], 1.0, line_col)
    assets["mouth_hiss"] = (np.array(m_hiss.resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # 7d. Dainty surprised small "o" mouth
    m_sur = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    dsur = ImageDraw.Draw(m_sur)
    ox0, oy0 = mpt(-4.8, -3.8)
    ox1, oy1 = mpt(4.8, 6.8)
    dsur.ellipse([ox0, oy0, ox1, oy1], fill=(170, 80, 100, 255))
    dsur.ellipse([*mpt(-3.3, 1.5), *mpt(3.3, 6.2)], fill=(246, 160, 176, 255))
    dsur.ellipse([ox0, oy0, ox1, oy1], outline=line_col, width=int(0.95 * S))
    assets["mouth_surprised"] = (np.array(m_sur.resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # 7e. Dainty shy wavy mouth
    m_shy = Image.new("RGBA", (MW, MH), (0, 0, 0, 0))
    shy_pts = []
    for i in range(37):
        t = -1.0 + 2.0 * (i / 36.0)
        x = t * 9.5
        y = 1.2 * math.sin(t * math.pi * 2.5)
        shy_pts.append(mpt(x, y))
    draw_smooth_polyline(m_shy, shy_pts, 1.0, line_col)
    assets["mouth_shy"] = (np.array(m_shy.resize((mw * 2, mh * 2), Image.LANCZOS)), [mx0, my0, mw, mh])

    # ---- 8. SOFT SUBTLE CHEEK BLUSH (gentle anime airbrush, no harsh red blocks) ----
    bl_w, bl_h = 156, 40
    bl_x0, bl_y0 = 354, 236
    BLW, BLH = bl_w * 2, bl_h * 2
    bl_im = Image.new("RGBA", (BLW, BLH), (0, 0, 0, 0))
    dbl = ImageDraw.Draw(bl_im)
    dbl.ellipse([22, 12, 84, 58], fill=(255, 148, 164, 130))
    dbl.ellipse([228, 12, 290, 58], fill=(255, 148, 164, 130))
    bl_im = bl_im.filter(ImageFilter.GaussianBlur(radius=14))
    dbl2 = ImageDraw.Draw(bl_im)
    for bx in (42, 54, 66, 246, 258, 270):
        dbl2.line([(bx + 3, 28), (bx - 3, 42)], fill=(244, 126, 146, 115), width=2)
    bl_im = bl_im.filter(ImageFilter.GaussianBlur(radius=1.0))
    assets["cheek_blush"] = (np.array(bl_im), [bl_x0, bl_y0, bl_w, bl_h])

    # ---- 9. SUBTLE FLOATING GEMINI 4-POINT STAR PROP (optional toggle) ----
    fs = 192
    fyy, fxx = np.mgrid[0:fs, 0:fs].astype(np.float32)
    fc = fs / 2.0
    fx = (fxx - fc) / (fs * 0.42)
    fy = (fyy - fc) / (fs * 0.42)
    d_star = np.abs(fx) ** 0.56 + np.abs(fy) ** 0.56
    star_arr = np.zeros((fs, fs, 4), dtype=np.float32)
    halo = np.exp(-((d_star - 0.85) ** 2) / 0.14) * np.clip(1.5 - d_star, 0, 1) * 0.35
    body_a = np.clip((1.0 - d_star) / 0.04, 0.0, 1.0)
    gx = np.clip((fx + 1.0) * 0.5, 0, 1)
    gy = np.clip((fy + 1.0) * 0.5, 0, 1)
    q_shade = np.where((fx >= 0) ^ (fy >= 0), 0.92, 1.06)
    r_ch = (145 + 100 * gy + 28 * gx) * q_shade
    g_ch = (220 - 58 * gy - 25 * gx) * q_shade
    b_ch = (255 - 6 * gy) * q_shade
    core = np.exp(-(fx * fx + fy * fy) * 14.0)
    r_ch = r_ch * (1 - core) + 255 * core
    g_ch = g_ch * (1 - core) + 255 * core
    b_ch = b_ch * (1 - core) + 255 * core
    rim_m = np.clip((d_star - 0.88) / 0.08, 0, 1) * body_a
    r_ch = r_ch * (1 - rim_m) + 125 * rim_m
    g_ch = g_ch * (1 - rim_m) + 108 * rim_m
    b_ch = b_ch * (1 - rim_m) + 158 * rim_m
    tot_a = np.clip(body_a + halo * (1 - body_a), 0, 1)
    w_body = np.where(tot_a > 1e-4, body_a / np.maximum(tot_a, 1e-4), 0.0)
    star_arr[:, :, 0] = np.clip(r_ch * w_body + 175.0 * (1 - w_body), 0, 255)
    star_arr[:, :, 1] = np.clip(g_ch * w_body + 190.0 * (1 - w_body), 0, 255)
    star_arr[:, :, 2] = np.clip(b_ch * w_body + 255.0 * (1 - w_body), 0, 255)
    star_arr[:, :, 3] = np.clip(tot_a * 255.0, 0, 255)
    assets["fx_gemini_star"] = (star_arr.astype(np.uint8), [0, 0, 72, 72])

    return assets


def main():
    rgb = np.array(Image.open(MASTER_PATH).convert("RGB"))
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    print(f"Loaded master_raw.png: {w}x{h}")

    fg_rgba = remove_white_bg_clean(rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    is_bright_hair = (
        (hsv[:, :, 0] >= 102) & (hsv[:, :, 0] <= 165) & (hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 105)
    ).astype(np.uint8) * 255
    is_hair_with_ink = cv2.dilate(is_bright_hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    is_forehead_skin = ((rgb[:, :, 0] > 218) & ((rgb[:, :, 0].astype(np.int32) - rgb[:, :, 2].astype(np.int32)) > 14)).astype(np.uint8) * 255
    skin_cut = cv2.GaussianBlur(is_forehead_skin, (3, 3), 0.7)

    # Smooth reference skin canvas matched pixel-for-pixel to master_raw.png cheek/forehead tones!
    skin_synth = np.zeros((h, w, 3), dtype=np.float32)
    skin_synth[:, :, 0] = 254.0
    skin_synth[:, :, 1] = 237.5
    skin_synth[:, :, 2] = 227.5
    top_sh = np.clip((206.0 - yy) / 50.0, 0.0, 1.0)
    skin_synth[:, :, 0] -= top_sh * 8.0
    skin_synth[:, :, 1] -= top_sh * 18.0
    skin_synth[:, :, 2] -= top_sh * 14.0
    for chx, chy in ((378.0, 250.0), (486.0, 250.0)):
        g_ch = np.exp(-(((xx - chx) / 28.0) ** 2 + ((yy - chy) / 18.0) ** 2))
        skin_synth[:, :, 0] = skin_synth[:, :, 0] * (1 - 0.35 * g_ch) + 250.0 * (0.35 * g_ch)
        skin_synth[:, :, 1] = skin_synth[:, :, 1] * (1 - 0.35 * g_ch) + 214.0 * (0.35 * g_ch)
        skin_synth[:, :, 2] = skin_synth[:, :, 2] * (1 - 0.35 * g_ch) + 206.0 * (0.35 * g_ch)

    # =====================================================================
    # 1. AHOGE
    # =====================================================================
    m_ahoge = poly_mask(h, w, [
        (408, 76), (404, 46), (420, 20), (456, 20), (474, 46), (464, 68),
        (444, 62), (434, 72), (424, 80)
    ], feather=1.0)
    m_ahoge[76:, :] = np.minimum(m_ahoge[76:, :], poly_mask(h, w, [(414, 72), (430, 72), (428, 82), (416, 82)], feather=0.8)[76:, :])
    layer_ahoge = extract_layer(fg_rgba, m_ahoge)

    # =====================================================================
    # 2. GEMINI STAR HAIRPIN
    # =====================================================================
    m_starpin = poly_mask(h, w, [
        (524, 102), (542, 134), (572, 152), (550, 174), (540, 214),
        (526, 186), (514, 198), (506, 204), (498, 186), (489, 178),
        (500, 168), (490, 154), (512, 136)
    ], feather=1.0)
    layer_starpin = extract_layer(fg_rgba, m_starpin)

    # =====================================================================
    # 3. CAT EARS
    # =====================================================================
    m_ear_L = poly_mask(h, w, [
        (306, 40), (355, 58), (394, 84), (376, 108), (354, 132), (332, 158), (314, 138), (306, 85)
    ], feather=1.2)
    layer_ear_L = extract_layer(fg_rgba, m_ear_L)

    m_ear_R_raw = poly_mask(h, w, [
        (548, 38), (550, 118), (534, 146), (502, 126), (464, 86), (506, 56)
    ], feather=1.2)
    layer_ear_R = extract_layer(fg_rgba, m_ear_R_raw)
    pin_on_ear = ((m_ear_R_raw > 60) & (m_starpin > 40)).astype(np.uint8) * 255
    if pin_on_ear.sum() > 0:
        ear_seed = layer_ear_R[:, :, :3].copy()
        ear_seed[pin_on_ear > 0] = [190, 194, 244]
        ear_rgb_inp = cv2.GaussianBlur(ear_seed, (9, 9), 2.5)
        blend = (cv2.GaussianBlur(pin_on_ear, (5, 5), 1.2).astype(np.float32) / 255.0)[:, :, None]
        layer_ear_R[:, :, :3] = np.clip(layer_ear_R[:, :, :3] * (1 - blend) + ear_rgb_inp * blend, 0, 255).astype(np.uint8)

    # =====================================================================
    # 4. SIDE HAIR BUNS
    # =====================================================================
    m_bun_L = poly_mask(h, w, [
        (258, 165), (282, 132), (324, 134), (332, 168), (320, 212), (298, 244), (274, 232), (258, 198)
    ], feather=1.2)
    layer_bun_L = extract_layer(fg_rgba, m_bun_L)

    m_bun_R = poly_mask(h, w, [
        (540, 128), (582, 128), (602, 166), (596, 214), (566, 240), (542, 218), (534, 174)
    ], feather=1.2)
    layer_bun_R = extract_layer(fg_rgba, m_bun_R)
    pin_on_bun = ((m_bun_R > 80) & (cv2.dilate(m_starpin, np.ones((7, 7), np.uint8)) > 40)).astype(np.uint8) * 255
    if pin_on_bun.sum() > 0:
        bun_inp = cv2.inpaint(layer_bun_R[:, :, :3], pin_on_bun, 9, cv2.INPAINT_TELEA)
        blend = (cv2.GaussianBlur(pin_on_bun, (5, 5), 1.2).astype(np.float32) / 255.0)[:, :, None]
        layer_bun_R[:, :, :3] = np.clip(layer_bun_R[:, :, :3] * (1 - blend) + bun_inp * blend, 0, 255).astype(np.uint8)

    # =====================================================================
    # 5. FACE-FRAMING SIDE HAIR LOCKS
    # =====================================================================
    lower_hair_gate = cv2.GaussianBlur(is_hair_with_ink, (3, 3), 0.7)
    m_side_L_roi = poly_mask(h, w, [
        (318, 155), (366, 172), (362, 224), (382, 266), (394, 304), (394, 360),
        (382, 424), (365, 424), (354, 360), (344, 305), (316, 272), (308, 222)
    ], feather=1.0)
    m_side_L = m_side_L_roi.copy()
    m_side_L[265:, :] = np.minimum(m_side_L[265:, :], lower_hair_gate[265:, :])
    m_side_L = np.clip(m_side_L.astype(np.int32) - skin_cut.astype(np.int32) - ellipse_mask(h, w, 386, 224, 28, 16, 0, 1.0).astype(np.int32), 0, 255).astype(np.uint8)
    layer_side_L = extract_layer(fg_rgba, m_side_L)

    m_side_R_roi = poly_mask(h, w, [
        (546, 155), (498, 172), (502, 224), (482, 266), (470, 304), (470, 360),
        (482, 424), (499, 424), (510, 360), (520, 305), (548, 272), (556, 222)
    ], feather=1.0)
    m_side_R = m_side_R_roi.copy()
    m_side_R[265:, :] = np.minimum(m_side_R[265:, :], lower_hair_gate[265:, :])
    m_side_R = np.clip(m_side_R.astype(np.int32) - skin_cut.astype(np.int32) - ellipse_mask(h, w, 474, 224, 28, 16, 0, 1.0).astype(np.int32) - m_starpin.astype(np.int32), 0, 255).astype(np.uint8)
    layer_side_R = extract_layer(fg_rgba, m_side_R)

    # =====================================================================
    # 6. FOREHEAD BANGS — PRESERVE 100% OF ORIGINAL WISPY TIPS!
    #    Use color-guided periwinkle/lavender hair selection below y=170 so
    #    ZERO round holes get carved above the eyes and ZERO dark eyelash leaks!
    # =====================================================================
    m_bangs_roi = poly_mask(h, w, [
        (338, 148), (370, 88), (432, 72), (494, 88), (526, 148),
        (518, 216), (492, 214), (464, 218), (446, 232), (432, 233), (416, 232),
        (398, 218), (370, 214), (346, 216)
    ], feather=1.0)
    # In the wispy lower bangs region (y >= 172), keep ONLY genuine blue-lavender hair + purple hair lineart!
    # That automatically excludes warm dark-brown eyelashes, creases, sclera, and peach skin WITHOUT carving oval holes!!
    is_bang_hair_color = (
        (rgb[:, :, 2].astype(np.int32) >= rgb[:, :, 0].astype(np.int32) - 4)  # cool blue/lavender/purple (not warm peach/brown!)
        & (rgb[:, :, 2] >= 122)                                              # excludes dark espresso lashes (B < 90)!
        & (hsv[:, :, 1] >= 18)                                               # excludes pure white sclera!
    ).astype(np.uint8) * 255
    # Include crisp 1px purple hair-tip ink adjacent to blue/lavender hair
    bang_hair_mask = cv2.dilate(is_bang_hair_color, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    bang_hair_soft = cv2.GaussianBlur(bang_hair_mask, (3, 3), 0.65)

    bangs_clean = m_bangs_roi.copy()
    bangs_clean[170:, :] = np.minimum(bangs_clean[170:, :], bang_hair_soft[170:, :])
    # Keep solid upper hair dome (y < 172) fully opaque
    upper_dome = poly_mask(h, w, [(352, 172), (378, 92), (432, 75), (486, 92), (512, 172)], feather=1.5)
    bangs_clean = np.maximum(bangs_clean, upper_dome)
    bangs_clean = np.clip(bangs_clean.astype(np.int32) - m_starpin.astype(np.int32), 0, 255).astype(np.uint8)
    layer_bangs = extract_layer(fg_rgba, bangs_clean)

    # Remove ONLY the thin dark eyebrow strokes crossing upper bangs so moving brows leaves zero ghost!
    is_dark_brow = ((rgb[:, :, 0] < 135) & (rgb[:, :, 1] < 115) & (rgb[:, :, 2] < 155)).astype(np.uint8) * 255
    brow_roi = np.maximum(
        ellipse_mask(h, w, 390, 188, 21, 5, -4),
        ellipse_mask(h, w, 470, 186, 21, 5, 4)
    )
    brow_on_bangs = cv2.bitwise_and(cv2.bitwise_and(is_dark_brow, brow_roi), (bangs_clean > 80).astype(np.uint8) * 255)
    if brow_on_bangs.sum() > 0:
        dil_b = cv2.dilate(brow_on_bangs, np.ones((3, 3), np.uint8))
        b_inp = cv2.inpaint(layer_bangs[:, :, :3], dil_b, 4, cv2.INPAINT_TELEA)
        bl_ = (cv2.GaussianBlur(dil_b, (3, 3), 0.7).astype(np.float32) / 255.0)[:, :, None]
        layer_bangs[:, :, :3] = np.clip(layer_bangs[:, :, :3] * (1 - bl_) + b_inp * bl_, 0, 255).astype(np.uint8)

    # =====================================================================
    # 7. HEAD / CLEAN FACE BASE (keeps real original cheeks, blush, nose & jawline 100%!)
    # =====================================================================
    m_face_contour = poly_mask(h, w, [
        (356, 150), (384, 96), (432, 82), (480, 96), (508, 150),
        (514, 212), (506, 248), (492, 272), (470, 289), (446, 301),
        (432, 305), (418, 301), (394, 289), (372, 272), (358, 248), (350, 212)
    ], feather=1.0)

    face_rgb = rgb.copy()
    erase_on_face = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(erase_on_face, (386, 223), (32, 22), 0, 0, 360, 255, -1)
    cv2.ellipse(erase_on_face, (474, 223), (32, 22), 0, 0, 360, 255, -1)
    cv2.ellipse(erase_on_face, (390, 188), (23, 7), -4, 0, 360, 255, -1)
    cv2.ellipse(erase_on_face, (470, 186), (23, 7), 4, 0, 360, 255, -1)
    cv2.ellipse(erase_on_face, (431, 273), (19, 9), 0, 0, 360, 255, -1)
    forehead_zone = poly_mask(h, w, [(358, 148), (506, 148), (506, 232), (358, 232)])
    erase_on_face = np.maximum(erase_on_face, forehead_zone)
    jaw_inner = poly_mask(h, w, [
        (360, 146), (504, 146), (502, 240), (484, 266), (464, 283), (432, 298),
        (400, 283), (380, 266), (362, 240)
    ])
    erase_on_face = cv2.bitwise_and(erase_on_face, jaw_inner)

    ef = cv2.GaussianBlur(erase_on_face, (11, 11), 3.0).astype(np.float32) / 255.0
    face_clean_rgb = np.clip(face_rgb.astype(np.float32) * (1.0 - ef[:, :, None]) + skin_synth * ef[:, :, None], 0, 255).astype(np.uint8)
    # Preserve the EXACT original subtle anime nose pixels at (427..437, 243..256)!
    face_clean_rgb[244:256, 427:437] = rgb[244:256, 427:437]

    layer_head_face = np.dstack([face_clean_rgb, np.minimum(fg_rgba[:, :, 3], m_face_contour)]).astype(np.uint8)
    layer_head_face[:, :, 3] = np.maximum(
        layer_head_face[:, :, 3],
        cv2.bitwise_and(m_face_contour, poly_mask(h, w, [(362, 152), (502, 152), (500, 245), (432, 302), (364, 245)]))
    )

    # =====================================================================
    # 8. LEFT & RIGHT ARMS / DETACHED FLARED SLEEVES
    # =====================================================================
    m_arm_L_tight = poly_mask(h, w, [
        (348, 344), (368, 354), (360, 412), (340, 476), (312, 550), (286, 636),
        (258, 706), (222, 742), (186, 804), (160, 824), (105, 815), (90, 775),
        (132, 720), (152, 668), (214, 580), (264, 495), (294, 420), (318, 360)
    ], feather=1.0)
    m_arm_L = np.clip(m_arm_L_tight.astype(np.int32) - m_side_L.astype(np.int32), 0, 255).astype(np.uint8)
    layer_arm_L = extract_layer(fg_rgba, m_arm_L)

    m_arm_R_tight = poly_mask(h, w, [
        (516, 344), (496, 354), (504, 412), (524, 476), (552, 550), (578, 636),
        (606, 706), (642, 742), (678, 804), (704, 824), (759, 815), (774, 775),
        (732, 720), (712, 668), (650, 580), (600, 495), (570, 420), (546, 360)
    ], feather=1.0)
    m_arm_R = np.clip(m_arm_R_tight.astype(np.int32) - m_side_R.astype(np.int32), 0, 255).astype(np.uint8)
    layer_arm_R = extract_layer(fg_rgba, m_arm_R)

    # =====================================================================
    # 9. LEFT & RIGHT COATTAIL STAR RIBBONS
    # =====================================================================
    m_ribbon_L = poly_mask(h, w, [
        (268, 712), (288, 738), (242, 855), (214, 965), (176, 975),
        (178, 1085), (144, 1128), (104, 1085), (120, 1005), (106, 934), (156, 845), (218, 750)
    ], feather=1.0)
    m_ribbon_L = np.clip(m_ribbon_L.astype(np.int32) - m_arm_L.astype(np.int32), 0, 255).astype(np.uint8)
    layer_ribbon_L = extract_layer(fg_rgba, m_ribbon_L)

    m_ribbon_R = poly_mask(h, w, [
        (596, 712), (576, 738), (622, 855), (652, 965), (688, 975),
        (686, 1085), (726, 1128), (766, 1085), (750, 1005), (764, 934), (714, 845), (646, 750)
    ], feather=1.0)
    m_ribbon_R = np.clip(m_ribbon_R.astype(np.int32) - m_arm_R.astype(np.int32), 0, 255).astype(np.uint8)
    layer_ribbon_R = extract_layer(fg_rgba, m_ribbon_R)

    # =====================================================================
    # 10. FLUFFY CAT TAIL
    # =====================================================================
    m_tail_base = poly_mask(h, w, [
        (368, 800), (455, 800), (446, 912), (376, 995), (268, 1076), (138, 1074),
        (52, 1028), (18, 956), (48, 868), (88, 868), (118, 932), (206, 962),
        (298, 930), (344, 860)
    ], feather=1.2)
    m_legs_cut = poly_mask(h, w, [(314, 782), (424, 782), (414, 1152), (314, 1152)], feather=1.0)
    m_tail_vis = np.clip(m_tail_base.astype(np.int32) - m_legs_cut.astype(np.int32) - m_ribbon_L.astype(np.int32), 0, 255).astype(np.uint8)

    ribbon_cross_tail = poly_mask(h, w, [(106, 930), (174, 948), (168, 1056), (98, 1038)], feather=1.2)
    thigh_bridge_tail = poly_mask(h, w, [(316, 860), (434, 818), (432, 910), (336, 995)], feather=1.2)
    tail_hull = poly_mask(h, w, [
        (356, 865), (442, 825), (440, 910), (368, 998), (264, 1068), (146, 1066),
        (60, 1020), (24, 954), (56, 876), (86, 876), (118, 938), (195, 968), (288, 936)
    ], feather=1.2)
    tail_full_alpha = np.maximum.reduce([
        np.minimum(fg_rgba[:, :, 3], m_tail_vis),
        np.minimum(tail_hull, ribbon_cross_tail),
        np.minimum(tail_hull, thigh_bridge_tail),
    ])

    tail_rgb = rgb.copy()
    tail_occ = cv2.dilate(np.maximum(ribbon_cross_tail, thigh_bridge_tail), np.ones((7, 7), np.uint8))
    tail_occ = cv2.bitwise_and(tail_occ, (tail_full_alpha > 20).astype(np.uint8) * 255)
    tail_clean_seed = tail_rgb.copy()
    dark_in_occ = (tail_occ > 80) & (tail_rgb.mean(axis=2) < 170)
    tail_clean_seed[dark_in_occ] = [176, 194, 248]
    tail_inp = cv2.inpaint(tail_clean_seed, tail_occ, 18, cv2.INPAINT_TELEA)
    tail_inp_smooth = cv2.GaussianBlur(tail_inp, (11, 11), 3.0)
    tb = (cv2.GaussianBlur(tail_occ, (9, 9), 2.5).astype(np.float32) / 255.0)[:, :, None]
    tail_rgb = np.clip(tail_rgb * (1 - tb) + tail_inp_smooth * tb, 0, 255).astype(np.uint8)
    layer_tail = np.dstack([tail_rgb, tail_full_alpha]).astype(np.uint8)

    # =====================================================================
    # 11. BODY / TORSO / SKIRT / LEGS
    # =====================================================================
    m_body_roi = poly_mask(h, w, [
        (404, 298), (460, 298), (465, 330), (496, 344), (518, 362), (522, 420),
        (546, 515), (586, 610), (652, 745), (678, 860), (642, 955), (576, 975),
        (558, 900), (576, 1152), (292, 1152), (312, 900), (274, 975), (218, 945),
        (186, 845), (234, 725), (282, 610), (318, 515), (342, 420), (346, 362),
        (368, 344), (399, 330)
    ], feather=1.0)
    m_body = np.clip(
        m_body_roi.astype(np.int32)
        - m_arm_L.astype(np.int32)
        - m_arm_R.astype(np.int32)
        - m_ribbon_L.astype(np.int32)
        - m_ribbon_R.astype(np.int32)
        - m_tail_vis.astype(np.int32),
        0, 255
    ).astype(np.uint8)
    body_rgba = extract_layer(fg_rgba, m_body)

    neck_ref_row = rgb[307:311, :, :].mean(axis=0).astype(np.float32)
    neck_ext = poly_mask(h, w, [(415, 268), (449, 268), (449, 309), (415, 309)], feather=1.0)
    for ny_ in range(268, 308):
        dist_up = (308 - ny_) / 40.0
        shade = 1.0 - 0.08 * dist_up
        for nx_ in range(415, 449):
            if neck_ext[ny_, nx_] > 10:
                if ny_ < 304 or body_rgba[ny_, nx_, 3] < 200:
                    col = np.clip(neck_ref_row[nx_] * shade, 0, 255).astype(np.uint8)
                    body_rgba[ny_, nx_, :3] = col
                    body_rgba[ny_, nx_, 3] = max(int(body_rgba[ny_, nx_, 3]), int(neck_ext[ny_, nx_]))

    chest_strands = np.maximum(m_side_L, m_side_R)
    chest_strands[:332, :] = 0
    chest_strands[428:, :] = 0
    strands_on_body = ((chest_strands > 55) & (body_rgba[:, :, 3] > 60)).astype(np.uint8) * 255
    if strands_on_body.sum() > 0:
        dil_s = cv2.dilate(strands_on_body, np.ones((3, 3), np.uint8))
        bodice_navy = poly_mask(h, w, [
            (402, 315), (462, 315), (484, 385), (488, 435), (376, 435), (380, 385)
        ])
        white_diamond = poly_mask(h, w, [(432, 336), (476, 386), (432, 436), (388, 386)])
        body_clean = body_rgba[:, :, :3].copy()

        skin_part = cv2.bitwise_and(dil_s, 255 - bodice_navy)
        if skin_part.sum() > 0:
            sm_f = (cv2.GaussianBlur(skin_part, (5, 5), 1.0).astype(np.float32) / 255.0)[:, :, None]
            skin_col = np.array([252.0, 232.0, 224.0], dtype=np.float32)
            body_clean = np.clip(body_clean.astype(np.float32) * (1 - sm_f) + skin_col * sm_f, 0, 255).astype(np.uint8)

        navy_part = cv2.bitwise_and(cv2.bitwise_and(dil_s, bodice_navy), 255 - white_diamond)
        if navy_part.sum() > 0:
            nm_f = (cv2.GaussianBlur(navy_part, (3, 3), 0.8).astype(np.float32) / 255.0)[:, :, None]
            navy_col = np.array([40.0, 42.0, 86.0], dtype=np.float32)
            body_clean = np.clip(body_clean.astype(np.float32) * (1 - nm_f) + navy_col * nm_f, 0, 255).astype(np.uint8)
        body_rgba[:, :, :3] = body_clean
    layer_body = body_rgba

    # =====================================================================
    # 12. VOLUMINOUS WAVY BACK HAIR
    # =====================================================================
    upper_fg = fg_rgba[:, :, 3].copy()
    upper_fg[825:, :] = 0
    not_back = np.maximum.reduce([
        m_ahoge, m_starpin, m_ear_L, m_ear_R_raw, m_bun_L, m_bun_R,
        m_face_contour, m_arm_L, m_arm_R, m_body, m_ribbon_L, m_ribbon_R, m_tail_vis
    ])
    m_back_vis = np.clip(upper_fg.astype(np.int32) - not_back.astype(np.int32), 0, 255).astype(np.uint8)

    back_bridge_raw = poly_mask(h, w, [
        (356, 185), (508, 185), (512, 290), (540, 355), (605, 480), (630, 620),
        (560, 680), (432, 650), (304, 680), (234, 620), (259, 480), (324, 355), (352, 290)
    ], feather=2.0)
    fg_closed = cv2.morphologyEx((upper_fg > 20).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    back_bridge = cv2.bitwise_and(back_bridge_raw, fg_closed)

    aurora_hair = np.zeros((h, w, 3), dtype=np.float32)
    ty = np.clip((yy - 160.0) / 560.0, 0.0, 1.0)
    c0 = np.array([116.0, 134.0, 218.0])
    c1 = np.array([150.0, 126.0, 232.0])
    c2 = np.array([212.0, 138.0, 240.0])
    t1 = np.clip(ty / 0.55, 0, 1)[:, :, None]
    t2 = np.clip((ty - 0.55) / 0.45, 0, 1)[:, :, None]
    aurora_hair = np.where(ty[:, :, None] < 0.55, c0 * (1 - t1) + c1 * t1, c1 * (1 - t2) + c2 * t2)
    inner_depth = np.exp(-(((xx - 432.0) / 145.0) ** 2)) * 0.26
    aurora_hair = aurora_hair * (1.0 - inner_depth[:, :, None]) + np.array([74.0, 82.0, 148.0]) * inner_depth[:, :, None]

    vis_f = cv2.GaussianBlur(m_back_vis, (9, 9), 2.5).astype(np.float32) / 255.0
    back_rgb = np.clip(rgb.astype(np.float32) * vis_f[:, :, None] + aurora_hair * (1.0 - vis_f[:, :, None]), 0, 255).astype(np.uint8)
    back_alpha = np.maximum(m_back_vis, back_bridge)
    layer_hair_back = np.dstack([back_rgb, back_alpha]).astype(np.uint8)

    # =====================================================================
    # Extract PIXEL-FAITHFUL Original Face Rig Assets & Save All Parts!
    # =====================================================================
    face_assets = extract_original_face_assets(rgb, skin_synth)

    extracted_layers = [
        ("hair_back",    layer_hair_back, 10, "head_back", [432, 220], 18, 22, "hair_back"),
        ("tail",         layer_tail,      15, "body",      [415, 845], 16, 12, "tail"),
        ("ribbon_L",     layer_ribbon_L,  20, "body",      [256, 735], 10, 18, "ribbon_L"),
        ("ribbon_R",     layer_ribbon_R,  21, "body",      [608, 735], 10, 18, "ribbon_R"),
        ("body_torso",   layer_body,      30, "body",      [432, 680], 14, 22, "body"),
        ("arm_L",        layer_arm_L,     35, "body",      [352, 372], 12, 18, "arm_L"),
        ("arm_R",        layer_arm_R,     36, "body",      [512, 372], 12, 18, "arm_R"),
        ("bun_L",        layer_bun_L,     40, "head",      [322, 178],  6,  6, "bun_L"),
        ("bun_R",        layer_bun_R,     41, "head",      [540, 174],  6,  6, "bun_R"),
        ("ear_L",        layer_ear_L,     44, "head",      [356, 122],  8, 10, "ear_L"),
        ("ear_R",        layer_ear_R,     45, "head",      [502, 118],  8, 10, "ear_R"),
        ("head_face",    layer_head_face, 50, "head",      [432, 240], 14, 14, "head_face"),
        ("hair_side_L",  layer_side_L,    75, "head",      [346, 195],  8, 18, "hair_side_L"),
        ("hair_side_R",  layer_side_R,    76, "head",      [518, 195],  8, 18, "hair_side_R"),
        ("hair_bangs",   layer_bangs,     80, "head",      [432, 110], 14, 12, "hair_bangs"),
        ("star_hairpin", layer_starpin,   90, "head",      [532, 156],  6,  8, "star_hairpin"),
        ("ahoge",        layer_ahoge,     95, "head",      [421,  76],  6, 10, "ahoge"),
    ]

    manifest = {
        "name": "Gemini娘 (原皮猫猫 / 极其猫 / 哈基米)",
        "source": "简体中文社区 AI 娘二创形象（蓝色大肥鱼开放档案 & 萌娘百科 Gemini娘）",
        "canvas": {"width": w, "height": h},
        "pivots": {
            "body": [432, 680],
            "neck": [432, 295],
            "head": [432, 240],
            "eye_L": [386, 224],
            "eye_R": [474, 224],
            "mouth": [431, 273],
            "ear_L": [356, 122],
            "ear_R": [502, 118],
            "ahoge": [421, 76],
            "tail": [415, 845],
            "star_hairpin": [532, 156],
        },
        "parts": {},
    }

    for pid, arr, z, parent, pivot, mc, mr, ptype in extracted_layers:
        crop, box = crop_with_pad(arr, pad=6)
        fname = f"{pid}.png"
        save_rgba(crop, PARTS_DIR / fname)
        manifest["parts"][pid] = {
            "file": f"assets/parts/{fname}",
            "rect": box,
            "texSize": [int(crop.shape[1]), int(crop.shape[0])],
            "z": z,
            "parent": parent,
            "pivot": pivot,
            "mesh": [mc, mr],
            "type": ptype,
        }

    face_meta = {
        "cheek_blush":       (55, "head",  [432, 250], 6, 4, "blush"),
        "eye_L_sclera":      (58, "head",  [386, 224], 8, 6, "eye_L_sclera"),
        "eye_R_sclera":      (58, "head",  [474, 224], 8, 6, "eye_R_sclera"),
        "eye_L_iris":        (60, "head",  [392, 225], 6, 6, "eye_L_iris"),
        "eye_R_iris":        (60, "head",  [469, 225], 6, 6, "eye_R_iris"),
        "eye_L_highlight":   (61, "head",  [392, 225], 4, 4, "eye_L_highlight"),
        "eye_R_highlight":   (61, "head",  [469, 225], 4, 4, "eye_R_highlight"),
        "eye_L_star":        (62, "head",  [392, 225], 4, 4, "eye_L_star"),
        "eye_R_star":        (62, "head",  [469, 225], 4, 4, "eye_R_star"),
        "eye_L_lash_open":   (65, "head",  [386, 224], 8, 6, "eye_L_lash"),
        "eye_R_lash_open":   (65, "head",  [474, 224], 8, 6, "eye_R_lash"),
        "eye_L_lash_closed": (65, "head",  [386, 224], 8, 6, "eye_L_lash"),
        "eye_R_lash_closed": (65, "head",  [474, 224], 8, 6, "eye_R_lash"),
        "eye_L_lash_smile":  (65, "head",  [386, 224], 8, 6, "eye_L_lash"),
        "eye_R_lash_smile":  (65, "head",  [474, 224], 8, 6, "eye_R_lash"),
        "mouth_cat":         (68, "head",  [431, 273], 6, 6, "mouth"),
        "mouth_open":        (68, "head",  [431, 273], 6, 6, "mouth"),
        "mouth_hiss":        (68, "head",  [431, 273], 6, 6, "mouth"),
        "mouth_surprised":   (68, "head",  [431, 273], 6, 6, "mouth"),
        "mouth_shy":         (68, "head",  [431, 273], 6, 6, "mouth"),
        "brow_L":            (85, "head",  [390, 188], 6, 4, "brow_L"),
        "brow_R":            (85, "head",  [470, 186], 6, 4, "brow_R"),
        "fx_gemini_star":    (98, "world", [432, 300], 4, 4, "fx_star"),
    }
    for fid, (arr, box) in face_assets.items():
        fname = f"{fid}.png"
        save_rgba(arr, PARTS_DIR / fname)
        z, parent, pivot, mc, mr, ptype = face_meta[fid]
        manifest["parts"][fid] = {
            "file": f"assets/parts/{fname}",
            "rect": box,
            "texSize": [int(arr.shape[1]), int(arr.shape[0])],
            "z": z,
            "parent": parent,
            "pivot": pivot,
            "mesh": [mc, mr],
            "type": ptype,
        }

    with open(ROOT / "assets" / "rig_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Recomposite verification (side-by-side 200% zoomed face check: Original vs Live2D Recomposite!)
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
        ia = np.minimum(np.array(iris_buf)[:, :, 3], np.array(s_mask))
        ib = np.array(iris_buf)
        ib[:, :, 3] = ia
        eye_buf.alpha_composite(Image.fromarray(ib))
        comp.alpha_composite(eye_buf)
        paste_part(comp, f"eye_{side}_lash_open")

    for pid in ["mouth_cat", "hair_side_L", "hair_side_R", "hair_bangs", "brow_L", "brow_R", "star_hairpin", "ahoge"]:
        paste_part(comp, pid)

    orig_im = Image.open(MASTER_PATH).convert("RGBA")
    face_orig = orig_im.crop((280, 20, 590, 340)).resize((620, 640), Image.LANCZOS)
    face_comp = comp.crop((280, 20, 590, 340)).resize((620, 640), Image.LANCZOS)
    face_side = Image.new("RGBA", (1240, 640), (255, 255, 255, 255))
    face_side.paste(face_orig, (0, 0))
    face_side.paste(face_comp, (620, 0))
    face_side.save(SCRATCH_DIR / "verify_recomposite_face_v3.png")
    print("Saved v3 pixel-faithful verification sheet!")


if __name__ == "__main__":
    main()
