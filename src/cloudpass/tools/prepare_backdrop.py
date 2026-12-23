"""Prepare the photographic backdrop layers for 云海之上 · 破云.

Inputs are the original CC0 / public-domain files listed in
src/cloudpass/assets/CREDITS.md. Run from the project root:

    python src/cloudpass/tools/prepare_backdrop.py <folder-with-originals>

Requires numpy, opencv-python, Pillow and `cwebp` on PATH. Writes WebP files
into src/cloudpass/assets/ plus a JSON manifest with the crop geometry that
backdrop.js uses for placement.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "src/cloudpass/assets"

# crop = (x0, y0, x1, y1) in original pixels. sky_rows: rows that are surely sky.
# fg_from: rows at or below which everything is surely foreground. width: output width.
LAYERS = {
    "peaks_main": dict(
        file="Mera_Peak_Panorama_Nepal.JPG",
        crop=(0, 0, 3638, 1300),
        sky_rows=100,
        fg_from=900,
        width=3638,
    ),
}


def push_pull(f, wgt):
    """Fill colour where wgt==0 from nearby weighted pixels (pyramid push-pull)."""
    levels = []
    c, w = f * wgt[..., None], wgt
    while min(w.shape) > 4:
        levels.append((c, w))
        c = cv2.resize(c, (max(1, c.shape[1] // 2), max(1, c.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        w = cv2.resize(w, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_AREA)
    filled = c / np.maximum(w[..., None], 1e-5)
    for c, w in reversed(levels):
        up = cv2.resize(filled, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        mine = c / np.maximum(w[..., None], 1e-5)
        k = np.clip(w * 4, 0, 1)[..., None]
        filled = mine * k + up * (1 - k)
    return filled.astype(np.float32)


def key_sky(img, sky_rows, fg_from, cut=None):
    """Binary sky segmentation with GrabCut seeded by blueness, then a soft edge."""
    h, w = img.shape[:2]
    f = img.astype(np.float32) / 255.0
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    blue = b - r
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    mask = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    mask[(blue > 0.2) & (lum < 0.8)] = cv2.GC_PR_BGD
    mask[:sky_rows] = cv2.GC_BGD
    mask[fg_from:] = cv2.GC_FGD
    mask[(blue < 0.08)] = np.where(mask[(blue < 0.08)] == cv2.GC_BGD, cv2.GC_BGD, cv2.GC_FGD)
    scale = 1600 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    smask = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(small, smask, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    fg_small = np.isin(smask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    coarse = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    # Refine the up-sampled edge at full resolution with a per-pixel blueness test.
    band = (coarse > 0.02) & (coarse < 0.98)
    sky_like = (blue > 0.17) & (lum < 0.82)
    fg = coarse > 0.5
    fg[band] = ~sky_like[band]
    fg[fg_from:] = True
    fg[:sky_rows] = False
    # Difference key against a smooth sky plate fitted to confident sky pixels.
    sure_sky = cv2.erode((~fg).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    sure_sky[:sky_rows] = True
    sure_sky[fg_from:] = False
    ys, xs = np.nonzero(sure_sky)
    pick = np.random.default_rng(3).choice(len(ys), min(len(ys), 60000), replace=False)
    ys, xs = ys[pick], xs[pick]

    def basis(x, y):
        x = x / w * 2 - 1
        y = y / h * 2 - 1
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3, y**4, x**4], -1)

    A = basis(xs.astype(np.float64), ys.astype(np.float64))
    target = f[ys, xs].astype(np.float64)
    ok = np.ones(len(ys), bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[ok], target[ok], rcond=None)
        res = np.abs(A @ coef - target).max(axis=1)
        ok = res < max(0.02, np.percentile(res, 90))
    gy, gx = np.mgrid[0:h, 0:w]
    plate = (basis(gx.astype(np.float64).ravel(), gy.astype(np.float64).ravel()) @ coef).reshape(h, w, 3)

    def distance(plate):
        diff = fs - plate
        # Snow is brighter and less blue than the sky, rock is darker; both move away from the plate.
        return np.sqrt((diff**2).sum(-1)) + 0.6 * np.maximum(0, diff[..., 0] - diff[..., 2])

    fs = cv2.GaussianBlur(f, (0, 0), 1.2)

    def top_connected(sky):
        n, labels = cv2.connectedComponents(sky.astype(np.uint8), connectivity=4)
        ids = np.unique(labels[0])
        ids = ids[ids > 0]
        return np.isin(labels, ids)

    d = distance(plate.astype(np.float32))
    sky = top_connected(d < 0.035)
    sky[fg_from:] = False
    # Grow the sky downward: a local plate pushed from confident sky pixels toward the ridges.
    for _ in range(6):
        plate = push_pull(fs, sky.astype(np.float32))
        sky = top_connected(distance(plate) < 0.03)
        sky[fg_from:] = False
    plate = push_pull(fs, sky.astype(np.float32))
    d = distance(plate)
    soft = np.clip((d - 0.028) / 0.06, 0, 1)
    soft = soft * soft * (3 - 2 * soft)
    soft[fg_from:] = 1
    soft[:sky_rows] = 0
    sky = top_connected(soft < 0.5)
    hard = (~sky).astype(np.uint8)
    band = cv2.dilate(hard, np.ones((5, 5), np.uint8)) - cv2.erode(hard, np.ones((5, 5), np.uint8))
    alpha = np.where(band > 0, soft, hard.astype(np.float32))
    # Thin translucent cloud wisps attached to summits keep their soft matte.
    wisp = cv2.medianBlur((soft * 255).astype(np.uint8), 5).astype(np.float32) / 255
    alpha = np.where(sky, np.where(wisp > 0.3, wisp * 0.7, 0) * (cv2.dilate(hard, np.ones((61, 61), np.uint8)) > 0), alpha)
    if cut:
        m = np.ones((h, w), np.uint8)
        cv2.fillPoly(m, [np.array(cut, np.int32)], 0)
        alpha *= cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.6)
    return np.clip(alpha, 0, 1)


def decontaminate(img, alpha):
    """Replace sky-tinted colours under and around the edge with pushed foreground colour."""
    f = img.astype(np.float32) / 255.0
    solid = (alpha > 0.97).astype(np.float32)
    levels = []
    c, wgt = f * solid[..., None], solid
    while min(wgt.shape) > 4:
        levels.append((c, wgt))
        c = cv2.resize(c, (max(1, c.shape[1] // 2), max(1, c.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        wgt = cv2.resize(wgt, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_AREA)
    filled = c / np.maximum(wgt[..., None], 1e-5)
    for c, wgt in reversed(levels):
        up = cv2.resize(filled, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        mine = c / np.maximum(wgt[..., None], 1e-5)
        k = np.clip(wgt * 4, 0, 1)[..., None]
        filled = mine * k + up * (1 - k)
    out = np.where(solid[..., None] > 0, f, filled)
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


def write_webp(rgba, path, quality=88):
    tmp = path.with_suffix(".png")
    cv2.imwrite(str(tmp), rgba)
    subprocess.run(
        ["cwebp", "-quiet", "-q", str(quality), "-alpha_q", "100", "-exact", "-sharp_yuv", "-m", "6", str(tmp), "-o", str(path)],
        check=True,
    )
    tmp.unlink()


def main(src):
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, cfg in LAYERS.items():
        img = cv2.imread(str(Path(src) / cfg["file"]), cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = cfg["crop"]
        img = img[y0:y1, x0:x1]
        alpha = key_sky(img, cfg["sky_rows"], cfg["fg_from"], cfg.get("cut"))
        rgb = decontaminate(img, alpha)
        w = cfg["width"]
        if w != rgb.shape[1]:
            hh = round(rgb.shape[0] * w / rgb.shape[1])
            rgb = cv2.resize(rgb, (w, hh), interpolation=cv2.INTER_AREA)
            alpha = cv2.resize(alpha, (w, hh), interpolation=cv2.INTER_AREA)
        rgba = np.dstack([rgb, np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)])
        write_webp(rgba, OUT / f"{name}.webp")
        # Highest foreground row per column, used to place the cloud line.
        cols = (alpha > 0.5).argmax(axis=0)
        manifest[name] = dict(width=rgba.shape[1], height=rgba.shape[0], skyline=int(np.percentile(cols, 10)))
        preview = rgb.astype(np.float32) * alpha[..., None] + np.array([90, 40, 160], np.float32) * (1 - alpha[..., None])
        cv2.imwrite(str(Path(src) / f"preview_{name}.jpg"), cv2.resize(preview.astype(np.uint8), None, fx=0.5, fy=0.5))
        print(name, rgba.shape, (OUT / f"{name}.webp").stat().st_size)

    sky = cv2.imread(str(Path(src) / "kloppenheim_06_puresky.jpg"), cv2.IMREAD_COLOR)
    H, W = sky.shape[:2]
    # Elevation +64 deg .. -6 deg of the equirectangular panorama.
    top, bottom = round((90 - 64) / 180 * H), round((90 + 6) / 180 * H)
    band = cv2.resize(sky[top:bottom], (6144, round((bottom - top) * 6144 / W)), interpolation=cv2.INTER_AREA)
    lum = cv2.cvtColor(sky, cv2.COLOR_BGR2GRAY)
    lum = cv2.GaussianBlur(lum, (0, 0), 9)
    lo = round((90 - 20) / 180 * H)
    sy, sx = np.unravel_index(np.argmax(lum[lo : H // 2]), lum[lo : H // 2].shape)
    sy += lo
    cv2.imwrite(str(OUT / "sky.jpg"), band, [cv2.IMWRITE_JPEG_QUALITY, 86, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    manifest["sky"] = dict(
        width=band.shape[1], height=band.shape[0], elevTop=64, elevBottom=-6,
        sunU=float(sx / W), sunElev=float(90 - sy / H * 180),
    )
    print("sky", band.shape, (OUT / "sky.jpg").stat().st_size, manifest["sky"])
    (OUT / "backdrop.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
