"""The machine that made the picture: a flatbed scanner, a copier, a fax, or a phone. Each works on float32 BGR in
0..1 (the light reaching the sensor) and returns it; the final 8-bit file is written in `simulate`.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from scansim.paper import noise


def optics_blur(rng, im, sigma):
    if sigma > 0.15:
        im = cv2.GaussianBlur(im, (0, 0), sigma)
    return im


def motion_blur(rng, im, length):
    """A shaking hand: a short straight streak at a random angle."""
    L = max(3, int(length) | 1)
    k = np.zeros((L, L), np.float32)
    a = rng.uniform(0, math.pi)
    c = L // 2
    cv2.line(k, (int(c - c * math.cos(a)), int(c - c * math.sin(a))), (int(c + c * math.cos(a)), int(c + c * math.sin(a))),
             1, 1, cv2.LINE_AA)
    return cv2.filter2D(im, -1, k / k.sum())


def sensor_noise(rng, g, im, level):
    """Shot noise grows with brightness, read noise does not; colour noise is coarser than the pixel grid."""
    # one draw serves both: shot and read noise are independent Gaussians, so their sum is one Gaussian
    sd = level * np.sqrt(np.clip(im, 0, 1) + 0.16)
    chroma = cv2.resize(g.standard_normal((im.shape[0] // 2 + 1, im.shape[1] // 2 + 1, 3), dtype=np.float32) * (level * 0.5),
                        (im.shape[1], im.shape[0]))
    return im + g.standard_normal(im.shape, dtype=np.float32) * sd + chroma


def bayer(im):
    """Sample a colour filter mosaic and demosaic it back: the faint colour fringes on every phone stroke."""
    u8 = np.clip(im * 255, 0, 255).astype(np.uint8)
    h, w = u8.shape[:2]
    raw = np.zeros((h, w), np.uint8)
    raw[0::2, 0::2] = u8[0::2, 0::2, 2]; raw[0::2, 1::2] = u8[0::2, 1::2, 1]
    raw[1::2, 0::2] = u8[1::2, 0::2, 1]; raw[1::2, 1::2] = u8[1::2, 1::2, 0]
    return cv2.cvtColor(raw, cv2.COLOR_BayerRG2BGR).astype(np.float32) / 255


def sharpen(rng, im, amount, sigma):
    bl = cv2.GaussianBlur(im, (0, 0), sigma)
    return im + amount * (im - bl)


def low_res(rng, im, meta, lo=0.4, hi=0.85):
    """Captured at a lower resolution than the file is saved at (a 150 dpi scan saved at 300, a phone's digital
    zoom): the letters lose their fine detail and gain stair steps, which no amount of paper noise does."""
    h, w = im.shape[:2]
    f = rng.uniform(lo, hi)
    small = cv2.resize(im, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    meta.append(f"low-res {f:.2f}")
    return cv2.resize(small, (w, h), interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST]))


def tone(im, black, white, gamma):
    return np.clip((im - black) / max(white - black, 1e-3), 0, 1) ** gamma


def scanner(rng, g, im, meta):
    """A flatbed: even light but a lamp that drifts across the bed, a lid shadow at an edge, dust and hair on the
    glass, now and then a stuck sensor pixel drawing a streak along the scan direction, and auto levels."""
    h, w = im.shape[:2]
    if rng.random() < 0.5:
        lamp = 1 + rng.uniform(0.01, 0.06) * np.linspace(-1, 1, h, dtype=np.float32)[:, None] * rng.choice([-1, 1])
        im = im * lamp[..., None]
    if rng.random() < 0.3:                                  # the lid not quite shut: a soft dark band at one side
        side = rng.choice(["top", "bottom", "left", "right"])
        n = int(rng.uniform(0.01, 0.05) * (h if side in ("top", "bottom") else w))
        ramp = np.linspace(rng.uniform(0.2, 0.6), 1, n, dtype=np.float32)
        if side == "top": im[:n] *= ramp[:, None, None]
        elif side == "bottom": im[h - n:] *= ramp[::-1][:, None, None]
        elif side == "left": im[:, :n] *= ramp[None, :, None]
        else: im[:, w - n:] *= ramp[::-1][None, :, None]
        meta.append("lid shadow")
    if rng.random() < 0.4:                                  # dust and hair, dark (on the glass) or light (on the lid)
        d = np.zeros((h, w), np.float32)
        for _ in range(rng.randint(5, 80)):
            x, y = rng.randint(0, w - 1), rng.randint(0, h - 1)
            if rng.random() < 0.85:
                cv2.circle(d, (x, y), rng.choice([0, 1, 1, 2]), 1, -1, cv2.LINE_AA)
            else:
                pts = np.int32([[x + rng.gauss(0, 1) * k * 3, y + k * rng.uniform(2, 5)] for k in range(rng.randint(4, 12))])
                cv2.polylines(d, [pts], False, 1, 1, cv2.LINE_AA)
        im = im * (1 - 0.8 * d[..., None])
        meta.append("dust")
    if rng.random() < 0.08:                                 # a streak along the scan direction
        x = rng.randint(0, w - 1); wd = rng.randint(1, 3)
        im[:, x:x + wd] = im[:, x:x + wd] * rng.uniform(0.3, 0.8) if rng.random() < 0.6 else np.minimum(1, im[:, x:x + wd] + 0.3)
        meta.append("streak")
    im = optics_blur(rng, im, rng.uniform(0.2, 0.8))
    if rng.random() < 0.4:
        im = low_res(rng, im, meta)
    im = sensor_noise(rng, g, im, rng.uniform(0.002, 0.012))
    if rng.random() < 0.5:
        im = sharpen(rng, im, rng.uniform(0.2, 1.0), rng.uniform(0.6, 1.4))
    # auto levels: paper pushed to white, ink to black, by the scanner's driver
    lo, hi = np.percentile(im, 1), np.percentile(im, 99.5)
    if rng.random() < 0.6:
        im = tone(im, lo * rng.uniform(0.3, 1), hi * rng.uniform(0.92, 1.0), rng.uniform(0.8, 1.25))
    return im


def copier(rng, g, im, meta):
    """A photocopy, one or more generations: contrast pushed hard, toner on the blank glass (speckle and grey
    streaks from a dirty drum), thin strokes eaten or bloated, a black border where the page did not cover the
    glass."""
    gens = rng.choices([1, 2, 3], [0.6, 0.3, 0.1])[0]
    h, w = im.shape[:2]
    gray = im.mean(2, keepdims=True)
    for _ in range(gens):
        gray = cv2.GaussianBlur(gray, (0, 0), rng.uniform(0.4, 1.0))[..., None] if gray.ndim == 3 else gray
        gray = gray.reshape(h, w, 1)
        # copiers darken more often than they fade: above 0.55 thin strokes vanished (cache sheet, 2026-11-27)
        t = rng.uniform(0.3, 0.55)
        gray = 1 / (1 + np.exp(-(gray - t) * rng.uniform(8, 25)))
        speck = (g.random((h, w, 1)) < rng.uniform(0.0002, 0.003)).astype(np.float32)
        gray = gray * (1 - speck * rng.uniform(0.5, 1))
    if rng.random() < 0.3:                                  # a dirty drum: faint grey streaks along the paper path
        prof = cv2.GaussianBlur(g.normal(0, 1, (1, w)).astype(np.float32), (0, 0), rng.uniform(2, 15)).ravel()
        prof = np.clip(prof / (prof.std() + 1e-6) - 1.0, 0, None)
        gray = gray * (1 - rng.uniform(0.05, 0.2) * np.clip(prof, 0, 1)[None, :, None])
        meta.append("dirty drum")
    if rng.random() < 0.4:
        side = rng.choice(["top", "bottom", "left", "right"])
        n = int(rng.uniform(0.005, 0.03) * (h if side in ("top", "bottom") else w))
        if side == "top": gray[:n] = 0.05
        elif side == "bottom": gray[h - n:] = 0.05
        elif side == "left": gray[:, :n] = 0.05
        else: gray[:, w - n:] = 0.05
        meta.append("copier border")
    meta.append(f"copy x{gens}")
    return np.repeat(gray, 3, axis=2)


def fax(rng, g, im, meta):
    """A fax: 1 bit, about 200 by 100 dots per inch (half the resolution down the page), lost scan lines."""
    h, w = im.shape[:2]
    gray = im.mean(2)
    small = cv2.resize(gray, (w, max(1, h // 2)), interpolation=cv2.INTER_AREA)
    bw = (small > rng.uniform(0.45, 0.6)).astype(np.float32)
    drop = g.random(bw.shape[0]) < rng.uniform(0.0, 0.01)
    bw[drop] = 1
    out = cv2.resize(bw, (w, h), interpolation=cv2.INTER_NEAREST)
    meta.append("fax")
    return np.repeat(out[..., None], 3, axis=2)


def phone(rng, g, im, meta, sw):
    """A phone camera over a page: light falling off and a soft shadow (the hand or the phone), white balance,
    vignetting, defocus that grows away from the focus point, a little shake, the sensor's mosaic and noise, and
    the phone's own sharpening and denoising."""
    h, w = im.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # light: a broad gradient from the window or the lamp
    a = rng.uniform(0, 2 * math.pi)
    grad = ((xx - w / 2) * math.cos(a) + (yy - h / 2) * math.sin(a)) / max(h, w)
    light = 1 + rng.uniform(0.05, 0.4) * grad
    if rng.random() < 0.35:                                  # a soft shadow over part of the page
        m = np.zeros((h, w), np.float32)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        pts = np.int32([[cx + rng.uniform(-0.6, 0.6) * w, cy + rng.uniform(-0.6, 0.6) * h] for _ in range(5)])
        cv2.fillPoly(m, [cv2.convexHull(pts)], 1)
        # blurred at an eighth of the size: a sigma of 200 px on the full page took 1.4 s of a 3.9 s page
        sm = cv2.resize(m, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
        m = cv2.resize(cv2.GaussianBlur(sm, (0, 0), rng.uniform(0.02, 0.08) * max(h, w) / 8), (w, h))
        light = light * (1 - rng.uniform(0.2, 0.55) * m)
        meta.append("shadow")
    vig = 1 - rng.uniform(0, 0.35) * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2
    im = im * (light * vig)[..., None]
    # white balance: warm lamp, cool daylight, or the phone getting it slightly wrong
    # (BGR) phones correct most of a cast: wider than this turned a third of the first sheet's pages blue
    wb = np.float32([rng.uniform(0.9, 1.04), rng.uniform(0.97, 1.02), rng.uniform(0.95, 1.08)])
    im = im * wb[None, None, :] * rng.uniform(0.8, 1.15)
    # focus: sharp round one point, softer away from it (the page is not parallel to the sensor)
    # in strokes: past about half a stroke width a thin stroke fades into the paper
    s0 = rng.uniform(0, 0.15) * sw
    s1 = s0 + rng.uniform(0, 0.3) * sw
    if s1 > 0.3:
        fx, fy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        d = np.sqrt((xx - fx) ** 2 + (yy - fy) ** 2) / max(h, w)
        sharp, soft = optics_blur(rng, im, s0), optics_blur(rng, im, s1)
        t = np.clip(d * 2, 0, 1)[..., None]
        im = sharp * (1 - t) + soft * t
        meta.append(f"defocus {s1:.1f}")
    if rng.random() < 0.15:
        im = motion_blur(rng, im, rng.uniform(2, max(2.5, 1.2 * sw))); meta.append("shake")
    if rng.random() < 0.25:
        im = low_res(rng, im, meta, 0.5, 0.9)
    if rng.random() < 0.5:
        im = bayer(np.clip(im, 0, 1))
    im = sensor_noise(rng, g, im, rng.uniform(0.004, 0.03))
    if rng.random() < 0.5:                                    # the phone's denoise smears fine detail
        im = cv2.bilateralFilter(np.clip(im, 0, 1).astype(np.float32), 5, rng.uniform(0.03, 0.1), 3)
    if rng.random() < 0.7:
        im = sharpen(rng, im, rng.uniform(0.3, 1.5), rng.uniform(0.8, 2.0)); meta.append("sharpen")
    return im


def background(rng, g, h, w):
    """What lies round the page in a photo: a desk, a table cloth, a lap. Flat colour with texture and light."""
    # desk colours: wood, grey, white, black, a muted cloth; not the saturated colours of random RGB
    c = np.float32(rng.choice([(0.25, 0.4, 0.55), (0.15, 0.25, 0.4), (0.5, 0.5, 0.5), (0.8, 0.8, 0.8),
                               (0.08, 0.08, 0.08), (0.45, 0.4, 0.35), (0.3, 0.35, 0.3)])) * rng.uniform(0.7, 1.2)
    c = c * np.float32([rng.uniform(0.9, 1.1) for _ in range(3)])
    bg = np.ones((h, w, 3), np.float32) * c[None, None, :]
    bg *= (1 + 0.15 * noise(g, h, w, rng.uniform(5, 60), 3))[..., None]
    if rng.random() < 0.4:                                    # wood grain
        yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
        bg *= (1 + 0.08 * np.sin(yy / rng.uniform(3, 12) + 3 * noise(g, h, w, 40, 2)))[..., None]
    return np.clip(bg, 0, 1)
