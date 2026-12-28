"""Warps that move the page and its boxes together.

Every warp knows both directions: `points` sends page coordinates to where they land in the output (for boxes), and
`apply` fills each output pixel from where it came from (cv2.remap needs the inverse). A box is warped corner by
corner and, for bending warps, along its edges too, so a curled line keeps a box that follows it.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


class Warp:
    size: tuple[int, int]          # output (w, h)

    def points(self, p: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def inverse_grid(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def apply(self, img: np.ndarray, border) -> np.ndarray:
        mx, my = self.inverse_grid()
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


class Homography(Warp):
    """Rotation, shift, scale or a camera's slant: a 3x3 matrix."""

    def __init__(self, m: np.ndarray, size):
        self.m, self.size = np.float64(m), size

    def points(self, p):
        return cv2.perspectiveTransform(p.reshape(-1, 1, 2).astype(np.float64), self.m).reshape(p.shape)

    def apply(self, img, border):
        return cv2.warpPerspective(img, self.m, self.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=border)


def rotation(w, h, deg, scale=1.0, dx=0.0, dy=0.0, expand=False):
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, scale)
    size = (w, h)
    if expand:
        c, s = abs(math.cos(math.radians(deg))) * scale, abs(math.sin(math.radians(deg))) * scale
        nw, nh = int(w * c + h * s + 0.5), int(w * s + h * c + 0.5)
        m[0, 2] += (nw - w) / 2; m[1, 2] += (nh - h) / 2
        size = (nw, nh)
    m[0, 2] += dx; m[1, 2] += dy
    return Homography(np.vstack([m, [0, 0, 1]]), size)


def slant(w, h, rng, strength, border):
    """A page photographed off-axis: each corner pulled in by up to `strength` of the side, a border round it."""
    bd = int(border * max(w, h))
    j = lambda: rng.uniform(0, strength)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[bd + j() * w, bd + j() * h], [bd + w - j() * w, bd + j() * h],
                      [bd + w - j() * w, bd + h - j() * h], [bd + j() * w, bd + h - j() * h]])
    return Homography(cv2.getPerspectiveTransform(src, dst), (w + 2 * bd, h + 2 * bd))


class BookCurl(Warp):
    """An open book's page: near the spine the paper bends away, so the text there is squeezed sideways, lifts
    (lines curve up or down) and darkens (the shading is done in `shade`).

    The spine is at the left or right edge. With u the distance from the spine as a share of the width, the page
    surface rises as z(u) = depth * exp(-u / reach); seen from above, the page coordinate u lands at the arc length
    folded flat, x(u) = u - squeeze * reach * exp(-u / reach) + const, which is monotonic, so the inverse is one
    np.interp. Lines bend by lift * z(u) * (y - h/2) / (h/2): a page held open bows outwards top and bottom.
    """

    def __init__(self, w, h, rng, side=None, reach=None, squeeze=None, lift=None):
        self.w, self.h, self.size = w, h, (w, h)
        self.side = side if side is not None else rng.choice(["left", "right"])
        self.reach = reach if reach is not None else rng.uniform(0.04, 0.14)
        self.squeeze = squeeze if squeeze is not None else rng.uniform(0.3, 0.9)
        self.lift = lift if lift is not None else rng.uniform(0.0, 0.05)
        u = np.linspace(0, 1, 2049)
        x = u - self.squeeze * self.reach * np.exp(-u / self.reach)
        x = (x - x[0]) / (x[-1] - x[0])                   # keep the page width
        self.u, self.x = u, x

    def _u(self, px):
        return px / self.w if self.side == "left" else 1 - px / self.w

    def _px(self, u):
        return u * self.w if self.side == "left" else (1 - u) * self.w

    def z(self, u):
        return np.exp(-u / self.reach)

    def points(self, p):
        p = np.asarray(p, np.float64).copy()
        u = np.clip(self._u(p[..., 0]), 0, 1)
        xu = np.interp(u, self.u, self.x)
        dy = self.lift * self.h * self.z(u) * (p[..., 1] - self.h / 2) / (self.h / 2)
        p[..., 0] = self._px(xu); p[..., 1] = p[..., 1] + dy
        return p

    def inverse_grid(self):
        xs = np.arange(self.w, dtype=np.float64); ys = np.arange(self.h, dtype=np.float64)
        xu = np.clip(self._u(xs), 0, 1)
        u = np.interp(xu, self.x, self.u)                 # output column -> page column
        sx = self._px(u)
        zz = self.z(u)
        # y_out = y + lift*h*z*(y - h/2)/(h/2)  =>  y = (y_out + lift*h*z) / (1 + 2*lift*z)
        k = self.lift * self.h * zz
        my = (ys[:, None] + k[None, :]) / (1 + 2 * self.lift * zz[None, :])
        mx = np.broadcast_to(sx[None, :], (self.h, self.w))
        return mx.astype(np.float32), my.astype(np.float32)

    def shade(self, w, h):
        """Brightness factor (h x w): the gutter darkens where the page turns away from the light."""
        u = np.clip(self._u(np.arange(w, dtype=np.float64)), 0, 1)
        f = 1 - 0.75 * self.z(u) ** 1.5
        return np.broadcast_to(f[None, :], (h, w)).astype(np.float32)


class Wave(Warp):
    """Paper that is not flat on the glass or the desk: a slow two-dimensional ripple of a few pixels."""

    def __init__(self, w, h, rng, amp=None, period=None):
        self.w, self.h, self.size = w, h, (w, h)
        self.amp = amp if amp is not None else rng.uniform(0.5, 0.004 * max(w, h) + 0.5)
        self.per = period if period is not None else rng.uniform(0.3, 1.2) * max(w, h)
        self.ph = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)

    def _d(self, x, y):
        dx = self.amp * np.sin(2 * math.pi * y / self.per + self.ph[0])
        dy = self.amp * np.sin(2 * math.pi * x / self.per + self.ph[1])
        return dx, dy

    def points(self, p):
        p = np.asarray(p, np.float64).copy()
        dx, dy = self._d(p[..., 0], p[..., 1])
        p[..., 0] += dx; p[..., 1] += dy
        return p

    def inverse_grid(self):
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float64)
        # small displacement: one fixed-point step inverts it to well under a pixel
        dx, dy = self._d(xx, yy)
        dx, dy = self._d(xx - dx, yy - dy)
        return (xx - dx).astype(np.float32), (yy - dy).astype(np.float32)


def warp_quads(warps: list[Warp], quads: np.ndarray, steps: int = 8) -> np.ndarray:
    """Quads (N x 4 x 2) through the warps. Bending warps can curve a straight edge, so each edge is sampled and
    the result is the rotated rectangle of minimum area round the warped samples, corners in the input's order
    (top-left first, clockwise)."""
    if len(quads) == 0:
        return quads.reshape(0, 4, 2)
    q = np.asarray(quads, np.float64)
    t = np.linspace(0, 1, steps, endpoint=False)
    edges = np.concatenate([q[:, i:i + 1] + (q[:, (i + 1) % 4:(i + 1) % 4 + 1] - q[:, i:i + 1]) * t[None, :, None]
                            for i in range(4)], axis=1)                # N x 4*steps x 2
    pts, corners = edges, q
    for w in warps:
        pts = w.points(pts); corners = w.points(corners)
    if all(isinstance(w, Homography) for w in warps):
        return corners.astype(np.float32)
    out = np.empty_like(corners)
    for i in range(len(q)):
        r = cv2.boxPoints(cv2.minAreaRect(pts[i].astype(np.float32)))
        # order the rectangle's corners like the warped original corners
        for k in range(4):
            out[i, k] = r[np.argmin(((r - corners[i, k]) ** 2).sum(1))]
    return out.astype(np.float32)
