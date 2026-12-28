// Where the sheet of paper ends in a phone photo: a port of khatkhan/sheet.py, which says why and how.
// Pure JavaScript, no DOM. g: the page in grey ({ w, h, data }).

const LONG = 480, BAND = 6, STEP = 14.0, SHARE = 0.85, CUT = 0.6, SLOPE = 0.16, BEYOND = 9, SIDES = 3, RIM = 4

function blocks(g, f) {                          // the mean of every f x f block, numpy's float64
  const h = Math.floor(g.h / f), w = Math.floor(g.w / f), d = new Float64Array(w * h)
  for (let y = 0; y < h * f; y++) for (let x = 0, o = Math.floor(y / f) * w; x < w * f; x++) d[o + Math.floor(x / f)] += g.data[y * g.w + x]
  for (let i = 0; i < d.length; i++) d[i] /= f * f
  return { w, h, d }
}

function view(s, side) {                         // the page turned so that the side asked for lies on the left
  if (side === 'left') return s
  const flip = side === 'right', w = flip ? s.w : s.h, h = flip ? s.h : s.w, d = new Float64Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
    d[y * w + x] = flip ? s.d[y * s.w + s.w - 1 - x] : s.d[(side === 'top' ? x : s.h - 1 - x) * s.w + y]
  return { w, h, d }
}

const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v))

function findSide(s, xText, spans, share = SHARE) {
  const { w: W, h: H, d: src } = s
  if (xText < 3) return null
  // rows averaged over five, then for every column the mean of BAND blocks from it on less the BAND blocks before it
  const N = xText + 1, D = new Float64Array(H * N), wide = new Float64Array(H * N), v = new Float64Array(W), c = new Float64Array(W + 2 * BAND + 1)
  for (let y = 0; y < H; y++) {
    v.fill(0)
    for (let k = -2; k <= 2; k++) { const o = clip(y + k, 0, H - 1) * W; for (let x = 0; x < W; x++) v[x] += src[o + x] }
    for (let x = 0; x < W + 2 * BAND; x++) c[x + 1] = c[x] + v[clip(x - BAND, 0, W - 1)] / 5
    for (let x = 1; x < N; x++) {
      // the brightest three blocks side by side in the BEYOND blocks before: past the sheet's edge the paper does not begin again
      let far = -Infinity
      for (let j = Math.max(0, x + BAND - BEYOND); j <= x + BAND - 3; j++) far = Math.max(far, (c[j + 3] - c[j]) / 3)
      D[y * N + x] = (c[x + 2 * BAND] - c[x + BAND]) / BAND - far < 0.5 * STEP ? 0 : (c[x + 2 * BAND] - 2 * c[x + BAND] + c[x]) / BAND
    }
    for (let x = 0; x < N; x++) {                // the paper waves by a block or two
      let m = -Infinity
      for (let k = -2; k <= 2; k++) m = Math.max(m, x + k < 0 || x + k >= N ? 0 : D[y * N + x + k])
      wide[y * N + x] = m
    }
  }
  const seen = []
  let y0, y1
  for ([y0, y1] of spans) {
    const rows = []
    for (let k = 0; k < 60; k++) { const r = Math.trunc(k === 59 ? y1 - 1 : y0 + k * ((y1 - 1 - y0) / 59)); if (r !== rows[rows.length - 1]) rows.push(r) }
    const lean = Math.trunc(SLOPE * (y1 - y0)), t = rows.map((r) => (r - y0) / Math.max(1, y1 - 1 - y0))
    for (let a = 1; a <= xText; a++) for (let b = Math.max(1, a - lean); b <= Math.min(xText, a + lean); b++) {
      let on = 0, q = 0
      for (let i = 0; i < rows.length; i++) {
        const z = wide[rows[i] * N + Math.floor(a + (b - a) * t[i] + 0.5)]
        if (z >= STEP) on++
        q += Math.min(z, 4 * STEP)
      }
      if (on / rows.length >= share) seen.push([q / rows.length, a, b])
    }
    if (seen.length) break
  }
  if (!seen.length) return null
  // the outermost of the clear ones: a photograph on the page has a straight side too, and lies further in
  const clear = 0.6 * seen.reduce((m, v) => Math.max(m, v[0]), -Infinity)
  let far = Infinity, best = null
  for (const [q, a, b] of seen) if (q >= clear) far = Math.min(far, a + b)
  for (const u of seen) if (u[0] >= clear && u[1] + u[2] <= far + 6 && (!best || u[0] > best[0] || (u[0] === best[0] && (u[1] > best[1] || (u[1] === best[1] && u[2] > best[2]))))) best = u
  const [, a, b] = best, out = new Int32Array(H)
  for (let r = 0; r < H; r++) {                  // the strongest step near the line, row by row: the wave of the paper
    const at = Math.floor(a + (b - a) * (r - y0) / Math.max(1, y1 - 1 - y0) + 0.5), lo = Math.max(1, at - 4), hi = Math.min(xText, at + 4)
    let k = -1
    for (let x = lo; x <= hi; x++) if (k < 0 || D[r * N + x] > D[r * N + k]) k = x
    out[r] = k >= 0 && D[r * N + k] >= STEP ? k : clip(at, 0, W)
  }
  return out
}

function percentile(a, q) {                      // numpy's, of float32 values
  const s = Float32Array.from(a).sort(), x = (s.length - 1) * q / 100, lo = Math.floor(x), hi = Math.ceil(x)
  return Math.fround(s[lo] + (s[hi] - s[lo]) * (x - lo))
}

export function findSheet(g, boxes) {
  // sheet.find: a mask { w, h, data }, 1 on the paper, or null when no sheet is seen. boxes: the lines that were read
  if (!boxes.length) return null
  const H = g.h, W = g.w, f = Math.max(1, Math.ceil(Math.max(H, W) / LONG)), s = blocks(g, f), { w, h } = s
  if (!w || !h) return null                      // a strip so narrow that not one block fits
  // where the text begins and ends; of many lines the outermost tenth may be the desk's grain taken for print
  const q = boxes.length >= 8 ? 10 : 0
  let [x0, y0, x1, y1] = [0, 1, 2, 3].map((k) => Math.trunc(percentile(boxes.map((b) => Math.fround(Math.fround(b[k]) / f)), k < 2 ? q : 100 - q)))
  x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(w, x1 + 1); y1 = Math.min(h, y1 + 1)
  const spans = (a, b, n) => {                   // a side is judged over a quarter of the picture at least
    const need = Math.trunc(0.25 * n) - (b - a)
    if (need <= 0) return [[a, b]]
    const half = Math.floor(need / 2)
    return [[half, half], [0, need], [need, 0]].map(([u, v]) => [Math.max(0, a - u), Math.min(n, b + v)])
  }
  const ys = spans(y0, y1, h), xs = spans(x0, x1, w)
  const turned = [[view(s, 'left'), x0, ys], [view(s, 'right'), w - x1, ys], [view(s, 'top'), y0, xs], [view(s, 'bottom'), h - y1, xs]]
  let side = turned.map((v) => findSide(...v))
  if (side.filter(Boolean).length < SIDES) return null
  side = side.map((u, k) => u || findSide(...turned[k], CUT))
  const [left, right, top, bottom] = side, m = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
    m[y * w + x] = (!left || x >= left[y] + RIM) && (!right || x < w - right[y] - RIM) && (!top || y >= top[x] + RIM) && (!bottom || y < h - bottom[x] - RIM) ? 1 : 0
  const out = new Uint8Array(W * H)
  for (let y = 0; y < H; y++) {
    const by = Math.floor(y / f)
    if (by >= h && bottom) continue
    const o = Math.min(by, h - 1) * w
    for (let x = 0; x < W; x++) { const bx = Math.floor(x / f); if (bx < w || !right) out[y * W + x] = m[o + Math.min(bx, w - 1)] }
  }
  for (const b of boxes) {                       // never a line that was read
    const xa = Math.max(0, Math.trunc(b[0])), xb = Math.min(W, Math.trunc(b[2]) + 1)
    for (let y = Math.max(0, Math.trunc(b[1])), e = Math.min(H, Math.trunc(b[3]) + 1); y < e; y++) if (xb > xa) out.fill(1, y * W + xa, y * W + xb)
  }
  return { w: W, h: H, data: out }
}

export function onEdge(mask, r, mh) {
  // sheet.on_edge: is this rule only the edge of the sheet?
  const { w: W, h: H, data } = mask, p = Math.trunc(mh), n = 24
  let near = 0
  for (let i = 0; i < n; i++) {
    const at = (a, b) => Math.trunc(i === n - 1 ? b : a + i * ((b - a) / (n - 1)))
    const x = clip(at(r[0], r[2]), 0, W - 1), y = clip(at(r[1], r[3]), 0, H - 1)
    let off = false
    for (let yy = Math.max(0, y - p); yy <= Math.min(H - 1, y + p) && !off; yy++) for (let xx = Math.max(0, x - p); xx <= Math.min(W - 1, x + p); xx++) if (!data[yy * W + xx]) { off = true; break }
    near += off
  }
  return near > 0.5 * n
}
