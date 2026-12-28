// From read lines to a document: a port of khatkhan/document.py. Pure JavaScript with no DOM, so it runs in Node.
//
//   const page = layoutPage(img, lines, widthPt, { save })    // one scanned page -> page
//   harmonise(pages, measure)                                   // letter sizes settled over the whole document
//
// img: { w, h, c: 3, data } RGB. lines: the reader's lines in reading order ({ box, text, conf, weakestDigit, unsure },
// and .nastaliq where the reader found Nastaliq). save(box) is called for every piece of the scan to keep as a
// picture, [x0, y0, x1, y1] in the pixels of the picture it is given as save(box, picture), and returns the name the
// picture goes by; cutting and encoding is the caller's. That picture is img itself, or img turned level when the page
// is turned (straight(): then every box of the page is in the straightened picture, and page.turn says by
// how many degrees). Each line's quad ({ quad: [[x, y] x 4] }, as the reader gives it) is what the turn is found from.
// tables (the Python reader's khatkhan.tables: { box, nRows, nCols, ruled, cells: [{ row, col, rowSpan, colSpan, box }] })
// slot in as in Python once the reader finds them.
//
// The page that comes out has the shape of document.Page.to_dict(), so Python's writers and scorers read it as is.
// The image routines below stand in for the OpenCV calls document.py makes; each says which.

import { raisedIn } from './numbers.js'
import { findSheet, onEdge } from './sheet.js'
import { flatten, offPage } from './flat.js'
import { lineEnds, margins } from './even.js'
import { pageAngle, MIN_TURN, move, findRules as findDrawn, rulesWithout, boxOf, adaptiveInk, morph1d, inkRuns } from './khatkhan.js'

export const HOPELESS = 0.6      // a line scored under this is kept as a picture of the scan: a logo or ruined print, not text
export const LINE_CONF = 0.90, DIGIT_CONF = 0.993     // under these a line or a number is shown as unsure
export const A4_W = 595.3, A4_H = 841.9

// ------------------------------------------------------------------------------------------------------------
// Numbers as numpy gives them

const r2 = (v) => Math.round(v * 100) / 100
function roundHalfEven(v) {                     // Python's round()
  const f = Math.floor(v), d = v - f
  if (Math.abs(d - 0.5) < 1e-9) return f % 2 === 0 ? f : f + 1
  return Math.round(v)
}
const trunc = Math.trunc                         // Python's int()
function median(a) {
  if (!a.length) return NaN
  const s = Float64Array.from(a).sort(), n = s.length
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
}
function medianU8(a) {                            // np.median of 8-bit values, by counting
  const hist = new Float64Array(256)
  for (let i = 0; i < a.length; i++) hist[a[i]]++
  const n = a.length, at = (k) => { let c = 0; for (let v = 0; v < 256; v++) { c += hist[v]; if (c > k) return v } return 255 }
  return n % 2 ? at((n - 1) / 2) : (at(n / 2 - 1) + at(n / 2)) / 2
}
function percentile(a, q) {                       // numpy's linear interpolation
  const s = Float64Array.from(a).sort(), x = (s.length - 1) * q / 100, lo = Math.floor(x), hi = Math.ceil(x)
  return s[lo] + (s[hi] - s[lo]) * (x - lo)
}
const midOf = (a) => a.slice().sort((x, y) => x - y)[Math.floor(a.length / 2)]     // sorted(a)[len(a) // 2]

// ------------------------------------------------------------------------------------------------------------
// Pictures: { w, h, data } with one byte a pixel for masks and grey

function grey(img) {                             // cv2.COLOR_RGB2GRAY, OpenCV's fixed point
  const n = img.w * img.h, g = new Uint8Array(n), d = img.data
  for (let i = 0, j = 0; i < n; i++, j += 3) g[i] = (d[j] * 4899 + d[j + 1] * 9617 + d[j + 2] * 1868 + 8192) >> 14
  return { w: img.w, h: img.h, data: g }
}

export function inkMask(img) {
  // cv2.adaptiveThreshold(grey, 1, MEAN_C, THRESH_BINARY_INV, 31, 15): ink where a pixel is 15 below the mean of its
  // 31 x 31 window, the edge repeated: the reader's own page ink (khatkhan.js)
  const g = img.c === 3 ? grey(img) : img, m = adaptiveInk(g, 31, 15)
  return { w: m.w, h: m.h, data: m.data }
}

function crop(m, x0, y0, x1, y1) {               // m[y0:y1, x0:x1], numpy's clipping
  x0 = Math.max(0, Math.min(m.w, x0)); x1 = Math.max(x0, Math.min(m.w, x1))
  y0 = Math.max(0, Math.min(m.h, y0)); y1 = Math.max(y0, Math.min(m.h, y1))
  const w = x1 - x0, h = y1 - y0, c = m.c || 1, d = new (m.data.constructor)(w * h * c)
  for (let y = 0; y < h; y++) d.set(m.data.subarray(((y0 + y) * m.w + x0) * c, ((y0 + y) * m.w + x1) * c), y * w * c)
  return { w, h, c, data: d, x0, y0 }
}
// numpy slice bounds: negative values count from the end
const sl = (v, n) => (v < 0 ? Math.max(0, n + v) : v)

// one row or column of a rectangular kernel len long, anchor in its middle (len // 2), as OpenCV: outside the picture
// counts as ink for erosion and as paper for dilation. khatkhan.js's passes (morph1d): run by run of ink along a row, and
// down a column by the last row each column held ink or paper.
const hpass = (m, len, erode) => (len <= 1 ? m : morph1d(m, len, 0, !erode))
const vpass = (m, len, erode) => (len <= 1 ? m : morph1d(m, len, 1, !erode))
// kw, kh: the kernel's width and height, as cv2's (width, height); a rectangle is a row then a column
const dilate = (m, kw, kh) => vpass(hpass(m, kw, false), kh, false)
const opening = (m, kw, kh) => hpass(vpass(vpass(hpass(m, kw, true), kh, true), kh, false), kw, false)
const closing = (m, kw, kh) => hpass(vpass(vpass(hpass(m, kw, false), kh, false), kh, true), kw, true)

function components(m, wantLabels = false) {
  // cv2.connectedComponentsWithStats, 8-connected: [[x, y, w, h, area]] by label from 1, labels numbered in the
  // order their first pixel comes in the scan (khatkhan.js's runs of ink)
  const { w, h, data } = m, R = inkRuns(data, w, h), st = [null]
  for (let c = 0; c < R.count; c++) st.push(null)
  const lab = wantLabels ? new Int32Array(w * h) : null
  for (let k = 0; k < R.n; k++) {
    const y = R.y[k], s = R.s[k], e = R.e[k], id = R.of[k] + 1
    const c = st[id] || (st[id] = [s, y, e - 1, y, 0])           // x0, y0, x1, y1 for now
    if (s < c[0]) c[0] = s; if (e - 1 > c[2]) c[2] = e - 1; if (y > c[3]) c[3] = y
    c[4] += e - s
    if (lab) lab.fill(id, y * w + s, y * w + e)
  }
  for (let id = 1; id < st.length; id++) { const c = st[id]; c[2] = c[2] - c[0] + 1; c[3] = c[3] - c[1] + 1 }
  return wantLabels ? [st, lab] : st
}

function resizeArea(m, tw, th) {
  // cv2.resize(INTER_AREA) of a 0/255 mask: each new pixel the mean of the old ones it covers, by covered area
  const { w, h, data } = m
  const taps = (n, tn) => {                       // flat: for each new pixel its first old one and their weights
    const s = n / tn, first = new Int32Array(tn), count = new Int32Array(tn), wts = []
    for (let i = 0; i < tn; i++) {
      const a = i * s, b = Math.min(n, a + s)
      first[i] = Math.min(n - 1, Math.floor(a))
      for (let k = first[i]; k < n && k < b; k++) { const v = Math.min(b, k + 1) - Math.max(a, k); if (v > 1e-9) { wts.push(v / (b - a)); count[i]++ } }
      if (!count[i]) { wts.push(1); count[i] = 1 }
    }
    return [first, count, Float32Array.from(wts)]
  }
  const [fx, cx, wx] = taps(w, tw), [fy, cy, wy] = taps(h, th)
  const rows = new Float32Array(h * tw)
  for (let y = 0; y < h; y++) {
    const o = y * w
    for (let x = 0, t = 0; x < tw; x++) {
      let s = 0
      for (let k = 0; k < cx[x]; k++, t++) s += data[o + fx[x] + k] * wx[t]
      rows[y * tw + x] = s
    }
  }
  const out = new Uint8Array(tw * th)
  // the vertical pass, summing whole rows
  const acc = new Float32Array(tw)
  for (let y = 0, t = 0; y < th; y++) {
    acc.fill(0)
    for (let k = 0; k < cy[y]; k++, t++) {
      const r = (fy[y] + k) * tw, c = wy[t]
      for (let x = 0; x < tw; x++) acc[x] += rows[r + x] * c
    }
    for (let x = 0; x < tw; x++) out[y * tw + x] = Math.min(255, Math.round(acc[x]))
  }
  return { w: tw, h: th, data: out }
}

function pad(m, k) {                             // cv2.copyMakeBorder, constant 0
  const w = m.w + 2 * k, h = m.h + 2 * k, d = new Uint8Array(w * h)
  for (let y = 0; y < m.h; y++) d.set(m.data.subarray(y * m.w, (y + 1) * m.w), (y + k) * w + k)
  return { w, h, data: d }
}

function distance(m) {
  // cv2.distanceTransform(DIST_L2, 3): OpenCV's 3 x 3 chamfer, 0.955 along and 1.3693 across
  const { w, h, data } = m, d = new Float32Array(w * h), A = Math.fround(0.955), B = Math.fround(1.3693), BIG = 1e9
  for (let i = 0; i < w * h; i++) d[i] = data[i] ? BIG : 0
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x
    if (!d[i]) continue
    let v = d[i]
    if (x > 0) v = Math.min(v, d[i - 1] + A)
    if (y > 0) {
      v = Math.min(v, d[i - w] + A)
      if (x > 0) v = Math.min(v, d[i - w - 1] + B)
      if (x < w - 1) v = Math.min(v, d[i - w + 1] + B)
    }
    d[i] = v
  }
  for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) {
    const i = y * w + x
    if (!d[i]) continue
    let v = d[i]
    if (x < w - 1) v = Math.min(v, d[i + 1] + A)
    if (y < h - 1) {
      v = Math.min(v, d[i + w] + A)
      if (x < w - 1) v = Math.min(v, d[i + w + 1] + B)
      if (x > 0) v = Math.min(v, d[i + w - 1] + B)
    }
    d[i] = v
  }
  return d
}

function otsu(vals) {                            // cv2.threshold(THRESH_OTSU) on 8-bit values: the threshold
  const hist = new Float64Array(256)
  for (const v of vals) hist[v]++
  const N = vals.length, scale = 1 / N
  let mu = 0
  for (let i = 0; i < 256; i++) mu += i * hist[i]
  mu *= scale
  let mu1 = 0, q1 = 0, maxSigma = 0, maxVal = 0
  const EPS = 1.1920929e-7
  for (let i = 0; i < 256; i++) {
    const p = hist[i] * scale
    mu1 *= q1; q1 += p
    const q2 = 1 - q1
    if (Math.min(q1, q2) < EPS || Math.max(q1, q2) > 1 - EPS) continue
    mu1 = (mu1 + i * p) / q1
    const mu2 = (mu - q1 * mu1) / q2, sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2)
    if (sigma > maxSigma) { maxSigma = sigma; maxVal = i }
  }
  return maxVal
}

function hsv(rgb) {                              // cv2.COLOR_BGR2HSV of one 8-bit colour: [h 0-180, s, v]
  const [r, g, b] = rgb.map((v) => Math.max(0, Math.min(255, trunc(v))))
  const v = Math.max(r, g, b), mn = Math.min(r, g, b), d = v - mn
  const s = v ? Math.round(255 * d / v) : 0
  let h = 0
  if (d) {
    if (v === r) h = 60 * (g - b) / d
    else if (v === g) h = 120 + 60 * (b - r) / d
    else h = 240 + 60 * (r - g) / d
    if (h < 0) h += 360
  }
  return [Math.round(h / 2) % 180, s, v]
}

// ------------------------------------------------------------------------------------------------------------
// The shape of a page (document.Piece, Row, Block, Page)

const piece = (text, box, unsure = [], base = 0, color = [], ground = []) => ({ text, box, unsure, base, color, ground })
const rowBase = (r) => r.pieces.reduce((a, p) => (p.box[2] - p.box[0] > a.box[2] - a.box[0] ? p : a)).base
const block = (kind, box, o = {}) => ({ kind, box, rows: [], align: 'both', indent: 0.0, column: [0.0, 0.0], size: 0.0, bold: false,
                                        pitch: 0.0, image: null, text: '', table: null, ...o })

const isAlpha = (c) => /\p{L}/u.test(c)
const DIGIT = /\p{Nd}/u
const conf = (l) => l.conf
const weakest = (l) => (l.weakestDigit !== undefined ? l.weakestDigit : l.weakest_digit)

// Every span of a line that must be shown as unsure: the whole line when its score is low, else its unsure words and
// its numbers when a digit is weak (the same rule as `khatkhan read`).
export function marks(line) {
  if (conf(line) < LINE_CONF || line.nastaliq) return [[0, line.text.length]]
  const spans = (line.unsure || []).map((s) => [s[0], s[1]])
  const wd = weakest(line)
  if (wd !== null && wd !== undefined && wd < DIGIT_CONF)
    for (const m of line.text.matchAll(/\S*\p{Nd}\S*/gu)) spans.push([m.index, m.index + m[0].length])
  const seen = new Set(), uniq = []
  for (const s of spans) { const k = s.join(','); if (!seen.has(k)) { seen.add(k); uniq.push(s) } }
  uniq.sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const out = []
  for (const [a, b] of uniq) {
    if (out.length && a < out[out.length - 1][1]) out[out.length - 1] = [out[out.length - 1][0], Math.max(b, out[out.length - 1][1])]
    else out.push([a, b])
  }
  return out
}

// ------------------------------------------------------------------------------------------------------------
// Ink

function tighten(ink, box) {
  // (ink box, baseline) of a detected line: the baseline is the row most of the ink lies on; the sides are the first
  // and last columns with ink, specks left out
  const H = ink.h, W = ink.w
  let [x0, y0, x1, y1] = box.map(roundHalfEven)
  x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(W, x1); y1 = Math.min(H, y1)
  const sub = crop(ink, x0, y0, x1, y1), sw = sub.w, sh = sub.h, d = sub.data
  const any = () => { for (let i = 0; i < d.length; i++) if (d[i]) return true; return false }
  if (d.length && any()) {
    const band = []
    for (let y = 0; y < sh; y++) { let s = 0; for (let x = 0; x < sw; x++) s += d[y * sw + x]; band.push(s / sw > 0.8) }
    if (band.some(Boolean) && !band.every(Boolean))     // a rule or a coloured strip's edge caught in the box, not letters
      for (let y = 0; y < sh; y++) if (band[y]) d.fill(0, y * sw, (y + 1) * sw)
  }
  if (!d.length || !any()) return [box.map(Number), Number(box[3])]
  const colSum = new Float64Array(sw), rowSum = new Float64Array(sh)
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) if (d[y * sw + x]) { colSum[x]++; rowSum[y]++ }
  const lim = Math.max(1, 0.04 * (y1 - y0))
  const cols = [], rows = []
  for (let x = 0; x < sw; x++) if (colSum[x] >= lim) cols.push(x)
  for (let y = 0; y < sh; y++) if (rowSum[y] >= 1) rows.push(y)
  if (!cols.length) return [box.map(Number), Number(box[3])]
  const h = y1 - y0, lo = trunc(0.35 * h)         // a band of dots or a kaf's bar above is never the baseline
  let base = h
  if (h > 6) {
    let best = -1, bi = 0
    for (let y = lo; y < sh; y++) {
      const v = (y > 0 ? rowSum[y - 1] : 0) + rowSum[y] + (y < sh - 1 ? rowSum[y + 1] : 0)
      if (v > best) { best = v; bi = y }
    }
    base = lo + (bi - lo)
  }
  return [[x0 + cols[0], y0 + rows[0], x0 + cols[cols.length - 1] + 1, y0 + rows[rows.length - 1] + 1], y0 + base + 1]
}

function bullet(ink, box, text, solid = false) {
  // the box of a list's bullet that the line finder took into the line and the reader passed over: a small round
  // thing alone at the right end, half way up. Its ink would otherwise count as the line's width. solid: half of its
  // square is ink at least, or it is a small word («به» at the start of a paragraph passes for a dot)
  const [x0, y0, x1, y1] = box.map(trunc)
  const sub = crop(ink, x0, y0, x1, y1), h = y1 - y0
  if (!text || !(isAlpha(text[0]) || '«("'.includes(text[0])) || sub.w < 3 * h || h < 8) return null
  const on = new Array(sub.w).fill(false)
  for (let y = 0; y < sub.h; y++) for (let x = 0; x < sub.w; x++) if (sub.data[y * sub.w + x]) on[x] = true
  let n = on.length - 1
  while (n > 0 && !on[n]) n--
  let a = n
  while (a > 0 && on[a]) a--
  let g = a
  while (g > 0 && !on[g]) g--
  const ys = []
  for (let y = 0; y < sub.h; y++) { let s = 0; for (let x = a + 1; x < n + 1; x++) s += sub.data[y * sub.w + x]; if (s) ys.push(y) }
  if (!ys.length) return null         // print too faint for the ink mask
  const w = n - a, t = ys[ys.length - 1] - ys[0] + 1, mid = (ys[0] + ys[ys.length - 1]) / 2
  if (a - g < 0.35 * h || !(0.1 * h <= w && w <= 0.6 * h) || t > 1.6 * w || w > 1.6 * t || !(0.25 * h < mid && mid < 0.85 * h)) return null
  if (solid) {
    let s = 0
    for (let y = ys[0]; y <= ys[ys.length - 1]; y++) for (let x = a + 1; x < n + 1; x++) s += sub.data[y * sub.w + x]
    if (s < 0.5 * t * w) return null
  }
  return [x0 + a + 1, y0 + ys[0], x0 + n + 1, y0 + ys[ys.length - 1] + 1]
}

// document._shorter: the line with `text`, its own from the character `start` on, every place in it moved along
function shorter(l, text, start) {
  const n = text.length
  return { ...l, text, unsure: (l.unsure || []).filter(([a, b]) => b > start && a - start < n).map(([a, b]) => [Math.max(0, a - start), Math.min(n, b - start)]),
    raised: (l.raised || []).map(([a, ...q]) => [Math.min(n, Math.max(0, a - start)), ...q]) }
}

const isSpace = (c) => /^\s+$/u.test(c)
// what an ornament is read as: a sign or the round zero, never another digit or a letter (document.SIGN)
const SIGN = /^(?:[^\p{L}\p{N}\s]|[_۰٠0])$/u

function withoutRules(ink, rules, boxes, mh) {
  // the ink less the level rules that run along the whole of a line's box (document._without_rules)
  const H = ink.h, W = ink.w, n = Math.max(24, trunc(1.2 * mh))
  let out = ink
  for (const r of rules) {
    if (r[2] - r[0] <= r[3] - r[1]) continue
    for (const b of boxes) {
      if (overlap(r[0], r[2], b[0], b[2]) < 0.9 * (b[2] - b[0]) || overlap(r[1] - 2, r[3] + 2, b[1], b[3]) <= 0) continue
      const ya = Math.max(0, trunc(r[1]) - 2), yb = Math.min(H, trunc(r[3]) + 3), xa = Math.max(0, trunc(b[0]) - n), xb = Math.min(W, trunc(b[2]) + n)
      if (yb <= ya || xb <= xa) continue
      // long level runs of ink only: a letter's foot that reaches the rule stays
      const w = xb - xa + 2 * n, h = yb - ya + 2, P = { w, h, data: new Uint8Array(w * h) }
      for (let y = ya; y < yb; y++) P.data.set(ink.data.subarray(y * W + xa, y * W + xb), (y - ya + 1) * w + n)
      const m = dilate(closing(opening(P, n, 1), n, 1), 1, 3)
      if (out === ink) out = { w: W, h: H, data: new Uint8Array(ink.data) }
      const u = Math.max(0, trunc(b[0]) - 1), v = Math.min(W, trunc(b[2]) + 2)
      for (let y = ya; y < yb; y++) for (let x = u; x < v; x++) if (m.data[(y - ya + 1) * w + n + x - xa]) out.data[y * W + x] = 0
    }
  }
  return out
}

// of the line's ink height: the white between letters and an ornament, and how much wider than the signs read there it is
const APART = 0.18, WIDER = 0.6

function headings(boxes, rules, mh) {
  // for each line's box: [x0, x1] of its column's text when the line has the place of a heading, else null
  // (document._headings): only such a line may lose what an ornament was read as
  const n = boxes.length, yc = boxes.map((b) => (b[1] + b[3]) / 2)
  return boxes.map((b, i) => {
    if (boxes.some((c, j) => j !== i && sameRow(b, c))) return null
    const mine = [...boxes.keys()].filter((j) => j !== i && overlap(b[0], b[2], boxes[j][0], boxes[j][2]) > 0).sort((p, q) => yc[p] - yc[q])
    const over = mine.filter((j) => yc[j] < yc[i]), under = mine.filter((j) => yc[j] > yc[i])
    if (!over.length || !under.length) return null
    // the text it heads, or the text over it: the lines next to it that are nearly as wide as the widest of them
    let wide = null, some
    for (some of [under.slice(0, 10), over.slice(-10)]) {
      const most = Math.max(...some.map((j) => boxes[j][2] - boxes[j][0])), w = some.filter((j) => boxes[j][2] - boxes[j][0] >= 0.85 * most)
      if (w.length >= 2 && most >= 8 * mh) { wide = w; break }
    }
    if (!wide) return null
    const steps = some.slice(1).map((q, j) => [some[j], q]).filter(([p, q]) => !sameRow(boxes[p], boxes[q])).map(([p, q]) => yc[q] - yc[p]).sort((p, q) => p - q)
    const pitch = steps.length ? Math.max(mh, steps[steps.length >> 1]) : 1.5 * mh
    const white = (j) => {
      const lo = Math.min(yc[i], yc[j]), hi = Math.max(yc[i], yc[j])
      return hi - lo >= 1.2 * pitch || rules.some((r) => r[2] - r[0] > r[3] - r[1] && lo < (r[1] + r[3]) / 2 && (r[1] + r[3]) / 2 < hi &&
        overlap(r[0], r[2], b[0], b[2]) > 0.5 * (b[2] - b[0]))
    }
    return white(over[over.length - 1]) && white(under[0]) ? [0, 2].map((k) => median(wide.map((j) => boxes[j][k]))) : null
  })
}

function central(col, u, v, p, q) {
  // a heading's letters, u to v, in a line from p to q: short beside the column, clear of its edges, in its middle (document._central)
  const w = col[1] - col[0], mid = (col[0] + col[1]) / 2
  return v - u <= 0.7 * w && Math.min(u - col[0], col[1] - v) >= 0.12 * w && (Math.abs((u + v) / 2 - mid) <= 0.08 * w || Math.abs((p + q) / 2 - mid) <= 0.04 * w)
}

function mayBe(c, w, t, h) {
  // could ink w wide and t tall be the sign or the letter that was read there, in a line h tall (document._may_be)?
  if ('-–—ـ_'.includes(c)) return t <= 0.3 * h
  if ('.،,·•۰٠0'.includes(c)) return w <= 0.45 * h && t <= 0.55 * h
  if (isAlpha(c)) return w <= 1.3 * h && t >= 0.2 * h
  return w <= 0.7 * h
}

function beside(ink, box, l, col = null) {
  // { sides: [the ink box left of the letters or null, right of them], text: without what was read there, off: characters taken off its
  // start and its end }: ink that stands apart from the outermost letters, where nothing or only signs were read, is an
  // ornament of however many pieces (document._beside). Nothing read is taken off a line that is no heading (col:
  // headings), nor when the ink next to the letters can be what was read there: in doubt the text stays
  const none = { sides: [null, null], text: l.text, off: [0, 0] }
  const [x0, y0, x1, y1] = box.map(trunc), sub = crop(ink, x0, y0, x1, y1), h = y1 - y0, spots = l.spots
  if (!spots || !spots.length || h < 8 || sub.w < 1.5 * h) return none
  const lx = l.box[0], lw = l.box[2] - l.box[0], at = [], ends = new Set([0])
  for (const [c, u] of spots) if (isSpace(c)) ends.add(at.length); else at.push([c, lx + u * lw - x0])
  ends.add(at.length)
  // a zero in a number with another digit is a digit («673.000.000»)
  const number = new Set(), text = at.map(([c]) => [...c][0])
  for (let a = 0; a < text.length; a++) {
    if (!DIGIT.test(text[a])) continue
    let b = a + 1
    while (b < text.length && (DIGIT.test(text[b]) || '.,:/٫٬،-'.includes(text[b]))) b++
    if (text.slice(a, b).some((c) => !'۰٠0'.includes(c))) for (let i = a; i < b; i++) number.add(i)
    a = b - 1
  }
  // and a letter alone between two spaces is what some ornaments are read as («ه» for a ring and an arrow)
  const lone = new Set(at.map((_, i) => i).filter((i) => /^\p{L}+$/u.test(at[i][0]) && ends.has(i) && ends.has(i + 1)))
  const solid = at.filter(([c], i) => number.has(i) || (!lone.has(i) && !SIGN.test(c))).map(([, x]) => x)
  if (!solid.length) return none
  const on = []
  for (let x = 0; x < sub.w; x++) { let s = 0; for (let y = 0; y < sub.h; y++) s += sub.data[y * sub.w + x]; if (s >= Math.max(1, 0.04 * h)) on.push(x) }
  if (!on.length) return none
  const a = [on[0]], b = []                      // the groups of ink, left to right
  for (let i = 1; i < on.length; i++) if (on[i] - on[i - 1] > APART * h) { b.push(on[i - 1] + 1); a.push(on[i]) }
  b.push(on[on.length - 1] + 1)
  const rowsOf = (u, v) => { let t = -1, e = -1; for (let y = 0; y < sub.h; y++) for (let x = u; x < v; x++) if (sub.data[y * sub.w + x]) { if (t < 0) t = y; e = y; break } return [t, e] }
  // each letter's own group is the nearest: wide-set digits are read a little beside themselves
  const near = (x) => { let g = 0, d = Infinity; a.forEach((_, i) => { const v = Math.max(0, a[i] - x, x - b[i]); if (v < d) { d = v; g = i } }); return g }
  // a colon or a bracket whose ink has the size of one is one («شغل :», «( ۱ )»), whatever stands beyond it
  for (const [c, x] of at) {
    if (!':؛()[]'.includes(c)) continue
    const g = near(x), [y, z] = rowsOf(a[g], b[g]), t = z - y + 1, w = b[g] - a[g]
    if (':؛'.includes(c) ? w <= 0.35 * h && t > 1.5 * w : w <= 0.5 * h && t > 1.8 * w) solid.push(x)
  }
  const mine = solid.map(near), e = 0.15 * h, tall = (g) => { const [y, z] = rowsOf(a[g], b[g]); return z - y + 1 }
  let first = Math.min(...mine), last = Math.max(...mine)
  // and so is each sign or lone letter next to them, outwards, as long as the ink can be it
  const read = new Map()
  for (const [i, [, x]] of at.entries()) { const g = near(x); if (!read.has(g)) read.set(g, []); read.get(g).push(text[i]) }
  const fits = (g) => read.has(g) && read.get(g).some((c) => mayBe(c, b[g] - a[g], tall(g), h))
  // a dot the reader passed over («. . .») does not end them
  const dot = (g) => !read.has(g) && b[g] - a[g] <= 0.3 * h && tall(g) <= 0.3 * h
  while (first > 0 && (fits(first - 1) || (first > 1 && dot(first - 1) && fits(first - 2)))) first--
  while (last < a.length - 1 && (fits(last + 1) || (last < a.length - 2 && dot(last + 1) && fits(last + 2)))) last++
  const heads = col && central(col, x0 + a[first], x0 + b[last], x0 + a[0], x0 + b[b.length - 1])
  const sides = [null, null], off = [0, 0]
  for (const [k, [u, v]] of [[0, first], [last + 1, a.length]].entries()) {
    if (u === v) continue
    const p = a[u], q = b[v - 1]
    const there = at.map((_, i) => i).filter((i) => { const x = at[i][1], g = near(x); return (p - e <= x && x <= q + e) || (u <= g && g < v) })
    if (there.length && !heads) continue
    let signs = there.length, one = there.filter((i) => lone.has(i)).length
    const dashes = there.filter((i) => '-–—ـ_'.includes(text[i])).length
    // a dash is as long as it likes, a letter twice as wide as a sign; the blank of a form is long, level and thin
    let blank = 0
    for (let g = u; g < v; g++) if (b[g] - a[g] > 0.3 * h && tall(g) <= 0.15 * h) blank += b[g] - a[g]
    if (q - p - blank - (0.45 * (signs + one) + 1.2 * dashes) * h < WIDER * h) continue
    // the signs read there go with it: from the text's start for what stands right of the letters, else from its end
    const t = k === 1 ? [...l.text] : [...l.text].reverse()
    let n = 0
    while (signs && n < t.length && (isSpace(t[n]) || SIGN.test(t[n]) || (one && isAlpha(t[n]) && n + 1 < t.length && isSpace(t[n + 1])))) {
      if (!isSpace(t[n])) signs--
      if (isAlpha(t[n])) one--
      n++
    }
    if (signs) continue         // the text's end is not what was read on this ink: in doubt it stays
    while (n && n < t.length && isSpace(t[n])) n++
    const [top, bot] = rowsOf(p, q)
    sides[k] = [x0 + p, y0 + top, x0 + q, y0 + bot + 1]
    off[1 - k] = t.slice(0, n).join('').length
  }
  return off[0] + off[1] < l.text.length ? { sides, text: l.text.slice(off[0], l.text.length - off[1]), off } : none
}

const TWINS = 0.6                // how much of their ink two ornaments share, laid on each other as they are or mirrored

function ornaments(ink, box, text) {
  // the boxes of the two ornaments a heading stands between, or none (document._ornaments)
  const [x0, y0, x1, y1] = box.map(trunc), sub = crop(ink, x0, y0, x1, y1), h = y1 - y0
  if (h < 8 || sub.w < 3 * h || !text || !isAlpha(text[0]) || !isAlpha(text[text.length - 1])) return []
  const on = []
  for (let x = 0; x < sub.w; x++) { let s = 0; for (let y = 0; y < sub.h; y++) s += sub.data[y * sub.w + x]; if (s >= Math.max(1, 0.04 * h)) on.push(x) }
  const gaps = on.slice(1).map((x, i) => x - on[i]), words = text.split(/\s+/).filter(Boolean)
  const cut = [...gaps.keys()].filter((i) => gaps[i] > 0.33 * h)
  if (cut.length < 2 || (words.length > 1 && words[0] === words[words.length - 1])) return []
  const c0 = cut[0], c1 = cut[cut.length - 1]
  if (Math.min(gaps[c0], gaps[c1]) < 1.25 * Math.max(0, ...gaps.slice(c0 + 1, c1))) return []
  // no more groups of ink than words read: the outer two are words themselves
  const wide = Math.min(0.33 * h, 0.5 * Math.min(gaps[c0], gaps[c1]))
  if (gaps.filter((g) => g > wide).length + 1 <= words.length) return []
  const ends = [[on[0], on[c0] + 1], [on[c1 + 1], on[on.length - 1] + 1]], [wa, wb] = ends.map(([u, v]) => v - u), inner = on[c1] + 1 - on[c0 + 1]
  if (Math.min(wa, wb) < 0.4 * h || Math.max(wa, wb) > 1.25 * Math.min(wa, wb) || Math.max(wa, wb) > 4 * h || inner < h) return []
  const out = [], own = []
  for (const [u, v] of ends) {
    let top = -1, bot = -1
    for (let y = 0; y < sub.h; y++) for (let x = u; x < v; x++) if (sub.data[y * sub.w + x]) { if (top < 0) top = y; bot = y; break }
    own.push(crop(sub, u, top, v, bot + 1)); out.push([x0 + u, y0 + top, x0 + v, y0 + bot + 1])
  }
  if (Math.max(own[0].h, own[1].h) > 1.25 * Math.min(own[0].h, own[1].h)) return []
  const S = 16, [p, q] = own.map((o) => shrunk(o, S))
  const alike = (f) => { let a = 0, b = 0; for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const u = p[y * S + x], v = q[y * S + f(x)]; a += Math.min(u, v); b += Math.max(u, v) } return a / Math.max(1 / 255, b) }
  return Math.max(alike((x) => x), alike((x) => S - 1 - x)) >= TWINS ? out : []
}

function shrunk(m, S) {                          // the share of ink in each cell of an S x S grid laid over a mask
  const out = new Float64Array(S * S), fx = m.w / S, fy = m.h / S
  for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) {
    let s = 0
    for (let y = Math.floor(j * fy); y < Math.min(m.h, (j + 1) * fy); y++) {
      const wy = Math.min(y + 1, (j + 1) * fy) - Math.max(y, j * fy)
      for (let x = Math.floor(i * fx); x < Math.min(m.w, (i + 1) * fx); x++) if (m.data[y * m.w + x]) s += wy * (Math.min(x + 1, (i + 1) * fx) - Math.max(x, i * fx))
    }
    out[j * S + i] = s / fx / fy
  }
  return out
}

function coloured(c) {                           // a printed colour, not grey, nor the yellow or brown of old paper
  const [h, s, v] = hsv(c)
  return s > 70 && v > 40 && !(8 <= h && h <= 32 && v > 120)
}
const toRgb = (c) => c.map((v) => trunc(v))

// In colour beside `by`, the paper under the same light: a warm lamp makes black print brown, but against the paper's
// own share of each colour it is black (document._tinted)
const TINT = 0.3
function tinted(c, by) {
  const r = c.map((v, i) => v / Math.max(1, by[i]))
  return Math.max(...r) - Math.min(...r) > TINT
}

function colours(img, box, page, photo = false) {
  // (ink, ground) of a line, each empty when it is ordinary: black on the page's own paper. photo: the light is not the
  // scanner's white, so a colour is told against the paper beside it
  const [x0, y0, x1, y1] = box.map(trunc)
  const sub = crop(img, Math.max(0, x0), Math.max(0, y0), x1, y1)
  const n = sub.w * sub.h
  if (!n) return [[], []]
  const d = sub.data, lum = new Float32Array(n), l8 = new Uint8Array(n)
  for (let i = 0, j = 0; i < n; i++, j += 3) {
    lum[i] = Math.fround(Math.fround(Math.fround(d[j + 2] * Math.fround(0.114)) + Math.fround(d[j + 1] * Math.fround(0.587))) + Math.fround(d[j] * Math.fround(0.299)))
    l8[i] = trunc(lum[i])
  }
  const t = otsu(l8)
  let nd = 0
  const dark = new Uint8Array(n)
  for (let i = 0; i < n; i++) if (lum[i] <= t) { dark[i] = 1; nd++ }
  const light = nd / n > 0.5                     // the fewer are the letters
  let nl = 0
  for (let i = 0; i < n; i++) if (dark[i] ? !light : light) nl++
  if (nl < 20 || n - nl < 20) return [[], []]
  const ll = new Float32Array(nl), letters = new Int32Array(nl), rest = new Int32Array(n - nl)
  for (let i = 0, a = 0, b = 0; i < n; i++) if (dark[i] ? !light : light) { ll[a] = lum[i]; letters[a++] = i } else rest[b++] = i
  const cut = percentile(ll, light ? 60 : 40)
  const core = letters.filter((_, k) => (light ? ll[k] >= cut : ll[k] <= cut))   // without the soft edges
  const med = (ix) => [0, 1, 2].map((c) => { const v = new Uint8Array(ix.length); for (let k = 0; k < ix.length; k++) v[k] = d[3 * ix[k] + c]; return medianU8(v) })
  const ink = med(core), ground = med(rest)
  if (photo) {
    const k = Math.max(...ground) / Math.max(1, ...page), lit = page.map((v) => v * k), off = tinted(ground, lit)
    return [tinted(ink, off ? lit : ground) || (light && off) ? toRgb(ink) : [], off ? toRgb(ground) : []]
  }
  const other = coloured(ground) && Math.max(...[0, 1, 2].map((c) => Math.abs(ground[c] - page[c]))) > 40
  return [coloured(ink) || (light && (other || coloured(page))) ? toRgb(ink) : [], other ? toRgb(ground) : []]
}

function stroke(ink, box) {
  // typical pen width in a box: twice the mean distance to paper along the strokes' middle
  const [x0, y0, x1, y1] = box.map(trunc)
  const sub = crop(ink, Math.max(0, x0), Math.max(0, y0), x1, y1)
  if (!sub.data.length || !sub.data.some((v) => v)) return 0.0
  const p = pad(sub, 1), d = distance(p), w = p.w, h = p.h
  let s = 0, k = 0
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = d[y * w + x]
    if (v <= 0) continue
    let top = v
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx
      if (yy >= 0 && yy < h && xx >= 0 && xx < w && d[yy * w + xx] > top) top = d[yy * w + xx]
    }
    if (v >= top) { s += v; k++ }
  }
  return k ? 2 * s / k : 0.0
}

// ------------------------------------------------------------------------------------------------------------
// Lines to rows to blocks

const overlap = (a0, a1, b0, b1) => Math.min(a1, b1) - Math.max(a0, b0)
function sameRow(a, b) {
  const h = Math.min(a[3] - a[1], b[3] - b[1])
  return h > 0 && overlap(a[1], a[3], b[1], b[3]) >= 0.5 * h
}
const union = (bs) => [Math.min(...bs.map((b) => b[0])), Math.min(...bs.map((b) => b[1])), Math.max(...bs.map((b) => b[2])), Math.max(...bs.map((b) => b[3]))]
// a right-to-left letter (bidi class R or AL), as bidi._rtl: Python's unicodedata (Unicode 17.0.0) for the BMP, as
// start, end pairs
const RTL_RANGES = [
  0x590, 0x590, 0x5BE, 0x5BE, 0x5C0, 0x5C0, 0x5C3, 0x5C3, 0x5C6, 0x5C6, 0x5C8, 0x5FF, 0x608, 0x608, 0x60B, 0x60B,
  0x60D, 0x60D, 0x61B, 0x64A, 0x66D, 0x66F, 0x671, 0x6D5, 0x6E5, 0x6E6, 0x6EE, 0x6EF, 0x6FA, 0x710, 0x712, 0x72F,
  0x74B, 0x7A5, 0x7B1, 0x7EA, 0x7F4, 0x7F5, 0x7FA, 0x7FC, 0x7FE, 0x815, 0x81A, 0x81A, 0x824, 0x824, 0x828, 0x828,
  0x82E, 0x858, 0x85C, 0x88F, 0x892, 0x896, 0x8A0, 0x8C9, 0x200F, 0x200F, 0xFB1D, 0xFB1D, 0xFB1F, 0xFB28, 0xFB2A,
  0xFBC2, 0xFBD3, 0xFD3D, 0xFD50, 0xFD8F, 0xFD92, 0xFDC7, 0xFDF0, 0xFDFC, 0xFE70, 0xFEFE,
]
const RTL = new Uint8Array(0x10000)
for (let i = 0; i < RTL_RANGES.length; i += 2) RTL.fill(1, RTL_RANGES[i], RTL_RANGES[i + 1] + 1)
export const isRtl = (c) => RTL[c.charCodeAt(0)] === 1
export const hasRtl = (s) => { for (const c of s) if (isRtl(c)) return true; return false }

// pieces: [piece, detector box] in reading order. Two that follow each other on one row, the second left of the first,
// are one printed line; a gap under 1.2 line heights is a word space the detector cut at.
export function toRows(pieces) {
  const out = []
  let cur = []
  for (const [p, db] of pieces) {
    const last = cur[cur.length - 1]
    if (last && sameRow(last[1], db) && db[2] <= last[1][0] + 0.5 * (db[3] - db[1])) {
      const [q, qb] = last
      const h = Math.min(qb[3] - qb[1], db[3] - db[1])
      if (q.box[0] - p.box[2] < 1.2 * h) {
        const big = q.box[2] - q.box[0] >= p.box[2] - p.box[0] ? q : p
        // the right one is read first, but with no Persian letter in either the left one is
        const [f, g] = hasRtl(q.text + p.text) ? [q, p] : [p, q]
        const n = f.text.length + 1
        const one = piece(f.text + ' ' + g.text, union([q.box, p.box]), [...f.unsure, ...g.unsure.map(([a, b]) => [a + n, b + n])], big.base, big.color, big.ground)
        if (f.from && g.from) one.from = [...f.from, ...g.from.map(([l, a, b]) => [l, a + n, b + n])]
        cur[cur.length - 1] = [one, union([qb, db])]
      } else cur.push([p, db])
      continue
    }
    if (cur.length) out.push(cur)
    cur = [[p, db]]
  }
  if (cur.length) out.push(cur)
  return out.map((c) => ({ pieces: c.map(([p]) => p), box: union(c.map(([p]) => p.box)) }))
}

function runs(rows, mh, group = null) {
  // rows in reading order cut into runs that stand in one text column. beside: another row stands level with this
  // one and apart from it, so it is inside a set of columns. group: a row of another group (a ruled box) never goes
  // on a run
  const n = rows.length, B = rows.map((r) => r.box)
  const beside = B.map((b, i) => B.some((c, j) => j !== i && sameRow(b, c) && overlap(b[0], b[2], c[0], c[2]) < 0))
  const out = []
  let cur = [], ext = null
  for (let i = 0; i < n; i++) {
    if (cur.length) {
      const p = B[cur[cur.length - 1]]
      const ov = overlap(p[0], p[2], B[i][0], B[i][2])
      let ok = B[i][1] > p[1] && ov > 0.3 * Math.min(p[2] - p[0], B[i][2] - B[i][0]) && B[i][1] - p[3] < 4 * mh
      if (ok && beside[i] !== beside[cur[cur.length - 1]]) {
        const within = B[i][0] >= ext[0] - 0.7 * mh && B[i][2] <= ext[2] + 0.7 * mh
        if (beside[i]) ok = within && Math.abs(B[i][0] - ext[0]) < mh && Math.abs(B[i][2] - ext[2]) < mh   // into columns: only a row as wide as the run
        else ok = within                                                                                  // past the end of the shorter column
      }
      if (!ok || (group && group[i] !== group[cur[cur.length - 1]])) { out.push(cur); cur = [] }
    }
    cur.push(i)
    ext = union(cur.map((k) => B[k]))
  }
  if (cur.length) out.push(cur)
  return [out, beside]
}

export function toBlocks(rows, group = null, frames = null) {
  // group: for each row the ruled box it stands in, or null; frames: x0, x1 of each box. The rows of a box are blocks
  // of their own, measured against the box and not the page
  if (!rows.length) return []
  const mh = Math.max(1.0, midOf(rows.map((r) => r.box[3] - r.box[1])))
  const [rs0, beside] = runs(rows, mh, group)
  // a speck read as a row (a dot or a stray mark in a corner) does not set the page's edges: one 5 pt wide at a letter's
  // bottom left stood 21 pt left of the text, and with rows measured straight its eight lines all came out
  // "short", each a paragraph of its own (document.to_blocks)
  const wide = rows.filter((r) => r.box[2] - r.box[0] >= mh)
  const page = union((wide.length ? wide : rows).map((r) => r.box))
  const out = []
  for (const run of rs0) {
    const rs = run.map((i) => rows[i])
    const own = union(rs.map((r) => r.box))
    // a box holds labels more often than a paragraph: a line set larger than the next keeps its own size
    const boxed = !!group && group[run[0]] !== null
    let col
    if (boxed) col = [...frames[group[run[0]]]]
    else if (run.some((i) => beside[i])) {
      const right = rs.map((r) => r.box[2]).sort((a, b) => a - b), left = rs.map((r) => r.box[0]).sort((a, b) => a - b)
      col = rs.length >= 5 ? [left[Math.floor(left.length / 10)], right[right.length - 1 - Math.floor(right.length / 10)]] : [own[0], own[2]]
    } else col = [page[0], page[2]]
    const gaps = rs.slice(1).map((b, k) => rowBase(b) - rowBase(rs[k]))
    const pitch = gaps.length ? midOf(gaps) : 0.0
    const shape = (r) => {
      const sl = r.box[0] - col[0], sr = col[1] - r.box[2]
      if (sl > 1.5 * mh && sr > 1.5 * mh && Math.abs(sl - sr) < Math.max(mh, 0.12 * (col[1] - col[0]))) return 'center'
      if (sr > 0.35 * (col[1] - col[0]) && sl < 2 * mh) return 'left'
      return sl < 1.2 * mh ? 'full' : 'short'
    }
    let cur = [], prev = null
    const flush = () => { if (cur.length) out.push(makeBlock(cur.slice(), col, mh, shape, pitch)); cur = [] }
    for (const r of rs) {
      const s = shape(r)
      if (prev) {
        const ps = shape(prev), d = rowBase(r) - rowBase(prev), hr = (r.box[3] - r.box[1]) / Math.max(1.0, prev.box[3] - prev.box[1])
        const indented = col[1] - r.box[2] > 0.7 * mh && col[1] - prev.box[2] < 0.5 * mh
        const tabbed = r.pieces.length > 1 || prev.pieces.length > 1
        if ((s === 'center') !== (ps === 'center') || (s === 'left') !== (ps === 'left') || ps === 'short' || indented || tabbed ||
            d > 1.45 * pitch || !(0.6 < hr && hr < 1.67) || (boxed && !(0.87 < hr && hr < 1.15))) flush()
      }
      cur.push(r); prev = r
    }
    flush()
  }
  return out
}

function makeBlock(rs, col, mh, shape, pitch) {
  const kinds = rs.map(shape)
  let align
  if (kinds.every((k) => k === 'center')) align = 'center'
  else if (kinds.every((k) => k === 'left')) align = 'left'
  else align = rs.length > 1 ? 'both' : 'right'
  let ind = 0.0
  if (align === 'both' || align === 'right') {
    const first = col[1] - rs[0].box[2]
    const rest = rs.slice(1).map((r) => col[1] - r.box[2])
    ind = first - (rest.length ? midOf(rest) : 0.0)
    ind = Math.abs(ind) > 0.6 * mh ? ind : 0.0
  }
  const gaps = rs.slice(1).map((b, k) => rowBase(b) - rowBase(rs[k]))
  return block('para', union(rs.map((r) => r.box)), { rows: rs, align, indent: ind, column: [...col], pitch: gaps.length ? midOf(gaps) : 0.0 })
}

// ------------------------------------------------------------------------------------------------------------
// Pictures and printed rules

function boxPercentile5(g, b) {
  const y0 = trunc(b[1]), y1 = trunc(b[3]) + 1, x0 = trunc(b[0]), x1 = trunc(b[2]) + 1
  // numpy's percentile of the box's grey levels, by counting them: sorting each box's pixels as float64 was 3 % of
  // the layout
  const xa = Math.max(0, Math.min(g.w, x0)), xb = Math.max(xa, Math.min(g.w, x1)), ya = Math.max(0, Math.min(g.h, y0)), yb = Math.max(ya, Math.min(g.h, y1))
  const n = (xb - xa) * (yb - ya)
  if (!n) return NaN
  const hist = new Int32Array(256), d = g.data
  for (let y = ya; y < yb; y++) for (let i = y * g.w + xa, e = y * g.w + xb; i < e; i++) hist[d[i]]++
  const x = (n - 1) * 5 / 100, lo = Math.floor(x), hi = Math.ceil(x)
  const at = (k) => { let c = 0; for (let v = 0; v < 256; v++) { c += hist[v]; if (c > k) return v } return 255 }
  const p = at(lo), q = hi === lo ? p : at(hi)
  return p + (q - p) * (x - lo)
}

// Straight printed lines at least 6 line heights long and thinner than a third of one: [x0, y0, x1, y1]. They are at
// least half as dark against the paper as the letters are: a fold in the paper is a long thin line too.
function darkOf(g, boxes, mh) {
  // document._dark: how dark a printed line is at least, what is that dark, the wide dark areas with a margin
  const W = g.w, H = g.h
  const paper = g.median ?? (g.median = medianU8(g.data))
  const dark = boxes.slice(0, 80).filter((b) => b[2] > b[0] && b[3] > b[1]).map((b) => boxPercentile5(g, b))
  const limit = paper - 0.5 * (paper - (dark.length ? median(dark) : 0.0))
  const solid = new Uint8Array(W * H)
  for (let i = 0; i < W * H; i++) solid[i] = g.data[i] < limit ? 1 : 0      // a local threshold hollows out a thick rule
  const S = { w: W, h: H, data: solid }
  const k1 = Math.max(5, trunc(0.6 * mh)), k2 = Math.max(3, trunc(0.5 * mh))
  return [limit, solid, dilate(opening(S, k1, k1), k2, k2)]                 // shadow, pictures
}

export function findRules(g, ink, boxes, mh, dark = null) {
  const out = [], n = Math.max(30, trunc(6 * mh)), W = g.w, H = g.h
  const [limit, solid, wide] = dark || darkOf(g, boxes, mh)
  const m0 = new Uint8Array(W * H)
  for (let i = 0; i < W * H; i++) m0[i] = (ink.data[i] | solid[i]) & (1 - wide.data[i])
  const M = { w: W, h: H, data: m0 }
  for (const [kw, kh] of [[n, 1], [1, n]]) {
    let m = opening(M, kw, kh)
    m = closing(m, kw && Math.max(1, trunc(kw / 3)), Math.max(1, trunc(kh / 3)))
    const st = components(m)
    for (let i = 1; i < st.length; i++) {
      const [x, y, w, h, a] = st[i]
      if (!(Math.min(w, h) <= 0.6 * mh && a / Math.max(w, h) <= Math.max(3.0, 0.45 * mh))) continue
      // the median over the rule's length of the darkest pixel across it
      const mins = []
      if (w > h) for (let xx = x; xx < x + w; xx++) { let v = 255; for (let yy = y; yy < y + h; yy++) v = Math.min(v, g.data[yy * W + xx]); mins.push(v) }
      else for (let yy = y; yy < y + h; yy++) { let v = 255; for (let xx = x; xx < x + w; xx++) v = Math.min(v, g.data[yy * W + xx]); mins.push(v) }
      if (median(mins) < limit) out.push([x, y, x + w, y + h])
    }
  }
  // a long stroke through the middle of a line is the line's own: a kashida, or heavy letters on one baseline
  const kept = out.filter((r) => !(r[2] - r[0] > r[3] - r[1] && boxes.some((b) =>
    b[1] + 0.2 * (b[3] - b[1]) < (r[1] + r[3]) / 2 && (r[1] + r[3]) / 2 < b[1] + 0.85 * (b[3] - b[1]) && overlap(r[0], r[2], b[0], b[2]) > 0.5 * (r[2] - r[0]))))
  // a rule a little aslant breaks into pieces that go on where the last one ended
  kept.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2] || a[3] - b[3])
  const done = []
  for (const r of kept) {
    const flat = r[2] - r[0] > r[3] - r[1]
    const d = done.find((d) => flat && d[2] - d[0] > d[3] - d[1] && r[0] - d[2] < 2 * mh && Math.abs((r[1] + r[3]) - (d[1] + d[3])) < mh)
    if (d) d.splice(0, 4, ...union([d, r]))
    else done.push([...r])
  }
  return done
}

// Boxes of what is printed but is not text: the ink outside every line box and rule, joined over two line heights, at
// least 4 line heights each way. A dark band along the edge of the scan (binding shadow, the facing page) is not a
// picture: it touches the edge and is narrow or nearly all dark.
// stains: what is surely nothing but brown spots of old paper (onlySpots) is no picture either; its box is added there.
// limit (darkOf): how dark a printed line is at least; with it, what is much fainter than the letters is no picture.
// Its box is added to `pale`.
// typed: the boxes of the lines that will be set as type, which a picture is cut clear of.
// document.follow_rules: the level rules of a photographed page with their ends where their ink ends
export function followRules(ink, rules, mh) {
  const { w: W, h: H, data: d } = ink, thick = Math.max(4, trunc(0.12 * mh)), out = [], level = (r) => r[2] - r[0] > r[3] - r[1]
  // of the ink in column x between rows a and b, the row nearest to y (the upper of two), or null
  const nearest = (x, a, b, y) => { let n = null; for (let i = a; i < b; i++) if (d[i * W + x] && (n === null || Math.abs(i - y) < Math.abs(n - y))) n = i; return n }
  for (let r of rules) {
    r = [...r]
    if (level(r)) for (const [k, step] of [[0, -1], [2, 1]]) {
      let x = trunc(r[k]) - (k === 2 ? 1 : 0), y = (r[1] + r[3]) / 2, miss = 0
      // where its ink is at this end: a rule a little aslant ends above or below its middle
      const near = nearest(Math.min(W - 1, Math.max(0, x)), Math.max(0, trunc(y - 0.3 * mh)), Math.min(H, trunc(y + 0.3 * mh) + 1), y)
      if (near !== null) y = near
      let last = x
      while (miss <= 0.3 * mh && 0 <= x + step && x + step < W) {
        x += step
        const on = nearest(x, Math.max(0, trunc(y) - 2), Math.min(H, trunc(y) + 3), y)
        if (on === null) { miss++; continue }
        let p = on, q = on
        while (p > 0 && d[(p - 1) * W + x] && q - p <= thick) p--
        while (q < H - 1 && d[(q + 1) * W + x] && q - p <= thick) q++
        if (q - p >= thick) { miss++; continue }
        y = (p + q) / 2; last = x; miss = 0
      }
      r[k] = k === 0 ? Math.min(r[0], last) : Math.max(r[2], last + 1)
    }
    // a second piece of the same rule reaches the same ends now
    if (!(level(r) && out.some((q) => level(q) && Math.abs(r[1] + r[3] - q[1] - q[3]) < 0.6 * mh && Math.abs(r[0] - q[0]) < mh && Math.abs(r[2] - q[2]) < mh))) out.push(r)
  }
  return out
}

export function findPictures(g, ink, lines, rules, mh, limit = null, pale = null, typed = null, stains = null, img = null) {
  const H = ink.h, W = ink.w, f = Math.max(1, trunc(mh / 8))
  const m = new Uint8Array(ink.data)
  const gm = g.median ?? (g.median = medianU8(g.data))
  for (let i = 0; i < W * H; i++) if (g.data[i] < 0.45 * gm) m[i] = 1      // the inside of a dark picture is no "ink" to a local threshold
  const clear = (x0, y0, x1, y1) => {
    x0 = sl(x0, W); y0 = sl(y0, H); x1 = Math.min(W, x1); y1 = Math.min(H, y1)
    for (let y = y0; y < y1; y++) m.fill(0, y * W + x0, y * W + Math.max(x0, x1))
  }
  for (const [x0, y0, x1, y1] of lines) {
    const p = 0.15 * (y1 - y0)
    clear(Math.max(0, trunc(x0 - p)), Math.max(0, trunc(y0 - p)), trunc(x1 + p) + 1, trunc(y1 + p) + 1)
  }
  for (const [x0, y0, x1, y1] of rules) clear(Math.max(0, trunc(x0) - 2), Math.max(0, trunc(y0) - 2), trunc(x1) + 3, trunc(y1) + 3)
  const M = opening({ w: W, h: H, data: m }, 2, 2)
  for (let i = 0; i < M.data.length; i++) M.data[i] *= 255
  let s = resizeArea(M, trunc(W / f) + 1, trunc(H / f) + 1)
  for (let i = 0; i < s.data.length; i++) s.data[i] = s.data[i] > 25 ? 1 : 0
  const k = Math.max(3, trunc(1.2 * mh / f))
  const c = closing(pad(s, k), k, k)
  s = crop(c, k, k, c.w - k, c.h - k)
  const st = components(s)
  const out = []
  for (let i = 1; i < st.length; i++) {
    const [x, y, w, h] = st[i].slice(0, 4).map((v) => v * f)
    const x1 = Math.min(W, x + w), y1 = Math.min(H, y + h)
    if (w < 4 * mh || h < 4 * mh || st[i][4] < 0.25 * st[i][2] * st[i][3]) continue
    const edge = x <= 0.01 * W || y <= 0.01 * H || x1 >= 0.99 * W || y1 >= 0.99 * H
    // the shadow runs along most of the edge and fades to one side; a picture printed to the edge has detail
    const along = ((x <= 0.01 * W || x1 >= 0.99 * W) && h > 0.5 * H && w < 0.35 * W) || ((y <= 0.01 * H || y1 >= 0.99 * H) && w > 0.5 * W && h < 0.35 * H)
    if (edge && (along || Math.min(w / W, h / H) < 0.06 || w * h > 0.85 * W * H)) continue
    const b = [x, y, x1, y1]
    if (lines.filter((l) => b[0] <= (l[0] + l[2]) / 2 && (l[0] + l[2]) / 2 <= b[2] && b[1] <= (l[1] + l[3]) / 2 && (l[1] + l[3]) / 2 <= b[3]).length >= 3)
      continue      // text is printed on it: paper in shadow or a tinted ground
    if (lines.reduce((a, l) => a + Math.max(0, overlap(b[0], b[2], l[0], l[2])) * Math.max(0, overlap(b[1], b[3], l[1], l[3])), 0) > 0.4 * w * h) continue
    if (CLEAR && limit !== null) {
      // the other side of the leaf showing through, a stain, a watermark: its darkest tenth is not a fifth as far
      // below the paper as the letters are (document.find_pictures has the measurements)
      const hist = new Uint32Array(256)
      let n = 0
      for (let yy = y; yy < y1; yy++) for (let i = yy * W + x, e = yy * W + x1; i < e; i++) if (m[i]) { hist[g.data[i]]++; n++ }
      let v = 0, a = 0
      while (n && (a += hist[v]) < 0.1 * n) v++
      if (FAINT && n && gm - v < FAINT * 2 * (gm - limit)) { if (pale) pale.push(b); continue }
    }
    if (stains && img && onlySpots(img, { w: W, h: H, data: m }, b, mh)) { stains.push(b); continue }
    const c = CLEAR ? clearOf(b, typed || lines, mh) : b
    // what is left of a cut picture is kept down to one line height each way (document.find_pictures)
    if (c && c[2] - c[0] >= mh && c[3] - c[1] >= mh) out.push(c)
  }
  return out
}

const SPOTS = 12                 // spots at least, before a patch can be a stain

function onlySpots(img, ink, b, mh) {
  // is this patch nothing but the brown spots that age and damp leave in paper (document._spots)
  if (img.c !== 3) return false
  const [x0, y0, x1, y1] = b.map(trunc), sub = crop(img, x0, y0, x1, y1), m = crop(ink, x0, y0, x1, y1), d = sub.data
  const [st, lab] = components(m, true), seen = [...st.keys()].filter((i) => i && st[i][4] >= 4)      // less than that is the scan's grain
  let area = 0, most = 0, odd = 0
  for (const i of seen) {
    const [, , w, h, a] = st[i], long = Math.max(w, h)
    area += a; most = Math.max(most, long)
    if (long >= 5 && (long > 2.2 * Math.min(w, h) || a < 0.4 * w * h)) odd++         // a smaller one has no shape
  }
  if (seen.length < SPOTS || area > 0.07 * m.data.length || most > 0.6 * mh || odd > 0.08 * seen.length) return false
  // the paper's share of each colour that each spot keeps: brown takes blue away first and red last
  const n = new Float64Array(st.length), sum = [0, 1, 2].map(() => new Float64Array(st.length)), hist = [0, 1, 2].map(() => new Float64Array(256))
  let bare = 0
  for (let i = 0; i < m.data.length; i++) {
    if (!m.data[i]) { bare++; for (let c = 0; c < 3; c++) hist[c][d[3 * i + c]]++ } else { n[lab[i]]++; for (let c = 0; c < 3; c++) sum[c][lab[i]] += d[3 * i + c] }
  }
  const mid = (t) => { const at = (k) => { let a = 0; for (let v = 0; v < 256; v++) { a += t[v]; if (a > k) return v } return 255 }; return bare % 2 ? at((bare - 1) / 2) : (at(bare / 2 - 1) + at(bare / 2)) / 2 }
  const paper = hist.map((t) => Math.max(1, mid(t))), share = (i, c) => sum[c][i] / n[i] / paper[c]
  const rb = seen.map((i) => share(i, 0) - share(i, 2)), gb = seen.map((i) => share(i, 1) - share(i, 2))
  if (median(rb) < 0.06 || rb.filter((v) => v > 0.02).length / rb.length < 0.95 || median(gb) < 0) return false
  // a far fainter look: a worn stamp or a pencil note among the spots must not vanish
  const weak = components(adaptiveInk(box3(grey(sub)), 31, 5))
  return weak.every((c) => !c || Math.max(c[2], c[3]) <= mh)
}

function box3(g) {                               // cv2.blur(g, (3, 3)): the edge mirrored without its own pixel
  const { w, h, data: d } = g, out = new Uint8Array(w * h), at = (i, n) => (n === 1 ? 0 : i < 0 ? 1 : i >= n ? n - 2 : i)
  for (let y = 0; y < h; y++) {
    const a = at(y - 1, h) * w, b = y * w, c = at(y + 1, h) * w
    for (let x = 0; x < w; x++) {
      const l = at(x - 1, w), r = at(x + 1, w)
      out[b + x] = Math.round((d[a + l] + d[a + x] + d[a + r] + d[b + l] + d[b + x] + d[b + r] + d[c + l] + d[c + x] + d[c + r]) / 9)
    }
  }
  return { w, h, data: out }
}

export let CLEAR = true          // document.CLEAR
const FAINT = 0                  // document.FAINT
export const setClear = (on) => { CLEAR = on }

// document.clear_of: b cut back, side by side, until no line reaches more than a third of a line height into it; null
// when nothing is left. Each cut is the one that leaves most of the picture.
export function clearOf(b, lines, mh) {
  b = [...b]
  const p = mh / 3, area = (c) => Math.max(0, c[2] - c[0]) * Math.max(0, c[3] - c[1])
  for (;;) {
    const l = lines.find((l) => overlap(b[0], b[2], l[0], l[2]) > p && overlap(b[1], b[3], l[1], l[3]) > p)
    if (!l) return b
    const cuts = [[l[2], b[1], b[2], b[3]], [b[0], b[1], l[0], b[3]], [b[0], l[3], b[2], b[3]], [b[0], b[1], b[2], l[1]]]
    b = cuts.reduce((a, c) => (area(c) > area(a) ? c : a))
    if (b[2] <= b[0] || b[3] <= b[1]) return null
  }
}

// document.in_letters: an upright stroke that runs inside lines of print for most of its length is their own ink
export function inLetters(r, boxes) {
  if (r[2] - r[0] > r[3] - r[1]) return false
  const x = (r[0] + r[2]) / 2
  let n = 0
  for (const b of boxes) {
    const e = 0.5 * (b[3] - b[1])
    if (b[0] + e < x && x < b[2] - e) n += Math.max(0, overlap(r[1], r[3], b[1], b[3]))
  }
  return n > 0.5 * (r[3] - r[1])
}

// document.uncover: the unread lines kept as pictures, kept off the lines that were read
export function uncover(lost, good, mh) {
  const out = []
  for (let [b, text, of] of lost) {
    const over = good.filter((g) => overlap(b[0], b[2], g[0], g[2]) > 0 && overlap(b[1], b[3], g[1], g[3]) > 0)
    if (over.length) {
      const area = (b[2] - b[0]) * (b[3] - b[1])
      const inside = over.filter((g) => b[0] <= (g[0] + g[2]) / 2 && (g[0] + g[2]) / 2 <= b[2] && b[1] <= (g[1] + g[3]) / 2 && (g[1] + g[3]) / 2 <= b[3]).length
      if (inside >= 3 || Math.max(...over.map((g) => overlap(b[0], b[2], g[0], g[2]) * overlap(b[1], b[3], g[1], g[3]))) > 0.7 * area) continue
      const c = clearOf(b, over, mh)
      if (inside && (!c || c[3] - c[1] < 0.5 * mh || c[2] - c[0] < mh)) continue
      if (c && (inside || (c[2] - c[0]) * (c[3] - c[1]) >= 0.5 * area)) b = c
    }
    out.push([b, text, of])
  }
  return out
}

// Boxes of small printed things nothing else has claimed: a lone figure the line finder passed over, an ornament, a
// list's bullets. Print must not vanish without a trace, and dirt must not become print: at least 0.6 line heights
// high and dark throughout, or a compact dot just right of where a line begins.
export function findMarks(g, ink, taken, lines, mh) {
  const H = ink.h, W = ink.w
  const paper = g.median ?? (g.median = medianU8(g.data))
  const m = new Uint8Array(W * H)
  for (let i = 0; i < W * H; i++) m[i] = ink.data[i] > 0 && g.data[i] < 0.6 * paper ? 1 : 0
  for (const b of taken) {
    const p = 0.12 * mh
    const x0 = sl(Math.max(0, trunc(b[0] - p)), W), y0 = sl(Math.max(0, trunc(b[1] - p)), H), x1 = Math.min(W, trunc(b[2] + p) + 1), y1 = Math.min(H, trunc(b[3] + p) + 1)
    for (let y = y0; y < y1; y++) m.fill(0, y * W + x0, y * W + Math.max(x0, x1))
  }
  const kk = Math.max(1, trunc(0.2 * mh))
  const j = dilate({ w: W, h: H, data: m }, kk, kk)
  const [st, lab] = components(j, true)
  const out = []
  for (let i = 1; i < st.length; i++) {
    let [x, y, w, h] = st[i]
    if (w < 0.15 * mh || h < 0.15 * mh || x < 0.03 * W || y < 0.02 * H || x + w > 0.97 * W || y + h > 0.98 * H) continue    // dust, the scan's rim
    let xmin = Infinity, ymin = Infinity, xmax = -1, ymax = -1, cnt = 0
    for (let yy = y; yy < y + h; yy++) for (let xx = x; xx < x + w; xx++) {
      const q = yy * W + xx
      if (m[q] && lab[q] === i) { cnt++; if (xx < xmin) xmin = xx; if (xx > xmax) xmax = xx; if (yy < ymin) ymin = yy; if (yy > ymax) ymax = yy }
    }
    if (!cnt) continue
    const b = [xmin, ymin, xmax + 1, ymax + 1]
    w = b[2] - b[0]; h = b[3] - b[1]
    const full = cnt / Math.max(1, w * h)
    if (h >= 0.6 * mh && w >= 0.2 * mh && full > 0.12) out.push([b, false])
    else if (0.12 * mh <= Math.min(w, h) && Math.max(w, h) < 0.6 * mh && Math.max(w, h) < 1.8 * Math.min(w, h) && full > 0.25) {
      const yc = (b[1] + b[3]) / 2
      if (lines.some((l) => 0 < b[0] - l[2] && b[0] - l[2] < 2.5 * mh && l[1] + 0.2 * (l[3] - l[1]) < yc && yc < l[3] - 0.1 * (l[3] - l[1]))) out.push([b, true])
    }
  }
  const big = out.filter(([, d]) => !d).map(([b]) => b), dots = out.filter(([, d]) => d).map(([b]) => b)
  return [...(big.length <= 12 ? big : []), ...(dots.length <= 2 * lines.length ? dots : []),    // more is a dirty scan
    ...numbersLeft({ w: W, h: H, data: m }, [...big, ...dots], lines, mh)]
}

function numbersLeft(m, found, lines, mh) {
  // small print in the page's first or last row, or beyond it, that the line finder passed over: a page number beside
  // the running head (document._numbers). At most two at each end, or it is a dirty scan
  if (lines.length < 4) return []
  const H = m.h, W = m.w, x0 = Math.min(...lines.map((b) => b[0])) - mh, x1 = Math.max(...lines.map((b) => b[2])) + mh, out = []
  for (const end of [lines.reduce((a, b) => (b[1] + b[3] < a[1] + a[3] ? b : a)), lines.reduce((a, b) => (b[1] + b[3] > a[1] + a[3] ? b : a))]) {
    const [ya, yb] = end[1] + end[3] < H ? [Math.max(0.02 * H, end[1] - 3 * mh), end[3] + 0.7 * mh] : [end[1] - 0.7 * mh, Math.min(0.98 * H, end[3] + 3 * mh)]
    const a = trunc(ya), b = trunc(yb), u = trunc(Math.max(0.03 * W, x0)), v = trunc(Math.min(0.97 * W, x1))
    if (b - a < 2 || v - u < 2) continue
    const sub = crop(m, u, a, v, b), n = Math.max(24, trunc(1.2 * mh)), k = Math.max(1, trunc(0.35 * mh))
    // a rule too bent to be found as one ties the number to itself
    const level = dilate(opening(sub, n, 1), 1, 3)
    for (let i = 0; i < sub.data.length; i++) if (level.data[i]) sub.data[i] = 0
    const [st, lab] = components(dilate(sub, k, Math.max(1, Math.floor(k / 3))), true), own = []
    for (let i = 1; i < st.length; i++) {
      const [x, y, sw, sh] = st[i]
      let xa = Infinity, ya = Infinity, xb = -1, yb = -1, c = 0
      for (let yy = y; yy < y + sh; yy++) for (let xx = x; xx < x + sw; xx++) {
        const q = yy * sub.w + xx
        if (sub.data[q] && lab[q] === i) { c++; if (xx < xa) xa = xx; if (xx > xb) xb = xx; if (yy < ya) ya = yy; if (yy > yb) yb = yy }
      }
      if (!c) continue
      const w = xb - xa + 1, h = yb - ya + 1, q = [u + xa, a + ya, u + xb + 1, a + yb + 1]
      if (!(0.25 * mh <= h && h <= 1.5 * mh) || !(0.1 * mh <= w && w <= 4 * mh) || (c > 0.65 * w * h && h < 1.8 * w) || c < 0.12 * w * h) continue
      // cut by the region's border: a part of something larger
      if (q[0] <= u || q[2] >= v || q[1] <= a || q[3] >= b) continue
      if (!found.some((f) => overlap(q[0], q[2], f[0], f[2]) > 0 && overlap(q[1], q[3], f[1], f[3]) > 0)) own.push(q)
    }
    if (own.length <= 2) out.push(...own)
  }
  return out
}

// Set as type, not kept as a picture. A Nastaliq line (line.nastaliq) is a picture too: the reader reads it badly,
// often with a high score
const readable = (l) => !!(conf(l) >= HOPELESS && l.text.trim() && !l.nastaliq)

// (lines to set as type, [[box, text]] to keep as pictures). Setting what the reader could not read gives a page of
// large nonsense; the scan itself says more. Lost lines that touch become one picture, and one that lies on a picture
// already belongs to it.
export function keepReadable(lines, pics, mh) {
  // a Nastaliq line (line.nastaliq) too: the reader reads it badly, often with a high score
  const good = lines.filter(readable), bad = lines.filter((l) => !readable(l))
  let groups = []
  for (const l of bad) {
    const b = [...l.box], p = 0.5 * mh
    if (pics.some((q) => overlap(b[0], b[2], q[0], q[2]) > 0.5 * (b[2] - b[0]) && overlap(b[1], b[3], q[1], q[3]) > 0.5 * (b[3] - b[1]))) continue
    if (speck(b, mh)) continue       // a speck
    const near = groups.filter((g) => overlap(b[0] - p, b[2] + p, g[0][0], g[0][2]) > 0 && overlap(b[1] - p, b[3] + p, g[0][1], g[0][3]) > 0)
    // never over a line that was read: it would be in the copy twice
    const whole = union([b, ...near.map((g) => g[0])])
    if (near.length && !good.some((g) => overlap(whole[0], whole[2], g.box[0], g.box[2]) > 0 && overlap(whole[1], whole[3], g.box[1], g.box[3]) > 0.3 * mh))
      groups = [...groups.filter((g) => !near.includes(g)), [whole, [...near.map((g) => g[1]), l.text].join(' '), [...near.flatMap((g) => g[2]), l]]]
    else groups.push([b, l.text, [l]])
  }
  return [good, groups]
}

function insert(blocks, b) {
  // a picture or table into the reading order: before the first block that starts below its middle and shares its
  // width, else after the last one above it
  let at = null
  const yc = (b.box[1] + b.box[3]) / 2
  for (let i = 0; i < blocks.length; i++) {
    const o = blocks[i]
    if (overlap(b.box[0], b.box[2], o.box[0], o.box[2]) > 0) {
      if ((o.box[1] + o.box[3]) / 2 > yc) { at = at === null ? i : at; break }
      at = null
    }
  }
  blocks.splice(at === null ? blocks.length : at, 0, b)
}

function headAndFoot(blocks, height, mh) {
  // a one-row block at the very top with a clear gap under it is the running head, one at the bottom that is short or
  // a number is the page number. Only these two places, and never a line that looks like a title (much larger).
  const text = blocks.filter((b) => b.kind === 'para')
  if (text.length < 4) return
  const top = text.reduce((a, b) => (b.box[1] < a.box[1] ? b : a)), bot = text.reduce((a, b) => (b.box[3] > a.box[3] ? b : a))
  for (const [b, side] of [[top, 'head'], [bot, 'foot']]) {
    const level = text.filter((o) => sameRow(o.box, b.box))
    if (level.some((o) => o.rows.length > 1)) continue
    const words = level.flatMap((o) => o.rows.flatMap((r) => r.pieces.map((p) => p.text))).join(' ')
    const number = /^[^\p{L}\p{N}]*\p{Nd}{1,4}[^\p{L}\p{N}]*$/u.test(words)
    const rest = text.filter((o) => !level.includes(o))
    if (!rest.length) continue
    let ok
    if (side === 'head') {
      const gap = Math.min(...rest.map((o) => o.box[1])) - b.box[3]
      ok = b.box[1] < 0.15 * height && (number || (DIGIT.test(words) && [...words].length < 80 && gap > 0.5 * mh))
    } else ok = b.box[3] > 0.85 * height && number
    if (ok) for (const o of level) o.kind = side
  }
}

function weights(blocks, strokes) {
  // headings and bold: a centred or short block much larger or with a heavier pen than the page's running text
  const rows = blocks.flatMap((b) => b.rows)
  if (!rows.length) return
  const h = (r) => r.box[3] - r.box[1]
  // a page number beside the running head says nothing about its weight: the round zeros of «۳۰۰» pass for a heavy pen
  const w = (b) => {
    const ps = b.rows.flatMap((r) => r.pieces), said = ps.filter((p) => isAlpha(p.text)), v = (said.length ? said : ps).map((p) => strokes.get(p) || 0.0)
    return v.length ? median(v) : 0.0
  }
  let body = blocks.filter((b) => b.kind === 'para' && b.rows.length >= 2)
  if (!body.length) body = blocks.filter((b) => b.rows.length)
  const mh = median(body.flatMap((b) => b.rows.map(h)))
  const mw = median(body.flatMap((b) => b.rows.map(() => w(b)))) || 1.0
  for (const b of blocks) {
    if (b.kind !== 'para') continue
    const bh = median(b.rows.map(h)), heavy = w(b) / mw
    b.bold = heavy > 1.3 && heavy > 0.95 * bh / mh
    const n = b.rows.reduce((a, r) => a + r.pieces.reduce((c, p) => c + [...p.text].length, 0), 0)
    if (b.rows.length <= 3 && n < 120 && b.rows.every((r) => r.pieces.length === 1) && (bh > 1.35 * mh || (b.bold && b.align !== 'left'))) b.kind = 'heading'
  }
}

// ------------------------------------------------------------------------------------------------------------
// A page

// The page a photo or picture is set on when it has no paper size: the A4 page it fits into
export function paperWidth(W, H) {
  return H >= W ? Math.min(A4_W, A4_H * W / H) : Math.min(A4_H, A4_W * W / H)
}

// Turned pages (document.straight, level). The reader levels a turned page only for its own use and gives
// every line back as it stands in the picture: the upright box around a sloping line is taller than the line by its
// width times the slope (a 1,500-pixel line turned 3 degrees: 79 pixels more, two line heights), so neighbouring
// boxes overlapped, rows were joined or split and the typed rows stood on each other (533 rows
// overlapping on 40 pages at 5 degrees before, 10 after). So the page is laid out turned level by its own lines' slope.

let LEVEL = true                 // document.LEVEL: off only to measure the layout without it
export function setLevel(on) { LEVEL = !!on }

// [the picture turned so that lines sloping by `degrees` run level, on a sheet of the same size; the 2 x 3 matrix that
// takes a point of img there] (document.level: cv2.getRotationMatrix2D about the centre and cv2.warpAffine, bilinear,
// the corners that turn in filled with the paper's median colour). The same size keeps the paper's size in points.
// OpenCV interpolates in fixed point and this in floating point, so a pixel can differ by a level.
export function level(img, degrees) {
  const W = img.w, H = img.h, c = img.c || 3, d = img.data
  const t = degrees * Math.PI / 180, al = Math.cos(t), be = Math.sin(t), cx = W / 2, cy = H / 2
  const m = [[al, be, (1 - al) * cx - be * cy], [-be, al, be * cx + (1 - al) * cy]]
  const fill = []
  for (let ch = 0; ch < c; ch++) {
    const v = []
    for (let y = 0; y < H; y += 7) for (let x = 0; x < W; x += 7) v.push(d[c * (y * W + x) + ch])
    fill.push(Math.min(255, roundHalfEven(medianU8(v))))           // the Scalar as cv2 rounds it into 8 bits
  }
  // the inverse turn, from a point of the new sheet back into img
  const ia = al, ib = -be, ic = -(ia * m[0][2] + ib * m[1][2]), id = be, ie = al, iF = -(id * m[0][2] + ie * m[1][2])
  const out = new Uint8Array(W * H * c), px = new Float64Array(4 * c)
  // walked along each row by adding the matrix's first column, and the three colours written out: 3-4 times faster
  // than a point and a channel at a time (a 1,300 x 1,900 page: 60-90 ms in Node instead of 220-340)
  for (let y = 0; y < H; y++) {
    let sx = ib * y + ic, sy = ie * y + iF
    for (let x = 0, o = c * y * W; x < W; x++, o += c, sx += ia, sy += id) {
      const x0 = Math.floor(sx), y0 = Math.floor(sy)
      if (x0 >= 0 && y0 >= 0 && x0 + 1 < W && y0 + 1 < H) {
        const fx = sx - x0, fy = sy - y0, gx = 1 - fx, gy = 1 - fy
        const a = gx * gy, b = fx * gy, e = gx * fy, g = fx * fy
        const p = c * (y0 * W + x0), q = p + c * W
        if (c === 3) {
          out[o] = a * d[p] + b * d[p + 3] + e * d[q] + g * d[q + 3] + 0.5
          out[o + 1] = a * d[p + 1] + b * d[p + 4] + e * d[q + 1] + g * d[q + 4] + 0.5
          out[o + 2] = a * d[p + 2] + b * d[p + 5] + e * d[q + 2] + g * d[q + 5] + 0.5
        } else for (let ch = 0; ch < c; ch++) out[o + ch] = a * d[p + ch] + b * d[p + c + ch] + e * d[q + ch] + g * d[q + c + ch] + 0.5
      } else if (x0 < -1 || y0 < -1 || x0 >= W || y0 >= H) {
        for (let ch = 0; ch < c; ch++) out[o + ch] = fill[ch]
      } else {                                // on the picture's edge: what lies outside it is the paper's colour
        const fx = sx - x0, fy = sy - y0
        for (let k = 0; k < 4; k++) {
          const xx = x0 + (k & 1), yy = y0 + (k >> 1), inside = xx >= 0 && yy >= 0 && xx < W && yy < H
          for (let ch = 0; ch < c; ch++) px[k * c + ch] = inside ? d[c * (yy * W + xx) + ch] : fill[ch]
        }
        for (let ch = 0; ch < c; ch++) {
          out[o + ch] = (px[ch] * (1 - fx) + px[c + ch] * fx) * (1 - fy) + (px[2 * c + ch] * (1 - fx) + px[3 * c + ch] * fx) * fy + 0.5
        }
      }
    }
  }
  return [{ w: W, h: H, c, data: out }, m]
}

// { img, lines, tables, turn, matrix }: a page whose lines slope by at least MIN_TURN degrees turned straight, its lines
// and cells with it (document.straight); not one where a line has no quad to measure the slope by.
export function straight(img, lines, tables = []) {
  const turn = LEVEL && lines.every((l) => l.quad) ? pageAngle(lines.map((l) => l.quad)) : 0
  if (!(Math.abs(turn) >= MIN_TURN)) return { img, lines, tables, turn: 0, matrix: null }
  const [lv, m] = level(img, turn)
  const f = Math.fround                       // reader.move gives float32, as the boxes Python measures from
  const moved = (l) => {
    const q = move(l.quad, m).map(([x, y]) => [f(x), f(y)]), xs = q.map((p) => p[0]), ys = q.map((p) => p[1])
    return { ...l, quad: q, box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] }
  }
  return { img: lv, lines: lines.map(moved), tables: (tables || []).map((t) => ({ ...moved(t), cells: t.cells.map(moved) })), turn, matrix: m }
}

// lines: the reader's lines in reading order, in img's pixels. tables: as the Python reader's, the same coordinates.
// save(box, picture) keeps a piece of the scan as a picture and returns its name; without it nothing is kept as a
// picture. A turned page is laid out straightened (straight()), and its pictures are cut from the straightened scan.
let RULED = true                 // document.RULED: ruled boxes as blocks of their own, their frames and worn rules drawn
export function setRuled(on) { RULED = !!on }

function ruled(g, lines, tables, rules, mh, dark) {
  // document.ruled: [the page's rules (khatkhan.js findRules), the printed lines to draw: `rules` with the boxes' frames
  // and the free rules the table finder's strokes show]
  const quads = lines.map((l) => l.quad || [[l.box[0], l.box[1]], [l.box[2], l.box[1]], [l.box[2], l.box[3]], [l.box[0], l.box[3]]])
  const rl = rulesWithout(findDrawn(g, quads, mh), tables), wide = dark[2], W = g.w, H = g.h
  const printed = (r) => {          // not the paper's edge on a photo: that runs along a wide dark area
    const [x0, y0, x1, y1] = r.map(roundHalfEven)
    const ya = Math.max(0, y0 - 2), yb = Math.min(H, y1 + 3), xa = Math.max(0, x0 - 2), xb = Math.min(W, x1 + 3)
    if (yb <= ya || xb <= xa) return false
    const flat = x1 - x0 > y1 - y0
    let hit = 0
    if (flat) for (let x = xa; x < xb; x++) { for (let y = ya; y < yb; y++) if (wide.data[y * W + x]) { hit++; break } }
    else for (let y = ya; y < yb; y++) { for (let x = xa; x < xb; x++) if (wide.data[y * W + x]) { hit++; break } }
    return hit / (flat ? xb - xa : yb - ya) < 0.3
  }
  let fresh = rl.v.map(([a, b, p, q]) => [Math.min(p, q) - 1, a, Math.max(p, q) + 1, b])
  for (const [a, b, p, q] of rl.h) {
    const y = (p + q) / 2
    const own = lines.some((l) => l.box[1] + 0.2 * (l.box[3] - l.box[1]) < y && y < l.box[1] + 0.85 * (l.box[3] - l.box[1]) &&
      overlap(a, b, l.box[0], l.box[2]) > 0.5 * (b - a))
    if (b - a >= 6 * mh && !own) fresh.push([a, Math.min(p, q) - 1, b, Math.max(p, q) + 1])
  }
  fresh = fresh.filter(printed)
  for (const [x0, y0, x1, y1] of rl.boxes) fresh.push([x0, y0 - 1, x1, y0 + 1], [x0, y1 - 1, x1, y1 + 1], [x0 - 1, y0, x0 + 1, y1], [x1 - 1, y0, x1 + 1, y1])
  let out = rules.map((r) => [...r])
  for (const e of fresh) {
    const flat = e[2] - e[0] > e[3] - e[1], k = flat ? 0 : 1, c = flat ? 1 : 0       // along the rule, across it
    const part = out.filter((r) => (r[2] - r[0] > r[3] - r[1]) === flat && Math.abs((r[c] + r[c + 2]) - (e[c] + e[c + 2])) / 2 < mh &&
      overlap(r[k], r[k + 2], e[k], e[k + 2]) > 0.5 * (r[k + 2] - r[k]))
    if (part.some((r) => r[k] <= e[k] + mh && r[k + 2] >= e[k + 2] - mh)) continue   // drawn already, whole
    if (part.length) {
      const w = Math.max(...part.map((r) => r[c + 2] - r[c])) / 2, m = (e[c] + e[c + 2]) / 2
      e[c] = m - w; e[c + 2] = m + w
      const lo = Math.min(e[k], ...part.map((r) => r[k])), hi = Math.max(e[k + 2], ...part.map((r) => r[k + 2]))
      e[k] = lo; e[k + 2] = hi
      out = out.filter((r) => !part.includes(r))
    }
    out.push(e)
  }
  return [rl, out]
}

export let SHEET = true          // document.SHEET
export const setSheet = (on) => { SHEET = on }

const speck = (b, mh) => b[3] - b[1] < 0.5 * mh && b[2] - b[0] < mh       // document._speck

function onPaper(img, g, ink, lines) {
  // document._on_paper: the picture and its grey with what lies round the sheet painted in the paper's colour, and
  // the ink without what lies there; null when no sheet is seen
  const mask = SHEET ? findSheet(g, lines.filter(readable).map((l) => l.box)) : null
  if (!mask) return null
  const { w: W, h: H } = img, m = mask.data, mh = midOf(lines.map((l) => l.box[3] - l.box[1]))
  // a line of print outside: a white panel on a tinted page, not a sheet (document._on_paper)
  if (lines.some(({ box: b }) => !speck(b, mh) && !m[Math.max(0, Math.min(H - 1, trunc((b[1] + b[3]) / 2))) * W + Math.max(0, Math.min(W - 1, trunc((b[0] + b[2]) / 2)))])) return null
  const data = new Uint8Array(img.data), left = new Uint8Array(ink.data)
  const paint = [0, 1, 2].map((c) => {
    const v = []
    for (let y = 0; y < H; y += 7) for (let x = 0; x < W; x += 7) if (m[y * W + x]) v.push(img.data[3 * (y * W + x) + c])
    return trunc(medianU8(v))
  })
  for (let i = 0; i < W * H; i++) if (!m[i]) { data[3 * i] = paint[0]; data[3 * i + 1] = paint[1]; data[3 * i + 2] = paint[2]; left[i] = 0 }
  const out = { ...img, data }
  return { img: out, g: grey(out), ink: { ...ink, data: left }, mask }
}

export function layoutPage(img, lines, widthPt = null, { tables = [], save = null, timing = null, flat = null } = {}) {
  const t = timing ? () => performance.now() : () => 0
  let t0 = t(), turn = 0
  // flat: the reader's map of a photographed page (flat.js): it is laid out on the sheet put flat and cut to its paper
  if (flat) {
    if (widthPt) widthPt *= flat.shape[1] / img.w            // a pixel of the sheet is one of the photo, in the middle of the page
    ;({ img, lines, tables } = flatten(flat, img, lines, tables))
  } else ({ img, lines, tables, turn } = straight(img, lines, tables))
  if (timing) { timing.level = t() - t0; t0 = t() }
  const H = img.h, W = img.w
  if (!widthPt) widthPt = paperWidth(W, H)
  const k = widthPt / W
  let g = grey(img), ink = inkMask(g)
  // the desk round a photographed sheet is left out; the rules are looked for on the picture as it came, and
  // those off the sheet dropped at the end (document.py says why)
  const raw = g, allInk = ink
  const paper = onPaper(img, g, ink, lines)
  if (paper) ({ img, g, ink } = paper)
  const keep = save ? (b) => save(b, img) : null
  if (timing) { timing.ink = t() - t0; t0 = t() }
  // the line finder's margin can reach past the paper, where there is nothing to measure
  lines = lines.map((l) => ({ ...l, box: [Math.max(0.0, Math.min(W - 1.0, l.box[0])), Math.max(0.0, Math.min(H - 1.0, l.box[1])),
                                          Math.max(1.0, Math.min(W, l.box[2])), Math.max(1.0, Math.min(H, l.box[3]))] }))
  const hs = lines.length ? lines.map((l) => l.box[3] - l.box[1]) : [H / 50]
  const mh = midOf(hs)
  const boxes = lines.map((l) => l.box)
  const dark = darkOf(raw, boxes, mh)
  const rules0 = findRules(raw, allInk, boxes, mh, dark)
  if (timing) { timing.rules = t() - t0; t0 = t() }
  // pale: patches of the other side showing through or of stained paper; an unread line and a "rule" there belong to
  // the patch, as they did when it was kept as a picture (document.layout_page)
  const pale = [], stains = []
  let pics = save ? findPictures(g, ink, [...boxes, ...tables.map((tb) => tb.box)], rules0, mh, dark[0], pale,
    [...lines.filter(readable).map((l) => l.box), ...tables.map((tb) => tb.box)], stains, img) : []
  if (flat) [pics] = offPage(pics, [], lines.filter(readable).map((l) => l.box), [W, H], mh)
  if (timing) { timing.pictures = t() - t0; t0 = t() }
  let lost = [], specks = []
  if (save) {
    const every = lines
    ;[lines, lost] = keepReadable(every, [...pics, ...pale], mh)
    if (CLEAR) lost = uncover(lost, lines.map((l) => l.box), mh)
    let all = every
    if (paper) {                                 // the desk's grain taken for print: only specks
      const off = (b) => !paper.mask.data[Math.min(H - 1, trunc((b[1] + b[3]) / 2)) * W + Math.min(W - 1, trunc((b[0] + b[2]) / 2))]
      all = every.filter((l) => readable(l) || !off(l.box))
    }
    // too small to set or to stand as a block of its own, but the line finder took it for print: kept where it was
    const kept = [...lines.map((l) => l.box), ...pics, ...pale, ...lost.map(([b]) => b)]
    specks = all.filter((l) => !kept.some((b) => overlap(l.box[0], l.box[2], b[0], b[2]) > 0 && overlap(l.box[1], l.box[3], b[1], b[3]) > 0))
      .map((l) => l.box.map(trunc))
  }
  lines = lines.filter((l) => l.text.trim())
  // `dark` was measured with every line, Python measures it again with the readable ones: the same unless more than
  // 80 lines stand on the page and one of the first 80 was dropped
  let [rl, drawn] = RULED ? ruled(raw, lines, tables, rules0, mh, lines.length === boxes.length ? dark : darkOf(raw, lines.map((l) => l.box), mh))
    : [{ v: [], h: [], boxes: [] }, rules0]
  if (paper) drawn = drawn.filter((r) => !onEdge(paper.mask, r, mh))
  if (CLEAR) drawn = drawn.filter((r) => !inLetters(r, boxes))
  if (flat) {
    [, drawn] = offPage([], drawn, lines.map((l) => l.box), [W, H], mh)
    drawn = followRules(allInk, drawn, mh)
  }
  const inbox = rl.boxes.length ? boxOf(rl, lines.map((l) => l.box)) : lines.map(() => null)
  const pt = (b) => b.map((v) => r2(v * k))
  const ps = [], strokes = new Map()
  const page = [0, 1, 2].map((c) => {
    const v = []
    for (let y = 0; y < H; y += 7) for (let x = 0; x < W; x += 7) v.push(img.data[3 * (y * W + x) + c])
    return medianU8(v)
  })
  const dots = [], said = [], free = withoutRules(ink, drawn, boxes, mh), places = save ? headings(lines.map((l) => l.box), drawn, mh) : []
  for (let [li, l] of lines.entries()) {
    const cx = (l.box[0] + l.box[2]) / 2, cy = (l.box[1] + l.box[3]) / 2
    const cell = tables.some((tb) => tb.box[0] <= cx && cx <= tb.box[2] && tb.box[1] <= cy && cy <= tb.box[3]), clean = cell ? ink : free
    let [ib, base] = tighten(clean, l.box)
    if (save && !cell) {
      const { sides: [a, b], text, off } = beside(clean, ib, l, places[li])
      if (a || b) {
        dots.push(...[a, b].filter(Boolean))
        ;[ib, base] = tighten(clean, [a ? a[2] + 1 : l.box[0], l.box[1], b ? b[0] - 1 : l.box[2], l.box[3]])
        // what was read there is on the page only as a small picture: said
        const gone = [l.text.slice(l.text.length - off[1]).trim(), l.text.slice(0, off[0]).trim()]
        for (const [i, s] of [a, b].entries()) if (s && gone[i]) said.push(['ornament', pt(s), gone[i]])
        l = shorter(l, text, off[0])
      }
    }
    const dot = save ? bullet(clean, ib, l.text, !!flat) : null
    if (dot) { dots.push(dot); ib = tighten(clean, [l.box[0], l.box[1], dot[0] - 1, l.box[3]])[0] }
    const pair = save && !dot ? ornaments(clean, ib, l.text) : []
    if (pair.length) { dots.push(...pair); [ib, base] = tighten(clean, [pair[0][2] + 1, l.box[1], pair[1][0] - 1, l.box[3]]) }
    if (![...l.text].some(isAlpha)) base = ib[3]       // digits stand on the line; the row with most of their ink can be anywhere
    const [text, spans] = raisedIn(l.text, l.raised, marks(l))
    const p = piece(text, pt(ib), spans, r2(base * k), ...colours(img, ib, page, !!flat))
    // which of the reader's lines this is, and where in the text: a word the visitor puts right finds its place by it (fix.js)
    if (l.at !== undefined) p.from = [[l.at, 0, text.length]]
    strokes.set(p, stroke(clean, ib) * k)
    ps.push([p, pt(l.box), inbox[li]])
  }
  if (timing) { timing.lines = t() - t0; t0 = t() }
  const cellOf = (b) => {
    const x = (b[0] + b[2]) / 2 / k, y = (b[1] + b[3]) / 2 / k
    for (let ti = 0; ti < tables.length; ti++) {
      const tb = tables[ti]
      if (tb.box[0] <= x && x <= tb.box[2] && tb.box[1] <= y && y <= tb.box[3]) {
        const inside = tb.cells.findIndex((c) => c.box[0] <= x && x <= c.box[2] && c.box[1] <= y && y <= c.box[3])
        return [ti, inside < 0 ? null : inside]
      }
    }
    return null
  }
  const flow = [], cells = new Map()
  for (const [p, db, held] of ps) {
    const at = cellOf(db)
    if (!at || at[1] === null) flow.push([p, db, held])
    else { const key = at.join(','); if (!cells.has(key)) cells.set(key, []); cells.get(key).push([p, db]) }
  }
  let blocks
  if (rl.boxes.length) {     // a box's lines are rows and blocks of their own, never joined to what stands beside the box
    const rows = [], group = []
    for (let a = 0, b = 1; b <= flow.length; b++) {
      if (b === flow.length || flow[b][2] !== flow[a][2]) {
        const rs = toRows(flow.slice(a, b))
        rows.push(...rs); for (const _ of rs) group.push(flow[a][2])
        a = b
      }
    }
    blocks = toBlocks(rows, group, rl.boxes.map(([x0, , x1]) => [x0 * k, x1 * k]))
  } else blocks = toBlocks(toRows(flow))
  tables.forEach((tb, ti) => {
    const cs = tb.cells.map((c, ci) => [c.row, c.col, c.rowSpan ?? c.row_span, c.colSpan ?? c.col_span, pt(c.box), toRows(cells.get(`${ti},${ci}`) || [])])
    const b = pt(tb.box)
    insert(blocks, block('table', b, { column: [b[0], b[2]], table: { n_rows: tb.nRows ?? tb.n_rows, n_cols: tb.nCols ?? tb.n_cols, ruled: !!tb.ruled, cells: cs } }))
  })
  for (const [b, text, of] of [...pics.map((b) => [b, '']), ...lost]) {
    const [x0, y0, x1, y1] = b.map(trunc), pb = pt(b), mine = (of || []).filter((l) => l.at !== undefined)
    insert(blocks, block('image', pb, { column: [pb[0], pb[2]], align: 'center', image: keep([x0, y0, x1, y1]), text,
      ...(mine.length ? { unread: mine.map((l) => [l.at, pt(l.box)]) } : {}) }))      // the lines kept as this picture, should they be typed by hand
  }
  headAndFoot(blocks, H * k, mh * k)
  weights(blocks, strokes)
  const small = []
  if (save) {
    const seen = [...boxes, ...pics, ...lost.map(([b]) => b), ...drawn]
    for (const [x0, y0, x1, y1] of [...findMarks(g, ink, seen, lines.map((l) => l.box), mh), ...dots, ...specks])
      small.push([pt([x0, y0, x1, y1]), keep([Math.max(0, x0 - 1), Math.max(0, y0 - 1), Math.min(W, x1 + 1), Math.min(H, y1 + 1)])])
  }
  const intable = [...tables.map((tb) => tb.box), ...pics, ...pale, ...stains]
  const rules = drawn.filter((r) => !intable.some((tb) => tb[0] - mh <= (r[0] + r[2]) / 2 && (r[0] + r[2]) / 2 <= tb[2] + mh && tb[1] - mh <= (r[1] + r[3]) / 2 && (r[1] + r[3]) / 2 <= tb[3] + mh) &&
    ((r[2] - r[0] > r[3] - r[1] && 0.01 * H < r[1] && r[1] < 0.99 * H) || (0.01 * W < r[0] && r[0] < 0.99 * W && r[3] - r[1] > r[2] - r[0])))
  if (timing) timing.blocks = t() - t0
  return { width: r2(widthPt), height: r2(H * k), blocks, ground: coloured(page) && !flat ? toRgb(page) : [], marks: small, rules: rules.map(pt), turn: Math.round(turn * 1000) / 1000,
           flat: flat ? flat.toDict() : null,
           ...(stains.length || said.length ? { left: [...stains.map((b) => ['spots', pt(b)]), ...said] } : {}) }     // what is on the scan and not on this page, said and not hidden
}

// A page that is nothing but its scan (convert.picture_page)
export function picturePage(W, H, widthPt, save) {
  const w0 = widthPt || paperWidth(W, H)
  const w = r2(w0), h = r2(H * w / W)
  return { width: w, height: h, blocks: [block('image', [0.0, 0.0, w, h], { column: [0.0, w], align: 'center', image: save([0, 0, W, H]) })],
           ground: [], marks: [], rules: [], turn: 0, flat: null }
}

// No typed line is set over another, whatever the picture was: the last step of the layout (document.keep_apart). From the
// top down, a line too near under one above it is moved down as far as needed, and the page grows when its last line does
// not fit any more. Two that only touch at their ends on one row are parted there instead.
// A printed rule keeps clear of the letters over it and under it too: it moves where there is room, else the line under it.
const ASCENT = 0.46, DESCENT = 0.30
const AIR = 0.08                 // document.AIR: the white kept between a printed rule and the letters, where there is room
const LARGER = 1.6               // document.LARGER: how much more a short line's letters may outgrow the page's than its ink does
// what these signs need over the baseline and under it in the output font (document.TALL, DEEP)
const TALL = [[0.84, "آأإٔ"], [0.78, "گ()[]{}؟?!/|"], [0.70, "الکكطظdbfhklt"], [0.60, "۰۱۲۳۴۵۶۷۸۹0123456789"]]
const DEEP = [[0.31, "جچحخعغمنیيىئوؤرزژقصضسشلپgjpqy"], [0.15, "()[]{}،؛,;/|"]]
const reach = (text, table, least) => { const t = [...text]; for (const [v, cs] of table) if (t.some((c) => cs.includes(c))) return v; return least }

function barsOf(page, rows) {
  // the page's level rules for keepApart, those a point or two apart as one, with the pieces of the rows printed over and
  // under them, by row (document._bars). A box's side is none: it stands where its uprights end
  const isLevel = (r) => r[2] - r[0] > r[3] - r[1], up = page.rules.filter((r) => !isLevel(r)), out = []
  for (const r of page.rules.filter(isLevel).sort((a, b) => a[1] + a[3] - b[1] - b[3])) {
    const y = (r[1] + r[3]) / 2
    if (up.some((u) => r[0] - 4 < u[0] && u[0] < r[2] + 4 && u[1] - 4 < y && y < u[3] + 4)) continue
    // a stroke of a headline's own letters, or a form's blank: in the line, and shorter than it
    if (rows.some(([l]) => l.pieces.some(({ box: b }) => { const o = overlap(r[0], r[2], b[0], b[2]); return b[1] < y && y < b[3] && 0.7 * (r[2] - r[0]) < o && o < 0.9 * (b[2] - b[0]) }))) continue
    const w = Math.min(1, (r[3] - r[1]) / 2), v = out[out.length - 1]
    if (v && y - v.mid < 5 && overlap(r[0], r[2], ...v.x) > 0) { v.rules.push(r); v.y[1] = y + w; v.mid = y; v.x = [Math.min(v.x[0], r[0]), Math.max(v.x[1], r[2])] }
    else out.push({ rules: [r], y: [y - w, y + w], mid: y, x: [r[0], r[2]], over: new Map(), under: new Map() })
  }
  for (const v of out) {
    const y = (v.y[0] + v.y[1]) / 2
    rows.forEach(([r, b], i) => {
      const on = r.pieces.filter((p) => overlap(p.box[0], p.box[2], ...v.x) > 2)
      // only a line near enough to touch it
      if (on.length && Math.min(...on.map((p) => Math.abs(p.base - y))) < 1.5 * b.size)
        v[on.reduce((s, p) => s + p.box[1] + p.box[3], 0) / 2 / on.length < y ? 'over' : 'under'].set(i, on)
    })
  }
  return out
}

export function keepApart(page) {
  const rows = []
  for (const b of page.blocks) if (b.kind !== 'image')
    for (const r of b.table ? b.table.cells.flatMap((c) => c[5]) : b.rows) if (r.pieces.length) rows.push([r, b])
  const high = (r) => Math.min(...r.pieces.map((p) => p.base)), low = (r) => Math.max(...r.pieces.map((p) => p.base))
  const order = [...rows.keys()].sort((i, j) => high(rows[i][0]) - high(rows[j][0]) || rows[j][0].box[2] - rows[i][0].box[2] || i - j)
  const over = (p, q) => overlap(p.box[0], p.box[2], q.box[0], q.box[2])
  const part = (p, q) => {                       // two pieces that share only their ends: both cut back to the middle
    const [a, b] = p.box[0] + p.box[2] <= q.box[0] + q.box[2] ? [p, q] : [q, p]
    if (a.box[2] - b.box[0] > 0.25 * Math.min(a.box[2] - a.box[0], b.box[2] - b.box[0])) return false
    a.box[2] = b.box[0] = r2((a.box[2] + b.box[0]) / 2)
    return true
  }
  const done = [], laid = []
  let moved = 0, bars = barsOf(page, rows)
  for (const i of [...order, null]) {
    // a rule comes once every line that was printed above it stands: it keeps clear of them, and what is under it of it
    for (const v of bars.filter((v) => i === null || v.under.has(i))) {
      bars = bars.filter((o) => o !== v); laid.push(v)
      const lo = [...v.over].flatMap(([j, ps]) => ps.map((p) => p.base + reach(p.text, DEEP, 0.02) * rows[j][1].size))
      const hi = [...v.under].flatMap(([j, ps]) => ps.map((p) => p.base - reach(p.text, TALL, 0.55) * rows[j][1].size))
      const low = lo.length ? Math.max(...lo) : 0, high = hi.length ? Math.min(...hi) : page.height
      // and a little white besides where there is room for it: just clear still looks as if it touched
      const air = Math.min(AIR * Math.max(0, ...[...v.over.keys(), ...v.under.keys()].map((j) => rows[j][1].size)), Math.max(0, (high - low - v.y[1] + v.y[0]) / 2))
      const to = Math.max(low + air - v.y[0], Math.min(0, high - air - v.y[1]))
      if (Math.abs(to) > 0.02) {
        for (const q of v.rules) { q[1] = r2(q[1] + to); q[3] = r2(q[3] + to) }
        v.y = [v.y[0] + to, v.y[1] + to]
      }
    }
    if (i === null) break
    const [r, b] = rows[i], ps = r.pieces.map((p, k) => [p, k]).sort((x, y) => x[0].box[0] + x[0].box[2] - y[0].box[0] - y[0].box[2] || x[1] - y[1]).map((x) => x[0])
    let bad = false
    for (let k = 0; k + 1 < ps.length && !bad; k++) if (over(ps[k], ps[k + 1]) > 0 && !part(ps[k], ps[k + 1])) bad = true
    if (bad || ps.some((p, k) => ps.slice(k + 1).some((q) => over(p, q) > 0))) {
      // one on the other: side by side over the row's width, each by its own
      let x = Math.min(...ps.map((p) => p.box[0]))
      const k = (Math.max(...ps.map((p) => p.box[2])) - x) / Math.max(0.01, ps.reduce((s, p) => s + p.box[2] - p.box[0], 0))
      for (const p of ps) { const w = (p.box[2] - p.box[0]) * k; p.box[0] = r2(x); p.box[2] = r2(x + w); x += w }
    }
    let shift = 0, again = true                  // what is pushed can meet the next one, so until nothing is too near
    while (again) {
      again = false
      for (const v of laid) for (const p of v.under.get(i) || []) {
        const need = v.y[1] + reach(p.text, TALL, 0.55) * b.size - p.base - shift
        if (need > 0.02) { shift += need; again = true }
      }
      for (const [s, c] of done) {
        const need = DESCENT * c.size + ASCENT * b.size
        for (const p of r.pieces) for (const q of s.pieces) {
          const gap = p.base + shift - q.base
          if (gap >= need - 0.02 || gap <= -(DESCENT * b.size + ASCENT * c.size) + 0.02 || over(p, q) <= 0) continue
          if (Math.abs(gap) < 0.3 * Math.min(b.size, c.size) && part(p, q)) continue
          shift += need - gap; again = true
        }
      }
    }
    if (shift > 0) {
      moved++
      for (const p of r.pieces) { p.base = r2(p.base + shift); p.box[1] = r2(p.box[1] + shift); p.box[3] = r2(p.box[3] + shift) }
      r.box = union(r.pieces.map((p) => p.box))
    }
    done.push([r, b])
  }
  if (moved) {
    for (const b of page.blocks) if (b.rows.length) b.box = union(b.rows.map((r) => r.box))
    page.height = r2(Math.max(page.height, ...rows.map(([r, b]) => low(r) + (DESCENT + 0.5) * b.size)))
  }
  return moved
}

export let EVEN = true           // document.EVEN
export const setEven = (on) => { EVEN = !!on }

// The last steps for typed pages, once the letter sizes are known: line ends, lines kept apart, margins (even.js)
export function settle(pages, measure) {
  for (const pg of pages) { if (EVEN) lineEnds(pg, measure); keepApart(pg) }
  if (EVEN) margins(pages)
}

// Letter sizes for every block, from the width of its lines in the output font (measure(text, bold) is the width at
// size 1). Returns the document's body size. A block within 12 % of it gets exactly that size: a printed book has one
// body size, and the scatter is the reader's and the font's, not the printer's.
// apart: no line is left over another and the margins are evened (settle); off for text hidden on its scan, which lies where the scan's words are.
export function harmonise(pages, measure, apart = true) {
  const est = (rows, bold) => {
    const v = []
    for (const r of rows) for (const p of r.pieces) {
      const w = measure(p.text, bold)
      if (w > 0 && [...p.text].length >= 4) {
        // letterspaced type is wide, not large: a letter is never so much smaller than its size
        const cap = ([...p.text].some(isAlpha) ? 2.2 : 1.7) * (p.box[3] - p.box[1])
        v.push([Math.min(cap, (p.box[2] - p.box[0]) / w), w])
      }
    }
    if (!v.length) return 0.0
    v.sort((a, b) => a[0] - b[0] || a[1] - b[1])
    const half = v.reduce((a, [, w]) => a + w, 0) / 2
    let t = 0.0
    for (const [s, w] of v) { t += w; if (t >= half) return s }
    return v[v.length - 1][0]
  }
  let every = [], tall = []
  const h = (b) => (b.rows.length ? median(b.rows.map((r) => r.box[3] - r.box[1])) : 0.0)
  for (const pg of pages) for (const b of pg.blocks) {
    const rows = b.table ? b.table.cells.flatMap((c) => c[5]) : b.rows
    b.size = est(rows, b.bold)
    if (b.kind === 'para' && b.rows.length >= 2 && b.size) {
      for (let i = 0; i < b.rows.length; i++) { every.push(b.size); tall.push(h(b)) }
    }
  }
  if (!every.length) {
    every = pages.flatMap((pg) => pg.blocks.filter((b) => b.size).map((b) => b.size))
    if (!every.length) every = [12.0]
    tall = pages.flatMap((pg) => pg.blocks.filter((b) => b.rows.length).map(h))
    if (!tall.length) tall = [0.0]
  }
  const body = median(every), bh = median(tall)
  for (const pg of pages) { for (const b of pg.blocks) {
    if (b.kind === 'image') continue
    // a short line's width says little about its size (one stretched word moves it by a third), so one or two lines as
    // tall as the body's are body, unless the width says otherwise loudly
    const n = b.rows.reduce((a, r) => a + r.pieces.reduce((c, p) => c + [...p.text].length, 0), 0)
    const near = n > 120 || b.table ? 0.12 : bh && 0.75 < h(b) / bh && h(b) / bh < 1.3 ? 0.35 : 0.12
    if (!b.size || Math.abs(b.size / body - 1) < near) b.size = body
    // a short line's letters are never so much larger than the page's when their ink is not
    if (bh && h(b) && n <= 120 && !b.table) b.size = Math.min(b.size, Math.max(body, LARGER * body * h(b) / bh))
    b.size = b.pitch ? Math.min(b.size, 1.3 * b.pitch) : b.size
    b.size = roundHalfEven(2 * Math.min(96.0, Math.max(5.0, b.size))) / 2
  } }
  if (apart) settle(pages, measure)
  return roundHalfEven(2 * body) / 2
}
