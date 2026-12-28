// A typed PDF from a laid-out document (document.js): a port of khatkhan/pdf.py. Pure JavaScript with no DOM, so it
// runs in Node and in a worker.
//
//   const hb = await import('./vendor/harfbuzz/index.mjs')          // harfbuzzjs (MIT)
//   const face = new Face(hb, fontBytes, 400)
//   const pdf = new PdfWriter({ regular: [face, ...], bold: [...], mark: true, title })
//   const ref = await pdf.image(jpegBytes)        // as soon as a page's pictures are cut, so they need not be kept
//   ...
//   const parts = await pdf.finish(pages, refs)   // Uint8Array pieces of the file, in order (new Blob(parts))
//
// Why Persian text copied out of most PDFs is broken, and what is done here about it (as in pdf.py): fonts draw ب as a
// tooth and a dot, and the PDF's letter table (ToUnicode) has to say what each drawn shape means, but the same tooth
// also serves پ ت ن. So every drawn letter gets a glyph of its own: the outlines HarfBuzz placed for one letter (or
// one ligature) are merged into one glyph of a small new font, built here by hand, whose entry in the letter table is
// exactly the characters it stands for. The font holds only what the document uses.

// ------------------------------------------------------------------------------------------------------------
// Faces and shaping

import { hasRtl } from './document.js'
import { Flat } from './flat.js'
import { UP, drawnDigits } from './numbers.js'

let bidiLib = null
// bidi: bidi-js's factory result, for the levels of lines that mix directions
export function useBidi(bidi) { bidiLib = bidi }

function levels(text) {
  // as bidi.levels: the embedding level of each character, the paragraph right to left
  return Array.from(bidiLib.getEmbeddingLevels(text, 'rtl').levels)
}

export class Face {
  constructor(hb, bytes, wght = null, { variable = false } = {}) {
    this.hb = hb
    this.bytes = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)
    this.face = new hb.Face(new hb.Blob(this.bytes))
    this.font = new hb.Font(this.face)
    this.wght = wght
    if (variable && wght) this.font.setVariations([new hb.Variation('wght', wght)])
    this.upem = this.face.upem
    // the name an editor looks for when a word is changed: the embedded font holds only the letters already used
    const nm = (id) => { try { return this.face.getName(id, 'en') || '' } catch { return '' } }
    const fam = (nm(16) || nm(1)).replace(/[^A-Za-z0-9 -]/g, '').trim()
    this.family = fam || 'Khatkhan'
    this.psname = this.family.replace(/[^A-Za-z0-9]/g, '') + ((wght || 400) >= 600 ? '-Bold' : '-Regular')
    const ext = this.font.hExtents()
    this.ascent = ext.ascender / this.upem
    this.descent = -ext.descender / this.upem
    this.hasCache = new Map()
    this.outlines = new Map()
    this.inks = new Map()
  }

  has(ch) {
    let v = this.hasCache.get(ch)
    if (v === undefined) {
      const g = this.font.nominalGlyph(ch.codePointAt(0))
      v = !!g
      this.hasCache.set(ch, v)
    }
    return v
  }

  // [[first character, end character, advance, [[glyph, dx, dy]]]] left to right, one entry per letter or ligature,
  // in font units (character indices are UTF-16 code units, as JavaScript strings count)
  shape(text, rtl) {
    const hb = this.hb, buf = new hb.Buffer()
    const cps = [], at = []           // code points, and the code unit each starts at
    for (let i = 0; i < text.length;) { const c = text.codePointAt(i); cps.push(c); at.push(i); i += c > 0xffff ? 2 : 1 }
    buf.addCodePoints(cps)
    buf.setDirection(rtl ? hb.Direction.RTL : hb.Direction.LTR)
    buf.setScript(rtl ? 'Arab' : 'Latn')
    buf.setLanguage(rtl ? 'fa' : 'en')
    hb.shape(this.font, buf)
    const infos = buf.getGlyphInfos(), pos = buf.getGlyphPositions()
    const out = []
    for (let k = 0; k < infos.length; k++) {
      const cl = at[infos[k].cluster], p = pos[k]
      const o = out[out.length - 1]
      if (o && o[0] === cl) { o[3].push([infos[k].codepoint, o[2] + p.xOffset, p.yOffset]); o[2] += p.xAdvance }
      else out.push([cl, 0, p.xAdvance, [[infos[k].codepoint, p.xOffset, p.yOffset]]])
    }
    const starts = out.map((o) => o[0]).sort((a, b) => a - b)
    starts.push(text.length)
    for (const o of out) o[1] = starts[starts.indexOf(o[0]) + 1]
    return out
  }

  // left, bottom, right, top of a glyph's outline, in font units
  ink(gid) {
    let e = this.inks.get(gid)
    if (!e) {
      const x = this.font.glyphExtents(gid)
      e = x ? [x.xBearing, x.yBearing + x.height, x.xBearing + x.width, x.yBearing] : [0, 0, 0, 0]
      this.inks.set(gid, e)
    }
    return e
  }

  // contours of a glyph, each [[x, y, onCurve]], in font units, components drawn through
  outline(gid) {
    let c = this.outlines.get(gid)
    if (c) return c
    c = []
    let cur = null, last = null
    const close = () => {
      if (cur && cur.length > 1) {
        const a = cur[0], b = cur[cur.length - 1]
        if (b[2] && a[0] === b[0] && a[1] === b[1]) cur.pop()
        if (cur.length > 1) c.push(cur)
      }
      cur = null
    }
    for (const { type, values: v } of this.font.glyphToJson(gid)) {
      if (type === 'M') { close(); cur = [[v[0], v[1], true]]; last = [v[0], v[1]] }
      else if (type === 'L') { cur.push([v[0], v[1], true]); last = [v[0], v[1]] }
      else if (type === 'Q') { cur.push([v[0], v[1], false], [v[2], v[3], true]); last = [v[2], v[3]] }
      else if (type === 'C') {
        // a cubic (a CFF font): four quadratic pieces, each fitted at its middle
        const [x0, y0] = last, P = [[x0, y0], [v[0], v[1]], [v[2], v[3]], [v[4], v[5]]]
        const at = (t) => { const u = 1 - t; return [0, 1].map((j) => u * u * u * P[0][j] + 3 * u * u * t * P[1][j] + 3 * u * t * t * P[2][j] + t * t * t * P[3][j]) }
        const d = (t) => { const u = 1 - t; return [0, 1].map((j) => 3 * u * u * (P[1][j] - P[0][j]) + 6 * u * t * (P[2][j] - P[1][j]) + 3 * t * t * (P[3][j] - P[2][j])) }
        for (let s = 0; s < 4; s++) {
          const t0 = s / 4, t1 = (s + 1) / 4, a = at(t0), b = at(t1), da = d(t0), db = d(t1)
          // control point: where the two end tangents meet, else the middle
          const den = da[0] * db[1] - da[1] * db[0]
          let q = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
          if (Math.abs(den) > 1e-9) { const tt = ((b[0] - a[0]) * db[1] - (b[1] - a[1]) * db[0]) / den; q = [a[0] + tt * da[0], a[1] + tt * da[1]] }
          cur.push([q[0], q[1], false], [b[0], b[1], true])
        }
        last = [v[4], v[5]]
      } else if (type === 'Z') close()
    }
    close()
    this.outlines.set(gid, c)
    return c
  }
}

// The letters of one line, left to right as printed: [[start, end, face index, advance, glyphs]], sizes per em.
// Footnote numbers (numbers.js raisedIn), as pdf.py _lay_raised: the face's own digits at SMALL of their size, standing RISE
// of an em over the line, each number one entry and one code, on the side of what it follows that the line reads to.
const SMALL = 0.6, RISE = 0.38
function layRaised(text, faces) {
  let rest = '', k = 0
  const back = [], ups = []
  for (const m of text.matchAll(UP)) {
    for (; k < m.index; k++) { rest += text[k]; back.push(k) }
    ups.push([rest.length, m]); k = m.index + m[0].length
  }
  for (; k < text.length; k++) { rest += text[k]; back.push(k) }
  const ls = lay(rest, faces).map(([a, b, f, adv, gl]) => [back[a], back[b - 1] + 1, f, adv, gl])
  const rtl = hasRtl(rest), lv = rtl ? levels(rest) : new Array(rest.length).fill(0)
  for (const [at, m] of ups) {
    const latin = !rtl || (at > 0 && /[A-Za-z0-9]/.test(rest[at - 1])), t = drawnDigits(m[0], !latin)
    const f = Math.max(0, faces.findIndex((q) => q.has(t[0]))), u = faces[f].upem, gl = []
    let x = 0
    for (const [, , adv, g] of faces[f].shape(t, false)) {
      for (const [c, gx, gy] of g) gl.push([c, roundHalfEven(x + SMALL * gx), roundHalfEven(RISE * u + SMALL * gy), SMALL])
      x += SMALL * adv
    }
    let i = at ? ls.findIndex((l) => l[0] <= back[at - 1] && back[at - 1] < l[1]) : -1
    if (i < 0) i = rtl ? ls.length : 0
    else if (!latin) {
      let a = at - 1               // to the left of the whole number it follows: a number's digits run rightward
      while (a > 0 && lv[a] % 2 === 0 && lv[a - 1] === lv[a]) a--
      i = ls.findIndex((l) => l[0] <= back[a] && back[a] < l[1])
    } else i++
    ls.splice(i, 0, [m.index, m.index + m[0].length, f, x / u, gl])
  }
  return ls
}
const roundHalfEven = (v) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r }

export function lay(text, faces) {
  if (!text) return []
  if (text.search(UP) >= 0) return layRaised(text, faces)
  const rtl = hasRtl(text)
  const lv = rtl ? levels(text) : new Array(text.length).fill(0)   // a line without Persian letters stays
  const fi = []
  let last = 0
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (!faces[last].has(c) || last) { last = faces.findIndex((f) => f.has(c)); if (last < 0) last = 0 }
    fi.push(last)
  }
  let runs = []
  for (let i = 0; i < text.length;) {
    let j = i
    while (j < text.length && lv[j] === lv[i] && fi[j] === fi[i]) j++
    runs.push([i, j, lv[i], fi[i]]); i = j
  }
  // rule L2 of the bidi algorithm, on runs: reverse every stretch at or above each level, highest first
  for (let k = Math.max(...lv); k > 0; k--) {
    for (let i = 0; i < runs.length;) {
      if (runs[i][2] < k) { i++; continue }
      let j = i
      while (j < runs.length && runs[j][2] >= k) j++
      runs = [...runs.slice(0, i), ...runs.slice(i, j).reverse(), ...runs.slice(j)]; i = j
    }
  }
  const out = []
  for (const [a, b, l, f] of runs) {
    const u = faces[f].upem
    for (const [s, e, adv, gl] of faces[f].shape(text.slice(a, b), l % 2 === 1)) out.push([a + s, a + e, f, adv / u, gl])
  }
  return out
}

// measure(text, bold): the width of a line at size 1, as pdf.measurer
export function measurer(regular, bold) {
  const memo = new Map()
  return (text, heavy = false) => {
    const k = (heavy ? '1' : '0') + text
    let v = memo.get(k)
    if (v === undefined) { v = lay(text, heavy ? bold : regular).reduce((a, l) => a + l[3], 0); memo.set(k, v) }
    return v
  }
}

// ------------------------------------------------------------------------------------------------------------
// One small TrueType font per face

class Bytes {
  constructor() { this.a = []; this.n = 0 }
  u8(v) { this.a.push(v & 255); this.n++ }
  u16(v) { this.u8(v >> 8); this.u8(v) }
  i16(v) { this.u16(v < 0 ? v + 65536 : v) }
  u32(v) { this.u16((v >>> 16) & 0xffff); this.u16(v & 0xffff) }
  bytes(b) { for (const x of b) this.u8(x) }
  pad4() { while (this.n % 4) this.u8(0) }
  out() { return Uint8Array.from(this.a) }
}

function checksum(b) {
  let s = 0
  for (let i = 0; i < b.length; i += 4) s = (s + (((b[i] << 24) | ((b[i + 1] || 0) << 16) | ((b[i + 2] || 0) << 8) | (b[i + 3] || 0)) >>> 0)) >>> 0
  return s
}

function glyphBytes(contours) {
  // a simple glyph: every point stored with 16-bit deltas, one flag each
  const pts = contours.flat()
  if (!pts.length) return { data: new Uint8Array(0), xMin: 0, yMin: 0, xMax: 0, yMax: 0, n: 0, nc: 0 }
  const xs = pts.map((p) => Math.round(p[0])), ys = pts.map((p) => Math.round(p[1]))
  const b = new Bytes()
  const box = { xMin: Math.min(...xs), yMin: Math.min(...ys), xMax: Math.max(...xs), yMax: Math.max(...ys) }
  b.i16(contours.length); b.i16(box.xMin); b.i16(box.yMin); b.i16(box.xMax); b.i16(box.yMax)
  let e = -1
  for (const c of contours) { e += c.length; b.u16(e) }
  b.u16(0)                                          // no instructions
  for (const p of pts) b.u8(p[2] ? 1 : 0)
  let px = 0, py = 0
  for (const x of xs) { b.i16(x - px); px = x }
  for (const y of ys) { b.i16(y - py); py = y }
  b.pad4()
  return { data: b.out(), ...box, n: pts.length, nc: contours.length }
}

function nameTable(names) {
  // platform 3 (Windows), encoding 1, English (US)
  const recs = Object.entries(names).map(([id, s]) => {
    const d = new Bytes()
    for (const ch of s) d.u16(ch.charCodeAt(0))
    return [Number(id), d.out()]
  })
  const b = new Bytes()
  b.u16(0); b.u16(recs.length); b.u16(6 + 12 * recs.length)
  let off = 0
  for (const [id, d] of recs) { b.u16(3); b.u16(1); b.u16(0x409); b.u16(id); b.u16(d.length); b.u16(off); off += d.length }
  for (const [, d] of recs) b.bytes(d)
  return b.out()
}

export function buildFont(face, glyphs) {
  // glyphs: [{ contours, adv (font units) }] for glyph ids 1..n; glyph 0 is an empty .notdef
  const all = [{ contours: [], adv: Math.floor(face.upem / 2) }, ...glyphs]
  const gs = all.map((g) => ({ ...glyphBytes(g.contours), adv: Math.max(0, Math.round(g.adv)) }))
  const nonEmpty = gs.filter((g) => g.n)
  const bb = nonEmpty.length ? { xMin: Math.min(...nonEmpty.map((g) => g.xMin)), yMin: Math.min(...nonEmpty.map((g) => g.yMin)),
                                 xMax: Math.max(...nonEmpty.map((g) => g.xMax)), yMax: Math.max(...nonEmpty.map((g) => g.yMax)) }
    : { xMin: 0, yMin: 0, xMax: 0, yMax: 0 }
  const asc = Math.round(face.ascent * face.upem), desc = -Math.round(face.descent * face.upem)

  const glyf = new Bytes(), loca = new Bytes()
  for (const g of gs) { loca.u32(glyf.n); glyf.bytes(g.data) }
  loca.u32(glyf.n)

  const head = new Bytes()
  head.u32(0x00010000); head.u32(0x00010000); head.u32(0)  /* checkSumAdjustment, set below */; head.u32(0x5F0F3CF5)
  head.u16(0b1011); head.u16(face.upem)
  head.u32(0); head.u32(3850070400); head.u32(0); head.u32(3850070400)     // made and changed: 2026-01-01, in seconds from 1904
  head.i16(bb.xMin); head.i16(bb.yMin); head.i16(bb.xMax); head.i16(bb.yMax)
  head.u16(0); head.u16(3); head.i16(2); head.i16(1) /* long offsets */; head.i16(0)

  const hhea = new Bytes()
  hhea.u32(0x00010000); hhea.i16(asc); hhea.i16(desc); hhea.i16(0)
  hhea.u16(Math.max(...gs.map((g) => g.adv))); hhea.i16(Math.min(0, ...nonEmpty.map((g) => g.xMin)))
  hhea.i16(Math.min(0, ...nonEmpty.map((g) => g.adv - g.xMax))); hhea.i16(Math.max(0, ...nonEmpty.map((g) => g.xMax)))
  hhea.i16(1); hhea.i16(0); hhea.i16(0); for (let i = 0; i < 4; i++) hhea.i16(0)
  hhea.i16(0); hhea.u16(gs.length)

  const hmtx = new Bytes()
  for (const g of gs) { hmtx.u16(g.adv); hmtx.i16(g.n ? g.xMin : 0) }

  const maxp = new Bytes()
  maxp.u32(0x00010000); maxp.u16(gs.length); maxp.u16(Math.max(0, ...gs.map((g) => g.n))); maxp.u16(Math.max(0, ...gs.map((g) => g.nc)))
  maxp.u16(0); maxp.u16(0); maxp.u16(2); maxp.u16(0); maxp.u16(0); maxp.u16(0); maxp.u16(0); maxp.u16(0); maxp.u16(0); maxp.u16(0); maxp.u16(0)

  const os2 = new Bytes()
  os2.u16(4); os2.i16(Math.round(gs.reduce((a, g) => a + g.adv, 0) / gs.length)); os2.u16(face.wght && face.wght >= 600 ? 700 : 400); os2.u16(5)
  os2.u16(0); for (let i = 0; i < 10; i++) os2.i16(0)
  os2.i16(0) /* family class */; for (let i = 0; i < 10; i++) os2.u8(0)
  for (let i = 0; i < 4; i++) os2.u32(0)
  os2.bytes([75, 72, 78, 65])     /* KHNA */; os2.u16(face.wght && face.wght >= 600 ? 0x20 : 0x40); os2.u16(0); os2.u16(0)
  os2.i16(asc); os2.i16(desc); os2.i16(0); os2.u16(asc); os2.u16(-desc); os2.u32(0); os2.u32(0)
  os2.i16(0); os2.i16(0); os2.u16(0); os2.u16(0); os2.u16(0)

  const cmap = new Bytes()          // an empty map: the PDF reaches glyphs by number; ToUnicode says what they mean
  cmap.u16(0); cmap.u16(1); cmap.u16(3); cmap.u16(1); cmap.u32(12)
  cmap.u16(4); cmap.u16(24); cmap.u16(0); cmap.u16(2); cmap.u16(2); cmap.u16(0); cmap.u16(0)
  cmap.u16(0xffff); cmap.u16(0); cmap.u16(0xffff); cmap.u16(1); cmap.u16(0)

  const post = new Bytes()
  post.u32(0x00030000); post.u32(0); post.i16(0); post.i16(0); post.u32(0); post.u32(0); post.u32(0); post.u32(0); post.u32(0)

  const style = face.psname.split('-')[1]
  const name = nameTable({ 1: face.family, 2: style, 3: face.psname, 4: `${face.family} ${style}`, 6: face.psname })

  const tables = { 'OS/2': os2.out(), cmap: cmap.out(), glyf: glyf.out(), head: head.out(), hhea: hhea.out(), hmtx: hmtx.out(),
                   loca: loca.out(), maxp: maxp.out(), name, post: post.out() }
  const tags = Object.keys(tables).sort()
  const n = tags.length, es = Math.floor(Math.log2(n)), sr = 16 * 2 ** es
  const f = new Bytes()
  f.u32(0x00010000); f.u16(n); f.u16(sr); f.u16(es); f.u16(16 * n - sr)
  let off = 12 + 16 * n
  const places = []
  for (const t of tags) {
    const d = tables[t]
    f.bytes([...t].map((c) => c.charCodeAt(0))); f.u32(checksum(d)); f.u32(off); f.u32(d.length)
    places.push(off); off += Math.ceil(d.length / 4) * 4
  }
  for (const t of tags) { f.bytes(tables[t]); f.pad4() }
  const out = f.out()
  const adj = (0xB1B0AFBA - checksum(out)) >>> 0
  const at = places[tags.indexOf('head')] + 8
  out[at] = adj >>> 24; out[at + 1] = (adj >>> 16) & 255; out[at + 2] = (adj >>> 8) & 255; out[at + 3] = adj & 255
  return out
}

export class Subset {
  // the letters of one face used so far; each (glyphs, characters) pair is one code
  constructor(face, name) { this.face = face; this.name = name; this.code = new Map() }

  add(glyphs, chars, adv) {
    const key = JSON.stringify(glyphs) + '\u0000' + chars
    let c = this.code.get(key)
    if (!c) { c = { n: this.code.size + 1, adv, glyphs, chars }; this.code.set(key, c) }
    return c.n
  }

  fontFile() {
    const glyphs = []
    for (const { glyphs: gl, adv } of this.code.values()) {
      const contours = []
      for (const [g, x, y, z = 1] of gl) for (const c of this.face.outline(g)) contours.push(c.map(([px, py, on]) => [z === 1 ? px + x : Math.round(z * px + x), z === 1 ? py + y : Math.round(z * py + y), on]))
      glyphs.push({ contours, adv: adv * this.face.upem })
    }
    return buildFont(this.face, glyphs)
  }

  toUnicode() {
    const hex = (s) => { let h = ''; for (let i = 0; i < s.length; i++) h += s.charCodeAt(i).toString(16).toUpperCase().padStart(4, '0'); return h }
    const rows = [...this.code.values()].filter((c) => c.chars).map((c) => `<${c.n.toString(16).toUpperCase().padStart(4, '0')}> <${hex(c.chars)}>`)
    const out = ['/CIDInit /ProcSet findresource begin 12 dict begin begincmap',
                 '/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def',
                 '/CMapName /Adobe-Identity-UCS def /CMapType 2 def', '1 begincodespacerange <0000> <FFFF> endcodespacerange']
    for (let i = 0; i < rows.length; i += 100) out.push(`${rows.slice(i, i + 100).length} beginbfchar`, ...rows.slice(i, i + 100), 'endbfchar')
    out.push('endcmap CMapName currentdict /CMap defineresource pop end end')
    return new TextEncoder().encode(out.join('\n'))
  }
}

// ------------------------------------------------------------------------------------------------------------
// The file

const latin1 = (s) => { const b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i) & 255; return b }

async function deflate(data) {
  // zlib, as pdf.py's zlib.compress: the Compression Streams API ('deflate' is the zlib format), in browsers and Node
  const s = new Blob([data]).stream().pipeThrough(new CompressionStream('deflate'))
  return new Uint8Array(await new Response(s).arrayBuffer())
}

export function jpegInfo(b) {
  // width, height and colour components from a JPEG's frame header
  for (let i = 2; i + 9 < b.length;) {
    if (b[i] !== 0xff) { i++; continue }
    const m = b[i + 1]
    if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7)) { i += 2; continue }
    const len = (b[i + 2] << 8) | b[i + 3]
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc)
      return { h: (b[i + 5] << 8) | b[i + 6], w: (b[i + 7] << 8) | b[i + 8], c: b[i + 9] }
    i += 2 + len
  }
  throw new Error('not a JPEG')
}

const f2 = (v) => v.toFixed(2)
const rgb = (c) => c.map((v) => (v / 255).toFixed(3)).join(' ')
const isSpace = (s) => /^\s+$/.test(s)

// the end (in ls) of a Persian number that begins at ls[j], or j (pdf.py's _number_run)
const NUM_RUN = /[۰-۹٠-٩]+(?:[٫٬.,/:][۰-۹٠-٩]+)*/y
function numberRun(text, ls, j) {
  const a = ls[j][0]
  if (j && ls[j - 1][1] === a && '۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬.,/:'.includes(text[a - 1])) return j
  NUM_RUN.lastIndex = a
  const m = NUM_RUN.exec(text)
  if (!m || m[0].length < 2) return j
  const end = a + m[0].length
  let k = j
  while (k < ls.length && ls[k][2] === ls[j][2] && ls[k][0] === (k > j ? ls[k - 1][1] : a) && ls[k][1] <= end) k++
  return k > j && ls[k - 1][1] === end ? k : j
}

// between two pieces on one line stands a glyph without ink and without width that means a space, and the line is one
// text object from left to right, as pdf.py's CELL_GAP (null: as before)
let cellGap = [' ', 0.0]
const LEAD = 100      // the one before a line's first piece stands this far left of it, in thousandths of the letter size
export function useCellGap(v) { cellGap = v }

export class PdfWriter {
  // regular, bold: faces in order of preference (a letter the first lacks is taken from the next)
  constructor({ regular, bold, mark = true, title = '' }) {
    this.regular = regular; this.bold = bold; this.mark = mark; this.title = title
    this.parts = [latin1('%PDF-1.7\n%\xe2\xe3\xcf\xd3\n')]
    this.size = this.parts[0].length
    this.at = []
    this.subs = new Map()
  }

  write(b) { this.parts.push(b); this.size += b.length }

  add(body) {
    this.at.push(this.size)
    this.write(latin1(`${this.at.length} 0 obj\n`))
    this.write(typeof body === 'string' ? latin1(body) : body)
    this.write(latin1('\nendobj\n'))
    return this.at.length
  }

  async stream(data, extra = '', pack = true) {
    if (pack) { data = await deflate(data); extra += ' /Filter /FlateDecode' }
    const head = latin1(`<< /Length ${data.length}${extra.trim() ? ' ' + extra.trim() : ''} >>\nstream\n`), tail = latin1('\nendstream')
    const body = new Uint8Array(head.length + data.length + tail.length)
    body.set(head); body.set(data, head.length); body.set(tail, head.length + data.length)
    return this.add(body)
  }

  // a picture, written at once so its bytes need not be kept: [object number, width, height]
  async image(jpeg) {
    const { w, h, c } = jpegInfo(jpeg)
    const cs = c === 1 ? '/DeviceGray' : c === 4 ? '/DeviceCMYK' : '/DeviceRGB'
    const o = await this.stream(jpeg, `/Type /XObject /Subtype /Image /Width ${w} /Height ${h} /ColorSpace ${cs} /BitsPerComponent 8 /Filter /DCTDecode`, false)
    return [o, w, h]
  }

  sub(face) {
    if (!this.subs.has(face)) this.subs.set(face, new Subset(face, `Khatkhan${this.subs.size + 1}`))
    return this.subs.get(face)
  }

  // pages: document.js pages, sizes harmonised; pictures: name -> image() result. Returns the file's pieces.
  // scans: an image() result a page (the page's scan, turned as the page was turned to be laid out): then the scan
  // stays visible and the text lies hidden on its words, as pdf.py's write with scans
  async finish(pages, pictures, scans = null) {
    const contents = []
    for (let n = 0; n < pages.length; n++) contents.push(await this.page(pages[n], pictures, scans ? scans[n] : null))
    const res = {}
    for (const s of this.subs.values()) {
      const data = s.fontFile()
      const ff = await this.stream(data, `/Length1 ${data.length}`)
      const a = Math.round(1000 * s.face.ascent), d = Math.round(1000 * s.face.descent)
      const tag = 'PRSNT' + String.fromCharCode(65 + Object.keys(res).length % 26)     // six letters and a plus: a subset
      const base = `${tag}+${s.face.psname}`
      const desc = this.add(`<< /Type /FontDescriptor /FontName /${base} /FontFamily (${s.face.family}) /Flags 4 /FontBBox [-500 ${-d} 2000 ${a}] ` +
                            `/ItalicAngle 0 /Ascent ${a} /Descent ${-d} /CapHeight 700 /StemV 80 /FontFile2 ${ff} 0 R >>`)
      const ws = [...s.code.values()].map((c) => (1000 * c.adv).toFixed(0)).join(' ')
      const cid = this.add(`<< /Type /Font /Subtype /CIDFontType2 /BaseFont /${base} /CIDSystemInfo << /Registry (Adobe) /Ordering ` +
                           `(Identity) /Supplement 0 >> /FontDescriptor ${desc} 0 R /DW 500 /W [1 [${ws}]] /CIDToGIDMap /Identity >>`)
      const tu = await this.stream(s.toUnicode())
      res[s.name] = this.add(`<< /Type /Font /Subtype /Type0 /BaseFont /${base} /Encoding /Identity-H ` +
                             `/DescendantFonts [${cid} 0 R] /ToUnicode ${tu} 0 R >>`)
    }
    const fonts = Object.entries(res).map(([k, v]) => `/${k} ${v} 0 R`).join(' ')
    const tree = this.at.length + pages.length + 1
    const kids = pages.map((_, i) => {
      const [c, xo, w, h] = contents[i]
      return this.add(`<< /Type /Page /Parent ${tree} 0 R /MediaBox [0 0 ${f2(w)} ${f2(h)}] /Contents ${c} 0 R /Resources ` +
                      `<< /Font << ${fonts} >> /XObject << ${Object.entries(xo).map(([k, v]) => `/${k} ${v} 0 R`).join(' ')} >> >> >>`)
    })
    this.add(`<< /Type /Pages /Count ${kids.length} /Kids [${kids.map((k) => `${k} 0 R`).join(' ')}] >>`)
    const root = this.add(`<< /Type /Catalog /Pages ${tree} 0 R /Lang (fa) /ViewerPreferences << /Direction /R2L >> >>`)
    let th = ''
    for (let i = 0; i < this.title.length; i++) th += this.title.charCodeAt(i).toString(16).toUpperCase().padStart(4, '0')
    const info = this.add(`<< /Title <FEFF${th}> /Producer (Khatkhan) >>`)
    const x = this.size, n = this.at.length + 1
    this.write(latin1(`xref\n0 ${n}\n0000000000 65535 f \n` + this.at.map((a) => `${String(a).padStart(10, '0')} 00000 n \n`).join('') +
                      `trailer\n<< /Size ${n} /Root ${root} 0 R /Info ${info} 0 R >>\nstartxref\n${x}\n%%EOF\n`))
    const parts = this.parts
    this.parts = []
    return parts
  }

  async page(pg, pictures, scan = null) {
    const ops = [], xo = {}
    // a photographed page was laid out on the sheet put flat; its scan is the photo turned level, and each word is hidden
    // where it stands there, by the map's way back (pdf.py says what was tried)
    let H = pg.height, wide = pg.width, way = null
    if (scan && pg.flat) {
      const fl = new Flat(pg.flat), k = pg.width / fl.shape[1]
      wide = fl.size[0] * k; H = fl.size[1] * k
      way = (x, y) => fl.level(fl.toPhoto([x / k, y / k])).map((v) => v * k)
    }
    const image = (ref, box) => {
      if (!ref) return
      const name = `I${Object.keys(xo).length + 1}`
      xo[name] = ref[0]
      ops.push(`q ${f2(box[2] - box[0])} 0 0 ${f2(box[3] - box[1])} ${f2(box[0])} ${f2(H - box[3])} cm /${name} Do Q`)
    }
    if (scan) image(scan, [0, 0, wide, H])
    if (pg.ground && pg.ground.length && !scan) ops.push(`q ${rgb(pg.ground)} rg 0 0 ${f2(pg.width)} ${f2(H)} re f Q`)

    // one piece: [what is drawn under its letters: [[operators, box]], where its letters go for `strings`]; the first
    // is a coloured strip and the marks of unsure words, the second is null for a piece without letters (pdf.py's under)
    const under = (p, size, heavy) => {
      const faces = heavy ? this.bold : this.regular
      const below = []
      {
        const ls = lay(p.text, faces)
        if (!ls.length) return [below, null]
        const [x0, , x1] = p.box
        const nat = size * ls.reduce((a, l) => a + l[3], 0)
        const gaps = ls.filter((l) => p.text.slice(l[0], l[1]) === ' ').length
        const extra = (x1 - x0) - nat
        let sx = 1.0, add = gaps ? extra / gaps : 0.0
        if (!gaps || !(-0.04 * size <= add && add <= 0.8 * size) || scan) {       // stretch the letters, the rest by spaces
          const want = (x1 - x0) / Math.max(nat, 0.1)
          sx = scan ? want : Math.min(1.15, Math.max(0.75, want))
          add = gaps ? (x1 - x0 - nat * sx) / gaps : 0.0
          add = Math.min(0.8 * size, Math.max(-0.04 * size, add))
        }
        const xs = []
        let x = 0.0
        for (const l of ls) { xs.push(x); x += l[3] * size * sx + (p.text.slice(l[0], l[1]) === ' ' ? add : 0.0) }
        const shift = hasRtl(p.text) ? x1 - x : x0
        const rect = (fill, r) => below.push([`q ${fill} rg ${f2(r[0])} ${f2(r[1])} ${f2(r[2])} ${f2(r[3])} re f Q`, [r[0], r[1], r[0] + r[2], r[1] + r[3]]])
        if (p.ground && p.ground.length && !scan) {
          const d = 0.12 * size
          rect(rgb(p.ground), [x0 - d, H - p.box[3] - d, x1 - x0 + 2 * d, p.box[3] - p.box[1] + 2 * d])
        }
        if (this.mark && !scan) {
          // a character no font here has comes out blank or as a box
          const none = []
          for (let i = 0; i < p.text.length; i++) if (!isSpace(p.text[i]) && p.text[i].search(UP) < 0 && !faces.some((q) => q.has(p.text[i]))) none.push([i, i + 1])
          for (const [a, b] of [...(p.unsure || []), ...none]) {
            const hit = []
            ls.forEach((l, i) => { if (l[0] < b && l[1] > a) hit.push(i) })
            if (hit.length) {
              const h1 = hit[hit.length - 1]
              const l0 = xs[hit[0]] + shift, l1 = xs[h1] + ls[h1][3] * size * sx + shift
              rect('1 0.93 0.55', [l0, H - p.base - 0.35 * size, l1 - l0, 1.25 * size])
            }
          }
        }
        // where the ink of the letters is, a point added on every side (pdf.py says why a point)
        const ink = [1e9, 1e9, -1e9, -1e9]
        ls.forEach((l, k) => {
          const u = faces[l[2]].upem
          for (const [g, gx, gy, z = 1] of l[4]) {
            const e = faces[l[2]].ink(g).map((v) => v * z)
            if (e[2] > e[0]) {
              ink[0] = Math.min(ink[0], shift + xs[k] + (gx + e[0]) / u * size * sx); ink[1] = Math.min(ink[1], H - p.base + (gy + e[1]) / u * size)
              ink[2] = Math.max(ink[2], shift + xs[k] + (gx + e[2]) / u * size * sx); ink[3] = Math.max(ink[3], H - p.base + (gy + e[3]) / u * size)
            }
          }
        })
        ink[0] -= 1.0; ink[1] -= 1.0; ink[2] += 1.0; ink[3] += 1.0
        // the strings are made here, in the order the pieces always came, and written later: a letter gets its code,
        // and the code its width, where it is first used (pdf.py says what moved when that order changed)
        const runs = [], hx = (n) => `<${n.toString(16).toUpperCase().padStart(4, '0')}>`
        for (let i = 0; i < ls.length;) {
          const fi = ls[i][2], st = this.sub(faces[fi])
          let pen = xs[i], arr = '', j = i
          while (j < ls.length && ls[j][2] === fi && !(way && j > i && p.text.slice(ls[j - 1][0], ls[j - 1][1]) === ' ')) {
            const [a, b, , adv, gl] = ls[j]
            const d = 1000 * (xs[j] - pen) / (size * sx)          // a space's extra width, as an adjustment
            arr += Math.abs(d) >= 1 ? `${(-d).toFixed(0)} ` : ''
            const t = p.text.slice(a, b)
            const k = numberRun(p.text, ls, j)
            if (k > j + 1) {
              // a Persian number as one glyph that stands for the whole number, as pdf.py (which says why: pypdf)
              const u = faces[fi].upem, g = []
              let off = 0.0
              for (let m = j; m < k; m++) { for (const [c, gx, gy] of ls[m][4]) g.push([c, gx + Math.round(off * u), gy]); off += ls[m][3] }
              arr += hx(st.add(g, p.text.slice(a, ls[k - 1][1]), off))
              pen = xs[j] + Math.round(1000 * off) / 1000 * size * sx
              j = k
              continue
            }
            if (t.length > 1 && [...t].every((c) => hasRtl(c))) {
              // a Persian ligature (Vazirmatn's لا) as one glyph a letter, the shape drawn in the last, as pdf.py: with
              // «لا» on one glyph PDFium (Chrome) copied it back as «ال»; left to right as drawn, each adv / n wide
              const m = t.length, u = faces[fi].upem
              for (let k = 0; k < m; k++) {
                const g = k === m - 1 ? gl.map(([c, gx, gy]) => [c, gx - Math.round((m - 1) * adv / m * u), gy]) : []
                arr += hx(st.add(g, t[m - 1 - k], adv / m))
              }
            } else arr += hx(st.add(gl, t, adv))
            pen = xs[j] + Math.round(1000 * adv) / 1000 * size * sx
            j++
          }
          runs.push([st, xs[i] + shift, arr, pen, pen + shift])
          i = j
        }
        return [below, [p, runs, x, sx, ink]]
      }
    }
    // The pieces of one printed line, from left to right, as one text object. One string a line, left to right as
    // printed: of four ways tried in pdf.py it copies best. A line of several pieces (a table's cells) is one text
    // object too, the left piece first, the font set once; it begins with a glyph without ink and without width that
    // means a space, and each piece ends with one: pdf.py says what pypdf, PDFium and pdf.js each need.
    const strings = (laid, size) => {
      if (!laid.length) return
      ops.push('BT' + (scan ? ' 3 Tr' : ''))
      let font = null, wx = 1, tall = 1, foot = 0, was = 0
      laid.forEach(([p, runs, x, sx], n) => {
        const colour = p.color && p.color.length && !scan
        if (colour) ops.push(`${rgb(p.color)} rg`)
        runs.forEach(([st, at, arr0, pen, end], i) => {
          let arr = arr0
          if (cellGap && laid.length > 1) {
            const c = st.add([], cellGap[0], cellGap[1]), gap = `<${c.toString(16).toUpperCase().padStart(4, '0')}>`
            if (i === 0 && n === 0) arr = `${LEAD} ${gap} ${-LEAD} ` + arr      // back, the glyph, forward again: the letters stay
            if (i === runs.length - 1) {
              const d = 1000 * (x - pen) / (size * sx)            // to the piece's right end
              arr += (Math.abs(d) >= 1 ? `${(-d).toFixed(0)} ` : '') + gap
            }
          }
          const tf = `/${st.name} ${f2(size)} Tf `
          if (way) {                                // each word lifted to its height on the photo (pdf.py)
            const o = way(at, p.base), mid = way((at + end) / 2, p.base)
            if (i === 0) {
              const last = runs[runs.length - 1][4], z = way(last, p.base), u = way(at, p.base - size)
              wx = (z[0] - o[0]) / Math.max(last - at, 0.1); tall = (o[1] - u[1]) / size
              foot = (o[1] + z[1]) / 2; was = o[0]
              ops.push(`${tf !== font ? tf : ''}${(sx * wx).toFixed(4)} 0 0 ${tall.toFixed(4)} ${f2(o[0])} ${f2(H - foot)} Tm`)
              font = tf
            }
            const jump = 1000 * (o[0] - was) / (size * sx * wx)
            ops.push(`${tf !== font ? tf : ''}${f2((foot - mid[1]) / tall)} Ts [${(-jump).toFixed(0)} ${arr}] TJ`)
            was = o[0] + (end - at) * wx
          } else ops.push(`${tf !== font ? tf : ''}${sx.toFixed(4)} 0 0 1 ${f2(at)} ${f2(H - p.base)} Tm [${arr}] TJ`)
          font = tf
        })
        if (colour) ops.push('0 g')
      })
      ops.push('ET')
    }
    const leftFirst = (ps) => ps.map((p, i) => [p, i]).sort((a, b) => a[0].box[0] - b[0].box[0] || a[1] - b[1]).map((a) => a[0])
    // seq: frames ([operators, box]) and pieces in the order they were always drawn; lines: the pieces of each printed
    // line from left to right. A line of several pieces is written as one text object after everything else of seq;
    // where a frame or mark drawn after one of its pieces reaches into that piece's ink the drawing would change, and
    // such a line, like every line of one piece, is written as it always was (pdf.py's flow)
    const flow = (seq, lines, size, heavy) => {
      const evs = []
      for (const it of seq) {
        if (Array.isArray(it)) { evs.push(['frame', it[0], it[1]]); continue }
        const [below, laid] = under(it, size, heavy)
        for (const [o, r] of below) evs.push(['under', o, r])
        if (laid) evs.push(['piece', laid, it])
      }
      const late = [], own = new Map(), touched = new Set()
      for (let n = evs.length - 1; n >= 0; n--) {
        const ev = evs[n]
        if (ev[0] === 'piece') {
          own.set(ev[2], ev[1])
          const ink = ev[1][4]
          for (const [kind, r] of late) {
            if (ink[0] < r[2] && r[0] < ink[2] && ink[1] < r[3] && r[1] < ink[3] &&
                !(kind === 'frame' && ink[0] > r[0] + 0.3 && ink[1] > r[1] + 0.3 && ink[2] < r[2] - 0.3 && ink[3] < r[3] - 0.3)) { touched.add(ev[2]); break }
          }
        } else late.push([ev[0], ev[0] === 'frame' ? [ev[2][0] - 0.3, ev[2][1] - 0.3, ev[2][2] + 0.3, ev[2][3] + 0.3] : ev[2]])
      }
      const after = (cellGap ? lines : []).map((line) => line.filter((p) => own.has(p)))
        .filter((line) => line.length > 1 && !line.some((p) => touched.has(p)))
      const later = new Set(after.flat())
      for (const ev of evs) {
        if (ev[0] !== 'piece') ops.push(ev[1])
        else if (!later.has(ev[2])) strings([ev[1]], size)
      }
      for (const line of after) strings(line.map((p) => own.get(p)), size)
    }
    const rows = (rs, size, heavy) => { for (const r of rs) flow(r.pieces, [leftFirst(r.pieces)], size, heavy) }
    // a table's pieces as printed lines, each from left to right; the lines in the order their first piece came
    const lines = (pieces, size) => {
      const out = []
      for (const p of pieces) {
        const line = out.find((l) => Math.abs(l[0].base - p.base) < 0.5 * size)
        if (line) line.push(p); else out.push([p])
      }
      return out.map(leftFirst)
    }
    for (const r of scan ? [] : pg.rules) {
      const w = Math.max(0.4, Math.min(r[2] - r[0], r[3] - r[1], 2.0))
      const x = (r[0] + r[2]) / 2, y = (r[1] + r[3]) / 2
      const a = r[2] - r[0] > r[3] - r[1] ? [r[0], y, r[2], y] : [x, r[1], x, r[3]]
      ops.push(`${f2(w)} w ${f2(a[0])} ${f2(H - a[1])} m ${f2(a[2])} ${f2(H - a[3])} l S`)
    }
    if (!scan) for (const [box, name] of pg.marks) image(pictures[name], box)
    // every picture before any type (pdf.py): a picture's box can reach over a line, and hid the line set before it
    if (!scan) for (const b of pg.blocks) if (b.kind === 'image') image(pictures[b.image], b.box)
    for (const b of pg.blocks) {
      if (b.kind === 'image') continue
      else if (b.table) {
        const seq = []
        for (const c of b.table.cells) {
          if (b.table.ruled && !scan) {
            const [x0, y0, x1, y1] = c[4]
            seq.push([`0.6 w ${f2(x0)} ${f2(H - y1)} ${f2(x1 - x0)} ${f2(y1 - y0)} re S`, [x0, H - y1, x1, H - y0]])
          }
          for (const r of c[5]) for (const p of r.pieces) seq.push(p)
        }
        flow(seq, lines(seq.filter((p) => !Array.isArray(p)), b.size), b.size, b.bold)
      } else rows(b.rows, b.size, b.bold)
    }
    return [await this.stream(new TextEncoder().encode(ops.join('\n'))), xo, wide, H]
  }
}
