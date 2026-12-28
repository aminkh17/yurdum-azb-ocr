// The text of a typed Persian PDF, put right from where its letters stand on the page: khatkhan/pdftext.py and
// khatkhan/textlayer.py for the browser, on pdf.js. No DOM, so it runs in Node and in a worker.
//
//   const pt = makePdfText(bidi)                         // bidi: bidi-js's factory result
//   const ls = await letters(page, pdfjs.OPS)            // every drawn glyph with its place (page: a pdf.js page)
//   pt.pageText(ls)             -> text, or null: the letters cannot be trusted
//   pt.pageLines(ls)            -> [{ text, x0, x1, base, size, unsure }];  pt.pageBlocks(lines, width, height, body) -> a page for docx.js
//                                  unsure: [[from, to], ...] in text: show these as unsure, never as plain text (a number
//                                  that may be two, a shape without a letter). null: columns or a table, letters in pieces
//   await pt.best(page, pdfjs.OPS, words) -> { text or null, verdict, how: 'rebuilt' | 'as it is' }    null: read the picture
//   check(text, words)          -> { take, kind, why, letters, hit, hitBack }      (textlayer.check)
//
// What pdf.js gives (pdfjs-dist 6.5): getTextContent hands out runs of text with one place a run, already glued and
// partly turned round, so a letter's own place is lost. The operator list (getOperatorList) is the page as drawn: every
// showText carries its glyphs one by one, each with the characters the file's letter table gives it (`unicode`), its
// advance (`width`, in the font's units: 1/1000, or the font matrix of a Type 3 font, which is what Chrome writes) and
// its number in the font (`fontChar`). The places are not in it: they are worked out here by following the text state
// (matrices, moves, spacing) as pdf.js's own canvas does. That gives the same list PDFium gives the Python side, and
// two things more: the glyph's number, which tells a letter's end shape from its middle shape exactly (Python has
// only the width of the ink), and the glyphs that have no text at all. PDFium drops those without a word; pdf.js
// hands them out as U+0000, so here a hole is seen: one is written as «�», and a page with many is given up.
import { norm } from './khatkhan.js'

const ZWNJ = '\u200c', HOLE = '\ufffd', ALM = '\u061c'
const SAME_LINE = 0.55, GAP = 0.18, PIECES = 0.05          // as khatkhan/pdftext.py, which says why
const NUM_WIDE = 0.5, NUM_UNSURE = 0.08, GUTTER = 0.9, GUTTER_LINES = 2     // the same: numbers apart, columns and tables
const DOUBT = '\ue000'                                     // beside a digit while a line is put together: its number is unsure
const NUMBER = '0-9\u06f0-\u06f9\u0660-\u0669.,\u066b\u066c/:\u066a%\u2212-'
const escapeRe = (t) => t.replace(/[.*+?^${}()|[\]\\/-]/g, '\\$&')
const HEADING = 1.15, NEW_PARA = 1.25
const med = (sorted) => (sorted.length % 2 ? sorted[sorted.length >> 1] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2)
const roundHalfEven = (v) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r }      // Python's round()
const NO_JOIN = new Set('اآأإدذرزژوؤةۀء'), ALEF = new Set('اآأإ')
const TO_FA = { '\u064a': '\u06cc', '\u0649': '\u06cc', '\u0643': '\u06a9', '\u200f': '', '\u200e': '', '\u00ad': '', '\u200d': '' }
const MARK = /^\p{Mn}/u, SPACE = /^[\s\u001c-\u001f\u0085]/u, DIGIT = /^\p{Nd}/u, ALNUM = /^[\p{L}\p{N}]/u
// a glyph whose text is nothing, a control character, a private-use character or «�»: the file does not say what it is
const NO_TEXT = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\ue000-\uf8ff\ufffd]/u
// \u06c0 stays one character, as khatkhan/pdftext.py and the reader's own alphabet have it
const fa = (s) => s.normalize('NFKC').replace(/[\u064a\u0649\u0643\u200f\u200e\u00ad\u200d]/g, (c) => TO_FA[c])
const collapse = (s) => s.split(/[\s\u001c-\u001f\u0085]+/u).filter(Boolean).join(' ')
const last = (s) => { const a = Array.from(s); return a[a.length - 1] }

// ------------------------------------------------------------------------------------------------------------
// The glyphs and their places, from the operator list

const mul = (a, b) => [a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1], a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3],
  a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5]]

// [{ x, y, r, size, ch, shape, n }]: left edge, baseline, right edge (the advance's end), the size as printed, the
// characters (as the file gives them; «�» where it gives none), the glyph's own name, its number in drawing order
export async function letters(page, OPS) {
  const ol = await page.getOperatorList()
  const fontOf = (name) => { for (const o of [page.commonObjs, page.objs]) { try { if (o.has(name)) return o.get(name) } catch { /* not there */ } } return null }
  let s = { ctm: [1, 0, 0, 1, 0, 0], tm: [1, 0, 0, 1, 0, 0], x: 0, y: 0, lx: 0, ly: 0, font: '', fm: 0.001, size: 0, dir: 1, cs: 0, ws: 0, hs: 1, rise: 0, lead: 0 }
  const stack = [], out = []
  const show = (glyphs) => {
    const M = mul(s.ctm, s.tm), hs = s.hs * s.dir, y = s.y + s.rise
    const size = s.size * Math.hypot(M[2], M[3]) || 1
    let x = 0
    for (const g of glyphs) {
      if (typeof g === 'number') { x -= g * s.size / 1000; continue }
      if (!g) continue
      const w = g.width * s.size * s.fm + ((g.isSpace ? s.ws : 0) + s.cs) * s.dir
      const a = s.x + x * hs, b = s.x + (x + g.width * s.size * s.fm) * hs
      const xa = M[0] * a + M[2] * y + M[4], xb = M[0] * b + M[2] * y + M[4]
      let ch = g.unicode ?? ''
      if (!ch || NO_TEXT.test(ch)) ch = HOLE
      out.push({ x: Math.min(xa, xb), y: M[1] * a + M[3] * y + M[5], r: Math.max(xa, xb), size, ch, shape: `${s.font}:${g.fontChar}:${g.width}`, n: out.length })
      x += w
    }
    s.x += x * hs
  }
  const nextLine = () => { s.lx += 0; s.ly -= s.lead; s.x = s.lx; s.y = s.ly }
  for (let i = 0; i < ol.fnArray.length; i++) {
    const a = ol.argsArray[i]
    switch (ol.fnArray[i]) {
      case OPS.save: stack.push({ ...s }); break
      case OPS.restore: if (stack.length) s = stack.pop(); break
      case OPS.transform: s.ctm = mul(s.ctm, a); break
      case OPS.paintFormXObjectBegin: stack.push({ ...s }); if (a[0]) s.ctm = mul(s.ctm, a[0]); break
      case OPS.paintFormXObjectEnd: if (stack.length) s = stack.pop(); break
      case OPS.beginText: s.tm = [1, 0, 0, 1, 0, 0]; s.x = s.y = s.lx = s.ly = 0; break
      case OPS.setTextMatrix: s.tm = Array.from(a[0]); s.x = s.y = s.lx = s.ly = 0; break
      case OPS.moveText: s.x = s.lx += a[0]; s.y = s.ly += a[1]; break
      case OPS.setLeadingMoveText: s.lead = -a[1]; s.x = s.lx += a[0]; s.y = s.ly += a[1]; break
      case OPS.setLeading: s.lead = a[0]; break
      case OPS.nextLine: nextLine(); break
      case OPS.setCharSpacing: s.cs = a[0]; break
      case OPS.setWordSpacing: s.ws = a[0]; break
      case OPS.setHScale: s.hs = a[0] / 100; break
      case OPS.setTextRise: s.rise = a[0]; break
      case OPS.setFont: {
        const f = fontOf(a[0])
        s.font = a[0]; s.fm = f?.fontMatrix?.[0] ?? 0.001
        s.size = Math.abs(a[1]); s.dir = a[1] < 0 ? -1 : 1
        break
      }
      case OPS.showText: show(a[0]); break
      case OPS.showSpacedText: show(a[0]); break
      case OPS.nextLineShowText: nextLine(); show(a[0]); break
      case OPS.nextLineSetSpacingShowText: s.ws = a[0]; s.cs = a[1]; nextLine(); show(a[2]); break
    }
  }
  return out
}

// ------------------------------------------------------------------------------------------------------------
// Is a page's text real Persian? (khatkhan/textlayer.py)

export const MIN_LETTERS = 40, FORMS = 0.02, ODD = 0.01, HIT = 0.78
const T_LETTER = /[\u0621-\u064a\u0671-\u06d3\u06d5\u06fa-\u06ff]/g, T_FORM = /[\ufb50-\ufdff\ufe70-\ufefe]/g
const T_ODD = /[\ue000-\uf8ff\ufffd\u0000-\u0008\u000b\u000c\u000e-\u001f]/g
const T_WORD = /[\u0621-\u064a\u0671-\u06d3\u06d5\u06fa-\u06ff\u200c]+/g
const count = (s, re) => (s.match(re) || []).length
const pc = (v) => (100 * v).toFixed(0)

export function check(text, words = null) {
  text = text || ''
  const nl = count(text, T_LETTER), forms = count(text, T_FORM)
  const v = (take, kind, why, hit = 0, hitBack = 0) => ({ take, kind, why, letters: nl, hit, hitBack })
  if (nl + forms < MIN_LETTERS) {
    const other = count(text, /\S/g)
    return v(false, other < MIN_LETTERS ? 'none' : 'not Persian letters', `${nl + forms} Persian letters, ${other} other characters`)
  }
  if (forms > FORMS * (nl + forms)) return v(false, 'forms', `${pc(forms / (nl + forms))} % of letters in presentation forms`)
  const odd = count(text, T_ODD)
  if (odd > ODD * Math.max(text.length, 1)) return v(false, 'odd', `${odd} private-use, replacement or control characters`)
  if (!words) return v(true, 'good', 'no word list: letters only checked')
  const ws = (text.normalize('NFC').match(T_WORD) || []).map(norm).filter((w) => w.length >= 2)
  if (!ws.length) return v(false, 'none', 'no Persian words')
  const hit = ws.filter((w) => words.has(w)).length / ws.length
  const back = ws.filter((w) => words.has(Array.from(w).reverse().join(''))).length / ws.length
  if (hit >= HIT && hit > back) return v(true, 'good', `${pc(hit)} % of words known`, hit, back)
  if (back > hit) return v(false, 'reversed', `${pc(back)} % of words known backwards, ${pc(hit)} % as they are`, hit, back)
  return v(false, 'unknown words', `${pc(hit)} % of words known (glued or wrong letters)`, hit, back)
}

// the text as pdf.js stores it: runs joined as they come, a line break where pdf.js marks one (bench/pagesets_pdfjs.mjs)
export async function stored(page) {
  const tc = await page.getTextContent()
  return tc.items.map((it) => (it.str ?? '') + (it.hasEOL ? '\n' : '')).join('')
}

// ------------------------------------------------------------------------------------------------------------
// Lines from the letters' places (khatkhan/pdftext.py, function by function)

export function makePdfText(bidi) {
  const rtlCache = new Map()
  const rtl = (c) => {
    let v = rtlCache.get(c)
    if (v === undefined) { const t = bidi.getBidiCharTypeName(c); v = t === 'R' || t === 'AL'; rtlCache.set(c, v) }
    return v
  }
  const mark = (l) => MARK.test(l.ch), space = (l) => SPACE.test(l.ch)

  // khatkhan.bidi._reorder: a right-to-left paragraph, what is seen from left to right turned into reading order. As there,
  // a half-space and the other characters the algorithm sets aside take the level of the character before them: bidi-js
  // alone gave a half-space after a number the level of the paragraph, and «۲‌ نماینده» came back as «‌۲ نماینده».
  const SKIP = new Set(['BN', 'LRE', 'RLE', 'LRO', 'RLO', 'PDF', 'LRI', 'RLI', 'FSI', 'PDI'])
  const typeCache = new Map()
  const type = (c) => { let t = typeCache.get(c); if (t === undefined) { t = bidi.getBidiCharTypeName(c); typeCache.set(c, t) } return t }
  function toLogical(visual) {
    if (!visual) return visual
    const n = visual.length, seq = visual.split(''), lv = new Array(n), at = []
    for (let i = 0; i < n; i++) if (!SKIP.has(type(visual[i]))) at.push(i)
    const core = at.map((i) => visual[i]).join('')
    const L = core ? bidi.getEmbeddingLevels(core, 'rtl').levels : []
    if (core) for (const [k, m] of bidi.getMirroredCharactersMap(core, L)) seq[at[k]] = m
    let lastLevel = 1, k = 0
    for (let i = 0; i < n; i++) { if (k < at.length && at[k] === i) lastLevel = L[k++]; lv[i] = lastLevel }
    let back = true                                     // L1: white space at the end of the line, and before a tab
    for (let i = n - 1; i >= 0; i--) {
      const t = type(visual[i])
      if (t === 'B' || t === 'S') back = true
      else if (t !== 'WS' && !SKIP.has(t)) back = false
      if (back) lv[i] = 1
    }
    for (let i = n - 1; i >= 0; i--) {                    // a mark stays after its letter
      if (!(lv[i] & 1) || type(visual[i]) !== 'NSM') continue
      const end = i
      for (i--; i >= 0 && lv[i] === lv[end] && (type(visual[i]) === 'NSM' || SKIP.has(type(visual[i]))); i--);
      if (i < 0 || lv[i] !== lv[end]) i++
      const seg = seq.slice(i, end + 1).reverse()
      seq.splice(i, seg.length, ...seg)
    }
    for (let level = Math.max(...lv); level >= 1; level--) {
      for (let i = 0; i < n;) {
        if (lv[i] < level) { i++; continue }
        let j = i
        while (j < n && lv[j] >= level) j++
        const seg = seq.slice(i, j).reverse()
        seq.splice(i, seg.length, ...seg)
        i = j
      }
    }
    return seq.join('')
  }
  const reading = (visual) => (Array.from(visual).some(rtl) ? toLogical(visual) : visual)

  // the letters by the baseline of their line, top to bottom: [[baseline, [letters]]]
  function lines(ls, size) {
    const cnt = new Map()
    for (const l of ls) { const y = Math.round(l.y * 10) / 10; cnt.set(y, (cnt.get(y) || 0) + 1) }
    const base = []
    for (const [y] of [...cnt.entries()].sort((a, b) => b[1] - a[1])) if (base.every((b) => Math.abs(y - b) > SAME_LINE * size)) base.push(y)
    base.sort((a, b) => b - a)
    const rows = base.map((b) => [b, []])
    for (const l of ls) {
      let k = 0
      for (let i = 1; i < base.length; i++) if (Math.abs(base[i] - l.y) < Math.abs(base[k] - l.y)) k = i
      rows[k][1].push(l)
    }
    return rows
  }

  // the letter a vowel mark was stored beside (pdftext.base_of)
  function baseOf(m, ls) {
    // a mark stands on a letter: beside a number it belongs to the word on its other side («بعداً ۳» came out «بعدا ً۳»)
    const letter = (i) => !mark(ls[i]) && /^\p{L}/u.test(ls[i].ch)
    let a = null, b = null
    for (let i = m - 1; i >= 0; i--) if (letter(i)) { a = i; break }
    for (let i = m + 1; i < ls.length; i++) if (letter(i)) { b = i; break }
    const off = (i) => Math.max(ls[i].x - ls[m].x, ls[m].x - ls[i].r, 0) / ls[m].size + (Math.abs(ls[i].y - ls[m].y) > ls[m].size ? 9 : 0)
    const near = [a, b].filter((i) => i !== null && off(i) < 0.5)
    if (near.length === 2) return ls[b].x < ls[a].x ? b : a
    if (near.length) return near[0]
    let best = null, bo = Infinity
    for (let i = 0; i < ls.length; i++) if (letter(i)) { const o = off(i); if (o < bo) { bo = o; best = i } }
    return best !== null && bo < 0.5 ? best : null
  }

  // one line from left to right as the eye sees it, each vowel mark just after its letter
  function seenOrder(row, ls) {
    const rank = (l) => (l.ch === ZWNJ ? 0 : space(l) ? 3 : ALEF.has(l.ch) ? 1 : 2)
    const key = (l) => Math.round(l.x * 10) / 10
    const out = row.filter((l) => !mark(l)).sort((p, q) => key(p) - key(q) || rank(p) - rank(q) || p.n - q.n)
    for (const m of row) {
      if (!mark(m)) continue
      const i = baseOf(m.n, ls)
      const at = i === null ? -1 : out.findIndex((l) => l.n === ls[i].n)
      if (at >= 0) out.splice(at + 1, 0, m)
    }
    return out
  }

  const PAIRS = ['()', '[]', '{}', '«»']
  const balanced = (seen, at, open) => {
    let depth = 0, ok = true
    for (const i of at) { depth += seen[i] === open ? 1 : -1; ok = ok && depth >= 0 }
    return ok && depth === 0
  }
  const turned = (seen, p) => seen.replace(/./gu, (c) => (c === p[0] ? p[1] : c === p[1] ? p[0] : c))
  // A file names a bracket by its look (Chrome: the shape that was drawn) or by its meaning (Khatkhan's own writer, as
  // pdf.js hands it out; then every one is the other way round as seen). Which, is one fact about the page, and no
  // single line can tell: a bracket that opens on one line and closes on the next pairs up neither way. So the page's
  // lines vote: a line whose brackets pair up only one way, and a bracket with its word on one side only (as seen, «(»
  // has its word on the right). Pages named by meaning are turned round as a whole before the lines are put right.
  function byMeaning(lines) {
    let look = 0, meaning = 0
    for (const seen of lines) {
      for (const p of PAIRS) {
        const at = []
        for (let i = 0; i < seen.length; i++) if (p.includes(seen[i])) at.push(i)
        if (!at.length) continue
        const a = balanced(seen, at, p[0]), b = balanced(seen, at, p[1])
        if (a !== b) { if (a) look += at.length; else meaning += at.length }
        for (const i of at) {
          const left = i > 0 && ALNUM.test(seen[i - 1]), right = i + 1 < seen.length && ALNUM.test(seen[i + 1])
          if (left !== right) { if ((seen[i] === p[0]) === right) look++; else meaning++ }
        }
      }
    }
    return meaning > 2 * look && meaning >= 2
  }
  function brackets(seen) {
    for (const p of PAIRS) {
      const at = []
      for (let i = 0; i < seen.length; i++) if (p.includes(seen[i])) at.push(i)
      if (balanced(seen, at, p[0])) continue
      const t = seen.split('')
      for (const i of at) {
        const left = i > 0 && ALNUM.test(seen[i - 1]), right = i + 1 < seen.length && ALNUM.test(seen[i + 1])
        if (left !== right) t[i] = left ? p[1] : p[0]
      }
      seen = t.join('')
    }
    return seen
  }

  // the shapes a letter has at the end of a joined run: «می» before «شد» is drawn with the ی that ends a word
  function endShapes(rows) {
    const end = new Map(), inside = new Map()
    for (const row of rows) {
      for (let i = 0; i < row.length; i++) {
        const l = row[i], left = i ? row[i - 1] : null, c = l.ch[0]
        if (!rtl(c) || NO_JOIN.has(l.ch)) continue
        const k = l.ch + '\u0000' + l.shape
        if (!left || space(left)) end.set(k, (end.get(k) || 0) + 1)
        else if (rtl(left.ch[0])) inside.set(k, (inside.get(k) || 0) + 1)
      }
    }
    const out = new Set()
    for (const [k, n] of end) if (n >= 2 && n >= 2 * (inside.get(k) || 0)) out.add(k)
    return out
  }

  // a glyph that stands for several letters (a lam-alef) holds them in reading order: as seen, the last is leftmost
  function asSeen(ch) {
    if (ch.length < 2 || !rtl(ch[0])) return ch
    const groups = []
    for (const c of ch) { if (MARK.test(c) && groups.length) groups[groups.length - 1] += c; else groups.push(c) }
    return groups.reverse().join('')
  }

  // one line as seen, from left to right
  // doubt (a Set) collects the numbers that may be one number or two, for unsureSpans
  function seenText(row, size, gaps, ends, doubt = null) {
    const out = []
    let right = null
    for (const l of row) {
      if (space(l)) { out.push(' '); right = null; continue }
      const prev = out.length ? last(out[out.length - 1]) : null, c = l.ch[0]
      const turn = out.length > 0 && !(rtl(c) && rtl(prev)) && !(DIGIT.test(c) && DIGIT.test(prev))
      if (right !== null && prev !== null && DIGIT.test(c) && DIGIT.test(prev) && l.x - right > NUM_UNSURE * size) out.push(l.x - right > NUM_WIDE * size ? ' ' : DOUBT + ' ' + DOUBT)
      else if ((gaps || turn) && right !== null && l.x - right > GAP * size) out.push(' ')
      else if (out.length && ends.has(l.ch + '\u0000' + l.shape) && rtl(prev)) out.push(ZWNJ)
      out.push(asSeen(l.ch))
      right = Math.max(l.r, right ?? l.r)
    }
    let text = collapse(fa(out.join('')))
    if (text.includes(DOUBT)) {
      for (const m of text.matchAll(new RegExp(`[${NUMBER}]*${DOUBT}[${NUMBER}]*`, 'g'))) if (doubt) doubt.add(m[0].replaceAll(DOUBT, ''))
      text = text.replaceAll(DOUBT, '')
    }
    return text
  }
  // What of a line in reading order must be shown as unsure (pdftext.unsure_spans): a shape without a letter, the whole
  // number such a shape stands in (the digits on its two sides change places when the line is turned), and a number
  // that may be two, or two that may be one (seenText's doubt). [[from, to], ...] in UTF-16 units
  function unsureSpans(text, doubt = []) {
    const spans = []
    for (const m of text.matchAll(/\S+/g)) {
      const w = m[0]
      if (w.includes(HOLE) && /\p{Nd}/u.test(w)) spans.push([m.index, m.index + w.length])
      else for (let i = 0; i < w.length; i++) if (w[i] === HOLE) spans.push([m.index + i, m.index + i + 1])
    }
    for (const d of doubt) if (d) for (const m of text.matchAll(new RegExp(`(?<![${NUMBER}])${escapeRe(d)}(?![${NUMBER}])`, 'g'))) spans.push([m.index, m.index + m[0].length])
    spans.sort((a, b) => a[0] - b[0] || a[1] - b[1])
    const out = []
    for (const [a, b] of spans) { if (out.length && a <= out[out.length - 1][1]) out[out.length - 1][1] = Math.max(b, out[out.length - 1][1]); else out.push([a, b]) }
    return out
  }
  // Columns or a table: a wide gap that stands at the same place in GUTTER_LINES lines or more (pdftext.gutter, which
  // says why the two sides need not be one line). rows: seenOrder's; bases: their baselines
  function gutter(rows, size, bases = null) {
    const pieces = []                                    // [left, right, baseline]: a line cut at its wide gaps
    rows.forEach((row, n) => {
      let right = null
      for (const l of row) {
        if (space(l) || l.ch === ZWNJ) continue
        if (right === null || l.x - right > GUTTER * size) { pieces.push([l.x, l.r, bases ? bases[n] : n * 9 * size]); right = l.r } else right = Math.max(l.r, right)
        pieces[pieces.length - 1][1] = right
      }
    })
    const strips = []
    for (const a of pieces) {
      const beside = pieces.filter((b) => b[0] - a[1] > GUTTER * size && Math.abs(b[2] - a[2]) <= 0.8 * size).map((b) => b[0])
      if (beside.length) strips.push([a[1] + 0.15 * size, Math.min(...beside) - 0.15 * size])
    }
    return strips.some(([a]) => strips.filter(([x0, x1]) => x0 <= a && a <= x1).length >= GUTTER_LINES)
  }
  // a line as seen, turned into reading order (pastefix.js turns pasted lines with it too)
  function logical(s) {
    // A number at the left end of a line: read, it comes after the Persian word on its right, and that word decides
    // how the number and its signs were laid out («۱٪» after a Persian letter is drawn «٪۱»). The reordering looks to
    // the left for that word and finds the edge of the line, so «دارای ٪۱» came back as «٪۱»: it is told what stood there
    const lead = /^[^\p{L}]*\p{Nd}[^\p{L}]*/u.exec(s)
    if (lead && lead[0].length < s.length && rtl(String.fromCodePoint(s.codePointAt(lead[0].length)))) s = ALM + s
    // a line without letters is left as seen; a Persian comma or the like still says which way it runs
    s = /[،؛؟٪]/.test(s) ? toLogical(s) : reading(s)
    return s.replaceAll(ALM, '')
  }
  const read = (seen) => collapse(logical(brackets(seen)))
  const lineText = (row, size, gaps, ends) => read(seenText(row, size, gaps, ends))

  // the page's lines from top to bottom: [{ text, x0, x1, base, size, unsure }], in the page's own measure (points,
  // from the bottom). null: the page is not to be shown as text (pageWhy says why)
  const pageLines = (all) => pageWhy(all).rows
  // { rows, why }: why is '' or, with rows null, 'letters without text', 'letters in pieces', 'columns or a table'
  function pageWhy(all, columns = true) {
    // each glyph's characters as the letters they stand for (joined shapes folded, ی and ک after that)
    const ls = all.map((l) => ({ ...l, ch: l.ch === HOLE ? HOLE : fa(l.ch) || '' })).filter((l) => l.ch && !/^[\n\r]+$/.test(l.ch))
    ls.forEach((l, i) => { l.n = i })
    if (!ls.length) return { rows: [], why: '' }
    // Chrome draws a half-space as a space that takes no room: the next letter starts where it starts. PDFium hides
    // this (it hands out a half-space, or nothing); here it is seen, and a space on top of a letter is a half-space
    for (const l of ls) {
      if (!space(l)) continue
      for (let k = Math.max(0, l.n - 3); k <= Math.min(ls.length - 1, l.n + 3); k++) {
        const o = ls[k]
        if (o !== l && !space(o) && !mark(o) && o.ch !== ZWNJ && Math.abs(o.x - l.x) < 0.05 * l.size && Math.abs(o.y - l.y) < 0.1 * l.size) { l.ch = ZWNJ; l.x = o.x; l.r = o.x; break }
      }
    }
    if (ls.filter((l) => l.ch === HOLE).length > ODD * ls.length) return { rows: null, why: 'letters without text' }
    const size = med(ls.map((l) => l.size).sort((a, b) => a - b))
    const rows = lines(ls, size)
    const seen = rows.map(([, r]) => seenOrder(r, ls))
    if (columns && gutter(seen, size, rows.map(([b]) => b))) return { rows: null, why: 'columns or a table' }
    let off = 0, n = 0
    for (const [b, r] of rows) for (const l of r) if (rtl(l.ch[0])) { n++; if (Math.abs(l.y - b) > 0.1 * size) off++ }
    if (off > PIECES * n) return { rows: null, why: 'letters in pieces' }
    const gaps = ls.filter(space).length < 0.08 * ls.length
    const ends = ls.some((l) => l.ch === ZWNJ) ? new Set() : endShapes(seen)
    const doubts = seen.map(() => new Set())
    let texts = seen.map((r, i) => seenText(r, size, gaps, ends, doubts[i]))
    if (byMeaning(texts)) texts = texts.map((t) => PAIRS.reduce(turned, t))
    const out = []
    texts.forEach((t, i) => {
      const text = read(t), ink = rows[i][1].filter((l) => !space(l) && l.ch !== ZWNJ)
      if (!text || !ink.length) return
      const sz = ink.map((l) => l.size).sort((a, b) => a - b)
      out.push({ text, x0: Math.min(...ink.map((l) => l.x)), x1: Math.max(...ink.map((l) => l.r)), base: rows[i][0], size: med(sz), unsure: unsureSpans(text, doubts[i]) })
    })
    return { rows: out, why: '' }
  }
  function pageText(all) {
    const rows = pageLines(all)
    return rows === null ? null : rows.map((r) => r.text).join('\n')
  }

  // The lines of pageLines as a page of paragraphs and headings for docx.js (pdftext.page_blocks): lines of
  // one paragraph are one pitch apart, the next paragraph begins further down, a heading is set in bigger letters.
  // The page is what document.js's layoutPage gives for a scan: { width, height, blocks, rules }
  function pageBlocks(rows, width, height, body = null) {
    if (!rows.length) return { width, height, blocks: [], rules: [] }
    body = body || bodySize([rows])
    const steps = []
    for (let i = 0; i + 1 < rows.length; i++) { const d = rows[i].base - rows[i + 1].base; if (Math.abs(rows[i].size - rows[i + 1].size) < 0.1 * body && d > 0) steps.push(d) }
    steps.sort((a, b) => a - b)
    const pitch = steps.length ? steps[steps.length >> 2] : 1.6 * body       // the lower quartile: steps between paragraphs are the larger ones
    const groups = []
    rows.forEach((r, i) => {
      const prev = i ? rows[i - 1] : null, d = prev ? prev.base - r.base : 0
      if (!prev || Math.abs(r.size - prev.size) > 0.1 * body || !(d > 0 && d < NEW_PARA * pitch * Math.max(r.size, prev.size) / body)) groups.push([])
      groups[groups.length - 1].push(r)
    })
    const x0 = Math.min(...rows.map((r) => r.x0)), x1 = Math.max(...rows.map((r) => r.x1))
    const spread = (v) => Math.max(...v) - Math.min(...v)
    const blocks = groups.map((g) => {
      const size = med(g.map((r) => r.size).sort((a, b) => a - b))
      const rs = g.map((r) => {
        const y = height - r.base, box = [r.x0, y - 0.8 * r.size, r.x1, y + 0.25 * r.size]
        // a shape the file gave no letter for stands in the text as U+FFFD: shown as unsure, never left out; so is a
        // number that holds one, or that may be two numbers (unsureSpans)
        const unsure = r.unsure || unsureSpans(r.text)
        return { pieces: [{ text: r.text, box, unsure, base: y, color: [], ground: [] }], box }
      })
      const right = rs.map((r) => r.box[2]), left = rs.map((r) => r.box[0]), mid = rs.map((r) => (r.box[0] + r.box[2]) / 2)
      let align = 'right'
      if (spread(right) < size && ((rs.length === 1 && x1 - right[0] < size) || rs.length > 1)) align = rs.length > 2 && spread(left.slice(0, -1)) < size ? 'both' : 'right'
      else if (spread(mid) < size && Math.abs(mid[0] - (x0 + x1) / 2) < 2 * size) align = 'center'
      else if (spread(left) < size) align = 'left'
      const gaps = rs.slice(1).map((r, i) => r.pieces[0].base - rs[i].pieces[0].base).sort((a, b) => a - b)
      return { kind: size >= HEADING * body && rs.length <= 3 ? 'heading' : 'para', box: [Math.min(...left), rs[0].box[1], Math.max(...right), rs[rs.length - 1].box[3]], rows: rs,
        align, indent: 0.0, column: [x0, x1], size, bold: false, pitch: gaps.length ? gaps[gaps.length >> 1] : 0.0, image: null, text: '', table: null }
    })
    return { width, height, blocks, rules: [] }
  }

  // the letter size most of the text of these pages (their pageLines) is set in, by characters
  function bodySize(pages) {
    const c = new Map()
    for (const rows of pages) for (const r of rows || []) { const k = roundHalfEven(2 * r.size) / 2; c.set(k, (c.get(k) || 0) + r.text.length) }
    let best = 12.0, n = -1
    for (const [k, v] of c) if (v > n) { best = k; n = v }
    return best
  }

  // the page's text if it is real Persian: rebuilt from the letters' places, or as stored if only that is known words
  async function best(page, OPS, words) {
    const r = await bestLines(page, OPS, words)
    return { text: r.text, how: r.how, verdict: r.verdict }
  }
  async function bestLines(page, OPS, words) {
    const ls = await letters(page, OPS)
    const { rows, why } = pageWhy(ls), text = rows === null ? null : rows.map((r) => r.text).join('\n')
    if (text === null) {
      const say = { 'letters without text': 'the file does not say what some shapes are', 'letters in pieces': 'dots drawn apart from their letters', 'columns or a table': 'wide gaps at one place down the page' }
      return { text: null, rows: null, how: 'rebuilt', verdict: { take: false, kind: why, why: say[why], letters: 0, hit: 0, hitBack: 0 } }
    }
    const b = check(text, words)
    if (b.take) return { text, rows, how: 'rebuilt', verdict: b }
    const raw = await stored(page), a = check(raw, words)
    if (a.take) return { text: raw, rows: null, how: 'as it is', verdict: a }
    return { text: null, rows: null, how: 'rebuilt', verdict: b.hit > a.hit ? b : a }
  }
  // a typed page for docx.js: { rows, width, height } to be laid out once the whole file's body size is known
  // (pageBlocks(rows, width, height, bodySize(all rows))), or rows null with the verdict that says why not: the page
  // must be rebuilt and known as real Persian (text given as it is stored has no places to make paragraphs from)
  async function bestRows(page, OPS, words) {
    const r = await bestLines(page, OPS, words)
    const [x0, y0, x1, y1] = page.view
    if (r.text !== null && r.how !== 'rebuilt') return { rows: null, verdict: { ...r.verdict, take: false, kind: 'only the stored text is known words' } }
    return { rows: r.rows, width: x1 - x0, height: y1 - y0, verdict: r.verdict }
  }

  return { pageText, pageLines, pageWhy, unsureSpans, seenText, read, gutter, pageBlocks, bodySize, best, bestRows, toLogical, reading, logical, lines, seenOrder, lineText }
}
