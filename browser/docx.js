// A Word file from laid-out pages: khatkhan/docx.py for the browser, line for line. Pure JavaScript with no
// DOM and no library: the file is plain XML in a zip, written here. Its word/document.xml
// is Python's for the same pages, letter for letter.
//
//   const bytes = await writeDocx(pages, { font, body, pictures, mark, title })     // new Blob([bytes])
//     pages: document.js's pages (layoutPage), or pdftext.js's (typed PDFs); font: the font's name; body: the body
//     letter size in points; pictures: (name) => JPEG bytes of a picture a page names
//
// What Word needs to treat Persian as Persian, and most converters leave out (docx.py says more): w:bidi on every
// paragraph and section, w:rtl on every run that is not Latin, and size and font given again for complex scripts.

import { UP, drawnDigits } from './numbers.js'

const W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
const NS = W + ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"' +
  ' xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"' +
  ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"' +
  ' xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
const HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
const OFF = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
const BASE = 0.78         // share of an exact line that stands above the baseline in Word
export const LATIN = /[A-Za-zÀ-ɏ](?:[^֐-ࣿיִ-ﻼ]*[A-Za-z0-9À-ɏ])?/g
const BREAK = /(?<=[\p{L}\p{Nl}\p{No}])\s?[-–ـ]$/u
const LETTER = /^[\p{L}\p{Nl}\p{No}]/u
export const BAD = /[\u0000-\u0008\u000b\u000c\u000e-\u001f￾￿]/g

export const escape = (s, quot = false) => { s = String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); return quot ? s.replace(/"/g, '&quot;') : s }
function roundHalfEven(v) {                     // Python's round()
  const r = Math.round(v)
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r
}
const tw = (pt) => roundHalfEven(20 * pt)       // points to twips
const overlap = (a0, a1, b0, b1) => Math.min(a1, b1) - Math.max(a0, b0)
const sameRow = (a, b) => { const h = Math.min(a[3] - a[1], b[3] - b[1]); return h > 0 && overlap(a[1], a[3], b[1], b[3]) >= 0.5 * h }
const union = (bs) => [Math.min(...bs.map((b) => b[0])), Math.min(...bs.map((b) => b[1])), Math.max(...bs.map((b) => b[2])), Math.max(...bs.map((b) => b[3]))]

// text as runs: Latin stretches left to right, the rest right to left, unsure spans highlighted
export function runs(text, spans, size, bold, mark) {
  text = text.replace(BAD, '')
  const latin = Array.from(text.matchAll(LATIN), (m) => [m.index, m.index + m[0].length])
  const notes = Array.from(text.matchAll(UP), (m) => [m.index, m.index + m[0].length])
  const cut = new Set([0, text.length, ...notes.flat()])
  for (const [a, b] of latin) { cut.add(a); cut.add(b) }
  if (mark) for (const s of spans) for (const v of s) cut.add(Math.min(v, text.length))
  const cs = [...cut].sort((a, b) => a - b)
  let out = ''
  for (let i = 0; i + 1 < cs.length; i++) {
    const a = cs[i], b = cs[i + 1]
    const ltr = latin.some(([s, e]) => s <= a && b <= e)
    const hl = mark && spans.some(([s, e]) => s <= a && b <= e)
    let t = text.slice(a, b)
    const up = notes.some(([s, e]) => s <= a && b <= e)
    if (up) {     // Word's own raised digits, as in a book; the mark before them keeps ۴ out of the number before it
      const persian = !ltr && !/[A-Za-z0-9]$/.test(text.slice(0, a))
      t = (persian && /\p{Nd}$/u.test(text.slice(0, a)) ? '\u200f' : '') + drawnDigits(t, persian)
    }
    const pr = (bold ? '<w:b/><w:bCs/>' : '') + `<w:sz w:val="${Math.trunc(2 * size)}"/><w:szCs w:val="${Math.trunc(2 * size)}"/>` +
      (hl ? '<w:highlight w:val="yellow"/>' : '') + (up ? '<w:vertAlign w:val="superscript"/>' : '') + (ltr ? '' : '<w:rtl/>')
    out += `<w:r><w:rPr>${pr}</w:rPr><w:t xml:space="preserve">${escape(t)}</w:t></w:r>`
  }
  return out
}

export function para(content, jc = 'start', { before = 0, pitch = 0, ind = 0, first = 0, end = 0, style = '', tabs = [], border = '', extra = '', keep = false } = {}) {
  jc = { start: 'left', end: 'right' }[jc] || jc          // "left" is the start side in a bidi paragraph
  let p = (style ? `<w:pStyle w:val="${style}"/>` : '') + (keep ? '<w:keepNext/>' : '')
  p += border ? `<w:pBdr>${border}</w:pBdr>` : ''
  p += tabs.length ? '<w:tabs>' + tabs.map((t) => `<w:tab w:val="left" w:pos="${t}"/>`).join('') + '</w:tabs>' : ''
  p += '<w:bidi/>'
  p += `<w:spacing w:before="${Math.max(0, tw(before))}" w:after="0"` + (pitch ? ` w:line="${tw(pitch)}" w:lineRule="exact"` : '') + '/>'
  if (ind || first || end) {
    p += `<w:ind w:left="${tw(ind)}" w:right="${tw(end)}"`
    p += (first > 0 ? ` w:firstLine="${tw(first)}"` : first < 0 ? ` w:hanging="${tw(-first)}"` : '') + '/>'
  }
  return `<w:p><w:pPr>${p}<w:jc w:val="${jc}"/>${extra}</w:pPr>${content}</w:p>`
}

// the rows of a paragraph as one text; a hyphen at the end of a printed line becomes a half-space
export function joined(rows) {
  let text = '', spans = []
  for (const r of rows) {
    r.pieces.forEach((p, i) => {
      const m = text && i === 0 ? BREAK.exec(text) : null
      if (m && LETTER.test(p.text)) {
        text = text.slice(0, m.index) + '‌'
        spans = spans.filter(([a]) => a < text.length).map(([a, b]) => [a, Math.min(b, text.length)])
      } else if (text) text += ' '
      for (const [a, b] of p.unsure || []) spans.push([a + text.length, b + text.length])
      text += p.text
    })
  }
  return [text, spans]
}

// a row's baseline: its widest piece's (document.Row.base)
const rowBase = (r) => r.pieces.reduce((a, p) => (p.box[2] - p.box[0] > a.box[2] - a.box[0] ? p : a)).base
const spanOf = (col) => { const u = union(col.map((b) => b.box)); return [u[0], u[2]] }

// blocks in reading order as [[column, column...], ...]: blocks that stand side by side become columns
export function bands(blocks) {
  const n = blocks.length
  const beside = blocks.map((a, i) => blocks.some((b, j) => i !== j && overlap(a.box[1], a.box[3], b.box[1], b.box[3]) > 2 && overlap(a.box[0], a.box[2], b.box[0], b.box[2]) < 0))
  const out = []
  let i = 0
  while (i < n) {
    if (!beside[i]) {
      if (out.length && out[out.length - 1].length === 1) out[out.length - 1][0].push(blocks[i])
      else out.push([[blocks[i]]])
      i++; continue
    }
    const cols = [[blocks[i]]]
    let j = i + 1
    let y1 = Math.max(...blocks.filter((b) => overlap(b.box[1], b.box[3], blocks[i].box[1], blocks[i].box[3]) > 2).map((b) => b.box[3]))
    while (j < n) {
      const b = blocks[j], cur = cols[cols.length - 1], last = cur[cur.length - 1]
      if (b.box[2] <= last.box[0] + 2 && b.box[1] < last.box[3]) cols.push([b])          // up again and to the left: the next column
      else if (overlap(b.box[0], b.box[2], ...spanOf(cur)) > 0 && b.box[1] >= last.box[1] && (beside[j] || b.box[1] < y1) &&
               !cols.slice(0, -1).some((c) => overlap(b.box[0], b.box[2], ...spanOf(c)) > 4)) cur.push(b)
      else break
      y1 = Math.max(y1, b.box[3]); j++
    }
    out.push(cols); i = j
  }
  return out
}

function levelsOf(blocks) {
  const out = []
  for (const b of [...blocks].sort((p, q) => p.box[1] - q.box[1])) {
    if (out.length && sameRow(out[out.length - 1][0].box, b.box)) out[out.length - 1].push(b)
    else out.push([b])
  }
  return out
}

function edgeY(pg, kind, dflt) {
  const b = pg.blocks.filter((v) => v.kind === kind)
  if (!b.length) return dflt
  return Math.max(5.0, kind === 'head' ? Math.min(...b.map((v) => v.box[1])) : pg.height - Math.max(...b.map((v) => v.box[3])))
}

class Doc {
  constructor(font, pictures, mark) { this.font = font; this.pictures = pictures; this.mark = mark; this.parts = new Map(); this.rels = []; this.nPic = 0 }

  rel(kind, target) { this.rels.push([`rId${this.rels.length + 1}`, kind, target]); return this.rels[this.rels.length - 1][0] }

  async picture(name, w, h, text = '') {
    const k = ++this.nPic
    this.parts.set(`word/media/image${k}.jpg`, await this.pictures(name))
    const r = this.rel('image', `media/image${k}.jpg`)
    const cx = Math.trunc(w * 12700), cy = Math.trunc(h * 12700)
    return `<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="${cx}" cy="${cy}"/>` +
      `<wp:docPr id="${k}" name="Picture ${k}" descr="${escape(text.replace(BAD, ''), true)}"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">` +
      `<pic:pic><pic:nvPicPr><pic:cNvPr id="${k}" name="image${k}.jpg"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="${r}"/>` +
      `<a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="${cx}" cy="${cy}"/></a:xfrm>` +
      '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
  }

  // XML of a block in a column from x0 to x1 whose last line box ended at y: [xml, new y]
  async block(b, x0, x1, y, pitch, levels, rules) {
    const size = b.size ? Math.trunc(2 * b.size) / 2 : 12.0
    if (b.kind === 'image') {
      const w = Math.min(b.box[2] - b.box[0], x1 - x0)
      const h = (b.box[3] - b.box[1]) * (w / Math.max(1.0, b.box[2] - b.box[0]))
      const c = (b.box[0] + b.box[2]) / 2 - (x0 + x1) / 2
      const jc = Math.abs(c) < 0.1 * (x1 - x0) ? 'center' : c > 0 ? 'start' : 'end'
      return [para(await this.picture(b.image, w, h, b.text || ''), jc, { before: b.box[1] - y }), b.box[3]]
    }
    if (b.table) return [this.table(b, x1, size, pitch, b.box[1] - y), b.box[3]]
    const p = b.pitch || Math.max(1.25 * size, Math.min(pitch, 1.9 * size))
    const lastRow = b.rows[b.rows.length - 1]
    const top = rowBase(b.rows[0]) - BASE * p, bottom = rowBase(lastRow) + (1 - BASE) * p
    let border = ''
    for (const r of rules) {
      if (r[2] - r[0] > 0.2 * (x1 - x0) && -2 < r[1] - lastRow.box[3] && r[1] - lastRow.box[3] < 1.5 * p && overlap(r[0], r[2], x0, x1) > 0.5 * (r[2] - r[0]))
        border = '<w:bottom w:val="single" w:sz="4" w:space="4" w:color="auto"/>'
    }
    const kw = { before: top - y, pitch: p, border, style: b.kind === 'heading' ? `Heading${levels.get(size)}` : '', keep: b.kind === 'heading' }
    if (b.rows.length === 1 && b.rows[0].pieces.length > 1) {          // label ... value: tabs at the places printed
      const ps = b.rows[0].pieces
      const first = Math.max(0.0, x1 - ps[0].box[2])
      let body = runs(ps[0].text, ps[0].unsure || [], size, b.bold, this.mark)
      for (const q of ps.slice(1)) body += '<w:r><w:tab/></w:r>' + runs(q.text, q.unsure || [], size, b.bold, this.mark)
      return [para(body, 'start', { ind: first, tabs: ps.slice(1).map((q) => tw(x1 - q.box[2])), ...kw }), bottom]
    }
    const [text, spans] = joined(b.rows)
    const body = runs(text, spans, size, b.bold, this.mark)
    if (b.align === 'center') return [para(body, 'center', kw), bottom]
    if (b.align === 'left') return [para(body, 'end', kw), bottom]
    const rest = (b.rows.length > 1 ? b.rows.slice(1) : b.rows).map((r) => r.box)
    let ind = b.rows.length > 1 ? Math.max(0.0, x1 - rest.map((v) => v[2]).sort((a, c) => a - c)[rest.length >> 1]) : Math.max(0.0, x1 - b.rows[0].box[2])
    ind = ind > 0.7 * size ? ind : 0.0
    const end = b.rows.length > 2 ? Math.max(0.0, Math.min(...b.rows.map((r) => r.box[0])) - x0) : 0.0
    return [para(body, b.align === 'both' ? 'both' : 'start', { ind, first: b.rows.length > 1 ? b.indent : 0.0, end: end > 1.5 * size ? end : 0.0, ...kw }), bottom]
  }

  table(b, x1, size, pitch, before) {
    const t = b.table, n = t.n_rows, m = t.n_cols
    const right = new Array(m).fill(null), left = new Array(m).fill(null)        // column edges from the cells that span one column
    for (const [, c, , cs, box] of t.cells) {
      right[c] = Math.max(box[2], right[c] || 0)
      const e = c + cs - 1
      left[e] = Math.min(box[0], left[e] !== null ? left[e] : 1e9)
    }
    const edge = [b.box[2], ...new Array(m - 1).fill(null), b.box[0]]
    for (let c = 1; c < m; c++) {
      const v = [left[c - 1], right[c]].filter((x) => x !== null)
      edge[c] = v.length ? v.reduce((a, x) => a + x, 0) / v.length : edge[c - 1]
    }
    for (let c = 1; c <= m; c++) edge[c] = Math.min(edge[c], edge[c - 1] - 4)
    const width = Array.from({ length: m }, (_, c) => edge[c] - edge[c + 1])
    const sum = (a) => a.reduce((s, x) => s + x, 0)
    const grid = Array.from({ length: n }, () => new Array(m).fill(null))
    for (const cell of t.cells)
      for (let i = cell[0]; i < Math.min(n, cell[0] + cell[2]); i++)
        for (let j = cell[1]; j < Math.min(m, cell[1] + cell[3]); j++) grid[i][j] = cell
    const line = t.ruled ? 'single' : 'nil'
    const bd = ['top', 'left', 'bottom', 'right', 'insideH', 'insideV'].map((s) => `<w:${s} w:val="${line}" w:sz="4" w:space="0" w:color="auto"/>`).join('')
    let x = before > 1 ? para('', 'start', { before: Math.max(0, before - 1), pitch: 1 }) : ''
    x += `<w:tbl><w:tblPr><w:bidiVisual/><w:tblW w:w="${tw(sum(width))}" w:type="dxa"/><w:tblInd w:w="${Math.max(0, tw(x1 - b.box[2]))}" w:type="dxa"/>` +
      `<w:tblBorders>${bd}</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/>` +
      '</w:tblCellMar></w:tblPr><w:tblGrid>' + width.map((w) => `<w:gridCol w:w="${tw(w)}"/>`).join('') + '</w:tblGrid>'
    for (let i = 0; i < n; i++) {
      const tops = t.cells.filter((c) => c[0] === i && c[2] === 1).map((c) => c[4])
      const h = tops.length ? Math.max(...tops.map((v) => v[3] - v[1])) : 1.4 * size
      x += `<w:tr><w:trPr><w:trHeight w:val="${tw(h)}" w:hRule="atLeast"/></w:trPr>`
      let j = 0
      while (j < m) {
        const c = grid[i][j], span = c ? c[3] : 1
        let pr = `<w:tcW w:w="${tw(sum(width.slice(j, j + span)))}" w:type="dxa"/>` + (span > 1 ? `<w:gridSpan w:val="${span}"/>` : '')
        if (c && c[2] > 1) pr += c[0] === i ? '<w:vMerge w:val="restart"/>' : '<w:vMerge/>'
        let body = ''
        if (c && c[0] === i) {
          for (const r of c[5]) {
            const [text, spans] = joined([r])
            const sl = r.box[0] - c[4][0], sr = c[4][2] - r.box[2]
            const jc = Math.abs(sl - sr) < Math.max(size, 0.25 * (sl + sr)) ? 'center' : sr < sl ? 'start' : 'end'
            body += para(runs(text, spans, size, b.bold, this.mark), jc, { pitch: 1.35 * size })
          }
        }
        x += `<w:tc><w:tcPr>${pr}<w:vAlign w:val="center"/></w:tcPr>${body || para('', 'start', { pitch: 1.2 * size })}</w:tc>`
        j += span
      }
      x += '</w:tr>'
    }
    return x + '</w:tbl>'
  }

  // a header or footer part holding the running head or page number; an empty one stops Word repeating the last page's
  edge(kind, blocks, size, width) {
    const key = kind === 'head' ? 'header' : 'footer'
    let body = ''
    for (const group of levelsOf(blocks)) {
      if (group.length === 1) {
        const b = group[0], c = (b.box[0] + b.box[2]) / 2 / width
        const [text, spans] = joined(b.rows)
        body += para(runs(text, spans, b.size || size, b.bold, this.mark), Math.abs(c - 0.5) < 0.12 ? 'center' : c > 0.5 ? 'start' : 'end')
      } else {
        group.sort((p, q) => q.box[2] - p.box[2])
        const x1 = group[0].box[2], s = group[0].size || size
        const ps = group.flatMap((b) => b.rows.flatMap((r) => r.pieces))
        body += para(runs(ps[0].text, ps[0].unsure || [], s, false, this.mark) + ps.slice(1).map((p) => '<w:r><w:tab/></w:r>' + runs(p.text, p.unsure || [], s, false, this.mark)).join(''),
          'start', { tabs: ps.slice(1).map((p) => tw(x1 - p.box[2])) })
      }
    }
    const name = body ? `${key}${1 + [...this.parts.keys()].filter((p) => p.startsWith('word/' + key)).length}.xml` : `${key}0.xml`
    if (!this.parts.has(`word/${name}`)) {
      const tag = kind === 'head' ? 'hdr' : 'ftr'
      this.parts.set(`word/${name}`, HEAD + `<w:${tag} ${NS}>${body || para('', 'start', { pitch: 1 })}</w:${tag}>`)
      this.rel(key, name)
    }
    const rid = this.rels.find(([, , t]) => t === name)[0]
    return `<w:${key}Reference w:type="default" r:id="${rid}"/>`
  }
}

// the parts of the file, in order: [[name, string or bytes], ...]
export async function docxParts(pages, { font = 'Noto Naskh Arabic', body = 12, pictures = null, mark = true, title = '' } = {}) {
  const d = new Doc(font, pictures, mark)
  const sizes = [...new Set(pages.flatMap((pg) => pg.blocks.filter((b) => b.kind === 'heading').map((b) => Math.trunc(2 * b.size) / 2)))].sort((a, b) => b - a)
  const levels = new Map(sizes.map((s, i) => [s, Math.min(3, i + 1)]))
  const pitches = pages.flatMap((pg) => pg.blocks.flatMap((b) => (b.pitch ? b.rows.map(() => b.pitch) : []))).sort((a, b) => a - b)
  const pitch = pitches.length ? pitches[pitches.length >> 1] : 1.6 * body
  const x = []
  for (const pg of pages) {
    const flow = pg.blocks.filter((b) => b.kind !== 'head' && b.kind !== 'foot')
    const refs = d.edge('head', pg.blocks.filter((b) => b.kind === 'head'), body, pg.width) + d.edge('foot', pg.blocks.filter((b) => b.kind === 'foot'), body, pg.width)
    let groups = bands(flow)
    if (!groups.length) groups = [[[]]]
    let top = null, y = 0
    for (let gi = 0; gi < groups.length; gi++) {
      const cols = groups[gi]
      const spans = cols.map((c) => (c.length
        ? [Math.min(...c.map((b) => (cols.length === 1 ? Math.min(b.box[0], b.column[0]) : b.box[0]))), Math.max(...c.map((b) => (cols.length === 1 ? Math.max(b.box[2], b.column[1]) : b.box[2])))]
        : [50.0, pg.width - 50.0]))
      const all = cols.flat()
      const y0 = all.length ? Math.min(...all.map((b) => (b.rows.length ? rowBase(b.rows[0]) - BASE * (b.pitch || pitch) : b.box[1]))) : 50.0
      if (top === null) top = y = Math.max(10.0, y0)
      if (cols.length > 1 && y0 - y > 2) { x.push(para('', 'start', { pitch: y0 - y })); y = y0 }       // space above a set of columns
      const start = y
      for (let ci = 0; ci < cols.length; ci++) {
        const [a, b1] = spans[ci]
        if (ci) { x.push(para('<w:r><w:br w:type="column"/></w:r>', 'start', { pitch: 1 })); y = start }
        for (const b of cols[ci]) {
          const [xml, ny] = await d.block(b, a, b1, y, pitch, levels, pg.rules || [])
          x.push(xml); y = ny
        }
      }
      y = Math.max(y, ...all.map((b) => b.box[3]))
      const left = Math.min(...spans.map((s) => s[0])), right = Math.max(...spans.map((s) => s[1]))
      let sect = (gi === 0 ? refs : '') + `<w:type w:val="${gi === 0 ? 'nextPage' : 'continuous'}"/>`
      const land = pg.width > pg.height ? ' w:orient="landscape"' : ''
      sect += `<w:pgSz w:w="${tw(pg.width)}" w:h="${tw(pg.height)}"${land}/><w:pgMar w:top="${tw(top)}" w:bottom="${tw(Math.min(28.0, top))}" ` +
        `w:left="${Math.max(0, tw(left))}" w:right="${Math.max(0, tw(pg.width - right))}" w:header="${tw(edgeY(pg, 'head', top))}" ` +
        `w:footer="${tw(edgeY(pg, 'foot', 20.0))}" w:gutter="0"/>`
      if (cols.length > 1) {
        sect += `<w:cols w:num="${cols.length}" w:equalWidth="0">`
        spans.forEach(([a, b1], ci) => {
          const gap = ci + 1 < spans.length ? Math.max(0.0, a - spans[ci + 1][1]) : 0.0
          sect += `<w:col w:w="${tw(b1 - a)}" w:space="${tw(gap)}"/>`
        })
        sect += '</w:cols>'
      }
      x.push([`<w:sectPr>${sect}<w:bidi/></w:sectPr>`])
    }
  }
  // the last section's settings stand at the end of the body, every other section's in its last paragraph
  let last = -1
  x.forEach((v, i) => { if (Array.isArray(v)) last = i })
  const bodyxml = x.map((v, i) => (typeof v === 'string' ? v : i === last ? v[0] : para('', 'start', { pitch: 1, extra: v[0] }))).join('')
  const f = escape(String(font).replace(BAD, ''), true)
  const heads = [1, 2, 3].map((i) => `<w:style w:type="paragraph" w:styleId="Heading${i}"><w:name w:val="heading ${i}"/><w:basedOn w:val="Normal"/>` +
    `<w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:outlineLvl w:val="${i - 1}"/></w:pPr></w:style>`).join('')
  const styles = `<w:styles ${W}><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="${f}" w:hAnsi="${f}" w:eastAsia="${f}" w:cs="${f}"/>` +
    `<w:sz w:val="${Math.trunc(2 * body)}"/><w:szCs w:val="${Math.trunc(2 * body)}"/><w:lang w:val="en-US" w:bidi="fa-IR"/></w:rPr></w:rPrDefault></w:docDefaults>` +
    `<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>${heads}</w:styles>`
  d.rel('styles', 'styles.xml')
  const over = [...d.parts.keys()].filter((p) => p.endsWith('.xml')).map((p) => `<Override PartName="/${p}" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.${p.slice(5, -4).replace(/[^a-z]/g, '')}+xml"/>`).join('')
  return [
    ['[Content_Types].xml', HEAD + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' +
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>' +
      '<Default Extension="jpg" ContentType="image/jpeg"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>' +
      '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>' +
      '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>' + over + '</Types>'],
    ['_rels/.rels', HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
      `<Relationship Id="rId1" Type="${OFF}/officeDocument" Target="word/document.xml"/><Relationship Id="rId2" ` +
      'Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>'],
    ['docProps/core.xml', HEAD + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" ' +
      `xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>${escape(String(title).replace(BAD, ''))}</dc:title><dc:creator></dc:creator></cp:coreProperties>`],
    ['word/document.xml', HEAD + `<w:document ${NS}><w:body>${bodyxml}</w:body></w:document>`],
    ['word/styles.xml', HEAD + styles],
    ['word/_rels/document.xml.rels', HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
      d.rels.map(([i, k, t]) => `<Relationship Id="${i}" Type="${OFF}/${k}" Target="${t}"/>`).join('') + '</Relationships>'],
    ...d.parts.entries(),
  ]
}

// ------------------------------------------------------------------------------------------------------------
// A zip file: the XML parts deflated where the platform can (CompressionStream), pictures stored as they are, and the
// `mimetype` an EPUB begins with (epub.js)

const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0 } return t })()
function crc32(b) { let c = 0xffffffff; for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0 }
async function deflateRaw(data) {
  if (typeof CompressionStream === 'undefined') return null
  const s = new Blob([data]).stream().pipeThrough(new CompressionStream('deflate-raw'))
  return new Uint8Array(await new Response(s).arrayBuffer())
}

export async function zip(parts) {
  const enc = new TextEncoder(), chunks = [], central = []
  let off = 0
  const put = (b) => { chunks.push(b); off += b.length }
  for (const [name, content] of parts) {
    const data = typeof content === 'string' ? enc.encode(content) : content, nm = enc.encode(name)
    const packed = name.endsWith('.jpg') || name === 'mimetype' ? null : await deflateRaw(data)
    const body = packed && packed.length < data.length ? packed : data, method = body === data ? 0 : 8
    const h = new DataView(new ArrayBuffer(30))
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true); h.setUint16(8, method, true)
    h.setUint16(10, 0, true); h.setUint16(12, 0x21, true)                       // no time kept: 1980-01-01
    h.setUint32(14, crc32(data), true); h.setUint32(18, body.length, true); h.setUint32(22, data.length, true); h.setUint16(26, nm.length, true)
    const c = new DataView(new ArrayBuffer(46))
    c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true)
    new Uint8Array(c.buffer).set(new Uint8Array(h.buffer, 6, 24), 8)             // flags, method, time, date, crc, sizes, name length
    c.setUint32(42, off, true)
    central.push(new Uint8Array(c.buffer), nm)
    put(new Uint8Array(h.buffer)); put(nm); put(body)
  }
  const start = off
  let size = 0
  for (const b of central) { chunks.push(b); size += b.length }
  const e = new DataView(new ArrayBuffer(22))
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, parts.length, true); e.setUint16(10, parts.length, true); e.setUint32(12, size, true); e.setUint32(16, start, true)
  chunks.push(new Uint8Array(e.buffer))
  const out = new Uint8Array(start + size + 22)
  let at = 0
  for (const b of chunks) { out.set(b, at); at += b.length }
  return out
}

export async function writeDocx(pages, options = {}) {
  return zip(await docxParts(pages, options))
}
