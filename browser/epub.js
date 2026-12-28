// An EPUB 3 book from laid-out pages: khatkhan/epub.py for the browser, line for line. Pure JavaScript with no
// DOM and no library: XHTML in a zip, written by docx.js's own zip writer. Every part of the file
// is Python's for the same pages, letter for letter; what is joined, linked and left out is told in epub.py.
//
//   const bytes = await writeEpub(pages, { body, pictures, mark, title })     // new Blob([bytes], { type: 'application/epub+zip' })
//     pages, body, pictures: as writeDocx takes them (a picture may be a promise of its bytes)
import { UP, drawnDigits } from './numbers.js'
import { BAD, LATIN, escape, joined, zip } from './docx.js'

const HEAD = '<?xml version="1.0" encoding="UTF-8"?>\n'
const FILE_PAGES = 20         // a file of the book is closed at the first page end after this many pages: apps open a file whole
const NUM = '[0-9۰-۹٠-٩]', RAISED = '[⁰¹²³⁴-⁹]+'
// the number that points to a note: raised, or in brackets as many books set it
const REF = new RegExp(`${RAISED}|[(]${NUM}{1,2}[)]|[[]${NUM}{1,2}[\\]]`, 'g')
// the number a note begins with: raised, in brackets, or plain with a dash, a dot or a space after it
const NOTE = new RegExp(`^[([]?(${RAISED}|${NUM}{1,2}(?=[\\])]| ?[-–ـ.:]| ))`)
const SIGN = new RegExp(`^(?:[([]?(?:${RAISED}|${NUM}{1,2})(?:[\\])]| ?[-–ـ.:])|[-–ـ] )`)      // surely a note's beginning, its number read or not
const LETTER = /[\p{L}\p{Nl}\p{No}]/u
const END = /[.!?؟:؛…»)\]]$/       // a line that ends so ends its paragraph, as far as a page's end can tell

const CSS = `body { margin: 0 5%; line-height: 1.9; }
p { margin: 0; text-indent: 1.2em; text-align: justify; }
h1, h2, h3 { margin: 1.6em 0 0.8em; line-height: 1.6; text-align: center; page-break-after: avoid; break-after: avoid; }
h1 { font-size: 1.5em; } h2 { font-size: 1.3em; } h3 { font-size: 1.1em; }
.c, .e, .row { text-indent: 0; } .c { text-align: center; } .e { text-align: left; }
.b { font-weight: bold; } .s { font-size: 0.85em; } .l { font-size: 1.2em; }
.row { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0 1em; } .verse { margin: 0.8em 4%; }
figure { margin: 1em auto; text-align: center; page-break-inside: avoid; break-inside: avoid; } img { width: 100%; height: auto; }
table { width: 100%; margin: 1em 0; border-collapse: collapse; } td { padding: 0.3em; vertical-align: middle; font-size: 0.85em; overflow-wrap: anywhere; }
.ruled td { border: 1px solid; }
mark { color: inherit; background: rgba(255, 200, 0, 0.3); }
sup { font-size: 0.7em; line-height: 0; } a { text-decoration: none; }
nav ol { list-style: none; } .notes { margin-top: 2em; padding-top: 0.6em; border-top: 1px solid; font-size: 0.85em; } .notes p { text-indent: 0; }
`

const number = (s) => Number(Array.from(s.normalize('NFKC'), (c) => {
  const v = c.charCodeAt(0)
  return v >= 0x30 && v <= 0x39 ? c : v >= 0x6f0 && v <= 0x6f9 ? v - 0x6f0 : v >= 0x660 && v <= 0x669 ? v - 0x660 : ''
}).join(''))
const clean = (s) => escape(s.replace(BAD, ''))
const half = (v) => Math.trunc(2 * v) / 2
const pagebreak = (n) => `<span epub:type="pagebreak" role="doc-pagebreak" id="page-${n}" aria-label="${n}"></span>`
const plain = (b) => b.kind === 'para' && !b.table && b.rows.length > 0
const spansOf = (re, text) => Array.from(text.matchAll(re), (m) => [m.index, m.index + m[0].length])

// Text as XHTML: Latin stretches left to right, raised numbers small, unsure spans marked, numbers linked.
// links: [start, end, target's id, own id]; note: the same for the number a note begins with
function inline(text, spans, mark, links = [], breaks = [], note = null) {
  const raised = spansOf(UP, text), latin = spansOf(LATIN, text)
  const cut = new Set([0, text.length, ...raised.flat(), ...latin.flat(), ...[...links, ...(note ? [note] : [])].flatMap((t) => [t[0], t[1]]), ...breaks.map((b) => b[0])])
  if (mark) for (const s of spans) for (const v of s) cut.add(Math.min(v, text.length))
  const cs = [...cut].sort((a, b) => a - b), pages = (at) => breaks.filter((b) => b[0] === at).map((b) => pagebreak(b[1])).join('')
  let out = ''
  for (let i = 0; i + 1 < cs.length; i++) {
    const a = cs[i], b = cs[i + 1], within = ([s, e]) => s <= a && b <= e
    let t = text.slice(a, b)
    const ltr = latin.some(within)
    if (raised.some(within)) {        // drawn as docx.js's runs draws them, the mark before them for the same reason
      const persian = !ltr && !/[A-Za-z0-9]$/.test(text.slice(0, a))
      t = (persian && /\p{Nd}$/u.test(text.slice(0, a)) ? '‏' : '') + `<sup>${drawnDigits(t, persian)}</sup>`
    } else t = clean(t)
    if (ltr) t = `<span dir="ltr">${t}</span>`
    for (const l of links) if (within(l)) t = `<a epub:type="noteref" role="doc-noteref" href="#${l[2]}"${a === l[0] ? ` id="${l[3]}"` : ''}>${t}</a>`
    if (note && within(note)) t = `<a role="doc-backlink" href="#${note[2]}">${t}</a>`
    if (mark && spans.some(within)) t = `<mark>${t}</mark>`
    out += pages(a) + t
  }
  return out + pages(text.length)
}

// the number a printed line begins with, when words follow it: null for any other line
function startsWith(r) {
  const t = r.pieces[0].text, m = NOTE.exec(t)
  return m && (LETTER.test(t.slice(m[0].length)) || r.pieces.length > 1) ? number(m[0]) : null
}
// the numbers in a text that may point to a note; one at its very beginning is a note's or a list's own
const refsIn = (text) => Array.from(text.matchAll(REF)).filter((m) => m.index).map((m) => number(m[0]))

// The notes at a page's end: [[block, its rows]] before them, [number or null, rows, block], the numbers that can be linked
function notesOf(blocks) {
  const whole = blocks.map((b) => [b, b.rows]), seen = new Set(), known = []
  blocks.forEach((b, j) => b.rows.forEach((r, k) => {
    const d = plain(b) ? startsWith(r) : null
    if (seen.has(d)) known.push([d, j, k])
    for (const v of refsIn(r.pieces.map((p) => p.text).join(' '))) seen.add(v)
  }))
  if (!known.length) return [whole, [], new Set()]
  const low = Math.min(...known.map((s) => s[0]))
  const [, j0, k0] = known.filter((s) => s[0] === low).pop()          // the notes run from there to the page's end
  const head = [...whole.slice(0, j0), ...(k0 ? [[blocks[j0], blocks[j0].rows.slice(0, k0)]] : [])]
  const tail = [[blocks[j0], blocks[j0].rows.slice(k0)], ...whole.slice(j0 + 1)]
  const size = (bs) => bs.reduce((s, [, rows]) => s + rows.reduce((q, r) => q + r.pieces.reduce((v, p) => v + p.text.length, 0), 0), 0)
  if (!tail.every(([b]) => plain(b)) || size(tail) > 2 * size(head)) return [whole, [], new Set()]
  const notes = [], begin = []
  let last = null
  for (const [b, rows] of tail) {
    rows.forEach((r, k) => {
      const d = startsWith(r)
      begin.push(d)
      if (last === null || (d !== null && last < d && d <= last + 3)) { notes.push([d, [r], b]); last = d }
      else if (!k && SIGN.test(r.pieces[0].text)) notes.push([null, [r], b])          // a note whose number was lost or misread: one of its own, never linked
      else notes[notes.length - 1][1].push(r)
    })
  }
  const refs = head.flatMap(([b, rows]) => (b.table ? [] : refsIn(joined(rows)[0]))), once = (a, d) => a.filter((v) => v === d).length === 1
  return [head, notes, new Set(notes.map((v) => v[0]).filter((d) => d !== null && once(begin, d) && once(refs, d)))]
}

// is block q the rest of paragraph a, cut by the end of a page or a column?
function goesOn(a, q, page, lastPage) {
  const p = a.block
  if (!plain(p) || !plain(q) || p.bold !== q.bold || !(p.size && q.size) || Math.abs(p.size - q.size) > 0.1 * p.size) return false
  const x = a.rows[a.rows.length - 1], y = q.rows[0]
  if (lastPage === page && q.box[1] >= x.box[1]) return false         // on one page only from a column's foot to the next one's head
  if (![p, q].every((b) => b.align === 'both' || b.align === 'right') || x.pieces.length > 1 || y.pieces.length > 1) return false
  const hx = x.box[3] - x.box[1], hy = y.box[3] - y.box[1]
  const full = x.box[0] - p.column[0] < 1.2 * hx && q.column[1] - y.box[2] < 0.7 * hy
  return full && !END.test(x.pieces[x.pieces.length - 1].text) && LETTER.test(y.pieces[0].text)
}

// The book in reading order, epub.py's items_of: [items, notes], notes as [page number, number, rows, item index]
function itemsOf(pages) {
  const sizes = [...new Set(pages.flatMap((pg) => pg.blocks.filter((b) => b.kind === 'heading').map((b) => half(b.size))))].sort((a, b) => b - a)
  const levels = new Map(sizes.map((s, i) => [s, Math.min(3, i + 1)]))
  const item = (block, rows, page, before, level = 0) => ({ block, rows, page, before, level, breaks: [], links: [], text: '', spans: [] })
  const out = [], linked = []
  let waiting = [], lastPage = null
  pages.forEach((pg, at) => {
    const n = at + 1
    waiting.push(n)
    const [keep, notes, good] = notesOf(pg.blocks.filter((b) => b.kind !== 'head' && b.kind !== 'foot')), first = out.length
    for (const [b, rows] of keep) {
      const it = out[out.length - 1]
      if (it && rows.length && goesOn(it, b, pg, lastPage)) {
        it.rows = [...it.rows, ...rows]
        const text = joined(it.rows)[0], p = text.indexOf(' ', Math.max(0, text.length - joined(rows)[0].length - 1))      // never inside a word a hyphen had cut
        it.breaks.push(...waiting.map((w) => [p >= 0 ? p : text.length, w]))
        it.block = { ...it.block, column: b.column, box: b.box, align: 'both' }      // the first one's look, the last one's column
      } else out.push(item(b, rows, pg, waiting, b.kind === 'heading' ? levels.get(half(b.size)) : 0))
      waiting = []; lastPage = pg
    }
    const old = new Map()
    for (const [d, rows, b] of notes) {
      if (good.has(d)) old.set(d, rows)
      else { out.push(item(b, rows, pg, waiting)); waiting = [] }
    }
    // the numbers that point to the linked notes: looked for in this page's part of the text
    for (let i = Math.max(0, first - 1); i < out.length; i++) {
      const it = out[i]
      ;[it.text, it.spans] = it.rows.length ? joined(it.rows) : ['', []]
      const here = it.breaks.find((b) => b[1] === n)
      if (i < first && !here) continue                          // it ended on the page before
      const start = i < first ? here[0] : 0
      for (const m of it.text.matchAll(REF)) {
        const d = number(m[0])
        if (!old.has(d) || m.index <= start) continue
        it.links.push([m.index, m.index + m[0].length, n, d])
        linked.push([n, d, old.get(d), i]); old.delete(d)
      }
    }
    for (const [d, rows] of old) {        // its number was lost in the joining: the note stays in sight
      const it = item(notes.find((v) => v[0] === d)[2], rows, pg, [])
      ;[it.text, it.spans] = joined(rows)
      out.push(it)
    }
    lastPage = pg
  })
  if (waiting.length && out.length) { const it = out[out.length - 1]; it.breaks.push(...waiting.map((w) => [it.text.length, w])) }     // empty pages at the end
  return [out, linked]
}

class Book {
  constructor(pictures, mark, body) { this.pictures = pictures; this.mark = mark; this.body = body; this.images = [] }

  async item(it) {
    const b = it.block, pages = it.before.map(pagebreak).join('')
    if (b.kind === 'image') {
      const name = `images/image${this.images.length + 1}.jpg`
      this.images.push([name, await this.pictures(b.image)])
      const flow = it.page.blocks.filter((v) => v.kind !== 'head' && v.kind !== 'foot')
      const wide = Math.max(1, Math.max(...flow.map((v) => v.box[2])) - Math.min(...flow.map((v) => v.box[0])))
      const share = Math.max(5, Math.min(100, Math.trunc(100 * (b.box[2] - b.box[0]) / wide + 0.5)))
      return `<figure style="width: ${share}%">${pages}<img src="${name}" alt="${escape((b.text || '').replace(BAD, ''), true)}"/></figure>\n`
    }
    if (b.table) return (pages ? `<div>${pages}</div>\n` : '') + this.table(b)
    let cls = { center: ['c'], left: ['e'] }[b.align] || [], text
    const links = it.links.map(([s, e, n, d]) => [s, e, `note-${n}-${d}`, `ref-${n}-${d}`])
    if (it.level) return `<h${it.level}>${pages}${inline(it.text, it.spans, this.mark, links, it.breaks)}</h${it.level}>\n`
    if (it.rows.length === 1 && it.rows[0].pieces.length > 1) {         // hemistichs, or a label and its value: apart, as printed
      const parts = []
      let at = 0
      for (const p of it.rows[0].pieces) {
        const e = at + p.text.length, a = at
        parts.push(`<span>${inline(p.text, p.unsure || [], this.mark, links.filter((l) => a <= l[0] && l[1] <= e).map(([s, f, ...r]) => [s - a, f - a, ...r]))}</span>`)
        at = e + 1
      }
      text = pages + parts.join(' ') + it.breaks.map((v) => pagebreak(v[1])).join(''); cls = ['row']
    } else text = pages + inline(it.text, it.spans, this.mark, links, it.breaks)
    cls = [...cls, ...(b.bold ? ['b'] : []), ...(b.size && b.size < 0.9 * this.body ? ['s'] : b.size > 1.15 * this.body ? ['l'] : [])]
    return `<p${cls.length ? ` class="${cls.join(' ')}"` : ''}>${text}</p>\n`
  }

  table(b) {
    const t = b.table, n = t.n_rows, m = t.n_cols, grid = Array.from({ length: n }, () => new Array(m).fill(null)), done = new Set()
    t.cells.forEach((cell, c) => {
      for (let i = cell[0]; i < Math.min(n, cell[0] + cell[2]); i++) for (let j = cell[1]; j < Math.min(m, cell[1] + cell[3]); j++) grid[i][j] = c
    })
    let x = `<table${t.ruled ? ' class="ruled"' : ''}>\n`
    for (let i = 0; i < n; i++) {
      x += '<tr>'
      for (let j = 0; j < m; j++) {
        const c = grid[i][j]
        if (done.has(c)) continue
        if (c === null) { x += '<td></td>'; continue }
        done.add(c)
        const rs = Math.min(t.cells[c][2], n - i), cs = Math.min(t.cells[c][3], m - j)
        x += `<td${rs > 1 ? ` rowspan="${rs}"` : ''}${cs > 1 ? ` colspan="${cs}"` : ''}>${t.cells[c][5].map((r) => inline(...joined([r]), this.mark)).join('<br/>')}</td>`
      }
      x += '</tr>\n'
    }
    return x + '</table>\n'
  }

  note(n, d, rows) {
    const [text, spans] = joined(rows), m = NOTE.exec(text), a = m[0].length - m[1].length
    return `<aside epub:type="footnote" role="doc-footnote" id="note-${n}-${d}"><p>${inline(text, spans, this.mark, [], [], [a, m[0].length, `ref-${n}-${d}`])}</p></aside>\n`
  }
}

// [level, address, text] as nested lists; a level that skips one is only one deeper
function contents(entries) {
  const stack = []
  let out = ''
  for (const [level, href, text] of entries) {
    const was = stack.length
    while (stack.length && stack[stack.length - 1] >= level) stack.pop()
    stack.push(level)
    out += (stack.length > was ? '<ol>\n' : '</li>\n' + '</ol>\n</li>\n'.repeat(was - stack.length)) + `<li><a href="${href}">${text}</a>`
  }
  return out + '</li>\n' + '</ol>\n</li>\n'.repeat(stack.length - 1) + '</ol>\n'
}

const xhtml = (title, body) => HEAD + '<!DOCTYPE html>\n<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="fa" xml:lang="fa" dir="rtl">\n' +
  `<head>\n<title>${title}</title>\n<link rel="stylesheet" type="text/css" href="style.css"/>\n</head>\n<body dir="rtl">\n${body}</body>\n</html>\n`

// the files of the book in order: [[name, string or bytes], ...]
export async function epubParts(pages, { body = 12, pictures = null, mark = true, title = '', uid = '', modified = '' } = {}) {
  const book = new Book(pictures, mark, body), [items, notes] = itemsOf(pages)
  title = clean(String(title)).trim() || 'بی‌نام'
  // files: a new one where a large heading opens a page, and at the first page end after FILE_PAGES pages
  const files = []
  let begun = 0
  items.forEach((it, i) => {
    if (!files.length || (it.before.length && ((it.level === 1 && !items[i - 1].level) || it.before[0] - begun >= FILE_PAGES))) { files.push([]); begun = it.before.length ? it.before[0] : 1 }
    files[files.length - 1].push(i)
  })
  const xs = [], heads = [], places = [], pair = (it) => plain(it.block) && it.rows.length === 1 && it.rows[0].pieces.length === 2
  let k = 0
  for (const idx of files.length ? files : [[]]) {
    const name = `text-${String(++k).padStart(3, '0')}.xhtml`
    let x = '', verse = false
    for (const i of idx) {
      const it = items[i]
      const inside = pair(it) && [i - 1, i + 1].some((o) => idx[0] <= o && o <= idx[idx.length - 1] && pair(items[o]))
      if (inside !== verse) { x += inside ? '<div class="verse">\n' : '</div>\n'; verse = inside }
      let h = await book.item(it)
      if (it.level) {
        heads.push([it.level, `${name}#head-${heads.length + 1}`, clean(it.text.replace(UP, '')).trim() || '…'])
        h = h.replace(`<h${it.level}>`, `<h${it.level} id="head-${heads.length}">`)
      }
      places.push(...it.before.map((n) => [n, name]), ...it.breaks.map((b) => [b[1], name]))
      x += h
    }
    if (verse) x += '</div>\n'
    const mine = notes.filter((v) => idx.includes(v[3]))
    if (mine.length) x += '<section class="notes" epub:type="footnotes">\n' + mine.map(([n, d, rows]) => book.note(n, d, rows)).join('') + '</section>\n'
    xs.push([name, xhtml(title, x || '<p></p>\n')])
  }
  if (!places.length) places.push([1, xs[0][0]])
  const digits = (n) => Array.from(String(n), (c) => String.fromCharCode(0x6f0 + Number(c))).join('')
  const list = places.map(([n, f]) => [1, items.length ? `${f}#page-${n}` : f, digits(n)])
  const nav = xhtml(title, `<nav epub:type="toc" role="doc-toc" id="toc">\n<h1>فهرست</h1>\n${contents(heads.length ? heads : list.map(([, h, t]) => [1, h, 'صفحه‌ی ' + t]))}</nav>\n` +
    `<nav epub:type="page-list" role="doc-pagelist" id="pages" hidden="hidden">\n<h1>صفحه‌ها</h1>\n${contents(list)}</nav>\n`)
  uid = uid || `urn:uuid:${crypto.randomUUID()}`
  modified = modified || new Date().toISOString().slice(0, 19) + 'Z'
  const man = '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n<item id="css" href="style.css" media-type="text/css"/>\n' +
    xs.map(([n], i) => `<item id="text${i + 1}" href="${n}" media-type="application/xhtml+xml"/>\n`).join('') +
    book.images.map(([n], i) => `<item id="image${i + 1}" href="${n}" media-type="image/jpeg"/>\n`).join('')
  const opf = HEAD + '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid" xml:lang="fa" dir="rtl">\n' +
    `<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n<dc:identifier id="uid">${escape(uid)}</dc:identifier>\n<dc:title>${title}</dc:title>\n` +
    `<dc:language>fa</dc:language>\n<meta property="dcterms:modified">${escape(modified)}</meta>\n</metadata>\n<manifest>\n${man}</manifest>\n` +
    `<spine page-progression-direction="rtl">\n${xs.map((_, i) => `<itemref idref="text${i + 1}"/>\n`).join('')}</spine>\n</package>\n`
  const box = HEAD + '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n<rootfiles>\n' +
    '<rootfile full-path="book/package.opf" media-type="application/oebps-package+xml"/>\n</rootfiles>\n</container>\n'
  return [['mimetype', 'application/epub+zip'], ['META-INF/container.xml', box], ['book/package.opf', opf], ['book/nav.xhtml', nav], ['book/style.css', CSS],
    ...xs.map(([n, x]) => [`book/${n}`, x]), ...book.images.map(([n, d]) => [`book/${n}`, d])]
}

export async function writeEpub(pages, options = {}) {
  return zip(await epubParts(pages, options))
}
