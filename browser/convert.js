// A scan in, a typed PDF out, one page at a time: what khatkhan/convert.py does, for the worker and for the Node tests.
//
//   const book = new Book({ reader, regular, bold, encode, title })
//   for each page: const { lines, ms } = await book.add(img, widthPt)     // img: { w, h, c: 3, data } RGB
//   const { parts, ms } = await book.finish()                             // new Blob(parts, { type: 'application/pdf' })
//
// encode(img, box) returns the JPEG bytes of a piece of the page (quality 88, as convert.py); img is the page as given,
// or the page turned level when it was laid out straightened (document.straight). A page's pictures go into
// the file as soon as the page is laid out, so only the layout (a few kilobytes a page) waits for the end, where the
// letter sizes are settled over the whole document and the text and fonts are written: a 200-page book never holds
// more than one page's pixels.
import { layoutPage, picturePage, harmonise, settle, level, HOPELESS } from './document.js'
import { nastaliqReadable } from './khatkhan.js'
import { PdfWriter, measurer } from './typeset.js'

export class Book {
  // word: keep the pictures' JPEG bytes too, for finishDocx (off by default: a long book's pictures are not held twice)
  // searchable: finish() gives the scans with the text hidden on them instead of the typed pages (khatkhan convert
  // --searchable); encode(img, box, 75) is asked for each page's scan, quality 75 as convert.py
  // keep(name, jpeg): told of every picture, for a page that makes a book of the same pages itself (epub.js)
  constructor({ reader, regular, bold, encode, title = '', mark = true, word = false, searchable = false, keep = null, log = () => {} }) {
    this.reader = reader; this.encode = encode; this.log = log; this.keep = keep
    this.regular = regular; this.bold = bold
    this.title = title; this.mark = mark
    this.pdf = new PdfWriter({ regular, bold, mark, title })
    this.pages = []; this.pictures = {}
    this.jpegs = word ? {} : null; this.body = null
    this.scans = searchable ? [] : null
  }

  // reads and lays out one page; a page whose reading or layout fails is kept as a picture, and named
  // page: a page already laid out (pdftext.js's pageBlocks for a typed page): nothing is read, img is only its picture
  async add(img, widthPt = null, { lines = null, page: given = null } = {}) {
    const n = this.pages.length + 1, ms = {}
    let t = performance.now()
    const boxes = []
    // a turned page is laid out on its straightened picture, and its pictures are cut from that (save's second argument)
    const save = (box, from = img) => { const name = `page-${String(n).padStart(4, '0')}-${boxes.length + 1}.jpg`; boxes.push([name, box, from]); return name }
    let page = null, error = null, read = null
    try {
      if (given) { page = given; lines = [] }
      else if (!lines) {
        // a document is read with tables on, as khatkhan convert's Reader(tables=True); the page view keeps its own setting
        const was = this.reader.findTables
        this.reader.findTables = true
        try { lines = await this.reader.readPage(img) } finally { this.reader.findTables = was }
        // the document shows the ک/گ chooser's edition, its changed words already unsure (as khatkhan/convert.py)
        lines = lines.map((l) => (l.edition ? { ...l, text: l.edition } : l))
        read = lines                      // only what was read just now goes with the reader's map of the page (flat.js)
      }
      ms.read = performance.now() - t; t = performance.now()
      if (!given) page = layoutPage(img, lines.map((l, at) => ({ ...forLayout(l), at })), widthPt, { tables: this.reader?.tables || [], save, flat: lines === read ? this.reader?.flat : null })
      for (const [what, box, text] of page.left || []) {
        this.log(`page ${n}: ${what === 'spots' ? 'brown spots on the paper left out' : `an ornament beside a heading, read as ${text}, kept as a picture and not as text`}, at ${box.map(Math.round).join(', ')} points`)
      }
    } catch (e) {
      error = e
      boxes.length = 0
      page = picturePage(img.w, img.h, widthPt, save)
      this.log(`page ${n} is kept as a picture: ${e && e.message ? e.message : e}`)
    }
    ms.layout = performance.now() - t; t = performance.now()
    for (const [name, box, from] of this.scans && !this.jpegs ? [] : boxes) {     // a searchable PDF shows the scan, no cut pictures
      const jpeg = await this.encode(from, box)
      if (this.jpegs) this.jpegs[name] = jpeg
      this.keep?.(name, jpeg)
      if (!this.scans) this.pictures[name] = await this.pdf.image(jpeg)
    }
    if (this.scans) {
      // turned as the page was turned to be laid out, so the hidden text lies on its words
      // (a photo put flat is only turned level: the writer takes its words back to it)
      const turn = page.flat ? page.flat.turn : page.turn, flat = turn ? level(img, turn)[0] : img
      this.scans.push(await this.pdf.image(await this.encode(flat, [0, 0, flat.w, flat.h], 75)))
    }
    ms.pictures = performance.now() - t
    this.pages.push(page)
    return { lines: lines || [], page, ms, error }
  }

  async finish() {
    const t = performance.now()
    this.body = harmonise(this.pages, measurer(this.regular, this.bold), !this.scans)
    const parts = await this.pdf.finish(this.pages, this.pictures, this.scans)
    return { parts, ms: performance.now() - t }
  }

  // the same pages as a Word file (khatkhan/convert.py's build for a .docx name): the sizes settled once, by finish or
  // here; font is the name Word is to ask for (the reader's machine sets the page, no font is put in the file)
  async finishDocx(font = 'Noto Naskh Arabic') {
    if (!this.jpegs) throw new Error('Book was made without word: true')
    const t = performance.now()
    if (this.body == null) this.body = harmonise(this.pages, measurer(this.regular, this.bold))
    else if (this.scans) settle(this.pages, measurer(this.regular, this.bold))      // the sizes were settled for hidden text
    const { writeDocx } = await import('./docx.js')       // loaded only when asked for: the typed PDF's path stays as it was
    const bytes = await writeDocx(this.pages, { font, body: this.body, pictures: (name) => this.jpegs[name], mark: this.mark, title: this.title })
    return { bytes, ms: performance.now() - t }
  }
}

// document.readable for a line in Nastaliq: document.js keeps every line marked Nastaliq as a picture, as before the
// Nastaliq reader; one the Nastaliq reader read and does not find hopeless (nread at NASTALIQ_HOPELESS or over) is
// handed to it as an ordinary line scored HOPELESS: typed, and unsure as a whole (under LINE_CONF), as document.py
// treats it. Without the Nastaliq reader nread is null and nothing changes.
export function forLayout(l) {
  return l.nastaliq && nastaliqReadable(l) ? { ...l, nastaliq: false, conf: HOPELESS } : l
}

// the faces convert.py uses: Noto Naskh Arabic first, Vazirmatn for what it lacks; regular 400, bold 700.
// files: { naskh400, naskh700, vazirmatn } as bytes (Vazirmatn is one variable font)
export async function faces(hb, files) {
  const { Face } = await import('./typeset.js')
  return {
    regular: [new Face(hb, files.naskh400, 400), new Face(hb, files.vazirmatn, 400, { variable: true })],
    bold: [new Face(hb, files.naskh700, 700), new Face(hb, files.vazirmatn, 700, { variable: true })],
  }
}

// A typed PDF whose own text cannot be trusted, given a right text layer. Every page is kept as its picture
// (render(page) -> { w, h, c: 3, data }: pdf.js drawing it on a canvas) and the right text is hidden on it: pdftext.js's
// lines, each on its own place, where the page can be rebuilt from its letters and is known Persian; else Khatkhan's
// reading of the picture. The price is that the page is a picture afterwards: its letters no longer scale.
//   doc: a pdf.js document; OPS: pdfjs.OPS; pt: makePdfText(bidi); words: the word list; book: a Book made searchable
// Returns Book.finish()'s { parts, ms } and how each page got its text: 'letters' or 'picture'.
// Not used by the page, and `searchable` neither (2026-12-23): numbers do not all survive being copied out of the
// hidden text. pypdf gets them since the writer's number glyphs; PDFium still swaps a digit and a Latin letter beside
// it and the two sides of «۷٫۶۲x۵۱» (27 of 169 numbers on the test pages).
export async function relayer({ doc, OPS, pt, words, render, book }) {
  const got = []
  for (let i = 1; i <= doc.numPages; i++) { const page = await doc.getPage(i); got.push({ page, r: await pt.bestRows(page, OPS, words) }) }
  const body = pt.bodySize(got.map((g) => g.r.rows))
  const how = []
  for (const { page, r } of got) {
    const img = await render(page), [x0, , x1] = page.view
    if (r.rows) await book.add(img, x1 - x0, { page: { ground: [], marks: [], turn: 0, ...pt.pageBlocks(r.rows, r.width, r.height, body) } })
    else await book.add(img, x1 - x0)
    how.push(r.rows ? 'letters' : 'picture')
  }
  return { ...(await book.finish()), how }
}
