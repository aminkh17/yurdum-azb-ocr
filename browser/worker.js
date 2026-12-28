// Runs the reader off the page's main thread. In: { type: 'read' | 'pdf', image: { w, h, c: 3, data }, title };
// out: { type: 'ready' }, { type: 'progress', stage, done, total }, { type: 'lines', lines, ms }, { type: 'pdf', blob, ms },
// { type: 'error', message }. Everything is fetched from this folder: models/ and vendor/ are made by build.mjs.
import * as ort from './vendor/ort.wasm.min.mjs'
import bidiFactory from './vendor/bidi.min.mjs'
import { Reader } from './khatkhan.js'

ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href
// several threads only where the server sends the headers that isolate the page (COOP: same-origin, COEP: require-corp)
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1

async function bytes(path) {
  const r = await fetch(new URL(path, import.meta.url))
  if (!r.ok) throw new Error(`${path}: ${r.status} (has build.mjs been run?)`)
  return new Uint8Array(await r.arrayBuffer())
}
const text = (b) => new TextDecoder().decode(b)
const gunzip = (b) => new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).text()

async function makeReader() {
  const { files, detPP } = JSON.parse(text(await bytes('./models/manifest.json')))
  const get = (f) => (files[f] ? bytes(`./models/${f}`) : null)
  const [det, rec, dict, lexicon, words, numbers, finder, meta] = await Promise.all(
    ['det.onnx', 'rec.onnx', 'rec.dict.txt', 'lexicon.txt.gz', 'words.tsv.gz', 'numbers.onnx', 'nastaliq.onnx', 'rec.json'].map(get))
  return Reader.create({ ort, bidi: bidiFactory(), det, rec, dict: text(dict), lexicon: await gunzip(lexicon), words: await gunzip(words),
                         detPP, numbers, finder, recMeta: meta && JSON.parse(text(meta)), sessionOptions: { executionProviders: ['wasm'] } })
}

let typeset = null
async function loadTypeset() {
  // harfbuzzjs and the faces, fetched the first time a PDF is made
  const [hb, ts, cv, naskh400, naskh700, vazirmatn] = await Promise.all([
    import('./vendor/harfbuzz/index.mjs'), import('./typeset.js'), import('./convert.js'),
    ...['NotoNaskhArabic-Regular.ttf', 'NotoNaskhArabic-Bold.ttf', 'Vazirmatn-Variable.ttf'].map((f) => bytes(`./vendor/${f}`))])
  ts.useBidi(bidiFactory())
  return { Book: cv.Book, ...(await cv.faces(hb, { naskh400, naskh700, vazirmatn })) }
}

async function encode(img, [x0, y0, x1, y1], quality = 88) {
  // a piece of the page as JPEG, for what stays a picture in the PDF
  const w = x1 - x0, h = y1 - y0, rgba = new Uint8ClampedArray(w * h * 4)
  for (let y = 0; y < h; y++) {
    let s = 3 * ((y0 + y) * img.w + x0), d = 4 * y * w
    for (let x = 0; x < w; x++, s += 3, d += 4) { rgba[d] = img.data[s]; rgba[d + 1] = img.data[s + 1]; rgba[d + 2] = img.data[s + 2]; rgba[d + 3] = 255 }
  }
  const c = new OffscreenCanvas(w, h)
  c.getContext('2d').putImageData(new ImageData(rgba, w, h), 0, 0)
  return new Uint8Array(await (await c.convertToBlob({ type: 'image/jpeg', quality: quality / 100 })).arrayBuffer())
}

const failed = (e) => postMessage({ type: 'error', message: String(e.message || e) })
const making = makeReader()
making.then(() => postMessage({ type: 'ready' }), failed)

self.onmessage = async ({ data: m }) => {
  try {
    const reader = await making, t = performance.now()
    if (m.type === 'read') {
      const lines = await reader.readPage(m.image, (stage, done, total) => postMessage({ type: 'progress', stage, done, total }))
      postMessage({ type: 'lines', ms: performance.now() - t,
                    lines: lines.map(({ box, text, conf, weakestDigit, unsure, nastaliq, edition, raised }) => ({ box, text, conf, weakestDigit, unsure, nastaliq, edition, raised })) })
    } else {
      typeset = typeset || await loadTypeset()
      const book = new typeset.Book({ reader, regular: typeset.regular, bold: typeset.bold, encode, title: m.title || '' })
      const { error } = await book.add(m.image)
      if (error) throw error
      const { parts } = await book.finish()
      postMessage({ type: 'pdf', blob: new Blob(parts, { type: 'application/pdf' }), ms: performance.now() - t })
    }
  } catch (e) { failed(e) }
}
