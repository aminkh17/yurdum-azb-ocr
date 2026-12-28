// Puts what the page loads next to it, so that it contacts nothing but its own server:
//   npm ci && node build.mjs MODEL_DIR
// MODEL_DIR: a release folder of khatkhan (rec.onnx, rec.dict.txt, det/, lexicon.txt.gz, words.tsv.gz, numbers.onnx,
// nastaliq.onnx); `khatkhan where` prints the one `khatkhan fetch` got.
// vendor/  onnxruntime-web, bidi-js, harfbuzzjs (shapes Persian for a typed PDF), pdf.js, and the two faces a typed PDF
//          is set in, Noto Naskh Arabic and Vazirmatn (both SIL Open Font License), each with its licence
// models/  the model files, and manifest.json with their names, sizes, SHA-256 and the line finder's thresholds
import { copyFileSync, cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { basename } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = fileURLToPath(new URL('.', import.meta.url))
const dir = process.argv[2] || process.env.KHATKHAN_MODEL
if (!dir || !existsSync(`${dir}/rec.onnx`)) {
  console.error('node build.mjs MODEL_DIR: a release folder of khatkhan with rec.onnx in it (`khatkhan where` prints yours)')
  process.exit(2)
}
if (!existsSync(`${here}node_modules/onnxruntime-web`)) {
  console.error('the packages are missing: run `npm ci` in this folder first')
  process.exit(2)
}

const put = (from, to) => copyFileSync(`${here}node_modules/${from}`, `${here}vendor/${to}`)
for (const d of ['vendor', 'models']) rmSync(`${here}${d}`, { recursive: true, force: true })
for (const d of ['vendor/harfbuzz', 'vendor/pdfjs', 'models']) mkdirSync(`${here}${d}`, { recursive: true })
for (const f of ['onnxruntime-web/dist/ort.wasm.min.mjs', 'onnxruntime-web/dist/ort-wasm-simd-threaded.mjs',
                 'onnxruntime-web/dist/ort-wasm-simd-threaded.wasm', 'bidi-js/dist/bidi.min.mjs']) put(f, basename(f))
// harfbuzzjs: its module finds harfbuzz.wasm beside itself
for (const f of ['dist/index.mjs', 'dist/harfbuzz.js', 'dist/harfbuzz.wasm', 'LICENSE']) put(`harfbuzzjs/${f}`, `harfbuzz/${basename(f)}`)
const naskh = '@expo-google-fonts/noto-naskh-arabic'
put(`${naskh}/400Regular/NotoNaskhArabic_400Regular.ttf`, 'NotoNaskhArabic-Regular.ttf')
put(`${naskh}/700Bold/NotoNaskhArabic_700Bold.ttf`, 'NotoNaskhArabic-Bold.ttf')
put(`${naskh}/LICENSE_FONT`, 'NotoNaskhArabic-OFL.txt')
put('vazirmatn/fonts/variable/Vazirmatn[wght].ttf', 'Vazirmatn-Variable.ttf')
put('vazirmatn/OFL.txt', 'Vazirmatn-OFL.txt')
// pdf.js, for a page of your own that opens PDFs (pdftext.js, and pictures of scanned pages); the bare page does not
for (const f of ['build/pdf.min.mjs', 'build/pdf.worker.min.mjs', 'LICENSE']) put(`pdfjs-dist/${f}`, `pdfjs/${basename(f)}`)
for (const d of ['wasm', 'iccs', 'cmaps', 'standard_fonts']) cpSync(`${here}node_modules/pdfjs-dist/${d}`, `${here}vendor/pdfjs/${d}`, { recursive: true })

const files = {}
for (const [src, dst] of [['rec.onnx'], ['rec.dict.txt'], ['det/inference.onnx', 'det.onnx'], ['lexicon.txt.gz'], ['words.tsv.gz'],
                          ['numbers.onnx'], ['nastaliq.onnx'], ['rec.json']]) {
  if (!existsSync(`${dir}/${src}`)) {
    if (['numbers.onnx', 'nastaliq.onnx', 'rec.json'].includes(src)) continue       // a reader may do without these
    throw new Error(`${dir} has no ${src}`)
  }
  const buf = readFileSync(`${dir}/${src}`), to = dst || src
  writeFileSync(`${here}models/${to}`, buf)
  files[to] = { size: buf.length, sha256: createHash('sha256').update(buf).digest('hex') }
}
const yml = readFileSync(`${dir}/det/inference.yml`, 'utf8')
const num = (k) => Number(yml.match(new RegExp(`^\\s+${k}:\\s*([0-9.]+)`, 'm'))[1])
writeFileSync(`${here}models/manifest.json`, JSON.stringify(
  { files, detPP: { thresh: num('thresh'), boxThresh: num('box_thresh'), unclipRatio: num('unclip_ratio') } }, null, 1))
console.log(`${Object.keys(files).length} model files, ${(Object.values(files).reduce((a, f) => a + f.size, 0) / 1e6).toFixed(1)} MB; now serve this folder, e.g. python3 -m http.server`)
