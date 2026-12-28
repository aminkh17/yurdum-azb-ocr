// A Reader made from a release folder as the tests use it: KHATKHAN_MODEL=DIR. `opts` are reader.py's keyword
// arguments as browser/test/reference.py saved them (columns, level, tables, nastaliq, split_rules, det_trim).
import { readFileSync, existsSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import { pathToFileURL } from 'node:url'
import bidiFactory from 'bidi-js'

export const DETPP = { thresh: 0.2, boxThresh: 0.45, unclipRatio: 1.4 }      // PP-OCRv6 small's inference.yml

export function jsOptions(opts = {}) {
  const o = {}
  for (const [k, v] of Object.entries(opts)) o[k.replace(/_(.)/g, (_, c) => c.toUpperCase())] = v
  return o
}

// Where the lines are found: as the page finds them, in khatkhan.js's DET_STRIP strips (Reader.create's
// default), unless
//   KHATKHAN_DET_STRIP=0 (the whole page in one run, the tests' way before 2026-12-23) or =S,O (another strip), or
//   opts.det_strip, which browser/test/reference.py saves with a Python reference: that page is read as Python read it.
// A reference saved before reference.py wrote det_strip was read on the whole page by Python, and is read so here.
// Returns undefined for the default.
export function detStrip(opts = {}) {
  const e = process.env.KHATKHAN_DET_STRIP
  if (e !== undefined && e !== '') return e === '0' ? null : e.split(',').map(Number)
  if ('det_strip' in opts) return opts.det_strip
  if (opts.__reference) {
    console.error('load.mjs: this reference does not say how Python found its lines (saved before 2026-12-23); the whole page in one run is used. Save it again with reference.py to test the page\'s strips.')
    return null
  }
  return undefined
}

export async function makeReader({ ort, khatkhan, opts = {}, sessionOptions = {} }) {
  const strip = detStrip(opts)
  opts = Object.fromEntries(Object.entries(opts).filter(([k]) => k !== 'det_strip' && k !== '__reference'))
  const dir = process.env.KHATKHAN_MODEL
  if (!dir) throw new Error('KHATKHAN_MODEL: a release folder (rec.onnx, rec.dict.txt, det/, lexicon.txt.gz, words.tsv.gz)')
  const file = (p) => readFileSync(`${dir}/${p}`)
  // the Nastaliq finder as khatkhan.script.finder_path finds it: in the folder, else KHATKHAN_DATA/models/nastaliq-finder
  const fp = [`${dir}/nastaliq.onnx`, `${process.env.KHATKHAN_DATA}/models/nastaliq-finder/nastaliq.onnx`].find((p) => existsSync(p))
  const extra = {}
  if (fp) extra.finder = readFileSync(fp)
  if (existsSync(`${dir}/rec.json`)) extra.recMeta = JSON.parse(file('rec.json').toString('utf8'))
  if (existsSync(`${dir}/numbers.onnx`)) extra.numbers = file('numbers.onnx')
  return khatkhan.Reader.create({
    ort, bidi: bidiFactory(), det: file('det/inference.onnx'), rec: file('rec.onnx'),
    dict: file('rec.dict.txt').toString('utf8'),
    lexicon: gunzipSync(file('lexicon.txt.gz')).toString('utf8'), words: gunzipSync(file('words.tsv.gz')).toString('utf8'),
    detPP: DETPP, sessionOptions, ...extra, ...jsOptions(opts), ...(strip === undefined ? {} : { detStrip: strip }),
  })
}

export function pages(set) {
  // a set saved outside the repository (private pages) by its absolute path
  const D = set.startsWith('/') ? pathToFileURL(`${set}/`) : new URL(`data/${set}/`, import.meta.url)
  const index = JSON.parse(readFileSync(new URL('index.json', D)))
  return {
    // __reference: these options are a Python reference's (detStrip above)
    opts: index.opts ? { ...index.opts, __reference: true } : {},
    ids: (index.pages || index).filter((x) => !process.env.ONLY || process.env.ONLY.split(',').includes(x)),
    ref: (id) => JSON.parse(readFileSync(new URL(`${id}.json`, D))),
    img: (ref) => ({ w: ref.w, h: ref.h, c: 3, data: new Uint8Array(readFileSync(new URL(`${ref.id}.rgb`, D))) }),
  }
}
