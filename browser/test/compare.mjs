// The JavaScript reader against the Python one, page by page, on what browser/test/reference.py saved in data/SET.
//   KHATKHAN_MODEL=DIR [KHATKHAN_JS=FILE] node test/compare.mjs SET [ort-web]
// The Reader gets the options the Python one had (index.json). With "ort-web" the models run on onnxruntime-web's
// WebAssembly, as in a browser.
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { makeReader, pages } from './load.mjs'
// KHATKHAN_JS: another khatkhan.js to hold against Python (an older stage), else this folder's
const khatkhan = await import(process.env.KHATKHAN_JS ? pathToFileURL(resolve(process.env.KHATKHAN_JS)).href : '../khatkhan.js')

const set = process.argv[2] || 'pml', web = process.argv[3] === 'ort-web'
const ort = web ? await import('onnxruntime-web') : await import('onnxruntime-node')
if (web) ort.env.wasm.numThreads = Number(process.env.THREADS || 1)
const P = pages(set)
const reader = await makeReader({ ort, khatkhan, opts: P.opts })

function lev(a, b) {
  a = [...a]; b = [...b]
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i)
  for (let i = 1; i <= a.length; i++) {
    const cur = [i]
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1))
    prev = cur
  }
  return prev[b.length]
}
const J = JSON.stringify
const S = { order: 0, pairs: 0, L: 0, Ljs: 0, matched: 0, same: 0, edits: 0, chars: 0, flagSame: 0, fixedSame: 0, nq: 0, nqPy: 0, nqJs: 0, boxes: 0, boxesPy: 0, t: 0,
  flagsWhenSame: 0, bentPy: 0, bentJs: 0, bentSame: 0, bentPairs: 0, bentText: 0, bentTextSame: 0, edPy: 0, edJs: 0, edSame: 0, edgePages: 0, edgeSame: 0, edgeCut: 0, cellPairs: 0, cellSame: 0, ruledPages: 0, ruledSame: 0, tables: 0, tablesPy: 0, cellsSame: 0, words: 0, wordsFlagSame: 0 }
for (const id of P.ids) {
  const ref = P.ref(id), img = P.img(ref)
  const t0 = performance.now()
  const lines = await reader.readPage(img)
  const dt = performance.now() - t0; S.t += dt
  const quads = await reader.detect(img)
  S.boxes += quads.length; S.boxesPy += ref.quads.length
  const a = lines.map((l) => l.text).join('\n'), b = ref.lines.map((l) => l.text).join('\n')
  const e = lev(a, b); S.edits += e; S.chars += [...b].length
  let s = 0, f = 0, fx = 0, inOrder = 0, m0 = 0
  // the same line is the Python line whose box is nearest (within 4 px); the order is checked apart
  const pos = lines.map((l) => ref.lines.reduce((b, m, j) => {
    const d = Math.max(...l.box.map((v, k) => Math.abs(v - m.box[k]))); return d < b[0] ? [d, j] : b }, [1e9, -1]))
  pos.forEach(([d, j], i) => {
    if (d > 4) return
    m0++
    const m = ref.lines[j], l = lines[i]
    if (l.text === m.text) { s++; if (J(l.unsure) === J(m.unsure) && J(l.fixed) === J(m.fixed) && (l.conf < 0.9) === (m.conf < 0.9) && l.nastaliq === m.nastaliq) S.flagsWhenSame++; else if (process.env.SHOW) console.log('  flags differ:', l.text, J(l.unsure), J(m.unsure), J(l.fixed), J(m.fixed), l.conf, m.conf) }
    if (J(l.unsure) === J(m.unsure) && (l.conf < 0.9) === (m.conf < 0.9) && l.nastaliq === m.nastaliq) f++
    if (J(l.fixed) === J(m.fixed)) fx++
    if (ref.cell_of) {          // the same cell: table, row and column, as Python's cell_of
      const cj = reader.cellOf[i], cp = ref.cell_of[j]
      const at = (c, T, rowK, colK) => (c ? `${c[0]}:${T[c[0]].cells[c[1]][rowK]},${T[c[0]].cells[c[1]][colK]}` : '-')
      S.cellPairs++; if (at(cj, reader.tables, 'row', 'col') === at(cp, ref.tables, 'row', 'col')) S.cellSame++
    }
    if (l.nastaliq && m.nastaliq) S.nq++
    // bent lines: cut along a curve by both, and then read alike; the ک/گ proposal where read alike
    S.bentPairs++; if (!!l.bent === !!m.bent) S.bentSame++
    if (l.bent && m.bent) { S.bentText++; if (l.text === m.text) S.bentTextSame++ }
    if (l.text === m.text && (l.edition || m.edition)) { if (l.edition && m.edition) S.edSame += l.edition === m.edition && J(l.proposed) === J(m.proposed) ? 1 : 0; else if (process.env.SHOW) console.log('  edition differs:', l.text, l.edition, m.edition) }
    if (i > 0 && pos[i - 1][1] === j - 1) inOrder++
  })
  S.bentPy += ref.lines.filter((l) => l.bent).length; S.bentJs += lines.filter((l) => l.bent).length
  S.edPy += ref.lines.filter((l) => l.edition).length; S.edJs += lines.filter((l) => l.edition).length
  let edge = ''
  if (ref.edges) {             // the facing page's cut: on the same side, within 2 px
    const near = (a, b) => (a === null) === (b === null) && (a === null || Math.abs(a - b) <= 2)
    S.edgePages++; if (near(reader.edges[0], ref.edges[0]) && near(reader.edges[1], ref.edges[1])) S.edgeSame++
    if (ref.edges.some((e) => e !== null)) S.edgeCut++
    const f = (e) => e.map((v) => (v === null ? '-' : v.toFixed(1))).join('/')
    if (ref.edges.some((e) => e !== null) || reader.edges.some((e) => e !== null)) edge = `, edge cut ${f(reader.edges)} / ${f(ref.edges)}`
  }
  S.nqPy += ref.lines.filter((l) => l.nastaliq).length; S.nqJs += lines.filter((l) => l.nastaliq).length
  S.order += inOrder; S.pairs += Math.max(lines.length - 1, 0)
  S.L += ref.lines.length; S.Ljs += lines.length; S.matched += m0; S.same += s; S.flagSame += f; S.fixedSame += fx
  let tab = ''
  if (ref.tables) {
    const tp = ref.tables.map((t) => `${t.n_rows}x${t.n_cols}${t.ruled ? 'r' : 'u'}`), tj = reader.tables.map((t) => `${t.nRows}x${t.nCols}${t.ruled ? 'r' : 'u'}`)
    S.tablesPy += tp.length; S.tables += tj.length
    if (J(tp) === J(tj)) S.cellsSame++
    tab = `, tables ${tj.join(' ') || '-'} / ${tp.join(' ') || '-'}`
  }
  if (ref.ruled) {             // the printed rules (khatkhan/rules.py): the same number of each kind, each within 2 px
    const rj = reader.rules || { v: [], h: [], boxes: [] }
    const alike = ['v', 'h', 'boxes'].every((k) => rj[k].length === ref.ruled[k].length && rj[k].every((r, i) => r.every((x, c) => Math.abs(x - ref.ruled[k][i][c]) <= 2)))
    S.ruledPages++; if (alike) S.ruledSame++
    tab += `, rules ${rj.v.length}v ${rj.h.length}h ${rj.boxes.length}b / ${ref.ruled.v.length}v ${ref.ruled.h.length}h ${ref.ruled.boxes.length}b${alike ? '' : ' DIFFERENT'}`
  }
  console.log(`${id}: boxes ${quads.length}/${ref.quads.length}, lines ${lines.length}/${ref.lines.length}, same text ${s} of ${m0} matched, ` +
              `flags ${f}, put-in ${fx}, next line same ${inOrder}/${Math.max(lines.length - 1, 0)}, ${e} edits in ${[...b].length} chars${tab}, ` +
              `bent ${lines.filter((l) => l.bent).length}/${ref.lines.filter((l) => l.bent).length}${edge}, ${(dt / 1000).toFixed(1)} s`)
}
const pc = (x, n) => `${(100 * x / Math.max(n, 1)).toFixed(1)} %`
console.log(`\n${set}: boxes ${S.boxes}/${S.boxesPy}; lines ${S.Ljs}/${S.L}, ${S.matched} matched by box; ${S.same} read the same (${pc(S.same, S.matched)}), ` +
            `flags the same on ${S.flagSame} (${pc(S.flagSame, S.matched)}), put-in spans on ${S.fixedSame}; of the lines read the same, all flags the same on ${S.flagsWhenSame} (${pc(S.flagsWhenSame, S.same)}); Nastaliq ${S.nq} both, ${S.nqJs} js, ${S.nqPy} py; ` +
            `next line the same in ${pc(S.order, S.pairs)}; text ${(100 * S.edits / S.chars).toFixed(2)} % characters apart` +
            `; bent lines ${S.bentJs} js, ${S.bentPy} py, the same call on ${S.bentSame} of ${S.bentPairs} matched lines, bent by both ${S.bentText} of which read the same ${S.bentTextSame}` +
            `; ک/گ editions ${S.edJs} js, ${S.edPy} py, the same on ${S.edSame}` +
            `; edge cut the same on ${S.edgeSame} of ${S.edgePages} pages (${S.edgeCut} cut by Python)` +
            (S.tablesPy || S.tables ? `; tables ${S.tables}/${S.tablesPy}, pages with the same tables ${S.cellsSame}, lines in the same cell ${S.cellSame} of ${S.cellPairs}` : '') +
            (S.ruledPages ? `; printed rules the same on ${S.ruledSame} of ${S.ruledPages} pages` : '') + `; ${(S.t / 1000).toFixed(0)} s`)
