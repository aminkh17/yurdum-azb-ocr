// The typed page as a new sheet: line ends on straight edges, even margins, one sheet size for a book: khatkhan/even.py for the
// browser; why each rule and limit is what it is stands there.
//
//   lineEnds(page, measure)     the full lines of a column begin and end on the same two edges
//   margins(pages)              the text column in the middle of its sheet, nothing glued to an edge
export const FULL = 0.6, LONG = 5.0, NEAR = 14.0, ROWS = 3, DRIFT = 1.6, SNAP = 0.45, RULE = 1.5, LEAST = 0.06, ALIKE = 0.08, JUMP = 0.05

const r2 = (v) => Math.round(v * 100) / 100
const median = (v) => { const s = [...v].sort((a, b) => a - b), n = s.length; return n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2 }
const overlap = (a0, a1, b0, b1) => Math.min(a1, b1) - Math.max(a0, b0)
const least = (text) => Math.min(42.0, Math.max(20.0, LEAST / (1 - 2 * LEAST) * (text[2] - text[0])))
const isAlpha = (t) => /\p{L}/u.test(t)
const level = (r) => r[2] - r[0] > r[3] - r[1]

const textOf = (page) => page.blocks.filter((b) => !b.table).flatMap((b) => b.rows.filter((r) => r.pieces.length).map((r) => [r, b]))
const high = (rows) => Math.max(1.0, median(rows.map(([r]) => r.box[3] - r.box[1])))

function along(edge, y) {                        // the x of an edge, [[y, x]], at the height y
  if (y <= edge[0][0]) return edge[0][1]
  for (let i = 1; i < edge.length; i++) {
    const [a, u] = edge[i - 1], [b, v] = edge[i]
    if (y <= b) return u + (y - a) / Math.max(1e-6, b - a) * (v - u)
  }
  return edge[edge.length - 1][1]
}

class Column {
  constructor(left, right = left) {              // the boxes whose left and whose right ends stand on its edges
    const both = [left, right].map((v) => [...v].sort((a, b) => a[1] + a[3] - b[1] - b[3]))
    this.n = Math.min(...both.map((v) => v.length))
    this.top = Math.min(...both.map((v) => v[0][1])); this.foot = Math.max(...both.map((v) => v[v.length - 1][3]))
    // the middle one of five neighbours: one line's own end does not bend the edge
    const smooth = (v, k) => v.map((b, i) => [(b[1] + b[3]) / 2, median(v.slice(Math.max(0, i - 2), i + 3).map((q) => q[k]))])
    this.l = smooth(both[0], 0); this.r = smooth(both[1], 2)
    this.x0 = median(both[0].map((b) => b[0])); this.x1 = median(both[1].map((b) => b[2]))
  }

  at(y) { return [along(this.l, y), along(this.r, y)] }

  bend() { return Math.max(...[this.l, this.r].map((v) => Math.max(...v.map((p) => p[1])) - Math.min(...v.map((p) => p[1])))) }

  move(x, y) {                                   // how far a point of this column stands from where it belongs
    const [a, b] = this.at(y), t = Math.min(1.0, Math.max(0.0, (x - a) / Math.max(1.0, b - a)))
    return (this.x0 - a) * (1 - t) + (this.x1 - b) * t
  }
}

// [[Column], for each row the index of the column it is a full line of, or null]
export function columns(rows, mh) {
  const B = rows.map(([r]) => r.box), up = B.map((_, i) => i)
  const root = (i) => { while (up[i] !== i) { up[i] = up[up[i]]; i = up[i] } return i }
  const long = up.filter((i) => B[i][2] - B[i][0] >= LONG * mh).sort((i, j) => B[i][1] + B[i][3] - B[j][1] - B[j][3] || i - j)
  // a longer line between the two: these only happen to be alike (short lines of a talk)
  const wider = (b, p, q) => p[1] + p[3] < b[1] + b[3] && b[1] + b[3] < q[1] + q[3] && overlap(b[0], b[2], p[0], p[2]) > 0.7 * (p[2] - p[0])
    && (Math.min(p[0], q[0]) - b[0] > DRIFT * mh || b[2] - Math.max(p[2], q[2]) > DRIFT * mh)
  for (let a = 0; a < long.length; a++) for (let c = a + 1; c < long.length; c++) {
    const p = B[long[a]], q = B[long[c]]
    if (q[1] - p[3] > NEAR * mh) break
    if (Math.abs(p[0] - q[0]) <= FULL * mh && Math.abs(p[2] - q[2]) <= FULL * mh && overlap(p[1], p[3], q[1], q[3]) < 0.5 * mh
      && root(long[a]) !== root(long[c]) && !long.slice(a + 1, c).some((k) => wider(B[k], p, q))) up[root(long[c])] = root(long[a])
  }
  const sets = new Map()
  for (const i of long) { const k = root(i); if (!sets.has(k)) sets.set(k, []); sets.get(k).push(i) }
  // the same column again under a picture or a heading
  let done = []
  for (const s of sets.values()) {
    if (s.length < ROWS) continue
    const c = new Column(s.map((i) => B[i])), d = done.find((o) => Math.abs(o[1].x0 - c.x0) <= FULL * mh && Math.abs(o[1].x1 - c.x1) <= FULL * mh)
    if (d) { d[0].push(...s); d[1] = new Column(d[0].map((i) => B[i])) } else done.push([[...s], c])
  }
  done = done.filter(([, c]) => c.bend() <= DRIFT * mh)
  if (!done.length) done = byEdges(B, long, mh)
  const of = B.map(() => null)
  done.forEach(([s], k) => { for (const i of s) of[i] = k })
  return [done.map((d) => d[1]), of]
}

// the column of a page of talk, where hardly a line is full: the longest line, and three or more others at either of its ends
function byEdges(B, long, mh) {
  if (!long.length) return []
  const s = long.reduce((a, i) => (B[i][2] - B[i][0] > B[a][2] - B[a][0] ? i : a)), ends = []
  for (const k of [0, 2]) {
    const own = [s]
    for (const way of [long.filter((i) => B[i][1] < B[s][1]).reverse(), long.filter((i) => B[i][1] > B[s][1])]) {
      let x = B[s][k]
      for (const i of way) {                     // from line to line, for the edge of a photographed page may lean
        if ((k ? B[i][k] - x : x - B[i][k]) > DRIFT * mh) return []
        if (Math.abs(B[i][k] - x) <= FULL * mh) { own.push(i); x = (x + B[i][k]) / 2 }
      }
    }
    if (own.length <= ROWS) return []
    ends.push(own)
  }
  const c = new Column(ends[0].map((i) => B[i]), ends[1].map((i) => B[i]))
  return c.bend() <= DRIFT * mh ? [[ends[0].filter((i) => ends[1].includes(i)), c]] : []
}

// the column a row, a rule or a small picture belongs to: the nearest one up or down that holds most of its width
function home(cols, box, mh) {
  let best = null, near = null
  for (const c of cols) {
    if (overlap(box[0], box[2], c.x0 - mh, c.x1 + mh) < 0.7 * (box[2] - box[0])) continue
    const d = [Math.max(0.0, c.top - box[3], box[1] - c.foot), c.x1 - c.x0]
    if (!best || d[0] < near[0] || (d[0] === near[0] && d[1] < near[1])) { best = c; near = d }
  }
  return best
}

// room for a number set apart, which is set wider than its ink: it grows both ways and not out over the edge of the text
function numbers(rows, measure) {
  for (const [r, b] of rows) for (const p of r.pieces) {
    if (isAlpha(p.text) || (r.pieces.length === 1 && b.kind !== 'head' && b.kind !== 'foot')) continue
    const more = measure(p.text, b.bold) * b.size - (p.box[2] - p.box[0])
    if (more > 0 && !r.pieces.some((q) => q !== p && overlap(p.box[0] - more, p.box[2] + more, q.box[0], q.box[2]) > 0)) { p.box[0] -= more / 2; p.box[2] += more / 2 }
  }
}

export function lineEnds(page, measure = null) {
  const rows = textOf(page)
  if (!rows.length) return 0
  const mh = high(rows), [cols, of] = columns(rows, mh)
  if (!cols.length) return 0
  if (measure) numbers(rows, measure)
  if (page.flat) for (const [r] of rows) {       // a running head and the number at its other end stand on one line
    const y = r.pieces.reduce((a, p) => (p.box[2] - p.box[0] > a.box[2] - a.box[0] ? p : a)).base
    for (const p of r.pieces) {
      const d = y - p.base
      if (d && Math.abs(d) < mh) { p.base = y; p.box[1] = r2(p.box[1] + d); p.box[3] = r2(p.box[3] + d) }
    }
    r.box = [r.box[0], Math.min(...r.pieces.map((p) => p.box[1])), r.box[2], Math.max(...r.pieces.map((p) => p.box[3]))]
  }
  rows.forEach(([r], n) => {
    const on = of[n] !== null, c = on ? cols[of[n]] : home(cols, r.box, mh)
    if (!c) return
    const y = (r.box[1] + r.box[3]) / 2, ps = r.pieces
    for (const p of ps) { const a = c.move(p.box[0], y), b = c.move(p.box[2], y); p.box[0] += a; p.box[2] += b }
    const left = ps.reduce((a, p) => (p.box[0] < a.box[0] ? p : a)), right = ps.reduce((a, p) => (p.box[2] > a.box[2] ? p : a))
    let dl = c.x0 - left.box[0], dr = c.x1 - right.box[2]
    // over the first full line or under the last one nothing hangs out of the column on purpose by less than a line's height
    const end = !on && (y < c.top || y > c.foot), shift = (some, d) => { for (const p of some) { p.box[0] += d; p.box[2] += d } }
    if (end && -mh <= dr && dr < 0 && dl < 0) { shift(ps.length === 1 ? ps : [right], dr); dr = 0.0 }
    if (end && dl > 0 && dl <= mh && dr > 0) { shift(ps.length === 1 ? ps : [left], dl); dl = 0.0 }
    if (on || (Math.abs(dl) <= SNAP * mh && Math.abs(dr) <= SNAP * mh)) { left.box[0] = c.x0; right.box[2] = c.x1 }
    else if (Math.abs(dr) <= SNAP * mh) shift(ps, dr)              // a paragraph's last line: it keeps its length
    else if (Math.abs(dl) <= SNAP * mh) left.box[0] = c.x0         // its first line: it keeps its indent
    for (const p of ps) { p.box[0] = r2(p.box[0]); p.box[2] = r2(p.box[2]) }
    r.box = [Math.min(...ps.map((p) => p.box[0])), r.box[1], Math.max(...ps.map((p) => p.box[2])), r.box[3]]
  })
  for (const [m] of page.marks) {
    const c = home(cols, m, mh)
    if (c) { const d = c.move((m[0] + m[2]) / 2, (m[1] + m[3]) / 2); m[0] = r2(m[0] + d); m[2] = r2(m[2] + d) }
  }
  rules(page, cols, mh)
  const whole = [Math.min(...cols.map((c) => c.x0)), Math.max(...cols.map((c) => c.x1))]
  for (const b of page.blocks) if (b.rows.length && !b.table) {
    b.box = [Math.min(...b.rows.map((r) => r.box[0])), b.box[1], Math.max(...b.rows.map((r) => r.box[2])), b.box[3]]
    // the column a writer measures its indents against
    const c = home(cols, b.box, mh)
    for (const [x0, x1] of c ? [[c.x0, c.x1], whole] : [whole]) {
      if (Math.abs(b.column[0] - x0) <= DRIFT * mh && Math.abs(b.column[1] - x1) <= DRIFT * mh) { b.column = [r2(Math.min(x0, b.box[0])), r2(Math.max(x1, b.box[2]))]; break }
    }
  }
  return cols.length
}

function rules(page, cols, mh) {
  const up = page.rules.filter((r) => !level(r))
  // a frame's side ends where its uprights stand
  const free = page.rules.filter((r) => level(r) && !up.some((u) => r[0] - 4 < u[0] && u[0] < r[2] + 4 && u[1] - 4 < (r[1] + r[3]) / 2 && (r[1] + r[3]) / 2 < u[3] + 4))
  const whole = [Math.min(...cols.map((c) => c.x0)), Math.max(...cols.map((c) => c.x1))], left = []
  for (const r of free) {
    const c = home(cols, r, mh), y = (r[1] + r[3]) / 2
    if (c) { const a = c.move(r[0], y), b = c.move(r[2], y); r[0] += a; r[2] += b }
    const e = (c ? [[c.x0, c.x1], whole] : [whole]).find(([x0, x1]) => Math.abs(r[0] - x0) <= RULE * mh && Math.abs(r[2] - x1) <= RULE * mh)
    if (e) { [r[0], r[2]] = e; continue }
    // a footnote's short rule begins on the edge, and keeps its length
    const d = !c ? 0.0 : Math.abs(c.x1 - r[2]) <= SNAP * mh ? c.x1 - r[2] : Math.abs(c.x0 - r[0]) <= SNAP * mh ? c.x0 - r[0] : 0.0
    r[0] += d; r[2] += d
    left.push(r)
  }
  // two rules over one another that were printed as one ornament stay as they were to each other: the same ends
  left.forEach((r, i) => {
    const q = left.slice(0, i).find((q) => Math.abs(r[1] - q[1]) < 3 * mh && Math.abs(r[0] - q[0]) <= mh && Math.abs(r[2] - q[2]) <= mh)
    if (q) { r[0] = q[0]; r[2] = q[2] }
  })
  for (const r of free) { r[0] = r2(r[0]); r[2] = r2(r[2]) }
}

// ------------------------------------------------------------------------------------------------------------
// Margins

// everything on the page, moved as a whole; page.moved says by how much: the way back to the scan
function shiftPage(page, dx, dy) {
  const seen = new Set()
  const box = (b) => {
    if (seen.has(b)) return
    seen.add(b); b[0] = r2(b[0] + dx); b[2] = r2(b[2] + dx); b[1] = r2(b[1] + dy); b[3] = r2(b[3] + dy)
  }
  const row = (r) => { box(r.box); for (const p of r.pieces) { box(p.box); p.base = r2(p.base + dy) } }
  for (const b of page.blocks) {
    box(b.box); b.column = b.column.map((v) => r2(v + dx)); b.rows.forEach(row)
    for (const c of b.table ? b.table.cells : []) { box(c[4]); c[5].forEach(row) }
    for (const v of b.unread || []) box(v[1])    // where the lines of a picture nobody could read are typed, once the visitor reads them (fix.js)
  }
  for (const [m] of page.marks) box(m)
  for (const r of page.rules) box(r)
  for (const v of page.left || []) box(v[1])
  const was = page.moved && page.moved.length ? page.moved : [0.0, 0.0]
  page.moved = [r2(was[0] + dx), r2(was[1] + dy)]
}

function place(page, wide) {
  const rows = textOf(page), typed = [...rows.map(([r]) => r.box), ...page.blocks.filter((b) => b.table).map((b) => b.box)]
  // a picture printed to the edge of the paper stays there, and the page with it
  const { width: W, height: H } = page
  const fixed = page.blocks.some((b) => b.kind === 'image' && (b.box[0] < 0.015 * W || b.box[2] > 0.985 * W) && (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) > 0.1 * W * H)
  const out = { col: null, text: null, width: null, fixed }
  if (!typed.length) return out
  const x0 = Math.min(...typed.map((b) => b[0])), x1 = Math.max(...typed.map((b) => b[2]))
  out.text = [x0, Math.min(...typed.map((b) => b[1])), x1, Math.max(...typed.map((b) => b[3]))]
  const mh = rows.length ? high(rows) : 12.0, cols = columns(rows, mh)[0], big = Math.max(0, ...cols.map((c) => c.n))
  const broad = Math.max(0, ...cols.map((c) => c.x1 - c.x0))
  // a note of a few lines in the margin is no column of the page, but a page's end beside a full one is; a wide ruled table is as good as one
  let use = [...cols.filter((c) => c.n >= 0.25 * big || c.x1 - c.x0 >= 0.6 * broad).map((c) => [c.x0, c.x1]),
    ...page.blocks.filter((b) => b.table && b.table.ruled && b.box[2] - b.box[0] > 0.6 * (x1 - x0)).map((b) => [b.box[0], b.box[2]])]
  if (!use.length && wide) use = rows.map(([r]) => [r.box[0], r.box[2]]).filter((u) => Math.abs(u[1] - u[0] - wide) <= FULL * mh).slice(0, 1)
  if (use.length) {
    let a = Math.min(...use.map((u) => u[0])), b = Math.max(...use.map((u) => u[1]))
    // a list set in from its chapters' names: two rows or more that stand out a little are the column's edge
    for (const [k, sign] of [[0, -1], [2, 1]]) {
      const e = k ? b : a, v = rows.filter(([r, q]) => q.kind !== 'head' && q.kind !== 'foot' && sign * (r.box[k] - e) > FULL * mh && sign * (r.box[k] - e) <= 3 * mh
        && overlap(r.box[0], r.box[2], a, b) > 0.7 * (r.box[2] - r.box[0])).map(([r]) => r.box[k])
      if (v.length >= 2) { if (k) b = median(v); else a = median(v) }
    }
    if (W > 1.15 * H && (b < W / 2 || a > W / 2)) return out       // two facing pages, and nothing known of the other one: they stay where they are
    out.col = [a, b]; out.width = b - a
  }
  return out
}

const fit = (size, a, b, want, before, after) => (before + (b - a) + after > size ? [before + (b - a) + after, before - a]
  : [size, Math.min(Math.max(want, before), size - after - (b - a)) - a])

export function margins(pages) {
  let know = pages.map((p) => place(p, null))
  const ws = know.filter((k) => k.width).map((k) => k.width)
  if (ws.length >= 3) { const wide = median(ws); know = know.map((k, i) => (k.col ? k : place(pages[i], wide))) }
  const pictures = (p) => [...p.blocks.filter((b) => b.kind === 'image').map((b) => b.box), ...p.marks.map((m) => m[0])]
  const todo = pages.map((p, i) => {
    const k = know[i]
    let W = p.width, H = p.height, dx = 0.0, dy = 0.0
    if (k.text && !k.fixed) {
      let [x0, y0, x1, y1] = k.text
      const m = least(k.text), pics = pictures(p)
      // a rule over the running head is the top of the print
      for (const r of p.rules) if (level(r) && overlap(r[0], r[2], x0, x1) > 0) { y0 = Math.min(y0, r[1]); y1 = Math.max(y1, r[3]) }
      if (k.col) {
        // what is typed beside the column (a note) needs half a margin, a stamp or a drawing only the sheet
        const [a, b] = k.col, note = [a - x0 > 1.0, x1 - b > 1.0]
        const before = Math.max(m, a - x0 + m / 2, ...pics.map((q) => (q[2] <= a && !note[0] ? q[2] - q[0] : a - q[0])))
        const after = Math.max(m, x1 - b + m / 2, ...pics.map((q) => (q[0] >= b && !note[1] ? q[2] - q[0] : q[2] - b)))
        // what stands beside the column pushes it off the middle: a somewhat wider sheet brings it back
        const even = b - a + 2 * Math.max(before, after)
        if (W < even && even <= (1 + ALIKE) * W) W = even;
        [W, dx] = fit(W, a, b, (W - b + a) / 2, before, after)
      } else { const grow = Math.max(0.0, m - x0, m - (W - x1)); W += 2 * grow; dx = grow }
      y0 = Math.min(y0, ...pics.map((q) => q[1] + m)); y1 = Math.max(y1, ...pics.map((q) => q[3] - m));
      [H, dy] = fit(H, y0, y1, y0, m, m)
    }
    return [W, H, dx, dy]
  })
  oneSheet(pages, know, todo)
  pages.forEach((p, i) => {
    const [W, H, dx, dy] = todo[i]
    if (Math.abs(dx) > 0.005 || Math.abs(dy) > 0.005) shiftPage(p, dx, dy)
    p.width = r2(W); p.height = r2(H)
    if (dx) for (const q of pictures(p)) { const d = Math.max(0.0, -q[0]) || Math.min(0.0, p.width - q[2]); q[0] = r2(q[0] + d); q[2] = r2(q[2] + d) }
  })
}

// one sheet for the pages that are alike, and their running heads at one height
function oneSheet(pages, know, todo) {
  if (pages.length < 2) return
  const w = median(pages.map((p) => p.width)), h = median(pages.map((p) => p.height))
  const like = [...pages.keys()].filter((i) => Math.abs(pages[i].width - w) <= ALIKE * w && Math.abs(pages[i].height - h) <= ALIKE * h
    && todo[i][0] <= (1 + 2 * ALIKE) * w && todo[i][1] <= (1 + 2 * ALIKE) * h && !know[i].fixed)
  if (like.length < 2) return
  const W = Math.max(...like.map((i) => todo[i][0])), H = Math.max(...like.map((i) => todo[i][1])), done = new Set()
  // both heights as they were before anything moved for either
  const heads = ['head', 'foot'].map((kind) => like.flatMap((i) => {
    const r = pages[i].blocks.filter((b) => b.kind === kind).flatMap((b) => b.rows).find((r) => r.pieces.length)
    return r && know[i].text ? [[i, r.pieces[0].base + todo[i][3]]] : []
  }))
  for (const at of heads) {
    if (at.length < 3) continue
    const to = median(at.map((v) => v[1]))
    for (const [i, y] of at) {
      if (done.has(i) || Math.abs(to - y) > JUMP * h) continue
      const m = least(know[i].text), y0 = know[i].text[1] + todo[i][3], y1 = know[i].text[3] + todo[i][3]
      todo[i][3] += Math.min(Math.max(to - y, m - y0), Math.max(0.0, H - m - y1)); done.add(i)
    }
  }
  for (const i of like) { todo[i][2] += (W - todo[i][0]) / 2; todo[i][0] = W; todo[i][1] = H }
}
