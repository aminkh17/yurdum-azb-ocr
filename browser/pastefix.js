// Broken Persian text put right from the text alone: what was copied out of a PDF and pasted.
// khatkhan/pastefix.py for the browser, rule for rule; that file says why each rule is as it is.
// No DOM.
//
//   const fix = makePasteFix(bidi)                 // bidi: bidi-js's factory result
//   fix(text, words) -> { text, kind, steps, unsure }
//     words: a Set of known words, or a Map of word -> how often it was seen (words.tsv.gz), which can also choose
//            between two words that are each other backwards
//     kind:  'right' (returned letter for letter), 'repaired', 'not repairable' (the file is needed), 'not Persian'
//     unsure: [[start, end]] in text: words that are words both ways round, and numbers that may be backwards
import { norm } from './khatkhan.js'
import { makePdfText } from './pdftext.js'

export const HIT = 0.78, VISUAL = 0.15, MIXED = 0.10, RATIO = 20.0, LONE = 0.10, LEFT = 0.01
const FORM = /[ﭐ-﷿ﹰ-ﻼ]/g
const WORD = /[ء-يٱ-ۓەۺ-ۿ‌ً-ٰٟ]+/g
const LETTER = /[ء-يٱ-ۓەۺ-ۿ]/g
const ODD = /[-�\u0000-\u0008\u000b\u000c\u000e-\u001f]/g
const PERSIAN = /[پچژگیک۰-۹]/
const TURNED = /»\S[^«»\n]*\S«/, PROPER = /«\S[^«»\n]*\S»/
const LEAD = /^[.،؛][ء-يپ-ۓ]/m
const NUMBER = /[0-9۰-۹٠-٩]{2,}/g
const ZERO = '0\u06f0\u0660', D = '[0-9\\u06f0-\\u06f9\\u0660-\\u0669]'
const JOINED = new RegExp(`${D}+(?:[^\\s\\p{L}\\p{N}_()]${D}+|[x\\u00d7]${D}+)+|[%\\u066a]${D}+|${D}+[%\\u066a]`, 'gu')
const COMMA = /(^|[ («[])،([0-9۰-۹٠-٩]+)(?= |$)/g
const YK = { 'ي': 'ی', 'ى': 'ی', 'ك': 'ک' }
const PAIRS = ['()', '[]', '{}', '«»']
const MARK = /\p{Mn}/u
// the marks Python's unicodedata.combining() is over 0 for and \p{Mn} is too, in Arabic script: the same set
const count = (s, re) => (s.match(re) || []).length
const esc = (c) => c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
const rev = (s) => Array.from(s).reverse().join('')

// a word backwards, each vowel mark still after its letter
export function turn(word) {
  const groups = []
  for (const ch of word) { if (MARK.test(ch) && groups.length) groups[groups.length - 1] += ch; else groups.push(ch) }
  return groups.reverse().join('')
}

// the joined shapes as the letters they stand for; in a line in seen order a shape of two letters goes in turned round
export function fold(text, seen = false, yk = true) {
  return text.replace(FORM, (m) => {
    let s = m.normalize('NFKC')
    if (yk) s = s.replace(/[يىك]/g, (c) => YK[c])
    return seen && s.length > 1 ? turn(s) : s
  })
}

function counts(text, words) {
  const ws = (text.match(WORD) || []).map(norm).filter((w) => w.length >= 2)
  let fo = 0, bo = 0, f = 0
  for (const w of ws) {
    const a = words.has(w), b = words.has(rev(w))
    if (a) f++
    if (a && !b) fo++
    if (b && !a) bo++
  }
  return [fo, bo, f, ws.length]
}

function inverted(text) {
  const out = []
  for (const p of PAIRS) {
    const seq = Array.from(text).filter((ch) => p.includes(ch))
    const ok = (opening) => {
      let depth = 0, good = true
      for (const ch of seq) { depth += ch === opening ? 1 : -1; good = good && depth >= 0 }
      return good && depth === 0
    }
    if (seq.length && ok(p[1]) && !ok(p[0])) out.push(p)
  }
  return out
}

function brackets(line, pairs) {
  for (const p of pairs) {
    const o = esc(p[0]), c = esc(p[1])
    line = line.replace(new RegExp(`(\\S)${c} (?=\\S)`, 'g'), '$1 \u0000')
    line = line.replace(new RegExp(`(\\S) ${c}(?=\\S)`, 'g'), '$1\u0001 ')
    line = line.replace(new RegExp(`(\\S)${o}(?=[ ،.؛:]|$)`, 'g'), '$1\u0001')
    line = line.replace(new RegExp(`(\\S)${c}(?=\\S)`, 'g'), '$1\u0000')
    line = line.replaceAll('\u0000', p[0]).replaceAll('\u0001', p[1])
  }
  return line
}

function wordsRound(line, words, at, unsure) {
  const out = []
  let k = 0, len = 0
  const cnt = words instanceof Map ? (w) => words.get(w) || 0 : null
  for (const m of line.matchAll(WORD)) {
    let w = m[0]
    const before = line.slice(k, m.index)
    out.push(before); len += before.length; k = m.index + w.length
    const n = norm(w), r = rev(n)
    if (n.length >= 2 && n !== r) {
      const f = words.has(n), b = words.has(r)
      if (b && !f) w = turn(w)
      else if (b && f) {
        const cf = cnt ? cnt(n) : 1, cb = cnt ? cnt(r) : 1
        if (cb >= RATIO * cf) w = turn(w)
        else if (cf < RATIO * cb) unsure.push([at + len, at + len + w.length])
      }
    }
    out.push(w); len += w.length
  }
  out.push(line.slice(k))
  return out.join('')
}

export function makePasteFix(bidi) {
  const { logical } = makePdfText(bidi)
  return function fix(text, words) {
    const steps = []
    const res = (t, kind, s = [], unsure = []) => ({ text: t, kind, steps: s, unsure })
    const letters = count(text, LETTER), forms = count(text, FORM)
    if (letters + forms < 2) return res(text, 'not Persian')
    const odd = count(text, ODD)
    if (odd > 0.01 * text.length) return res(text, 'not repairable', ['shapes without letters: the file is needed'])
    // typed Arabic yeh, kaf and digits: only in a text that has none of the Persian ones
    let out = fold(text)
    let persian = PERSIAN.test(fold(text, false, false))
    if (forms && !persian) {
      // joined shapes without one Persian letter or digit: the word list says whether it is Persian (pastefix.py);
      // Arabic is left alone, its ي and ك with it
      const [, bo0, f0, n0] = counts(out, words)
      if (n0 < 3 || f0 + bo0 < HIT * n0) return res(text, 'not Persian')
      persian = true
    }
    const table = {}
    for (const [name, ar, fa, t] of [
      ['Arabic ي as ی', /[يى]/, /[یﯼ-ﯿ]/, { 'ي': 'ی', 'ى': 'ی' }],
      ['Arabic ك as ک', /ك/, /[کﮎ-ﮑ]/, { 'ك': 'ک' }],
      ['Arabic-Indic digits as Persian', /[٠-٩]/, /[۰-۹]/, Object.fromEntries(Array.from('٠١٢٣٤٥٦٧٨٩', (c, i) => [c, String.fromCharCode(0x6f0 + i)]))],
    ]) {
      if (persian && ar.test(out) && !fa.test(text)) { Object.assign(table, t); steps.push(name) }
    }
    const keys = Object.keys(table)
    const tr = (s) => (keys.length ? s.replace(new RegExp(`[${keys.join('')}]`, 'g'), (c) => table[c]) : s)
    out = tr(out)
    if (forms) steps.unshift('joined shapes folded to letters')
    let [fo, bo, f, n] = counts(out, words)
    const unsure = []
    if (bo >= 1 && fo <= VISUAL * (fo + bo)) {
      out = tr(fold(text, true)).split('\n').map(logical).join('\n')
      steps.push('lines turned from seen order into reading order')
    } else if (bo >= 2 && bo >= MIXED * (fo + bo)) {
      const lines = [], pairs = inverted(out)
      let at = 0
      for (let l of out.split('\n')) {
        l = brackets(l, pairs)
        l = l.replace(COMMA, '$1$2،')
        l = wordsRound(l, words, at, unsure)
        lines.push(l); at += l.length + 1
      }
      out = lines.join('\n')
      steps.push('words turned round')
    }
    ;[fo, bo, f, n] = counts(out, words)
    if (n >= 5 && f < HIT * n && (steps.length || bo > fo || count(text, FORM)))
      return res(text, 'not repairable', [`${(100 * f / n).toFixed(0)} % of words known after ${steps.join(', ') || 'nothing'}: the file is needed`])
    if (steps.length && steps[steps.length - 1].startsWith('lines turned') && bo >= 2 && bo > LEFT * n)
      return res(text, 'not repairable', [`${bo} words still backwards after the lines were turned: the file is needed`])
    const lone = (out.match(WORD) || []).map(norm).filter((w) => w.length === 1 && w !== 'و').length
    if (lone >= 5 && lone > LONE * (n + lone))
      return res(text, 'not repairable', [`${lone} single letters among ${n} words: the letters are in pieces, the file is needed`])
    // numbers: none is changed; where the text shows it went through an extractor, those it may have turned are marked
    const nums = out.match(NUMBER) || []
    const lead0 = nums.filter((x) => ZERO.includes(x[0])).length, trail0 = nums.filter((x) => ZERO.includes(x[x.length - 1])).length
    // word by word: /\S*\p{Nd}\S*/ tried from every letter of a long run without spaces took 8-12 s on 20,000 characters
    const numbers = () => Array.from(out.matchAll(/\S+/g)).filter((m) => /\p{Nd}/u.test(m[0]) && (m[0].match(/[\p{L}\p{N}]/gu) || []).length >= 2).map((m) => [m.index, m.index + m[0].length])
    let marks = []
    if ((TURNED.test(out) && !PROPER.test(out)) || LEAD.test(out) || (lead0 >= 2 && lead0 > trail0)) marks = numbers()
    else if (steps.length && steps[steps.length - 1] === 'words turned round') marks = [...Array.from(out.matchAll(JOINED), (m) => [m.index, m.index + m[0].length]), ...numbers()]
    const seen = new Set()
    for (const [a, b] of marks) {
      const k = `${a},${b}`
      if (!seen.has(k)) { seen.add(k); unsure.push([a, b]) }
    }
    if (seen.size) steps.push('numbers may be backwards: marked, not changed')
    unsure.sort((a, b) => a[0] - b[0] || a[1] - b[1])
    return res(out, out !== text ? 'repaired' : 'right', steps, unsure)
  }
}
