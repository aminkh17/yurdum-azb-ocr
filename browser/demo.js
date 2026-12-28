// The bare page's own script: a picture in, the text out with its unsure words marked, a typed PDF on request.
import { LINE_CONF, DIGIT_CONF } from './khatkhan.js'
import { raisedIn } from './numbers.js'

const $ = (id) => document.getElementById(id)
const MAX_SIDE = 2560      // larger pictures are shrunk to this before reading, as the benchmark does
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
let image = null, name = ''

function lineShown(l) {
  const p = document.createElement('p')
  const said = l.edition || l.text, spans = l.unsure.map((s) => [...s])
  if (l.weakestDigit !== null && l.weakestDigit < DIGIT_CONF) for (const m of said.matchAll(/\S*\p{Nd}\S*/gu)) spans.push([m.index, m.index + m[0].length])
  const [text, moved] = raisedIn(said, l.raised, spans)          // footnote numbers in their places
  let last = 0
  for (const [a, b] of moved.sort((x, y) => x[0] - y[0] || x[1] - y[1])) {
    if (a < last) continue
    const mark = document.createElement('mark')
    mark.textContent = text.slice(a, b)
    p.append(text.slice(last, a), mark); last = b
  }
  p.append(text.slice(last))
  if (l.conf < LINE_CONF || l.nastaliq) p.className = 'doubt'
  return p
}

worker.onerror = (e) => { $('status').textContent = `Error: ${e.message}` }
worker.onmessage = ({ data: m }) => {
  if (m.type === 'ready') { $('status').textContent = 'Ready.'; $('file').disabled = false }
  if (m.type === 'progress') $('status').textContent = `Reading: ${m.stage} ${m.done} of ${m.total}`
  if (m.type === 'lines') {
    $('text').replaceChildren(...m.lines.map(lineShown))
    $('status').textContent = `${m.lines.length} lines in ${(m.ms / 1000).toFixed(1)} s.`
    $('file').disabled = $('pdf').disabled = false
  }
  if (m.type === 'pdf') {
    const a = document.createElement('a')
    a.href = URL.createObjectURL(m.blob); a.download = `${name}.pdf`; a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 60000)
    $('status').textContent = `PDF made in ${(m.ms / 1000).toFixed(1)} s.`
    $('file').disabled = $('pdf').disabled = false
  }
  if (m.type === 'error') { $('status').textContent = `Error: ${m.message}`; $('file').disabled = false; $('pdf').disabled = !image }
}

$('file').onchange = async () => {
  const f = $('file').files[0]
  if (!f) return
  image = null; $('text').replaceChildren(); $('pdf').disabled = true
  let bmp
  try { bmp = await createImageBitmap(f, { imageOrientation: 'from-image' }) } catch { $('status').textContent = 'This file is no picture the browser can open.'; return }
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height)), w = Math.round(bmp.width * s), h = Math.round(bmp.height * s)
  const g = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true })
  g.fillStyle = '#fff'; g.fillRect(0, 0, w, h)
  g.imageSmoothingQuality = 'high'; g.drawImage(bmp, 0, 0, w, h)
  const rgba = g.getImageData(0, 0, w, h).data, data = new Uint8Array(w * h * 3)
  for (let i = 0, k = 0; i < rgba.length; i += 4) { data[k++] = rgba[i]; data[k++] = rgba[i + 1]; data[k++] = rgba[i + 2] }
  image = { w, h, c: 3, data }; name = f.name.replace(/\.[^.]*$/, '')
  $('file').disabled = true; $('status').textContent = 'Reading…'
  worker.postMessage({ type: 'read', image })
}
$('pdf').onclick = () => {
  $('file').disabled = $('pdf').disabled = true; $('status').textContent = 'Making the PDF…'
  worker.postMessage({ type: 'pdf', image, title: name })
}
