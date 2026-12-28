// The text of each page of some PDFs as pdf.js gives it (the extractor the browser page would use): bench/pagesets.py.
//   node bench/pagesets_pdfjs.mjs NODE_MODULES FILE.pdf ...   -> {"FILE.pdf": ["page 1 text", ...], ...} on stdout
// Items are joined as they come, a line break where pdf.js marks the end of a line (hasEOL).
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { join } from "node:path";

const [nm, ...files] = process.argv.slice(2);
const pdfjs = await import(pathToFileURL(join(nm, "pdfjs-dist", "legacy", "build", "pdf.mjs")).href);
const out = {};
for (const f of files) {
  const doc = await pdfjs.getDocument({ data: new Uint8Array(readFileSync(f)), verbosity: 0 }).promise;
  const pages = [];
  for (let i = 1; i <= doc.numPages; i++) {
    const tc = await (await doc.getPage(i)).getTextContent();
    pages.push(tc.items.map((it) => (it.str ?? "") + (it.hasEOL ? "\n" : "")).join(""));
  }
  out[f] = pages;
  await doc.cleanup?.();
}
process.stdout.write(JSON.stringify(out));
