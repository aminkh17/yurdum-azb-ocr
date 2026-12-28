# Khatkhan in the browser

The Python reader in plain JavaScript modules, on onnxruntime-web: the picture is read on the visitor's own computer.

| file | what it does |
|---|---|
| `khatkhan.js` | `Reader`: finds and reads the lines of a page (`Reader.create(...)`, `readPage(img)`) |
| `numbers.js` | the second reader of numbers, and raised footnote numbers |
| `document.js`, `sheet.js`, `flat.js` | from lines to a laid-out page; a photographed page put flat |
| `convert.js`, `typeset.js`, `docx.js` | pages to a typed PDF or a Word file |
| `pdftext.js`, `pastefix.js` | the text of typed PDFs, and pasted text that came out backwards |
| `index.html`, `demo.js`, `worker.js` | a bare page to try it on, and an example of how the modules are used |

To try it (Node 20 or newer; the model comes from `khatkhan fetch`, see the main README):

    cd browser
    npm ci
    node build.mjs "$(khatkhan where)"      # fills vendor/ and models/
    python3 -m http.server 8000              # then open http://localhost:8000/

The page contacts nothing but the server it came from. It reads on one thread; a server that sends
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` lets it use four.

To hold the JavaScript against the Python reader on pages of your own (from the main folder, with the Python package installed):

    python browser/test/reference.py mypages MODEL_DIR page1.jpg page2.png
    KHATKHAN_MODEL=MODEL_DIR node browser/test/compare.mjs mypages            # or: ... mypages ort-web
