"""Where the reader's files are, for someone who only installed Khatkhan.

    khatkhan fetch                      # once: download the release and check every file against khatkhan/release.json
    khatkhan fetch --from FILE.zip      # the same from a file carried over by hand, with no network at all
    khatkhan where                      # the folder in use

Only `fetch` ever uses the network, and only when asked: reading a page never does. Files are looked for in
KHATKHAN_DATA/models/khatkhan, then KHATKHAN_DATA/models/<the release's name>, then the user's own data folder, where fetch puts
them. release.json, written by train/release.py, is part of the package: a download that differs from it in one byte
is not used.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
import zlib
from pathlib import Path

RELEASE = json.loads((Path(__file__).parent / "release.json").read_text(encoding="utf-8"))
NAME = RELEASE["name"]


def user_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "khatkhan" / NAME


def candidates() -> list[Path]:
    v = os.environ.get("KHATKHAN_DATA")
    mine = [Path(v).expanduser() / "models" / n for n in ("khatkhan", NAME)] if v else []
    return mine + [user_dir()]


def folder() -> Path:
    for d in candidates():
        if (d / "rec.onnx").exists():
            return d
    raise SystemExit("Khatkhan's model is not on this computer yet. Get it once with:  khatkhan fetch\n"
                     "(or give a folder with --model DIR; looked in " + ", ".join(map(str, candidates())) + ")")


def nastaliq(model: Path | None = None) -> Path:
    """The Nastaliq reader: beside the reader in a release, else the folder of that name in KHATKHAN_DATA."""
    v = os.environ.get("KHATKHAN_DATA")
    ds = [(model or folder()) / "nastaliq"] + ([Path(v).expanduser() / "models" / RELEASE["nastaliq"]] if v else [])
    for d in ds:
        if (d / "rec.onnx").exists():
            return d
    raise SystemExit("no Nastaliq reader in " + " or ".join(map(str, ds)))


def unpack(z: Path, out: Path):
    """The files release.json names, all checked before the first is written; whatever else the zip holds is ignored."""
    files, wrong = {}, f"{z.name} is damaged or is not the release this version of Khatkhan wants ({NAME})"
    try:
        with zipfile.ZipFile(z) as f:
            for rel, want in RELEASE["files"].items():
                if f.getinfo(rel).file_size != want["size"]:
                    raise SystemExit(f"{wrong}: {rel}. Nothing was installed.")
                files[rel] = f.read(rel)
                if hashlib.sha256(files[rel]).hexdigest() != want["sha256"]:
                    raise SystemExit(f"{wrong}: {rel}. Nothing was installed.")
    except (zipfile.BadZipFile, zlib.error, KeyError) as e:
        raise SystemExit(f"{wrong}: {e}. Nothing was installed.")
    # rec.onnx last: folder() takes a folder for whole when it is there
    for rel in sorted(files, key=lambda r: r == "rec.onnx"):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        part = p.with_name(p.name + ".part")
        part.write_bytes(files[rel]); part.replace(p)


def fetch(argv: list[str]) -> int:
    out = user_dir()
    if "--from" in argv:
        i = argv.index("--from") + 1
        if i >= len(argv) or not Path(argv[i]).is_file():
            print("--from needs the release's zip file", file=sys.stderr); return 2
        unpack(Path(argv[i]), out)
    else:
        url = os.environ.get("KHATKHAN_RELEASE_URL") or RELEASE.get("url")
        if not url:
            print("this version has no released model yet; use --from FILE.zip or --model DIR", file=sys.stderr); return 1
        import urllib.request
        from khatkhan.tmp import tempdir
        with tempdir("fetch") as d:
            z = d / "release.zip"
            print(f"{url}  ({sum(f['size'] for f in RELEASE['files'].values()) / 1e6:.0f} MB)")
            try:
                with urllib.request.urlopen(url, timeout=60) as r, open(z, "wb") as f:
                    while b := r.read(1 << 20):
                        f.write(b)
            except OSError as e:        # urllib's errors and a dropped connection alike
                print(f"the download failed: {e}", file=sys.stderr); return 1
            unpack(z, out)
    print(out)
    return 0
