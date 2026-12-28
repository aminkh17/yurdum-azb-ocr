"""Khatkhan's one helper for temporary folders: every temp folder the code makes comes from here.

    from khatkhan.tmp import tempdir
    with tempdir("pdfimages") as d:      # a Path; removed when the block ends, also on an error or Ctrl-C
        ...

Why one helper: folders left behind by killed runs fill a disk. Folders from here are named khatkhan-<tag>-XXXX in the
system temp folder, so a leftover is always recognisable as Khatkhan's, and they are removed:
  - when the block ends, normally or by an exception (including KeyboardInterrupt);
  - on SIGTERM too (kill, a tmux window closing, a timeout): Python skips `finally` on SIGTERM by default, so the
    first tempdir() turns SIGTERM into SystemExit in the main thread;
  - after a kill -9 or a power cut nothing runs, so `python -m khatkhan.tmp sweep` removes khatkhan-* folders older
    than a day.
Downloads, models and generated data never go here: they belong in KHATKHAN_DATA.
"""
from __future__ import annotations

import shutil
import signal
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

PREFIX = "khatkhan-"


def _term_to_exit():
    """SIGTERM -> SystemExit, so `finally` blocks (and the cleanup below) run; only if nobody set a handler."""
    if threading.current_thread() is not threading.main_thread():
        return
    if signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
        signal.signal(signal.SIGTERM, lambda s, f: sys.exit(128 + s))


@contextmanager
def tempdir(tag: str = "tmp"):
    _term_to_exit()
    d = Path(tempfile.mkdtemp(prefix=f"{PREFIX}{tag}-"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def leftovers(older_than_h: float = 24.0):
    """Khatkhan temp folders and files older than the given hours: what a killed process left behind."""
    cut = time.time() - older_than_h * 3600
    roots = {Path(tempfile.gettempdir()), Path("/tmp")}
    out = []
    for root in roots:
        try:
            for p in root.iterdir():
                if p.name.startswith((PREFIX, "khatkhan_")) and p.lstat().st_mtime < cut:
                    out.append(p)
        except OSError:
            pass
    return sorted(set(out))


def sweep(older_than_h: float = 24.0) -> list[Path]:
    gone = []
    for p in leftovers(older_than_h):
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
        gone.append(p)
    return gone


if __name__ == "__main__":
    if sys.argv[1:2] == ["sweep"]:
        h = float(sys.argv[2]) if len(sys.argv) > 2 else 24.0
        for p in sweep(h):
            print(f"removed {p}")
    else:
        for p in leftovers(float(sys.argv[1]) if len(sys.argv) > 1 else 0):
            print(p)
