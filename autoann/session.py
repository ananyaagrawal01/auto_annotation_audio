"""Session folders: which recordings are there, what may be written, and writing it.

A "pinched" session folder looks like

    VCFROP/LTP123/session_2/
        0.wav 0.lst  1.wav 1.lst ...        one recording (and its word list) per delivery day
        final recall.wav                    (some experiments)
        wordpool.txt  or  ../all_items.txt  the item pool the annotator loads in Penn TotalRecall

The safety rules, all enforced here and nowhere else:

* A recording that already has an ``.ann`` (finished) or ``.par`` (parsed) file is never touched.
* A recording with a ``.tmp`` that a person has worked on is never touched.
* A ``.tmp`` that this program wrote and nobody has edited since may be replaced, only with ``redo``.
* Files are written whole and then moved into place, so Penn TotalRecall never sees half a file.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import __version__
from .annfile import HEADER_START, Mark, format_time, write_ann

DRAFT_TAG = "#autoann"
MARKER_FILE = "AUTOMATED_ANNOT"        # the lab's flag for "uncorrected automatic annotations here"
REPORT_DIR = "auto_annotation"
WORDPOOL_NAMES = ("wordpool.txt", "all_items.txt", "RAM_wordpool.txt")

TODO, ANNOTATED, PARSED, IN_PROGRESS, OWN_DRAFT = "todo", "annotated", "parsed", "in progress", "own draft"


@dataclass
class Recording:
    wav: Path
    session_dir: Path
    label: str                        # "LTP123/session_2"
    lst: Path | None = None
    wordpool: Path | None = None

    @property
    def stem(self) -> str:
        return self.wav.stem

    def sibling(self, ext: str) -> Path:
        return self.wav.with_name(self.wav.stem + "." + ext)

    @property
    def name(self) -> str:
        return f"{self.label}/{self.wav.name}"


def _natural(s: str):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", s)]


def is_recall_name(stem: str) -> bool:
    """Recordings annotated by default: numbered lists and final free recall."""
    s = stem.lower()
    return s.isdigit() or s.startswith("final") or s == "ffr"


def find_wordpool(session_dir: Path, explicit: str | Path | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"wordpool file not found: {p}")
        return p
    for d in (session_dir, session_dir.parent, session_dir.parent.parent):
        if not d.is_dir():
            continue
        files = {f.name.lower(): f for f in d.iterdir() if f.is_file()}
        for name in WORDPOOL_NAMES:
            if name.lower() in files:
                return files[name.lower()]
        cands = sorted(f for n, f in files.items() if "wordpool" in n and n.endswith(".txt"))
        if len(cands) == 1:
            return cands[0]
    return None


def _wavs_in(d: Path) -> list[Path]:
    return sorted((f for f in d.iterdir() if f.is_file() and f.suffix.lower() == ".wav" and not f.name.startswith(".")),
                  key=lambda f: _natural(f.name))


def find_recordings(path: str | Path, wordpool: str | Path | None = None, every_wav: bool = False,
                    max_depth: int = 3) -> tuple[list[Recording], list[Path]]:
    """Recordings under `path` (a .wav, a session folder, a subject folder or an experiment
    folder). Returns (recordings, wav files left out because they are not recall recordings)."""
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"no such file or folder: {path}")
    recs: list[Recording] = []
    skipped: list[Path] = []

    def label_of(d: Path) -> str:
        d = d.resolve()
        return f"{d.parent.name}/{d.name}" if d.parent.name else d.name

    def add_dir(d: Path) -> bool:
        wavs = _wavs_in(d)
        if not wavs:
            return False
        wp = find_wordpool(d, wordpool)
        for w in wavs:
            if not every_wav and not is_recall_name(w.stem):
                skipped.append(w)
                continue
            lst = w.with_name(w.stem + ".lst")
            recs.append(Recording(w, d, label_of(d), lst if lst.is_file() else None, wp))
        return True

    if path.is_file():
        if path.suffix.lower() != ".wav":
            raise ValueError(f"not a .wav file: {path}")
        d = path.parent
        lst = path.with_name(path.stem + ".lst")
        recs.append(Recording(path, d, label_of(d), lst if lst.is_file() else None, find_wordpool(d, wordpool)))
        return recs, skipped

    def walk(d: Path, depth: int):
        if add_dir(d) or depth >= max_depth:
            return
        for sub in sorted((s for s in d.iterdir() if s.is_dir() and not s.name.startswith(".") and s.name != REPORT_DIR),
                          key=lambda s: _natural(s.name)):
            walk(sub, depth + 1)

    walk(path, 0)
    return recs, skipped


# ---- what state is a recording in? -------------------------------------------------

def _body_digest(lines: list[str]) -> str:
    body = "\n".join(l.rstrip("\r\n") for l in lines if l.strip() and not l.startswith("#"))
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:16]


def draft_is_untouched(tmp: Path) -> bool:
    """True if `tmp` was written by this program and no annotation in it has been added,
    removed or changed since (Penn TotalRecall rewrites the file on every edit)."""
    try:
        lines = tmp.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    if not lines or not lines[0].startswith(DRAFT_TAG):
        return False
    m = re.search(r"check=([0-9a-f]{16})", lines[0])
    return bool(m) and m.group(1) == _body_digest(lines)


def state_of(rec: Recording) -> str:
    if rec.sibling("ann").exists():
        return ANNOTATED
    if rec.sibling("par").exists():
        return PARSED
    tmp = rec.sibling("tmp")
    if tmp.exists():
        return OWN_DRAFT if draft_is_untouched(tmp) else IN_PROGRESS
    return TODO


# ---- writing -------------------------------------------------------------------------

def _mark_lines(marks: list[Mark]) -> list[str]:
    out = []
    for m in sorted(marks, key=lambda m: m.time_ms):
        out.append(f"{format_time(max(0.0, m.time_ms))}\t{m.num}\t{m.word}")
    return out


def draft_text(marks: list[Mark], engine_note: str) -> str:
    """A draft for Penn TotalRecall. It deliberately has no Penn TotalRecall header:
    the program adds its own, with the annotator's name, the first time a person
    changes anything, and keeps the '#autoann' line underneath as a record of where
    the marks came from."""
    body = _mark_lines(marks)
    when = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    head = (f"{DRAFT_TAG} {__version__} automatic draft, not yet checked by a person. {engine_note}. "
            f"Written {when}. check={_body_digest(body)}")
    assert HEADER_START not in head
    return "\n".join([head, ""] + body) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    part = path.with_name(path.name + ".writing")
    with open(part, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(part, path)


@dataclass
class WriteResult:
    path: Path | None
    wrote: bool
    reason: str = ""


def write_draft(rec: Recording, marks: list[Mark], engine_note: str, redo: bool = False,
                as_ann: bool = False) -> WriteResult:
    """Write the draft next to the recording, if that is allowed (see module docstring)."""
    st = state_of(rec)
    if st == ANNOTATED:
        return WriteResult(None, False, "already has a finished .ann")
    if st == PARSED:
        return WriteResult(None, False, "already has a .par")
    if st == IN_PROGRESS:
        return WriteResult(None, False, "a person has an annotation in progress (.tmp)")
    if st == OWN_DRAFT and not redo:
        return WriteResult(None, False, "automatic draft already there (use --redo to replace it)")
    tmp = rec.sibling("tmp")
    if as_ann:
        out = rec.sibling("ann")
        if st == OWN_DRAFT:
            tmp.unlink()                       # .ann and .tmp must never exist together
        write_ann(out, [Mark(max(0.0, m.time_ms), m.num, m.word) for m in marks],
                  annotator=f"autoann {__version__} (automatic, not checked by a person)", extra_header=[engine_note])
        (rec.session_dir / MARKER_FILE).write_text(
            "Annotations in this folder were written by autoann and have not been corrected by a person.\n"
            "Remove this file once they have been.\n", encoding="utf-8")
        return WriteResult(out, True)
    _atomic_write(tmp, draft_text(marks, engine_note))
    if rec.sibling("ann").exists():            # someone finished the file while we were working
        tmp.unlink()
        return WriteResult(None, False, "a finished .ann appeared while working; draft withdrawn")
    return WriteResult(tmp, True)


def remove_drafts(recs: list[Recording]) -> list[Path]:
    """Delete this program's untouched drafts (never anything a person has edited)."""
    gone = []
    for r in recs:
        tmp = r.sibling("tmp")
        if tmp.exists() and draft_is_untouched(tmp):
            tmp.unlink()
            gone.append(tmp)
    return gone
