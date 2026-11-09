"""Reading and writing Penn TotalRecall annotation files (.ann / .tmp).

Format (tab separated), after a header of '#' comment lines and one blank line:

    <onset in ms, float>\t<wordpool number, or -1>\t<WORD>

* wordpool number is the 1-based LINE number of the word in wordpool.txt
  (Penn TotalRecall counts lines, blank lines included); -1 means "not in the wordpool".
* ``<>`` is a vocalization mark.
* ``.ann`` is a completed file; ``.tmp`` is an in-progress file that Penn TotalRecall
  opens for editing and renames to ``.ann`` when the annotator marks it complete.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

HEADER_START = "#Begin Header. [Do not edit before this line. Never edit with an instance of the program open.]"
VOCALIZATION = "<>"


@dataclass
class Mark:
    """One annotation line."""
    time_ms: float
    num: int
    word: str

    @property
    def is_vocalization(self) -> bool:
        return self.word == VOCALIZATION

    @property
    def is_number(self) -> bool:
        return self.word.isdigit()


def read_ann(path: str | Path) -> list[Mark]:
    """Parse an annotation file the same way Penn TotalRecall and the lab's event
    parsers do: skip '#' lines, take time / number / rest-of-line."""
    marks: list[Mark] = []
    with open(path, encoding="latin1") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            try:
                t = float(parts[0])
                n = int(parts[1])
            except ValueError:
                continue
            word = parts[2].strip()
            # tolerate trailing "[explanation]" columns used in training files
            if "[" in word and not word.startswith("["):
                word = word.split("[")[0].strip()
            marks.append(Mark(t, n, word.upper()))
    marks.sort(key=lambda m: m.time_ms)
    return marks


def annotator_of(path: str | Path) -> str | None:
    try:
        with open(path, encoding="latin1") as f:
            for line in f:
                if line.startswith("#Annotator:"):
                    return line.split(":", 1)[1].strip()
                if not line.startswith("#"):
                    break
    except OSError:
        pass
    return None


def format_time(t_ms: float) -> str:
    # Penn TotalRecall writes Java doubles; any plain decimal parses the same.
    s = f"{max(0.0, t_ms):.4f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def write_ann(path: str | Path, marks: list[Mark], annotator: str, extra_header: list[str] | None = None) -> None:
    """Write marks in Penn TotalRecall format. Refuses nothing by itself: callers
    decide whether a file may be replaced (see session.write_draft)."""
    now = datetime.now().astimezone()
    lines = [
        HEADER_START,
        f"#Annotator: {annotator}",
        "#UTC Locally Formatted: " + now.strftime("%B %d, %Y") + "\t" + now.strftime("%I:%M:%S %p %Z").lstrip("0"),
        f"#UNIX: {int(time.time())}",
        "#Program Version: autoann",
    ]
    for h in extra_header or []:
        lines.append("#" + h.replace("\n", " "))
    lines.append("")
    for m in sorted(marks, key=lambda m: m.time_ms):
        lines.append(f"{format_time(m.time_ms)}\t{m.num}\t{m.word}")
    tmp = str(path) + ".writing"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)
