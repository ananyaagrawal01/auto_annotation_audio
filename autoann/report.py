"""Review sheets: what was written, and where a person should look first.

Each drafted recording leaves a small JSON record in ``<session>/auto_annotation/``;
``review.txt`` and ``marks.csv`` are rebuilt from all the records there, so drafting
a session in several goes still gives one complete sheet.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import __version__

VOC, NUMBER, INTRUSION, ITEM, NOTE = "VOC", "NUMBER", "INTRUSION", "ITEM", "NOTE"


@dataclass
class Outcome:
    """What happened to one recording."""
    name: str                      # "LTP123/session_2/0.wav"
    wav: Path
    status: str                    # "drafted", "skipped", "failed"
    reason: str = ""
    out_path: Path | None = None
    rows: list[dict] = field(default_factory=list)     # one per event (see event_rows)
    n_marks: int = 0
    duration_s: float = 0.0
    seconds: float = 0.0
    settings: str = ""
    written: str = ""

    @property
    def flagged(self) -> list[dict]:
        return [r for r in self.rows if r["flags"]]


def event_rows(events) -> list[dict]:
    return [{"time_ms": round(e.mark_ms or e.onset_ms, 1), "num": e.num, "word": e.text, "kind": e.kind,
             "confidence": round(e.confidence, 2), "end_ms": round(e.end_ms), "extra_marks": e.n_cont,
             "onset_method": e.unit.how if e.unit else "", "heard": e.heard, "flags": list(e.flags)} for e in events]


def clock(ms: float) -> str:
    s = ms / 1000.0
    return f"{int(s // 60)}:{s % 60:05.2f}"


def _what(r: dict) -> str:
    if r["kind"] == VOC:
        return "<>"
    if r["kind"] == NOTE:
        return f"(no mark) {r['heard']}"
    if r["kind"] == NUMBER:
        return f"{r['word']} (value)"
    if r["kind"] == INTRUSION:
        return f"{r['word']} (not in wordpool)"
    return r["word"]


# ---- per-recording records --------------------------------------------------------

def save_record(report_dir: Path, o: Outcome) -> None:
    report_dir.mkdir(exist_ok=True)
    rec = {"recording": o.wav.name, "name": o.name, "draft": o.out_path.name if o.out_path else None, "version": __version__,
           "settings": o.settings, "written": o.written, "duration_s": round(o.duration_s, 2), "n_marks": o.n_marks,
           "seconds": round(o.seconds, 1), "events": o.rows}
    (report_dir / f"{o.wav.stem}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


def _natural(s: str):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", s)]


def load_records(report_dir: Path) -> list[Outcome]:
    out = []
    for f in sorted(report_dir.glob("*.json"), key=lambda f: _natural(f.stem)):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            out.append(Outcome(d["name"], report_dir.parent / d["recording"], "drafted", "", None, d["events"], d["n_marks"],
                               d["duration_s"], d.get("seconds", 0.0), d.get("settings", ""), d.get("written", "")))
        except (ValueError, KeyError, OSError):
            continue
    return out


# ---- the sheet ------------------------------------------------------------------------

def review_text(label: str, outcomes: list[Outcome], others: list[Outcome] = ()) -> str:
    n_marks = sum(o.n_marks for o in outcomes)
    n_flag = sum(len(o.flagged) for o in outcomes)
    settings = sorted({o.settings for o in outcomes if o.settings})
    L = [f"{label}: automatic draft annotations (autoann {__version__})",
         f"Sheet written {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}." + (f" {settings[0]}." if len(settings) == 1 else ""),
         "",
         f"{len(outcomes)} recording(s) drafted, {n_marks} marks, {n_flag} of them flagged below.",
         "",
         "What to do: open each recording in Penn TotalRecall as usual. The draft marks are",
         "already there. Listen to the whole recording, fix anything that is wrong (wrong",
         "word, missing or extra mark, mark in the wrong place), then mark it complete.",
         "The flagged marks are the ones the program was least sure of. It also makes",
         "mistakes it does not flag, so the unflagged marks need checking too.",
         ""]
    for o in outcomes:
        L.append(f"{o.wav.name}  ({o.duration_s:.0f} s): {o.n_marks} marks, {len(o.flagged)} flagged")
        if not o.rows:
            L.append("      no speech found. If the recording really is silent, just mark it complete.")
        for r in o.flagged:
            L.append(f"   {clock(r['time_ms']):>8}  {r['time_ms']:9.0f} ms  {_what(r)}")
            for f in r["flags"]:
                L.append(f"                              - {f}")
        L.append("")
    notes = [o for o in others if o.status in ("skipped", "failed")]
    if notes:
        L.append("Not drafted in the latest run:")
        for o in notes:
            L.append(f"   {o.wav.name}: {o.status}, {o.reason}")
    return "\n".join(L).rstrip() + "\n"


CSV_FIELDS = ["recording", "time_ms", "wordpool_number", "word", "kind", "confidence", "end_ms",
              "extra_marks", "onset_method", "heard", "flags"]


def marks_csv(outcomes: list[Outcome]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_FIELDS)
    for o in outcomes:
        for r in o.rows:
            if r["kind"] == NOTE:
                continue
            w.writerow([o.wav.name, f"{r['time_ms']:.1f}", r["num"], r["word"], r["kind"], f"{r['confidence']:.2f}", r["end_ms"],
                        r["extra_marks"], r["onset_method"], r["heard"], " | ".join(r["flags"])])
    return buf.getvalue()


def write_sheet(session_dir: Path, report_dir: Path, label: str, latest: list[Outcome]) -> Path:
    """Rebuild review.txt and marks.csv from every record whose draft is still a draft."""
    recs = []
    for o in load_records(report_dir):
        if o.wav.with_name(o.wav.stem + ".tmp").exists() or o.wav.with_name(o.wav.stem + ".ann").exists():
            recs.append(o)
    (report_dir / "review.txt").write_text(review_text(label, recs, latest), encoding="utf-8")
    (report_dir / "marks.csv").write_text(marks_csv(recs), encoding="utf-8")
    return report_dir / "review.txt"


def one_line(o: Outcome) -> str:
    if o.status == "skipped":
        return f"  {o.name}: skipped, {o.reason}"
    if o.status == "failed":
        return f"  {o.name}: FAILED, {o.reason}"
    words = sum(1 for r in o.rows if r["kind"] in (ITEM, INTRUSION))
    values = sum(1 for r in o.rows if r["kind"] == NUMBER)
    vocs = sum(1 for r in o.rows if r["kind"] == VOC)
    bits = [f"{words} words"]
    if values:
        bits.append(f"{values} values")
    if vocs:
        bits.append(f"{vocs} vocalizations")
    return f"  {o.name}: {', '.join(bits)} ({len(o.flagged)} flagged, {o.seconds:.0f} s)"
