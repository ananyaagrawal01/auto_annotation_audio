"""Score automatic annotations against human ones.

The comparison follows the lab's own Annotation Gauntlet checker
(annotation_gauntlet/verify_annotation.py) so the numbers mean what annotators
already know them to mean:

* each human ("QC") mark looks for the automatic mark with the same word that is
  closest in time (within 1 s); if that mark is still free it is a MATCH;
* a QC mark with no same-word partner but with some other automatic mark within
  25 ms is a MISMATCH (right place, wrong label); otherwise it is QC-only (missed);
* automatic marks left over are test-only (extra);
* a MATCH more than 25 ms away from the QC mark is a timing error.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median

from .annfile import Mark

TOLERANCE_MS = 25.0
MAX_MATCH_MS = 1000.0

MATCH, MISMATCH, QC_ONLY, TEST_ONLY = "match", "mismatch", "qc_only", "test_only"


@dataclass
class Cmp:
    kind: str
    qc: Mark | None = None
    test: Mark | None = None

    @property
    def diff(self) -> float | None:          # test - qc (positive = automatic mark is late)
        if self.qc is not None and self.test is not None:
            return self.test.time_ms - self.qc.time_ms
        return None

    @property
    def is_voc(self) -> bool:
        m = self.qc if self.qc is not None else self.test
        return m.is_vocalization


def compare(test: list[Mark], qc: list[Mark], tolerance_ms: float = TOLERANCE_MS) -> list[Cmp]:
    used = [False] * len(test)
    out: list[Cmp] = []

    def nonmatch(q: Mark, claim: bool) -> Cmp:
        if test:
            j = min(range(len(test)), key=lambda k: abs(test[k].time_ms - q.time_ms))
            if abs(test[j].time_ms - q.time_ms) < tolerance_ms:
                if claim:
                    used[j] = True
                return Cmp(MISMATCH, q, test[j])
        return Cmp(QC_ONLY, q)

    for q in qc:
        same = [k for k, t in enumerate(test) if t.word == q.word]
        if not same:
            out.append(nonmatch(q, True))
            continue
        j = min(same, key=lambda k: abs(test[k].time_ms - q.time_ms))
        if abs(test[j].time_ms - q.time_ms) > MAX_MATCH_MS:
            out.append(nonmatch(q, False))
            continue
        if not used[j]:
            used[j] = True
            out.append(Cmp(MATCH, q, test[j]))
        else:
            out.append(Cmp(QC_ONLY, q))
    for k, t in enumerate(test):
        if not used[k]:
            out.append(Cmp(TEST_ONLY, None, t))
    return out


@dataclass
class Summary:
    n_qc_words: int = 0
    n_qc_vocs: int = 0
    words_only_qc: int = 0
    words_only_test: int = 0
    vocs_only_qc: int = 0
    vocs_only_test: int = 0
    word_mismatch: int = 0
    voc_mismatch: int = 0
    timing_words: int = 0
    timing_vocs: int = 0
    word_diffs: list[float] = field(default_factory=list)
    voc_diffs: list[float] = field(default_factory=list)
    n_qc_numbers: int = 0
    numbers_matched: int = 0
    tolerance_ms: float = TOLERANCE_MS

    def add(self, cmps: list[Cmp]) -> None:
        for c in cmps:
            if c.qc is not None:
                if c.qc.is_vocalization:
                    self.n_qc_vocs += 1
                else:
                    self.n_qc_words += 1
                    if c.qc.is_number:
                        self.n_qc_numbers += 1
                        if c.kind == MATCH:
                            self.numbers_matched += 1
            if c.kind == QC_ONLY:
                if c.qc.is_vocalization:
                    self.vocs_only_qc += 1
                else:
                    self.words_only_qc += 1
            elif c.kind == TEST_ONLY:
                if c.test.is_vocalization:
                    self.vocs_only_test += 1
                else:
                    self.words_only_test += 1
            elif c.kind == MISMATCH:
                if c.qc.is_vocalization:
                    self.voc_mismatch += 1
                else:
                    self.word_mismatch += 1
            elif c.kind == MATCH:
                (self.voc_diffs if c.qc.is_vocalization else self.word_diffs).append(c.diff)
                if abs(c.diff) > self.tolerance_ms:
                    if c.qc.is_vocalization:
                        self.timing_vocs += 1
                    else:
                        self.timing_words += 1

    # ---- derived ----
    @property
    def words_found(self) -> int:
        return len(self.word_diffs)

    @property
    def edits_needed(self) -> int:
        """Marks a reviewer would have to add, delete, retype or move."""
        return (self.words_only_qc + self.words_only_test + self.vocs_only_qc + self.vocs_only_test
                + self.word_mismatch + self.voc_mismatch + self.timing_words + self.timing_vocs)

    def text(self, title: str = "") -> str:
        def pct(a, b):
            return f"{100.0 * a / b:5.1f}%" if b else "   n/a"

        def within(d, tol):
            return pct(sum(1 for v in d if abs(v) <= tol), len(d))

        L = []
        if title:
            L.append(title)
        L.append(f"Total words in QC: {self.n_qc_words}" + (f"   (of which spoken values: {self.n_qc_numbers})" if self.n_qc_numbers else ""))
        L.append(f"Total vocalizations in QC: {self.n_qc_vocs}")
        L.append("")
        L.append(f"Words found with the right label:   {self.words_found:4d} ({pct(self.words_found, self.n_qc_words)})")
        if self.n_qc_numbers:
            L.append(f"  spoken values with the right number: {self.numbers_matched:4d} ({pct(self.numbers_matched, self.n_qc_numbers)})")
        L.append(f"Words only in QC (missed):          {self.words_only_qc:4d} ({pct(self.words_only_qc, self.n_qc_words)})")
        L.append(f"Words only in test (extra):         {self.words_only_test:4d} ({pct(self.words_only_test, self.n_qc_words)})")
        L.append(f"Mismatches on words:                {self.word_mismatch:4d} ({pct(self.word_mismatch, self.n_qc_words)})")
        L.append(f"Timing errors on words (> {self.tolerance_ms:.0f} ms):   {self.timing_words:4d} ({pct(self.timing_words, self.n_qc_words)})")
        L.append("")
        L.append(f"Vocalizations only in QC (missed):  {self.vocs_only_qc:4d} ({pct(self.vocs_only_qc, self.n_qc_vocs)})")
        L.append(f"Vocalizations only in test (extra): {self.vocs_only_test:4d} ({pct(self.vocs_only_test, self.n_qc_vocs)})")
        L.append(f"Mismatches on vocalizations:        {self.voc_mismatch:4d} ({pct(self.voc_mismatch, self.n_qc_vocs)})")
        L.append(f"Timing errors on vocalizations:     {self.timing_vocs:4d} ({pct(self.timing_vocs, self.n_qc_vocs)})")
        L.append("")
        if self.word_diffs:
            d = self.word_diffs
            L.append(f"Word onsets (automatic - human), n={len(d)}: median {median(d):+.1f} ms, "
                     f"median |error| {median(abs(v) for v in d):.1f} ms; within 10 ms {within(d, 10)}, "
                     f"25 ms {within(d, 25)}, 50 ms {within(d, 50)}, 100 ms {within(d, 100)}")
        if self.voc_diffs:
            d = self.voc_diffs
            L.append(f"Vocalization onsets, n={len(d)}: median {median(d):+.1f} ms, "
                     f"median |error| {median(abs(v) for v in d):.1f} ms; within 25 ms {within(d, 25)}, 100 ms {within(d, 100)}")
        total = self.n_qc_words + self.n_qc_vocs
        L.append(f"Marks a reviewer would need to add, delete, retype or move: {self.edits_needed} "
                 f"(human file has {total} marks)")
        return "\n".join(L)


def describe(cmps: list[Cmp], tolerance_ms: float = TOLERANCE_MS) -> list[str]:
    """One line per disagreement, for the per-file detail listing."""
    out = []
    for c in sorted(cmps, key=lambda c: (c.qc or c.test).time_ms):
        if c.kind == MATCH and abs(c.diff) <= tolerance_ms:
            continue
        if c.kind == MATCH:
            out.append(f"  timing   {c.qc.time_ms:9.0f}  {c.qc.word:14s} automatic mark is {c.diff:+.0f} ms off")
        elif c.kind == MISMATCH:
            out.append(f"  label    {c.qc.time_ms:9.0f}  human {c.qc.word}  /  automatic {c.test.word}")
        elif c.kind == QC_ONLY:
            out.append(f"  missed   {c.qc.time_ms:9.0f}  {c.qc.word}")
        else:
            out.append(f"  extra    {c.test.time_ms:9.0f}  {c.test.word}")
    return out


# ---- Value Courier pairs -------------------------------------------------------------

def pairs(marks: list[Mark], voc_breaks: bool = False) -> list[list]:
    """[word, value or None, time_ms] for every recalled word.

    Default: the VCFROP event parser's reading (vcfrop_log_parser.py): a numeral
    belongs to the most recent word before it, and a later numeral for the same word
    replaces an earlier one.

    voc_breaks=True: the lab's analysis reading (ValueCourierAnalysis/vcfrop/rawio.py):
    the same, except that a vocalization between a word and a numeral breaks the pair,
    so that numeral is attached to nothing."""
    out: list[list] = []
    open_word = False
    for m in sorted(marks, key=lambda m: m.time_ms):
        if m.is_vocalization:
            if voc_breaks:
                open_word = False
            continue
        if m.is_number:
            if out and (open_word or not voc_breaks):
                out[-1][1] = int(m.word)
        else:
            out.append([m.word, None, m.time_ms])
            open_word = True
    return out


@dataclass
class PairSummary:
    n_words: int = 0            # words in the human file
    same: int = 0               # same word, same value (or both without a value)
    value_differs: int = 0      # same word, different value
    word_missing: int = 0       # the automatic file has no such word nearby
    extra_words: int = 0        # automatic words with no human counterpart
    n_with_value: int = 0       # human words that carry a value
    value_right: int = 0        # ... whose value the automatic file reproduces
    voc_breaks: bool = False    # which reading of the files (see `pairs`)

    def add(self, test: list[Mark], qc: list[Mark]) -> None:
        tp, qp = pairs(test, self.voc_breaks), pairs(qc, self.voc_breaks)
        used: set[int] = set()
        for w, val, t in qp:
            self.n_words += 1
            if val is not None:
                self.n_with_value += 1
            cand = [k for k, p in enumerate(tp) if p[0] == w and k not in used and abs(p[2] - t) <= MAX_MATCH_MS]
            if not cand:
                self.word_missing += 1
                continue
            k = min(cand, key=lambda k: abs(tp[k][2] - t))
            used.add(k)
            if tp[k][1] == val:
                self.same += 1
                if val is not None:
                    self.value_right += 1
            else:
                self.value_differs += 1
        self.extra_words += len(tp) - len(used)

    def text(self) -> str:
        def pct(a, b):
            return f"{100.0 * a / b:.1f}%" if b else "n/a"
        how = "as the analysis reads them, a <> in between breaking a pair" if self.voc_breaks else "as the event parser reads them"
        return (f"Word-value pairs ({how}): {self.same} of {self.n_words} identical ({pct(self.same, self.n_words)}); "
                f"value differs {self.value_differs}, word missing {self.word_missing}, extra automatic words {self.extra_words}. "
                f"Spoken values reproduced: {self.value_right} of {self.n_with_value} ({pct(self.value_right, self.n_with_value)}).")
