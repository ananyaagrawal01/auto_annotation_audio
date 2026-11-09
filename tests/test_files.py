"""File formats and the rules about what may be written where."""
import re

from autoann import session as ss
from autoann.annfile import HEADER_START, Mark, read_ann, write_ann, format_time

# The lab's VCFROP event parser accepts a line only if it matches this (vcfrop_log_parser.py).
VCFROP_ANN_REGEX = r'\d+(\.\d+)?\s+-?\d+\s+(([A-Z]+)|(<>)|(\[\?\?\?\])|(\d+))'

MARKS = [Mark(1637.364, -1, "<>"), Mark(2520.3, 184, "SCALE"), Mark(3135.0, -1, "2"), Mark(4570.82, 51, "DENTIST'S_CHAIR"),
         Mark(5612.1785, -1, "27"), Mark(8000.0, 61, "X-RAY_MACHINE"), Mark(9000.5, -1, "SANDWICH")]


def data_lines(path):
    return [l for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]


def test_ann_roundtrip_and_header(tmp_path):
    p = tmp_path / "0.ann"
    write_ann(p, MARKS, annotator="tester")
    text = p.read_text()
    assert text.splitlines()[0] == HEADER_START
    assert "#Annotator: tester" in text
    got = read_ann(p)
    assert [(m.num, m.word) for m in got] == [(m.num, m.word) for m in MARKS]
    assert all(abs(a.time_ms - b.time_ms) < 1e-3 for a, b in zip(got, MARKS))


def test_every_line_is_accepted_by_the_event_parser(tmp_path):
    p = tmp_path / "0.ann"
    write_ann(p, MARKS, annotator="tester")
    for line in data_lines(p):
        assert re.match(VCFROP_ANN_REGEX, line.strip()), line
        t, num, word = line.split("\t")           # Penn TotalRecall splits on tabs
        float(t); int(num)
        assert word == word.upper()


def test_time_format_is_plain_decimal():
    for v in (0.0, 5.0, 1637.364, 0.0001, 74999.99996, 123456.5):
        s = format_time(v)
        assert re.fullmatch(r"\d+\.\d+", s), s
        assert abs(float(s) - v) < 1e-3


def test_draft_has_no_totalrecall_header_so_the_annotator_gets_named(tmp_path):
    text = ss.draft_text(MARKS, "Recogniser: test")
    first = text.splitlines()[0]
    assert first.startswith("#autoann") and HEADER_START not in text
    for line in [l for l in text.splitlines() if l and not l.startswith("#")]:
        assert re.match(VCFROP_ANN_REGEX, line)
    p = tmp_path / "0.tmp"
    p.write_text(text)
    assert [(m.num, m.word) for m in read_ann(p)] == [(m.num, m.word) for m in MARKS]


def test_negative_times_are_clamped(tmp_path):
    text = ss.draft_text([Mark(-3.0, -1, "<>")], "x")
    assert text.splitlines()[-1].startswith("0.0\t")


def test_untouched_draft_detection(tmp_path):
    p = tmp_path / "0.tmp"
    p.write_text(ss.draft_text(MARKS, "Recogniser: test"))
    assert ss.draft_is_untouched(p)
    # Penn TotalRecall removes an annotation: the line disappears
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n")
    assert not ss.draft_is_untouched(p)
    # Penn TotalRecall adds an annotation and prepends its own header
    p.write_text(HEADER_START + "\n#Annotator: RA\n\n" + ss.draft_text(MARKS, "x") + "100.0\t-1\t<>\n")
    assert not ss.draft_is_untouched(p)
    # a person's own file
    p.write_text(HEADER_START + "\n#Annotator: RA\n\n100.0\t-1\t<>\n")
    assert not ss.draft_is_untouched(p)


def test_find_recordings(session):
    recs, skipped = ss.find_recordings(session)
    assert [r.wav.name for r in recs] == ["0.wav", "1.wav", "2.wav", "10.wav", "final recall.wav"]
    assert [s.name for s in skipped] == ["mic test.wav"]
    assert all(r.wordpool.name == "all_items.txt" for r in recs)
    assert recs[0].lst.name == "0.lst" and recs[-1].lst is None
    assert recs[0].label == "LTP999/session_0"
    # from the subject folder and the experiment folder
    assert len(ss.find_recordings(session.parent)[0]) == 5
    assert len(ss.find_recordings(session.parent.parent)[0]) == 5
    assert len(ss.find_recordings(session, every_wav=True)[0]) == 6
    one, _ = ss.find_recordings(session / "1.wav")
    assert [r.wav.name for r in one] == ["1.wav"]


def test_never_overwrite_human_work(session):
    recs, _ = ss.find_recordings(session)
    r0, r1, r2, r10 = recs[:4]
    human = HEADER_START + "\n#Annotator: RA\n\n100.0\t1\tAPPLE\n"
    r0.sibling("ann").write_text(human)
    r1.sibling("tmp").write_text(human)
    r2.sibling("par").write_text("100\t1\tAPPLE\n")
    for r, state in ((r0, ss.ANNOTATED), (r1, ss.IN_PROGRESS), (r2, ss.PARSED), (r10, ss.TODO)):
        assert ss.state_of(r) == state
        for redo in (False, True):
            for as_ann in (False, True):
                if state == ss.TODO:
                    continue
                res = ss.write_draft(r, MARKS, "x", redo=redo, as_ann=as_ann)
                assert not res.wrote and res.reason
    assert r0.sibling("ann").read_text() == human and not r0.sibling("tmp").exists()
    assert r1.sibling("tmp").read_text() == human and not r1.sibling("ann").exists()
    assert not r2.sibling("tmp").exists() and not r2.sibling("ann").exists()


def test_draft_redo_and_undo(session):
    recs, _ = ss.find_recordings(session)
    r = recs[0]
    assert ss.write_draft(r, MARKS, "x").wrote
    assert ss.state_of(r) == ss.OWN_DRAFT and not r.sibling("ann").exists()
    assert not ss.write_draft(r, MARKS[:2], "x").wrote                 # no silent replacement
    assert ss.write_draft(r, MARKS[:2], "x", redo=True).wrote
    assert len(read_ann(r.sibling("tmp"))) == 2
    # once a person edits it, redo and undo leave it alone
    with open(r.sibling("tmp"), "a") as f:
        f.write("9999.0\t-1\t<>\n")
    assert ss.state_of(r) == ss.IN_PROGRESS
    assert not ss.write_draft(r, MARKS, "x", redo=True).wrote
    assert ss.remove_drafts(recs) == []
    r1 = recs[1]
    ss.write_draft(r1, MARKS, "x")
    assert ss.remove_drafts(recs) == [r1.sibling("tmp")]
    assert not list(session.glob("*.writing"))


def test_as_ann_writes_marker(session):
    recs, _ = ss.find_recordings(session)
    r = recs[0]
    ss.write_draft(r, MARKS, "x")                       # an untouched draft first
    res = ss.write_draft(r, MARKS, "x", redo=True, as_ann=True)
    assert res.wrote and r.sibling("ann").exists() and not r.sibling("tmp").exists()
    assert (session / ss.MARKER_FILE).exists()
    assert "autoann" in r.sibling("ann").read_text().splitlines()[1]
