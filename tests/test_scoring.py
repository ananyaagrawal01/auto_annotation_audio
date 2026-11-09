"""The comparison against human files."""
from autoann import evaluate as ev
from autoann.annfile import Mark


def M(t, w, n=-1):
    return Mark(float(t), n, w)


def kinds(test, qc):
    return sorted(c.kind for c in ev.compare(test, qc))


def test_match_mismatch_missed_extra():
    qc = [M(1000, "APPLE", 1), M(2000, "15"), M(3000, "<>"), M(5000, "HORSE", 8)]
    test = [M(1004, "APPLE", 1), M(2060, "15"), M(3010, "<>"), M(5005, "HOUSE"), M(7000, "<>")]
    cm = ev.compare(test, qc)
    by = {(c.qc.word if c.qc else None, c.test.word if c.test else None): c.kind for c in cm}
    assert by[("APPLE", "APPLE")] == ev.MATCH and by[("15", "15")] == ev.MATCH
    assert by[("HORSE", "HOUSE")] == ev.MISMATCH            # right place, wrong word
    assert by[(None, "<>")] == ev.TEST_ONLY                 # the extra vocalization at 7000
    S = ev.Summary()
    S.add(cm)
    assert (S.n_qc_words, S.n_qc_vocs, S.words_found, S.word_mismatch, S.vocs_only_test) == (3, 1, 2, 1, 1)
    assert S.timing_words == 1                              # the value is 60 ms late: more than the 25 ms allowed
    assert S.n_qc_numbers == 1 and S.numbers_matched == 1
    assert S.edits_needed == 3
    assert "Total words in QC: 3" in S.text()


def test_missed_word_and_far_same_word():
    qc = [M(1000, "APPLE"), M(9000, "APPLE")]
    test = [M(1001, "APPLE")]
    assert kinds(test, qc) == [ev.MATCH, ev.QC_ONLY]


def test_pairs_follow_the_event_parser():
    marks = [M(500, "9"), M(1000, "TULIPS"), M(1500, "<>"), M(2000, "40"), M(2500, "41"), M(4000, "APPLE"), M(6000, "HORSE"), M(6500, "3")]
    assert [(w, v) for w, v, _ in ev.pairs(marks)] == [("TULIPS", 41), ("APPLE", None), ("HORSE", 3)]
    # the analysis lets a vocalization between word and value break the pair
    assert [(w, v) for w, v, _ in ev.pairs(marks, voc_breaks=True)] == [("TULIPS", None), ("APPLE", None), ("HORSE", 3)]


def test_pair_summary():
    human = [M(1000, "TULIPS"), M(2000, "15"), M(4000, "APPLE"), M(5000, "30"), M(7000, "HORSE")]
    auto = [M(1002, "TULIPS"), M(2002, "50"), M(4001, "APPLE"), M(5001, "30"), M(9000, "CAPE"), M(9500, "7")]
    P = ev.PairSummary()
    P.add(auto, human)
    assert (P.n_words, P.same, P.value_differs, P.word_missing, P.extra_words) == (3, 1, 1, 1, 1)
    assert (P.n_with_value, P.value_right) == (2, 1)
    assert "1 of 3 identical" in P.text()
