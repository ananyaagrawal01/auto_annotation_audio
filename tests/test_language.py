"""Wordpool matching, spoken numbers and the annotation rules, on recogniser text (no audio)."""
import pytest

from autoann import lexicon as lx
from autoann import rules
from autoann.asr import Word
from autoann.consensus import View, build_slots, decide
from autoann.lexicon import Wordpool
from autoann.tokens import tokenize

from conftest import POOL


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("pool")
    (d / "wordpool.txt").write_bytes(("\r\n".join(POOL) + "\r\n").encode())      # Windows line ends, one blank line
    (d / "0.lst").write_text("apple\ntulips\nhorse\nlocks\nconstruction_paper\n")
    return Wordpool.from_files(d / "wordpool.txt", d / "0.lst")


def words(spec):
    """'apple@1.0 fifteen@1.6' -> recogniser words"""
    out = []
    for item in spec.split():
        w, t = item.rsplit("@", 1)
        out.append(Word(w, float(t) * 1000.0, -0.05))
    return out


def events(pool, *passes, numbers=True):
    views = [View(f"v{i}", tokenize(words(p), pool, numbers=numbers, source=f"v{i}")) for i, p in enumerate(passes)]
    evs = rules.apply(decide(build_slots(views), views), numbers=numbers, list_items=[e for e in pool.entries if e.in_list])
    return [(e.kind, e.text, e.num) for e in evs], evs


# ---- wordpool ------------------------------------------------------------------------------

def test_wordpool_numbers_are_line_numbers(pool):
    num = {e.out: e.num for e in pool.entries}
    assert num["APPLE"] == 1 and num["BASEBALL_BAT"] == 3          # the blank second line is counted
    assert num["CAPE"] == 15 and num["CONSTRUCTION_PAPER"] == len(POOL)
    assert {e.out for e in pool.entries if e.in_list} == {"APPLE", "TULIPS", "HORSE", "LOCKS", "CONSTRUCTION_PAPER"}


@pytest.mark.parametrize("said, want", [
    ("baseball bat", "BASEBALL_BAT"), ("Baseball, bat.", "BASEBALL_BAT"), ("apples", "APPLE"), ("tulip", "TULIPS"),
    ("sandal", "SANDALS"), ("CDs", "CDS"), ("C Ds", "CDS"), ("c d s", "CDS"), ("cannoli", "CANOLLI"), ("Q-tips", "Q-TIPS"),
    ("q tips", "Q-TIPS"), ("cue tips", "Q-TIPS"), ("dentist's chair", "DENTIST'S_CHAIR"), ("dentist chair", "DENTIST'S_CHAIR"),
    ("half and half", "HALF-AND-HALF"), ("sweet and low", "SWEET-N-LOW"), ("x-ray machine", "X-RAY_MACHINE"),
    ("X ray machine", "X-RAY_MACHINE"),
    # exact homophones and recogniser misspellings of wordpool words
    ("flower", "FLOUR"), ("brakes", "BREAKS"), ("mozarella", "MOZZARELLA"), ("knot", "KNOT"), ("tulip's", "TULIPS"),
])
def test_items_are_found_however_the_recogniser_spells_them(pool, said, want):
    toks = tokenize([Word(w, 1000.0 + 300 * i) for i, w in enumerate(said.split())], pool, numbers=True)
    assert [(t.kind, t.text) for t in toks] == [(lx.ITEM, want)]


def test_homophones_need_no_review(pool):
    toks = tokenize([Word("flower", 1000.0)], pool, numbers=True)
    assert toks[0].kind == lx.ITEM and toks[0].text == "FLOUR" and toks[0].exact


def test_real_words_that_merely_sound_alike_are_not_swallowed(pool):
    # "hard" is not HEART and "cap" is not CAPE: a clear non-pool word is an intrusion
    for said in ("hard", "cap", "house"):
        toks = tokenize([Word(said, 1000.0)], pool, numbers=True)
        assert toks[0].kind == lx.OTHER, said


def test_sentence_words_never_become_items(pool):
    toks = tokenize([Word("not", 1000.0)], pool, numbers=True)        # KNOT is in the pool; "not" is still just "not"
    assert toks[0].kind == lx.SPEECH


def test_words_of_one_item_may_be_said_slowly_but_not_seconds_apart(pool):
    def said(gap_ms):
        return [(t.kind, t.text) for t in tokenize([Word("construction", 1000.0), Word("paper", 1000.0 + gap_ms)], pool, numbers=True)]
    assert said(750.0) == [(lx.ITEM, "CONSTRUCTION_PAPER")]            # "construction" alone takes about 0.8 s to say
    assert said(1200.0) == [(lx.ITEM, "CONSTRUCTION_PAPER")]
    assert len(said(3000.0)) == 2


# ---- numbers -------------------------------------------------------------------------------

@pytest.mark.parametrize("said, value, used", [
    ("fifteen", 15, 1), ("twenty three", 23, 2), ("twenty-three", 23, 1), ("23", 23, 1), ("$15", 15, 1), ("15.", 15, 1),
    ("forty", 40, 1), ("fifty dollars", 50, 2), ("seven bucks", 7, 2), ("a hundred", 100, 2), ("one", 1, 1),
    ("one hundred and five", 105, 4), ("thirty eight dollars", 38, 3),
])
def test_spoken_numbers(said, value, used):
    toks = [lx.clean(t) for t in said.split()]
    assert lx.parse_number(toks) == (value, used)


def test_a_long_pause_splits_a_number():
    assert lx.parse_number(["twenty", "five"], [200.0]) == (25, 2)
    assert lx.parse_number(["twenty", "five"], [900.0]) == (20, 1)      # "twenty ... five": two values


def test_non_numbers():
    for said in ("apple", "the", "fifteenth", "hundred"):
        assert lx.parse_number([said]) is None


# ---- rules ---------------------------------------------------------------------------------

def test_item_then_value(pool):
    got, _ = events(pool, "tulips@1.0 fifteen@1.6 Apple@4.0 twenty@4.8 three@5.1")
    assert got == [("ITEM", "TULIPS", 12), ("NUMBER", "15", -1), ("ITEM", "APPLE", 1), ("NUMBER", "23", -1)]


def test_numbers_are_ordinary_words_without_value_mode(pool):
    got, _ = events(pool, "tulips@1.0 fifteen@2.0", numbers=False)
    assert got == [("ITEM", "TULIPS", 12), ("INTRUSION", "FIFTEEN", -1)]


def test_for_fifteen_is_one_value_not_four_and_fifteen(pool):
    got, _ = events(pool, "tulips@1.0 for@1.5 fifteen@1.7 dollars@2.1")
    assert got == [("ITEM", "TULIPS", 12), ("VOC", "<>", -1), ("NUMBER", "15", -1)]


def test_lone_homophone_after_an_item_is_taken_as_its_value_and_flagged(pool):
    got, evs = events(pool, "tulips@1.0 to@2.0 horse@5.0 ate@6.0")
    assert got == [("ITEM", "TULIPS", 12), ("NUMBER", "2", -1), ("ITEM", "HORSE", 8), ("NUMBER", "8", -1)]
    assert all(e.flags for e in evs if e.kind == "NUMBER")


def test_sentences_are_one_vocalization_but_pool_words_inside_still_count(pool):
    got, _ = events(pool, "I@1.0 think@1.2 there@1.4 was@1.6 a@1.8 horse@2.0 um@5.0")
    assert got == [("VOC", "<>", -1), ("ITEM", "HORSE", 8), ("VOC", "<>", -1)]


def test_this_one_is_not_the_value_one(pool):
    got, _ = events(pool, "I@1.0 forgot@1.2 that@1.4 one@1.6")
    assert [k for k, _, _ in got] == ["VOC"]
    got, _ = events(pool, "tulips@1.0 nine@1.8 one@4.0 more@4.3")
    assert got == [("ITEM", "TULIPS", 12), ("NUMBER", "9", -1), ("VOC", "<>", -1)]
    got, _ = events(pool, "tulips@1.0 one@1.9")                       # on its own after an item it is the value 1
    assert got == [("ITEM", "TULIPS", 12), ("NUMBER", "1", -1)]


def test_two_numbers_written_as_one_token(pool):
    got, _ = events(pool, "tulips@1.0 20-25@1.8")
    assert got == [("ITEM", "TULIPS", 12), ("NUMBER", "20", -1), ("NUMBER", "25", -1)]


def test_a_word_said_in_place_of_an_item_is_written(pool):
    got, evs = events(pool, "something@1.0 forty@2.0 four@2.3 tulips@5.0 nine@5.8")
    assert got == [("INTRUSION", "SOMETHING", -1), ("NUMBER", "44", -1), ("ITEM", "TULIPS", 12), ("NUMBER", "9", -1)]
    assert any("in place of an item" in f for f in evs[0].flags)
    got, _ = events(pool, "blank@1.0 twelve@1.8")
    assert got == [("INTRUSION", "BLANK", -1), ("NUMBER", "12", -1)]
    # but not a filler, not a word inside a sentence, and not a word with no value after it
    got, _ = events(pool, "um@1.0 twelve@1.8")
    assert got[0][0] != "INTRUSION"
    got, _ = events(pool, "I@1.0 don't@1.2 know@1.4 twelve@2.0")
    assert [k for k, _, _ in got] == ["VOC", "NUMBER"]
    got, _ = events(pool, "something@1.0 tulips@4.0 nine@4.8")
    assert got == [("VOC", "<>", -1), ("ITEM", "TULIPS", 12), ("NUMBER", "9", -1)]
    # and words that merely lead into a number are not placeholders
    for lead in ("about", "maybe", "like", "to"):
        got, _ = events(pool, f"tulips@1.0 {lead}@1.8 twelve@2.1")
        assert [k for k, _, _ in got] == ["ITEM", "VOC", "NUMBER"], lead


def test_intrusion_is_written_as_a_word(pool):
    got, evs = events(pool, "sandwich@1.0 twelve@1.8")
    assert got == [("INTRUSION", "SANDWICH", -1), ("NUMBER", "12", -1)]
    assert any("not in the wordpool" in f for f in evs[0].flags)


def test_intrusion_of_several_words(pool):
    got, evs = events(pool, "ice@1.0 cream@1.3 twelve@2.2 tulips@5.0")
    assert got == [("INTRUSION", "ICE CREAM", -1), ("NUMBER", "12", -1), ("ITEM", "TULIPS", 12)]
    assert evs[0].flags
    # but talk is still talk
    got, _ = events(pool, "I@1.0 want@1.2 ice@1.4 cream@1.7")
    assert [k for k, _, _ in got] == ["VOC"]
    got, _ = events(pool, "um@1.0 ice@1.3 cream@1.6")
    assert [k for k, _, _ in got] == ["VOC"]


def test_words_that_together_sound_like_a_list_item(pool):
    got, evs = events(pool, "constructions@1.0 pay@1.75 per@1.9 nine@3.0")        # CONSTRUCTION_PAPER is on the list
    assert got == [("ITEM", "CONSTRUCTION_PAPER", len(POOL)), ("NUMBER", "9", -1)]
    assert evs[0].flags


def test_a_dropped_stray_word_does_not_turn_an_item_into_talk(pool):
    clean = "horse@1.0 nine@1.8"
    got, _ = events(pool, clean, clean, clean, clean, "the@0.85 horse@1.0 nine@1.8")     # one pass invents "the"
    assert got == [("ITEM", "HORSE", 8), ("NUMBER", "9", -1)]


def test_passes_vote_and_unclear_words_lean_to_the_wordpool(pool):
    got, evs = events(pool, "course@1.0 nine@1.8", "horse@1.02 nine@1.8", "course@0.98 nine@1.82", "horse@1.0 nine@1.8", "coarse@1.0 nine@1.8")
    assert got == [("ITEM", "HORSE", 8), ("NUMBER", "9", -1)]
    assert evs[0].flags                                     # and the reviewer is told


def test_slowly_said_number_is_one_number(pool):
    got, _ = events(pool, "tulips@1.0 twenty@2.0 one@2.7")
    assert got == [("ITEM", "TULIPS", 12), ("NUMBER", "21", -1)]
    got, _ = events(pool, "tulips@1.0 twenty@2.0 one@4.5")
    assert got == [("ITEM", "TULIPS", 12), ("NUMBER", "20", -1), ("NUMBER", "1", -1)]


def test_sound_alike_word_said_alone_is_taken_as_the_list_word(pool):
    got, evs = events(pool, "lux@1.0 nine@1.9")                      # LOCKS is on this list
    assert got == [("ITEM", "LOCKS", 18), ("NUMBER", "9", -1)]
    assert any("taken as the list word" in f for f in evs[0].flags)
    got, evs = events(pool, "hard@1.0 nine@1.9")                     # HEART is in the pool, though not on this list
    assert got == [("ITEM", "HEART", 14), ("NUMBER", "9", -1)]
    assert any("taken as the wordpool word HEART" in f for f in evs[0].flags)
    got, _ = events(pool, "cap@1.0 nine@1.9")                        # too short a word to argue from: CAPE is not assumed
    assert got == [("INTRUSION", "CAP", -1), ("NUMBER", "9", -1)]
    got, _ = events(pool, "I@1.0 think@1.2 lux@1.4 was@1.6")         # inside a sentence nothing is assumed
    assert [k for k, _, _ in got] == ["VOC"]


def test_fifteen_or_fifty_is_flagged_when_any_pass_dissents(pool):
    _, evs = events(pool, *["tulips@1.0 fifteen@1.8"] * 4, "tulips@1.0 fifty@1.8")
    assert evs[1].text == "15" and any("15 or 50?" in f for f in evs[1].flags)
    _, evs = events(pool, *["tulips@1.0 fifteen@1.8"] * 5)
    assert not evs[1].flags


def test_item_heard_whole_by_some_passes_and_in_pieces_by_others(pool):
    whole = "construction@1.0 paper@1.7 nine@3.0"
    odd = "construction@1.0 people@1.72 nine@3.0"                     # the second word misheard as something else
    got, evs = events(pool, whole, whole, odd, odd, odd)
    assert got == [("ITEM", "CONSTRUCTION_PAPER", len(POOL)), ("NUMBER", "9", -1)]
    assert evs[0].flags                                               # the passes disagreed, so it is flagged


def test_out_of_range_value_is_flagged(pool):
    _, evs = events(pool, "tulips@1.0 seventy@1.8")
    assert any("outside 1-50" in f for f in evs[1].flags)


def test_pair_notes(pool):
    _, evs = events(pool, "nine@0.5 tulips@2.0 apple@4.0 forty@4.8 forty@6.0 one@6.3 horse@9.0 three@9.8")
    rules.pair_notes(evs)
    by = {(e.kind, e.text): e.flags for e in evs}
    assert any("no word before" in f for f in by[("NUMBER", "9")])
    assert any("no value heard" in f for f in by[("ITEM", "TULIPS")])
    assert any("second value" in f for f in by[("NUMBER", "41")])
    assert not by[("ITEM", "HORSE")]


def test_doubtful_marks_between_a_word_and_its_value_are_flagged(pool):
    _, evs = events(pool, "tulips@1.0 fifteen@3.0 apple@6.0 nine@7.0")
    evs[0].n_cont = 1                                        # as if the word had been judged longer than 1 s
    ghost = rules.Event("VOC", "<>", -1, None, onset_ms=6500.0, acoustic_only=True)
    evs.insert(3, ghost)
    rules.pair_notes(evs)
    assert any("between this word and its value 15" in f for f in evs[0].flags)
    assert any("between a word and its value" in f for f in ghost.flags)
    assert not evs[2].flags                                  # APPLE itself is fine


def test_stutter_is_marked_once(pool):
    got, evs = events(pool, "t@1.0 tulips@1.5 six@2.5")
    assert got == [("ITEM", "TULIPS", 12), ("NUMBER", "6", -1)]
    assert evs[0].unit.tau_ms == 1000.0                     # at the first attempt


def test_letter_to_sound_rules_never_fail():
    import itertools, random
    from autoann import phonetics as ph
    rng = random.Random(0)
    for n in range(1, 8):
        for _ in range(300):
            w = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz'-") for _ in range(n))
            ph.pronunciations(w)
    for w in ("the", "tee", "yodo", "a", "e", "i", "o", "u", "y", "ye", "eye", "gnu", "xyz", "q", "qu"):
        ph.pronunciations(w)
    assert ph._rules("yodo") == ("Y", "OW", "D", "OW")


def test_words_only_drops_vocalizations_but_keeps_a_note_for_unclear_words(pool):
    _, evs = events(pool, "um@0.5 tulips@1.0 fifteen@1.8 tulp@3.0 I@5.0 think@5.2 that's@5.4 it@5.6")
    kinds_before = [e.kind for e in evs]
    assert kinds_before.count("VOC") == 3
    out = rules.words_only(evs)
    assert [(e.kind, e.text) for e in out] == [("ITEM", "TULIPS"), ("NUMBER", "15"), ("NOTE", "")]
    assert any("unclear word" in f for f in out[2].flags) and out[2].heard == "tulp"
    assert all(e.n_cont == 0 for e in out)
