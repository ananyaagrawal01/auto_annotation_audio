# autoann

Automatic **draft** annotations for spoken recall recordings, written for the VCFROP
experiment (Value Courier, free recall of item–tip pairs).

Point it at a pinched session folder. For every recall recording that has not been
annotated it writes a draft that Penn TotalRecall opens as an annotation in progress:

- each recalled item, with its wordpool number;
- each spoken tip value as a numeral (`15`, wordpool number `-1`), the form the VCFROP event parser expects;
- words that are not in the wordpool, as intrusions, including a word said in an
  item's place with a value after it ("something, 44" is written `SOMETHING`, `44`);
- `<>` for what the participant says that is not a word: "um", "uh", "hmm", "I don't
  know", "wait, wrong word", plus one `<>` for every further full second it goes on;
  a sound the recogniser could not make into speech at all (a hum, a breath, a noise)
  is not marked but listed on the review sheet for a person to decide;
- every mark placed 5 ms before the sound starts (or, with `--vcfrop`, no `<>` marks and
  each mark in the middle of the word).

A person then listens to each recording in Penn TotalRecall, fixes what is wrong and
marks it complete. The program never writes a finished annotation, never touches a
file a person has worked on, and never commits anything.

**It is a first pass, not a replacement for the annotator.** Participants' bonus pay
is computed from these annotations, and the program does make mistakes (see
[How accurate it is](#how-accurate-it-is)). Everything runs on your own computer; no
audio is sent anywhere.

## Install (once per computer)

Python 3.9 or newer is needed.

macOS / Linux:

```
python3 -m venv ~/autoann-env
~/autoann-env/bin/pip install /path/to/this/folder
```

Windows (PowerShell):

```
py -m venv $HOME\autoann-env
& $HOME\autoann-env\Scripts\pip install C:\path\to\this\folder
```

The first run downloads the speech recognition model (about 0.5 GB, kept in
`~/.cache/autoann`). To fetch it ahead of time: `autoann models`.

## Use

```
# after pinching a session as usual
~/autoann-env/bin/autoann draft ~/parse_files/VCFROP/LTP123/session_2 --vcfrop
```

(On Windows: `& $HOME\autoann-env\Scripts\autoann draft C:\...\session_2 --vcfrop`.)

`--vcfrop` is the convention the lab's VCFROP annotators use: items, values and
intrusions only, no `<>` marks, each mark placed in the middle of the word. Without it
you get the Annotation Gauntlet rules: `<>` marks too, and every mark 5 ms before the
sound starts.

Then open the session in Penn TotalRecall exactly as you normally would. The draft
marks are already there. Listen through each recording, correct it, mark it
complete, and commit the `.ann` files as usual.

You can also give it a subject folder or the whole experiment folder; it works
through every session and skips whatever is already annotated or in progress:

```
autoann draft ~/parse_files/VCFROP --vcfrop --dry-run     # only list what it would do
autoann draft ~/parse_files/VCFROP --vcfrop
```

A 75-second recording takes about half a minute to process.

### What it writes

In the session folder:

| File | What it is |
| --- | --- |
| `0.tmp`, `1.tmp`, … | The drafts. Penn TotalRecall treats a `.tmp` as an annotation in progress and renames it to `.ann` when you mark it complete. |
| `auto_annotation/review.txt` | The marks the program was least sure of, by recording and time, with the reason. Look at these first. |
| `auto_annotation/marks.csv` | Every mark with its confidence, what the recogniser heard, and how the onset was found. |

### What it will not do

- It skips any recording that already has an `.ann` or `.par` file.
- It skips any recording whose `.tmp` a person has touched.
- It replaces its own draft only if nobody has edited it, and only with `--redo`.
- `autoann undo <folder>` removes its untouched drafts and nothing else.

The first time you change anything in a draft, Penn TotalRecall adds its usual
header with your name. The line beginning `#autoann` stays underneath, so the
finished `.ann` records both that it started as an automatic draft and who checked it.

## Check it against your own annotations

Before relying on it, score it on sessions people have already annotated. This reads
the session folders and writes only to the report folder:

```
autoann compare ~/parse_files/VCFROP --vcfrop --timing-tolerance 1000 --out ~/autoann_compare
```

The report uses the same rules as the Annotation Gauntlet checker, and for VCFROP it
also counts how many item–value pairs come out identical once the event parser has read
them. By default a mark counts as mistimed if it is more than 25 ms from the human one,
the gauntlet rule; VCFROP annotators place the mark anywhere on the word, so there
`--timing-tolerance 1000` turns that check off. (The program's own marks are at the
onset either way.) Add `--words-only` when the human files carry no `<>` marks, so
that the program's vocalization marks are not counted against it.

## How accurate it is

**Real VCFROP recordings: one subject so far** (LTP690 session 0, five recall periods,
annotated by a lab annotator; those files carry no `<>` marks and place word marks
anywhere on the word). Of 136 words it labelled 134 correctly (98.5%), 66 of the 67
spoken values came out as the right number, and 66 of 69 item–value pairs were identical
to the human's as the event parser reads them (two values differed, one word was
missed). Onset timing and vocalizations could not be judged against these files. More
sessions should be run through `compare` before the numbers above are taken as typical.

The rest of what has been measured:

**Real recordings: the lab's Annotation Gauntlet** (`pennmem/annotation_gauntlet`,
12 recall periods of plain free recall with the expert "QC" annotation: 83 words and 65
vocalization marks). This is a deliberately hard set, with experimenters talking and
people walking in, and the program was tuned on it, so this is not a blind test.

| | |
| --- | --- |
| Words given the right label | 79 of 83 (95%) |
| Words missed / invented | 1 / 0 |
| Intrusions (words not in the pool) written as such | 10 of 11 (the other, a cough, was marked `<>`) |
| Word marks within 25 ms of the expert's | 67 of 79 (85%); half are within 6 ms |
| Vocalization marks found / missed / extra | 60 / 5 / 26 |
| Marks needing any correction (added, deleted, retyped or moved) | 66, against 148 expert marks |

Most of the extra vocalization marks are other people's speech, which the program
cannot tell from the participant's. For comparison, the lab's earlier WhisperX-based
work reported word onsets 71 ms late on average (SD 72 ms) on ltpFR2; here the median
error is 5 ms and 91% of word marks are within 50 ms.

**Synthetic VCFROP sessions** (`tools/synth_vcfrop.py`): computer voices saying Courier
items and tip values, with fillers, corrections, intrusions, "dollars", and sentences,
so that the truth is known exactly. They test the item-and-value logic, not robustness
to real voices and rooms, and the voices are clearer than real participants.

| | 3 sessions used during development | 3 further sessions, other voices |
| --- | --- | --- |
| Words given the right label | 397 of 402 (98.8%) | 426 of 431 (98.8%) |
| Spoken values written as the right number | 197 of 198 | 213 of 213 |
| Item–value pairs identical to the truth, as the event parser reads them | 198 of 204 (97.1%) | 211 of 218 (96.8%) |

The second column is the blind result. Three things it revealed were then fixed (a
stray word invented by one pass making an item look like talk, a several-word item
heard in pieces, and a non-word for a wordpool word), after which it scores 429 of 431
words and 216 of 218 pairs; the remaining misses are two words the synthetic voice itself
mangled ("croissant", "pump"). The short "um"s of one British voice are often missed, and onset timing against
synthetic audio is not meaningful (the generator's "first sample" is often an inaudible
lead-in), so those are not reported.

**Speed.** On the 2-core machine it was developed on, a 75-second recording takes about
30–40 seconds (five recognition passes); a current laptop should be faster.

## How it works

1. **Listen several times.** Each recording goes through a speech recogniser (NVIDIA
   Parakeet TDT 0.6b v2, run on the computer's own processor) five times, each time
   at a slightly different volume, speed or starting offset. On a clearly spoken
   word the five passes agree; on a mumbled one they do not. The passes vote word by
   word, and how well they agree is the program's confidence in that word.
2. **Read the words against the wordpool.** Recognised words are matched to the
   wordpool: plurals, items of several words ("baseball bat"), odd spellings
   ("Q-tips", "cue tips", "CDs"), exact sound-alikes ("flower" for FLOUR) and
   wordpool misspellings ("cannoli" for CANOLLI). Spoken numbers become numerals.
3. **Apply the lab's annotation rules** (Annotation Gauntlet rulebook). A wordpool word
   is always marked, even inside a sentence. A clear word that is not in the wordpool
   is an intrusion. Sentences, "um", and unclear noises are vocalizations. An unclear
   word is taken as a wordpool word, a word of the current list first. A stutter is
   marked once, at the first attempt. Anything longer than a second gets a further
   `<>` at each full second.
4. **Find where each sound starts.** A recogniser's word times are only good to about
   a tenth of a second, so onsets are taken from the audio itself: energy in four
   frequency bands at 1 ms resolution, read with a rule that depends on the word's
   first sound. The hiss of an "s" or "f" starts early and quietly, a "k" or "t"
   starts with a burst, a vowel or "m" starts where voicing begins. Each recognised
   word is matched to a stretch of sound, and the mark goes 5 ms before it.
5. **Say what it is unsure of.** Disagreement between passes, sound-alike matches,
   words that run on from the one before, sounds nobody transcribed, an item with no
   value after it, a value outside 1–50: all are listed in `review.txt`.

## What it gets wrong

- **Other people's voices.** It cannot tell the participant from an experimenter or a
  visitor, so their speech is marked as vocalizations (or words). Delete those marks.
- **Very quiet or mumbled words** can be missed or misheard. Those it misses are, by
  nature, not flagged.
- **Words that run together.** When two words are said without a pause, the second
  onset is found from a dip and rise in the sound and is less exact. These are flagged
  "onset approximate".
- **Vocalizations** are the weakest part: breaths, laughs and half-words are sometimes
  missed and sometimes over-marked, and the one-second rule depends on judging where a
  sound ends.
- **Real words that sound like a wordpool word** ("cop" for CUP). A clear, real word
  is written as an intrusion unless it sounds like a word of the current list; the
  rulebook leans further toward the wordpool than the program dares to on its own.
  They are flagged with the wordpool word they resemble.

## Options

```
autoann draft PATH [PATH ...]
  --vcfrop             the VCFROP convention: --words-only --mark-at middle
  --words-only         write only words and values, no <> marks at all
  --mark-at middle     put each word's mark halfway through the word (at most 0.5 s in)
                       instead of 5 ms before its sound starts
  --all-sounds         also write <> for voiced sounds the recogniser could not
                       transcribe (hums, mumbles); by default they are only listed on
                       the review sheet
  --dry-run            list what would be done, write nothing
  --redo               replace this program's own drafts that nobody has edited
  --wordpool FILE      wordpool file, if it is not wordpool.txt or all_items.txt in
                       the session folder or the subject folder
  --no-values          plain free recall: spoken numbers are ordinary words
  --value-range 1-50   values outside this range are flagged
  --all-wavs           also annotate .wav files that are neither numbered lists nor
                       "final ..." recordings
  --passes N           recognition passes, 1-9 (default 5)
  --whisper turbo      also consult a Whisper model (slower, a further 1 GB download)
  --threads N          processor threads for the recogniser
  --as-ann             write finished-looking .ann files and an AUTOMATED_ANNOT marker
                       instead of .tmp drafts (the convention of the lab's earlier
                       automatic annotation job; event creation skips such sessions
                       until the marker is removed)

autoann compare PATH [PATH ...] [--out DIR]     score against human .ann files
  --timing-tolerance MS   a mark further than this from the human one is a timing
                          error (default 25; use 1000 where marks are placed anywhere
                          on the word, as in VCFROP)
autoann undo PATH [PATH ...]                    remove untouched drafts
autoann models                                  download the recognition model now
```

Wordpool numbers are line numbers in the wordpool file, counted the way Penn
TotalRecall counts them. The word written for an item is the wordpool line in capitals,
exactly as Penn TotalRecall writes it. If a recording has a `.lst` file, its words are
favoured when something is unclear.

## How this relates to what the lab already has

- **Penn TotalRecall** stays the tool people annotate in. This only fills in the
  first draft.
- **`pennmem/automated_annotation`** (Zach Rentala's 2026 system, building on the
  2023–25 WhisperX work) transcribes sessions on Rhino with WhisperX or AssemblyAI,
  applies many of the same rulebook steps (wordpool matching, vocalizations, the
  one-second rule, the 5 ms lead), and writes `.ann` files with an `AUTOMATED_ANNOT`
  marker for annotators to correct. `autoann` is a separate, self-contained program.
  What it does differently: it writes spoken tip values as numerals for VCFROP; it
  takes onsets from the audio rather than from the recogniser's word times; it runs
  the recogniser several times and flags what the passes disagree on; it runs on the
  annotator's own computer with no GPU and no cloud service; and it writes `.tmp`
  drafts that cannot be mistaken for finished work. Its `--as-ann` mode follows the
  other system's file convention so the two can coexist. The two have not been run on
  the same sessions yet; they should be before either is made the standard.
- **`event_creation`** (`vcfrop_log_parser.py`) reads the finished `.ann` files. Every
  line `autoann` writes matches the pattern that parser accepts; there is a test for it.

## Tests

```
pip install pytest
python -m pytest                       # about 100 tests, a few seconds, no model needed
AUTOANN_GAUNTLET=/path/to/annotation_gauntlet python -m pytest tests/test_gauntlet.py
```

The last one runs the whole program on the Annotation Gauntlet recordings and fails if
the scores fall below what they were when it was written.

## Credits

Speech recognition: NVIDIA Parakeet TDT 0.6b v2 (CC-BY-4.0), run through
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0). Pronunciations: the
CMU Pronouncing Dictionary.
