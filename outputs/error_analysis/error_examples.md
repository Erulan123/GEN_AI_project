# What causes each error type: piano-roll examples (full fine-tune)

Figures: `outputs/error_analysis/examples/full_<error>.png`, made by `tools/error_examples.py` (4 random notes per
error type, seed 8, one each from N20EMv2, CSD English, CSD Korean and TONAS; 3 s around the note). Grey = labels,
green = the model, blue = sung pitch (pYIN), red box = the note, dotted line = a 2.048 s piece border.
The counts at the end come from `vibrato_slides_full.md`, made by the same script over all the notes, not only the examples.

Four examples per type are few: the causes below are what the examples show, and the count says how far they hold in general.

## Start more than 50 ms off (`full_onset_off.png`)

- **3 of 4 are late starts on a pitch change** (N20EMv2 92.25 s, CSD English 53.18 s, CSD Korean 123.43 s). The label
  starts the note when the voice *leaves* the previous pitch; the model starts it when the pitch *arrives*: after a
  scoop from below (N20EMv2) or a step down sung legato (CSD). The delay is the length of the transition, 50–100 ms.
- 1 of 4 is early: the first note of a TONAS recording, where the model starts at the first breath noise before the
  voice is steady.
- Cause: the label and the model put the start at different points of a sung transition. No single rule moves both
  ways, which fits the negative result of onset snapping.

## Wrong pitch (`full_wrong_pitch.png`)

- **All 4 are short notes (< 150 ms) inside a pitch movement.** The singer passes through the written note without
  holding it (CSD Korean 61.99 s: a quick note at 72 in a glide that peaks at 71.3; CSD English 2.78 s: the first note
  of a phrase, scooped from below).
- N20EMv2 91.41 s: the singer is flat by about a semitone and the model writes what is sung (57 instead of 58).
- TONAS 7.82 s: a flamenco ornament sung between two semitones (pYIN about 68.4); the label says 68, the model 69.
- Cause: the model follows the voice. Where the voice doesn't reach the written note, the label and the model disagree.
- Count over all wrong-pitch notes: the sung pitch matches the **model** (singer off the label) in 43–47% on N20EMv2
  and CSD, and in 54% on TONAS. It matches the **label** (the model is wrong) in 39–46%, and only 22% on TONAS.
  So about half of the "wrong pitches" can't be fixed by the model. This fits the pYIN check's negative result.

## Two notes merged into one (`full_merged.png`)

- **Repeated notes on the same pitch** (CSD English 58.67 s, CSD Korean 4.96 s). A new syllable on the same pitch
  has only a weak attack (a small dip in pYIN from the consonant), and the model writes one long note.
- **A glide to the next note** (N20EMv2 189.18 s): the model holds the earlier pitch through the slide down and
  covers the short note at the bottom.
- **Small ornament steps** (TONAS 15.85 s): one-semitone steps inside a melisma become one long note. This is the
  pattern of figure 8, and it is why merged notes are 54% on TONAS.
- Cause: no pitch change and a weak attack, or a pitch change that is a glide rather than a step.

## One note split in two (`full_split.png`)

- **Pitch drift inside a long note** (N20EMv2 122.42 s): the singer slides from 58 down towards 57 in the second
  half of the note, and the model starts a new note at 57.
- **A pitch movement at the start** (TONAS 0.43 s): an ornament at the start becomes two notes, 59 then 57.
- **A dip in the middle** (CSD Korean 155.00 s): a short pYIN dip (consonant or breath) inside the note, which
  also crosses a piece border.
- CSD English 3.65 s: a long note with a repeated note on the same pitch in the label. The cut isn't visible at this
  zoom, so its cause is unclear.
- Cause: vibrato, drift and slides inside one sung note (see the count below).

## Missed note (`full_missed.png`)

- **Starts just before a piece border** (CSD English 42.98 s: clearly sung, 20 ms before the 43.0 s border, and the
  model writes nothing). This is the case found in `piece_borders.md`: notes that start < 50 ms before a border are
  missed 24–27% of the time.
- **The landing note of a large slide** (N20EMv2 100.20 s, a slide down of 5 semitones; a piece border falls inside the note).
- **The singer anticipates the note** (CSD Korean 44.08 s): the voice reaches 76 about 200 ms before the label, so
  the model's note overlaps the previous labelled note more and is counted there. This one is a timing disagreement
  rather than a real miss.
- **An ornament inside a merged note** (TONAS 7.80 s): the model writes one long note over several labelled ones.

## Fake note (`full_extra.png`)

- **A sliver at a piece border** (N20EMv2 40.95 s: a note of a few ms on the border, between two notes of the same
  pitch). The tie that carries a note across the border goes wrong.
- **A passing pitch inside a slide** that the label leaves out (CSD Korean 36.30 s, TONAS 6.57 s).
- **Breath or a consonant before the phrase** (CSD English 1.87 s: a note at 60 where pYIN finds no voice).
- Cause: short sounds with no labelled note. This fits the small COnP gain from deleting notes shorter than 50 ms.

## Vibrato and slides (count over all notes longer than 0.25 s)

Share of notes with a slide (the first or last 80 ms are ≥ 0.75 semitone from the note's middle) or vibrato
(3.5–9 Hz, ≥ 0.3 semitone), against the correct notes of the same test set:

| Test set | Slide: correct / split / wrong pitch | Vibrato: correct / split / wrong pitch |
|---|---|---|
| N20EMv2 | 36% / 60% / 55% | 7% / 11% / 11% |
| CSD English | 28% / 60% / 71% | 8% / 24% / 17% |
| CSD Korean | 28% / 58% / 46% | 2% / 12% / 7% |
| TONAS | 27% / 32% / 33% | 18% / 41% / 33% |

- **Slides go with split and wrong-pitch notes** on the pop data: about twice the rate of correct notes on N20EMv2
  and CSD. Not on TONAS, where slides are everywhere.
- **Vibrato goes with split notes**, most on TONAS (41% against 18%) and CSD English (24% against 8%).
  Vibrato is less common than slides overall, so slides cause more of the errors.
- Caveat: the slide test also fires when the label starts a note before the voice arrives (the start-off case above),
  which is why 27–36% of the correct notes count as slides too. Compare the rates with each other, not on their own.
