# Current state

Where the project stands, what is broken, and what to do next. Updated 2026-12-19.
[`README.md`](README.md) explains how things work.

This file replaced a stack of dated updates, `HANDOVER.md` and `feasibility.md`. Their full text is
in git: `git show 1340661:CURRENT_STATE.md` (or `:HANDOVER.md`, `:feasibility.md`).

In every table, ↑ means higher is better and ↓ means lower is better.

## At a glance

- **Corpus:** rebuilt 2026-12-19. 88.0M words in Track A, 126.2M in Track B.
- **Models:** LATIN-VII (7.28M parameters) is published, retrained on the clean split on
  2026-12-22 and uploaded the same day. LATIN-LII (52M) is the strongest, and
  research-only.
- **OCR repair:** works on real scans, modestly. Only practice splits have been run.
- **Copying, written into LATIN-VII by hand:** works, but the same rule in code works better.
- **Validation text leaked into training** in every model so far. LATIN-LII's real score is 23.4,
  not 21.3. The corpus is now clean, and LATIN-VII is retrained on it; LATIN-LII is not. Read the next two sections
  first.

## The validation leak

Found 2026-12-19 while fixing the Caesar bug. Validation text is meant to be unseen. Splitting by
author name did not ensure that, because the same text can sit in one source under its author and in
another as an anonymous chapter. `build.py` now compares the text as well, and keeps out of
validation any author whose name may be a variant of another's.

**Verbatim** is the share of validation text whose 12-word runs also occur in training. **In leaking
records** is the share of validation words in records where that exceeds 5%. Old is the build of
2026-08-27, new is 2026-12-19.

| corpus | verbatim, old ↓ | verbatim, new ↓ | in leaking records, old ↓ | in leaking records, new ↓ |
|---|---:|---:|---:|---:|
| `corpus` | 14.55% | 1.28% | 60.6% | 0.9% |
| `classical` | 2.84% | 0.09% | 4.3% | 0.0% |
| `corpus-b` | 13.34% | 1.18% | 47.8% | 2.5% |
| `classical-b` | 9.87% | 0.04% | 26.4% | 0.0% |

The limit applies to an author's work as a whole, so single records can still exceed it. One person
under two unrelated names ("Vergilius" and "Maro") would also slip through if the texts differ.

**What it did to published figures.** Every model so far was trained and scored on the old split.

| | as reported | on unseen text only |
|---|---:|---:|
| LATIN-LII, perplexity ↓ | 21.3 | **23.4** |
| Track B bigram floor, perplexity | 185.9 | 192.6 |
| LATIN-LII, × floor ↑ | 8.73 | **about 8.2** |
| LATIN-VII, perplexity ↓ (Caesar only) | 70.1 | about 2% higher |
| OCR Tier 1, `fim`: damage repaired ↑ | 68.4% | 65.1% |
| OCR Tier 1, `fim`: broken per 1,000 ↓ | 1.91 | **2.22, over the limit of 2** |

"Unseen" means validation records sharing at most 5% of their runs with training, and for OCR the
144 of 240 dev passages sharing none. LATIN-LII's figure comes from 4,849 evenly spaced windows,
which give 21.3 over the whole split, as published. OCR Tiers 2 and 3 already excluded text shared
with training.

Corrected on 2026-12-22: the website (`site/`, once deployed), `docs/explainer.html` (kept as a
snapshot of 1 September, with a notice and the figures above), the cards in `docs/modelcards/`, and
LATIN-VII's card on Hugging Face.

## The rebuild of 2026-12-19

The corpus, the 4k vocabulary and the floors are new. The previous build is kept in
`data/archive/2026-08-27/` (interim, processed and reports; not in git).

- **No model trained before the rebuild can be scored on the new split.** They trained on some of
  what it holds out, and through another vocabulary. Score them against the archived build.
  LATIN-VII is retrained (below); LATIN-LII would take about 70 hours.
- **The corpus is 7% smaller in Track A and 6% in Track B, and what went is repetition.** Dedup used
  to estimate how much of a short text sits inside a long one, and beside a much longer text the
  estimate is noise. It now measures it. That rescued 56 Track A texts (176,456 words) dropped on
  chance matches, such as an ode of Horace "in" Erasmus' *Adagia*, and caught 1,149 second editions
  (7.1M words) it had missed: Justinian, the letters of Jerome and Augustine, Plautus. At most about
  35,000 of those words are in passages the kept copy lacks. `dedupe.py --verify` now finds nothing
  below its floor; before, it flagged 107 marks.
- **OCR Tier 1 was drawn from the old held-out text**, some of which is now in training. Rebuild and
  re-lock it before the next OCR run, which also removes its leak.
- The pipeline recomputes the floors for `corpus` and `classical` only. Track B needs
  `python src/evaluate.py --baselines --corpus corpus-b`.
- It used the sources already on disk (`--skip-fetch`), so `pipeline.py --status` still calls `fetch`
  stale. Add `--skip-fetch` unless you want to download them again.

## Open bugs

None known. The last one, `train.py` handing on its last step rather than its best, was fixed on
2026-12-26; see Training in the README.

## Next steps

1. Deploy the corrected website after merging. LATIN-LII on the clean split, or a larger one,
   waits for a use that needs it.
   104M parameters (dim 832, 12 layers, 13 heads) fit on the 16 GB M2. With `--precision bfloat16`,
   4 passes over `corpus-b` take about 105 hours plus evaluation, against 128 in 32-bit. Two limits:
   - The 16-bit test covered 2,000 steps, under 1% of that run (241,500 steps). Its loss was 0.0035
     higher at the end, with one seed, so whether the gap grows over a full run is untested.
   - By the sizing rule in the README, 4 passes suit about 50M parameters and 104M wants about 8.
     LATIN-LII was still improving when it stopped, so expect a gain, but not a guaranteed one.
2. OCR: settle the harm-limit decision below, rebuild Tier 1, re-tune, and run the test splits once.
3. OCR for the corpus: build a **quality gate** that estimates a page's error rate without a
   transcription, and **size the harvest**: how much new, recent-enough Latin archive.org holds.
4. Re-run the chat fine-tune on a better base. Only `latin-2-chat` exists, on the 15.9M model;
   re-mine `dialogue.py` from the new corpus first.
5. Run the disjoint-phase ablation: leave classical text out of phase 1, to separate transfer from
   extra passes over the same text.
6. Probe syntax with the UD Latin treebanks. They are declared as `eval`; keep them out of training.

## Open decisions

- **What does the OCR harm limit count on real scans?** Of 48 words `fim` "broke", about 35 were
  errors in the transcription that it had fixed. Options: keep the limit as is; apply it only to
  words in the lexicon and report the rest separately; or check the ~50 words per run by hand. This
  is worth more recall than any further work on the proposer.
- **What is "clean enough" for the corpus?** The explainer uses 2% of characters wrong as a
  placeholder.
- **Should the copy rule be wired into the scoring tools?** It lowers LATIN-VII's perplexity by
  8.8%. It must stay off when sampling, because copying feeds itself.
- **Does 19th-century editorial Latin belong in training?** About 447k words of CSEL prefaces,
  labelled NEOLATIN / SCHOLARSHIP. It is the hardest genre in the corpus for the bigram model.
- **Should OCR Tier 1 use noise fitted from real scans?** That re-locks it and changes every Tier 1
  number.

## Corpus

From `data/processed/*.summary.json` and `reports/baselines-*.json`. Regenerate those rather than
editing here.

| corpus | records | words | training tokens | bigram floor (perplexity) |
|---|---:|---:|---:|---:|
| `corpus` (Track A) | 9,687 | 87,954,940 | 169,580,971 | 198.4 |
| `classical` (Track A) | 211 | 4,728,242 | 10,022,257 | 161.9 |
| `corpus-b` (Track B) | 10,442 | 126,152,298 | 247,330,233 | 190.6 |
| `classical-b` (Track B) | 220 | 5,305,813 | – | – |

| period | Track A words | share | Track B words | share |
|---|---:|---:|---:|---:|
| CLASSICAL | 4,728,242 | 5.4% | 5,305,813 | 4.2% |
| LATE | 26,176,276 | 29.8% | 26,323,147 | 20.9% |
| MEDIEVAL | 21,225,165 | 24.1% | 42,461,987 | 33.7% |
| NEOLATIN | 938,868 | 1.1% | 20,512,112 | 16.3% |
| UNASSIGNED | 34,886,389 | 39.7% | 31,549,239 | 25.0% |

Track A text is 89.0% transcribed, 7.0% OCR-derived (CSEL) and 4.0% unknown (the Latin Library
and Tesserae).
Dedup removed 42.8M words, 32.7% of what was extracted.

### Sources

| source | status |
|---|---|
| Perseus, DigilibLT, CSEL, Latin Library, EDH, EDCS, Papyri.info, Vicifons, Tesserae | In Track A. Vicifons is by far the largest, because it hosts the *Patrologia Latina* |
| Corpus Corporum | In Track B: 1,518 records. Mostly medieval and neo-Latin |
| LASLA | In Track B, but nearly all duplicate. Its value is hand-verified morphology, for evaluation |
| Gutenberg | Reader written, never tried on real files. Needs a manual download, ~500k words |
| LatinISE | Off by default: largely derived from other collections |
| IntraText | Off. The licence would allow Track B, but the site forbids bulk download. Ask EuloTech for a dataset |
| Musisque Deoque | No licence stated, so unusable. The most valuable permission still to request |
| PHI | Nearly all classical Latin, not openly licensed. Also worth asking |

Derived collections add little: **95% of Tesserae was already present**. Expect the same of others,
whatever their headline size.

## Models

`python src/compare.py` is the source; this is a snapshot of 2026-12-22. Perplexity compares only
within one corpus build.

**On the corpus build of 2026-12-19**, the clean split

| run | params | trained on | epochs | perplexity ↓ | × floor ↑ | memorised ↓ |
|---|---:|---|---:|---:|---:|---:|
| **latin-vii** (published 2026-12-22) | 7.28M | classical | 14.2 | 60.9 | 2.66 | 0% |

Its × floor matches the old model's 2.65, as expected: the classical split barely leaked. In 1,903
twelve-word windows of its generated text, none is in training; from 5 words up it overlaps training
no more than real unseen Latin does (0.0% for both).

**On the corpus build of 2026-08-27** (× floor is against that build's floors), as reported before
[the correction](#the-validation-leak)

| run | params | trained on | epochs | perplexity ↓ | × floor ↑ | memorised ↓ |
|---|---:|---|---:|---:|---:|---:|
| latin-vii (published 2026-09-01 to 2026-12-22) | 7.28M | classical | 14.2 | 70.1 | 2.65 | 0% |
| **latin-lii-latinitas** (LATIN-LII) | 52.07M | corpus-b | 4.0 | 21.3 | 8.73 | 0% |
| latin-lii-fim (gap-filling, for OCR) | 52.07M | corpus-b | +0.2 | 21.4 | 8.69 | – |
| latin-lii-romanitas (abandoned) | 52.07M | classical | +2.0 | 30.2 | 6.15 | – |

**Older builds, not comparable with those or across builds**

| run | params | trained on | perplexity ↓ |
|---|---:|---|---:|
| latin-xxv-2-latinitas / latin-xxv-2 | 27.49M | corpus / then classical | 25.8 / 30.1 |
| latin-xxv-latinitas / latin-xxv | 27.49M | corpus / then classical | 25.2 / 29.8 |
| latin-2-latinitas / latin-2 | 15.90M | corpus / then classical | 48.2 / 44.1 |
| ablation-no-latinitas | 15.90M | classical | 58.3 |
| latin-0 | 3.53M | classical | 74.3 |

### What the runs established

- **More data beats a bigger model.** On classical text, doubling parameters from latin-0 to
  LATIN-VII gained about 6%; training on 25 times more Latin (LATIN-LII, 27.3) gained 61%.
  LATIN-VII's value is its licence, not its quality.
- **Narrowing onto classical text helps only small models.** It improved the 27M model on classical
  (34.8 → 28.3) and hurt the 52M one (27.3 → 30.2), which has too few classical tokens per
  parameter and overfits. LATIN-LII is therefore single-phase.
- **That narrowing phase adds no new text.** `classical.train` is a subset of `corpus.train`, so
  part of its benefit is extra passes rather than transfer. In the latin-0 → latin-2 ablation, size
  gave about 53% of the gain and the two-phase schedule about 47%.
- **The models do not recite.** 0 of 3,411 twelve-word windows for LATIN-LII and 0 of 3,476 for
  LATIN-VII. The control, held-out Latin, scored 6.0% against LATIN-LII's training text, but the
  leak inflated that, so do not read it as the natural rate. A gap between
  training and validation loss is *not* evidence of memorisation.

## OCR repair

The goal is to download OCR text from archive.org, correct it well enough, and add it to the
training corpus. Protocol: [`ocr/README.md`](ocr/README.md). Full account with charts:
[`docs/ocr-explainer.html`](docs/ocr-explainer.html). Proposed next design, not built:
[`docs/latin-lii-ocr-arch.md`](docs/latin-lii-ocr-arch.md).

**Given the same suggested corrections, does reading context with LATIN-LII repair more, and break
less, than counting word frequencies? Yes on overall repair, at similar harm, but real scans stay
hard.** Everything below is from practice (dev) splits; **the test splits have never been run**, and
running them freezes the hypotheses.

`unigram` scores by word frequency, `lii` by LATIN-LII, `fim` by the gap-filling version. Harm limit:
2 words broken per 1,000.

| benchmark | system | damage repaired ↑ | real-word damage ↑ | non-word damage ↑ | precision ↑ | broken per 1,000 ↓ |
|---|---|---:|---:|---:|---:|---:|
| Tier 1, simulated (240 passages) | unigram | 46.7% | 36.7% | 49.8% | 91.7% | 1.41 |
| | lii | 67.1% | 49.6% | 72.5% | 92.2% | 1.58 |
| | fim | 68.4% | 53.0% | 73.1% | 90.7% | 1.91 |
| Tier 2, real scans (652 passages) | unigram | 19.3% | 18.9% | 19.5% | 81.2% | 1.45 |
| | lii | 25.0% | 11.6% | 31.9% | 90.7% | 1.26 |
| | fim | 27.3% | 13.3% | 34.4% | 90.8% | 1.23 |

Tier 1 is flattered by [the validation leak](#the-validation-leak): on unseen passages `unigram`
repairs 44.0% (1.67 broken per 1,000), `lii` 64.1% (2.08) and `fim` 65.1% (2.22). The lead over
counting holds; the harm limit does not. Otherwise these are current. **The tables in `ocr/README.md` §1, §2 and §4 predate the rebuilt proposer** and
still need updating from here.

**Tier 3, archive.org's own OCR** (728 passages, 25 books): `fim` takes characters wrong from 4.71%
to 4.05% and repairs 21.2% of the damage, breaking 1.01 per 1,000. After repair 11 of 25 books are
at or below 2%; 7 stay above 5%.

Findings that should steer the work:

- **Simulated damage overstates real repair about 2.5×.** Quote Tier 2 or 3 as OCR performance,
  never Tier 1.
- **A fresh OCR reading beats repair on modern print.** Nine books archive.org has re-read went from
  11.2% to 5.0% of characters wrong with no model. Books from 1889–1912 lost 70–90% of their errors,
  early print far less.
- **About 45% of the proofread text in these books is already in the corpus**: close to 100% for
  classical works, close to 0% for neo-Latin and teaching texts.
- **The proposer caps what is possible.** The right word is among the suggestions for 57.4% of real
  damage (77.9% simulated).
- **Caution costs a lot of recall.** The rule declines 1,756 damaged words whose correction it was
  offered, and fixes 2,003. With margin 2 instead of 6, recall is 40.5%.
- **Frequency still wins on damage that forms another real word** in real scans, such as long s:
  `femen` for `semen`.
- **Gap-filling training helped scoring, not generation.** The model's own suggestions add 0.1
  points to the ceiling. A retrain would need to weight the closing token.
- Page-level clues are implemented, but do nothing on 60-word passages.
- **Speed:** about 4.7 s per passage, one model call per word. Batching is the obvious fix.

```bash
python ocr/bench.py run unigram lii fim --quiet            # Tier 1 dev, ~20 min
python ocr/bench.py run unigram lii fim --tier 2           # Tier 2 dev, ~1 h
python ocr/bench.py run identity unigram lii fim --tier 3 --split current    # ~2 h
python ocr/tune.py trace fim --tier 2 && python ocr/tune.py sweep fim:latin-lii-fim --tier 2 --frontier --save
python ocr/tune.py ceiling unigram --tier 2
python ocr/ia.py find && python ocr/ia.py fetch            # then: compare, build, overlap
python ocr/bench.py run unigram lii fim --split test --tier 2    # NOT YET RUN: freezes the hypotheses
```

## Copying, written into LATIN-VII

LATIN-VII cannot copy a word from earlier in the text. `weightwriting/copy_circuit.py` writes that
ability into new dimensions of the weights without training. On six locked test authors
(perplexity ↓): unedited 73.10, temperature alone 71.84, written circuit 69.46, the same idea as a
rule in code **66.69**. Use the rule where code can run, and only when scoring. These figures are
for the LATIN-VII of 2026-09-01, kept in `checkpoints/archive/2026-09-01-latin-vii/` with its
tokenizer in `data/archive/2026-08-27/`. `checkpoints/latin-vii.*` is now the retrained model, so
running `copy_circuit.py` again measures that one instead. Details:
[`weightwriting/README.md`](weightwriting/README.md).

## Settled: do not relitigate

- **4,000-token vocabulary.** Larger ones memorise whole inflected forms.
- **Fold `v`→`u` and `j`→`i` in the corpus.** Writing `v` would be a display step, not a corpus
  change.
- **Hold out whole authors**, not works or lines, and compare the text as well as the name.
- **Mark duplicates, do not delete them.** Only a direct comparison counts: chaining similar texts
  once discarded 12M words.
- **OCR harm limit of 2 broken words per 1,000**, deliberately strict. Only what it counts is open.
- **No direct OCR rewriter** until the alternatives are exhausted, and then judged on real scans.
- **Training does not need more CPU cores.** It is bound by the GPU and memory bandwidth.

## Gotchas

**Training and models**

- Keep batches small: 16 at dim 512, 8 at dim 640. Above that, memory spills to swap and speed
  falls 10× or more. Watch free memory, not the process size: MLX memory does not show in `ps`.
- Run one GPU job at a time. `_common.py` caps the MLX cache at 1 GB; keep it. `train.py` now does
  the same by default (`--cache-limit`), and `--gpu-share` and `taskpolicy -b` leave room for other
  work; see Training in the README.
- A model without its own vocabulary writes confident nonsense: LATIN-XXV-2 scored 3,740 through
  the wrong one. Loaders now refuse.
- Never quote one corpus's floor against another's model. It once overstated latin-0 by 23%.
- Record the model with any generated sample (`evaluate.py --sampled-from`).
- Checkpoints are 200–400 MB each, and this disk has run low.

**Pipeline**

- Do not edit a stage's script while it runs.
- Killing `pipeline.py` does not kill the stage it started.
- `pgrep -f "src/pipeline.py"` in a wait loop matches itself and never ends.
- macOS has no `setsid`. Launch long jobs detached, or they die with the shell.
- Dedup is sensitive at the margin: a trivial text change can flip which of two near-equal copies
  is kept.

**Text**

- Only 109 of 325 Perseus edition elements carry `xml:lang`. Requiring it once lost two thirds of
  the corpus. EpiDoc tags Latin as `la`, Perseus as `lat`.
- `<pb/>` and `<lb/>` fall inside words in literary editions, but separate them on inscriptions.
- The date in a TEI header can be the encoding date, not the date of composition.
- A preface is the editor's writing, not the ancient author's.
- Whole foreign-script paragraphs must be dropped before look-alike letters are repaired; stray
  foreign characters, after.

**OCR**

- `bench.py` fits its noise model on the tier it runs on. Never carry one tier's over to another;
  Tier 3 deliberately uses Tier 2's.
- Tier 3 must never include Tier 2's test books; `build` enforces it.
- Traces recorded before 2026-09-18 cannot be replayed.
- Wikisource "proofread" pages still contain errors.
- archive.org returns HTTP 500 for some items; `find` records them and moves on.

[`docs/external-review-2026-08-15.md`](docs/external-review-2026-08-15.md) is an independent review
that found five real bugs. It cites files as they were then.

## History

| date | what |
|---|---|
| 2026-08-12 | Project assessed: data is the limit, not compute |
| 2026-08-17 | 79M-word corpus from five sources; latin-0, latin-2 and the chat proof |
| 2026-08-19 | LATIN-XXV trained, 27.5M parameters |
| 2026-08-21 | Clean rebuild. An earlier build reproduced bit for bit from pinned sources |
| 2026-08-25 | Track B gets its first source. Dedup fix recovers 12M words |
| 2026-08-26 | Readers for every green source; Tesserae added |
| 2026-08-27 | Current corpus build; Corpus Corporum joins Track B |
| 2026-09-01 | LATIN-LII and LATIN-VII trained |
| 2026-09-06 | Code review of `src/`: ids, idempotence, tokenizer guards, parallel stages |
| 2026-09-17 | Demos and website merged; OCR benchmark defined |
| 2026-09-24 | OCR repair measured on real scans and on archive.org's text |
| 2026-11-03 | Copy circuit written into LATIN-VII and tested |
| 2026-12-19 | Validation leak and dedup errors found and fixed; corpus rebuilt |
| 2026-12-22 | LATIN-VII retrained on the clean split and uploaded (revision `bf521ac`) |
| 2026-12-26 | `train.py` keeps the weights with the lowest validation loss |
| 2026-12-27 | `train.py` can share the machine: `--cache-limit`, `--gpu-share` |
