# Current state

Where the project stands, what is broken, and what to do next. Condensed 2026-12-18.
[`README.md`](README.md) explains how things work.

This file replaced a stack of dated updates, `HANDOVER.md` and `feasibility.md`. Their full text is
in git: `git show 1340661:CURRENT_STATE.md` (or `:HANDOVER.md`, `:feasibility.md`).

In every table, ↑ means higher is better and ↓ means lower is better.

## At a glance

- **Corpus:** built 2026-08-27. 94.9M words in Track A, 134.6M in Track B.
- **Models:** LATIN-VII (7.28M parameters) is published. LATIN-LII (52M) is the strongest, and
  research-only.
- **OCR repair:** works on real scans, modestly. Only practice splits have been run.
- **Copying, written into LATIN-VII by hand:** works, but the same rule in code works better.
- **The next corpus rebuild is overdue**, and has consequences. Read the next section first.

## Before you rebuild

`pipeline.py --status` reports **all nine stages stale**, so a plain `python src/pipeline.py`
refetches and rebuilds everything. That is wanted eventually, but it:

- retrains the 4k vocabulary. Old ones are archived by content, so existing models still load;
- moves every floor, so no current model's "× floor" survives;
- may change the held-out text that OCR Tier 1 was drawn from. Its split is locked by hash, so
  check it afterwards.

Fix the open bugs below first, so that they land in one rebuild. Then run `dedupe.py --verify` and
re-measure the baselines.

## Open bugs

1. **Caesar is in both training and validation.** `classical.validation` holds *De Bello Civili* 1,
   which is also in training under "Julius Caesar". 31% of its 16-token runs are verbatim in
   training, against at most 0.10% for any other held-out author. It flatters LATIN-VII's published
   70.1 by about 2% (69.87 without Caesar, 68.41 with, as measured in `weightwriting/`), and makes
   the model card's "no author in the validation set appears anywhere in training" false. *Not
   fixed.*
2. **Record ids collide.** 16 ids cover 32 records in the built Track A corpus; none crosses the
   train/validation split. This is also why `dedupe.py --verify` reported 130 Track A and 193
   Track B marks below its 15% floor: it was looking up the wrong keepers. *Fixed in `extract.py`;
   takes effect at the next extract.*
3. **Editorial datelines remain.** `Scr. Romae…` headers above Cicero's letters were stripped from
   Perseus, but about 310 remain in the full corpus through other copies: 283 from the Latin
   Library, 29 from Vicifons (counted 2026-12-18 with a rough pattern). An earlier model learned to
   write them. *Not fixed for those sources.*
4. **Some Wikisource link residue remains** (`w:it:Clemente IU`). 54 matches, the ones inspected
   all in an Italian user page that is arguably not a Latin text at all. *Not fixed.*
5. **`train.py` saves the latest checkpoint, not the best.**
6. **A fresh install cannot train a tokenizer.** `requirements.txt` asks for `tokenizers>=0.20`, which
   now installs 1.0.0, and that version has no `tokenizers.trainers`. Three tests fail there
   (2026-12-18). The existing `.venv` has 0.23.1 and works. *Not fixed; capping it at `<1` would.*

## Next steps

1. Fix bugs 1, 3 and 4, then rebuild once.
2. OCR: settle the harm-limit decision below, re-tune, and run the test splits once.
3. OCR for the corpus: build a **quality gate** that estimates a page's error rate without a
   transcription, and **size the harvest**: how much new, recent-enough Latin archive.org holds.
4. Re-run the chat fine-tune on a better base. Only `latin-2-chat` exists, on the 15.9M model;
   re-mine `dialogue.py` after the rebuild.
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

From `data/processed/*.summary.json` and `token-growth.json`. Regenerate those rather than editing
here.

| corpus | records | words | training tokens | bigram floor (perplexity) |
|---|---:|---:|---:|---:|
| `corpus` (Track A) | 10,782 | 94,923,570 | 183,251,246 | 180.6 |
| `classical` (Track A) | 261 | 5,055,913 | 10,671,431 | 185.7 |
| `corpus-b` (Track B) | 11,706 | 134,566,581 | 263,542,144 | 185.9 |
| `classical-b` (Track B) | 278 | 5,691,906 | 11,958,293 | – |

| period | Track A words | share | Track B words | share |
|---|---:|---:|---:|---:|
| CLASSICAL | 5,055,913 | 5.3% | 5,691,906 | 4.2% |
| LATE | 28,040,177 | 29.5% | 29,036,865 | 21.6% |
| MEDIEVAL | 21,400,056 | 22.5% | 42,926,912 | 31.9% |
| NEOLATIN | 938,868 | 1.0% | 20,555,831 | 15.3% |
| UNASSIGNED | 39,488,556 | 41.6% | 36,355,067 | 27.0% |

Track A text is 87.4% transcribed, 6.6% OCR-derived (CSEL) and 6.0% unknown (the Latin Library
and Tesserae).
Dedup removed 35.8M words, 27.4% of what was extracted.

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

`python src/compare.py` is the source; this is a snapshot of 2026-12-18. Perplexity compares only
within one corpus build.

**Comparable to the current floors**

| run | params | trained on | epochs | perplexity ↓ | × floor ↑ | memorised ↓ |
|---|---:|---|---:|---:|---:|---:|
| **latin-vii** (published) | 7.28M | classical | 14.2 | 70.1 | 2.65 | 0% |
| **latin-lii-latinitas** (LATIN-LII) | 52.07M | corpus-b | 4.0 | 21.3 | 8.73 | 0% |
| latin-lii-fim (gap-filling, for OCR) | 52.07M | corpus-b | +0.2 | 21.4 | 8.69 | – |
| latin-lii-romanitas (abandoned) | 52.07M | classical | +2.0 | 30.2 | 6.15 | – |

**Older corpus builds, not comparable with those or across builds**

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
  LATIN-VII. Genuine unseen Latin scored 6.0% against LATIN-LII's training text. A gap between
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

These are current. **The tables in `ocr/README.md` §1, §2 and §4 predate the rebuilt proposer** and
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
rule in code **66.69**. Use the rule where code can run, and only when scoring. Details:
[`weightwriting/README.md`](weightwriting/README.md).

## Settled: do not relitigate

- **4,000-token vocabulary.** Larger ones memorise whole inflected forms.
- **Fold `v`→`u` and `j`→`i` in the corpus.** Writing `v` would be a display step, not a corpus
  change.
- **Hold out whole authors**, not works or lines.
- **Mark duplicates, do not delete them.** Only a direct comparison counts: chaining similar texts
  once discarded 12M words.
- **OCR harm limit of 2 broken words per 1,000**, deliberately strict. Only what it counts is open.
- **No direct OCR rewriter** until the alternatives are exhausted, and then judged on real scans.
- **Training does not need more CPU cores.** It is bound by the GPU and memory bandwidth.

## Gotchas

**Training and models**

- Keep batches small: 16 at dim 512, 8 at dim 640. Above that, memory spills to swap and speed
  falls 10× or more. Watch free memory, not the process size: MLX memory does not show in `ps`.
- Run one GPU job at a time. `_common.py` caps the MLX cache at 1 GB; keep it.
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
