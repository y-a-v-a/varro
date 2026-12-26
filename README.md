# Varro — an openly licensed Latin corpus, and language models trained only on Latin

Two deliverables:

1. **An open Latin corpus**: reproducible, licence-checked, with provenance for every text.
2. **Small GPT models trained from random initialisation on that corpus.** No English, no
   translations, no multilingual pretraining. The claim is "trained only on *Latin*", all
   periods of it, not "only on Classical Latin".

Published weights: **[LATIN-VII on Hugging Face](https://huggingface.co/vincent-b/latin-vii)**,
7.28M parameters, classical Latin, CC-BY-SA-4.0. The strongest model, LATIN-LII (52M), is
research-only, because part of its training text is NonCommercial.

**This file explains how the project works.
[`CURRENT_STATE.md`](CURRENT_STATE.md) says where it stands**: current figures, open bugs, next
steps, and decisions already made.

| Where | What |
|---|---|
| [`plan.md`](plan.md) | The original goals and model ladder |
| [`sources.md`](sources.md) | Licence survey of Latin text sources (historical; the manifest is authoritative) |
| [`manifest/`](manifest/) | What may enter the corpus, author dating, genres, pinned versions |
| [`demos/`](demos/README.md) | Five instruments built on the model, each paired with a held-out measurement |
| [`ocr/`](ocr/README.md) | Can LATIN-LII repair scanned Latin? Benchmark, repairers, results |
| [`weightwriting/`](weightwriting/README.md) | A copy ability written into LATIN-VII by hand, without training |
| [`site/`](site/README.md) | The public website |
| [`docs/`](docs/) | Illustrated explainers, model cards, and an external code review |
| [`reports/`](reports/) | Generated results. **The source of truth for any figure quoted in prose** |

## Quickstart

Use Python 3.14: annotations are evaluated lazily there, and the scripts rely on it. MLX runs on
Apple Silicon only, so the corpus half of the repo installs anywhere and the training half needs
a Mac.

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                 # no corpus, network or model needed

python src/fetch.py --list             # what is declared, and under what licence
python src/fetch.py --validate         # is the manifest sound?
python src/pipeline.py --status        # what is stale, and why
python src/pipeline.py                 # fetch and build, running only what changed

python src/train.py --dry-run          # check the sizing before committing to a run
python src/compare.py                  # every training run, side by side
python demos/serve.py                  # the demos, in a browser
```

Read [the rebuild warning](CURRENT_STATE.md#before-you-rebuild) before running the pipeline on a
machine that already has a corpus and models.

## Invariants

1. **`data/raw/` is immutable.** Corrections belong in code under `src/`. A hand-patched download
   breaks both reproducibility and the licence trail.
2. **Track A stays clean.** See the next section.
3. **Provenance is a standing obligation.** `python src/provenance.py --check` regenerates
   [`ATTRIBUTION.md`](ATTRIBUTION.md) and exits non-zero on drift. Run it after any manifest
   change and before publishing. Use `--corpus corpus-b` for Track B's
   [notice](ATTRIBUTION-corpus-b.md): NonCommercial limits use, it does not excuse crediting.
4. **Figures come from reports.** Copying numbers by hand is how these docs have drifted before.

## Two tracks

"May I train on this?" and "may I redistribute this?" are different questions.

| | Track A | Track B |
|---|---|---|
| Sources | Free licences only (`green`) | Adds NonCommercial sources (`amber`) |
| Published | Corpus and weights | Code, results and provenance only |
| Corpora | `corpus`, `classical` | `corpus-b`, `classical-b` |
| Models | LATIN-VII, LATIN-XXV | LATIN-LII |

Track membership is derived from the licence tier, never set by hand, and enforced in `fetch.py`,
`build.py` and `provenance.py --check`. `eval` sources never enter training. Tier `unknown` enters
neither track: silence is not permission.

**Legal basis, as the project reads it.** In the EU, Directive 2019/790 Art. 3 permits text and
data mining for scientific research by research organisations, and Art. 7(1) stops contracts
overriding that; Art. 4 extends a general exception to everyone, subject to opt-out. In the US,
non-commercial research is a strong fair-use position. Neither authorises *redistributing* the
corpus, which is why Track B is separate. Whether weights are a derivative of their training data
is unsettled, so Track B weights are not published.

## How the corpus is made

```
fetch → extract → enrich → normalize → dedupe → build → tokenizer → baselines → provenance
```

`pipeline.py` runs only what a change invalidated. Each stage's fingerprint is a hash of the
previous fingerprint, its own config and its own source. It does not use file times, because three
stages rewrite `data/interim/` in place. Extract is split per source, so adding a source
re-extracts only that one.

### Extraction

Readers are chosen by the manifest's `format` field, not by source. What they handle:

- **Editorial apparatus** (`<note>`, `<app>`, `<del>`, `<bibl>`) is dropped. `<choice>` resolves
  to the corrected or regularised reading. Editors' datelines above Cicero's letters (`Scr. Romae…`)
  go too, whether or not the source marks them.
- **Embedded Greek** is dropped by default (`--greek drop|tag|keep`). Most of it is grammarians and
  commentators quoting Greek inside Latin sentences, so it takes a token-level pass as well as
  markup.
- **English** is filtered by language tag and by a stopword list, because some translations carry
  no tag.
- **Inscriptions and papyri** (EpiDoc) follow other rules than literary TEI: a line break on a
  stone usually separates words, while in a printed edition it usually falls inside one.
- **Plain text** is the harder case. TEI names its apparatus; here running heads, section numbers
  and site furniture are inline and must be recognised by shape. Every rule matches one observed
  pattern, because a general heuristic on undifferentiated text deletes Latin.

### Dating

`enrich.py` applies [`manifest/authorities.yaml`](manifest/authorities.yaml) to give each *work* a
date and a period, with CLASSICAL ending at AD 200. Dates come from, in order: the authority file,
the source's own metadata, the volume of Migne's *Patrologia Latina* (which is ordered by author
death), and a per-source default. Every record carries `date_source` and `date_confidence`.
Inferred dates place a text on the right side of a period boundary; do not cite them as
scholarship. `--audit` lists unresolved authors.

### Normalization

The sources use opposing conventions. `v` was 12.9% of all u/v in Perseus and 0.6% in CSEL, so an
untreated tokenizer would learn publishers' habits as if they were Latin. `normalize.py`:

- folds `v`→`u` and `j`→`i` (the reverse needs morphology to know which `u` is a consonant);
- strips macrons, accents, editorial marks and stray scripts;
- repairs look-alike letters from other alphabets, and words hyphenated across lines.

Prompts are folded the same way at inference, so typing `venit` works.

### Deduplication

Latin collections copy one another heavily: 32.7% of extracted Track A words are duplicates.
`dedupe.py` compares content, not titles, using sketches of 5-word sequences.

- **Same work, several sources:** the better source wins (licence tier first, then curation rank).
- **One text inside another:** the larger wins, whatever its source. It counts as a copy when at
  least 60% of its 5-word runs occur there. Two editions of one work rarely match more closely than
  about 75%, because a single different spelling breaks five runs.
- A record is dropped only if it was **directly compared** with the one that replaces it.
- Each track is resolved separately, so Track A never depends on a research-only source.

Duplicates are marked, never deleted. `--verify` checks samples of each duplicate verbatim against
its keeper. That shows the text occurs there, not that dropping the whole record was right.

### Text provenance

Every source must declare how its text came to be text: `transcribed`, `ocr`, `model-corrected` or
`unknown`. Training on text an earlier model corrected is a feedback loop, so it has to be visible
and cappable:

```bash
python src/build.py --report
python src/build.py --exclude-provenance model-corrected
python src/build.py --max-share model-corrected=0.15
```

### Held-out text and tokenizer

Validation holds out **whole authors**, under one name per person however each source spells it,
and whole works where the author is unknown. Names are not enough, because the same text can sit in
one source under its author and in another as an anonymous chapter. So `build.py` also compares the
text: anything sharing more than 5% of its 12-word runs with the rest of the corpus stays in
training. So does any author whose name contains, or is contained in, another's ("Petrarca" and
"Francesco Petrarca"), until an alias in `authorities.yaml` makes them one person. Every build
reports what still overlaps. The models so far were scored on splits made before this check; see
[the correction](CURRENT_STATE.md#the-validation-leak).

The tokenizer is a 4,000-entry byte-level BPE, about 2 tokens per word. At that size none of twelve
test forms of *amo* is stored whole, so inflections stay visible as pieces; at 64,000 ten of twelve
are memorised. The twelve forms are an illustration, not a proof. **A model only works with the
exact vocabulary it was trained with**, so vocabularies are archived by content and loaders refuse
a mismatch.

### Record format

One JSON object per document, in JSONL, with metadata travelling alongside the text:

```json
{
  "id": "perseus/phi0119.phi001",
  "text": "Ut uos in uostris uoltis mercimoniis...",
  "author": "Plautus",
  "author_canonical": "Plautus",
  "work": "Amphitruo",
  "approximate_date": -195,
  "period": "CLASSICAL",
  "genre": "comedy",
  "source": "perseus-canonical-latinLit",
  "source_version": "4620cf8ab32865b127dce42a61e80c58b4c06de9",
  "license": "CC-BY-SA-4.0",
  "edition": "Teubner 1895",
  "language_variant": "lat-cls",
  "normalization": "v1",
  "n_words": 8412
}
```

Control tokens such as `<CLASSICAL>` are added at tokenization from `period`, so the tagging can
change without a corpus rebuild.

### Adding a source

1. Add it to `manifest/sources.yaml`. Licence, tier, format and `text_provenance` are required;
   `amber` also needs an `exclude_reason`.
2. `python src/fetch.py --validate`, then `python src/fetch.py --only <id>`.
3. `python src/pipeline.py`.
4. Commit the updated `manifest/fetch.lock.json`.

If the format already has a reader, no code is needed. A new one is a function added to
`FORMAT_EXTRACTORS` in `extract.py`.

## Sizing

The project is limited by data, not compute. The rule of thumb (Chinchilla) is about 20 training
tokens per parameter. Repeating the data helps almost as much as new data for about 4 passes
(epochs), then fades to nothing somewhere past 16 (Muennighoff et al. 2023). On the current corpora
that supports:

| epochs | classical (10.0M tokens) | Track A (169.6M) | Track B (247.3M) |
|---|---:|---:|---:|
| 4 (safe) | 2.0M params | 33.9M | 49.5M |
| 8 | 4.0M | 67.8M | 98.9M |
| 16 (aggressive) | 8.0M | 135.7M | 197.9M |

Classical Latin will stay small: Perseus already holds nearly all the canonical authors.

## Training

A run is a recipe in `configs/`:

```bash
python src/train.py --config latin-vii --dry-run
python src/train.py --config latin-xxv --phase latin-xxv-latinitas
```

Recipes state **epochs, never steps**, so the same recipe still trains the same model after the
corpus grows. Each report records the recipe, the corpus fingerprint and the tokenizer fingerprint.

A run leaves its model in `checkpoints/<run>.safetensors`: the weights with the **lowest
validation loss**, rewritten whenever a check improves on it. Every other tool loads that file
(`sample.py`, `score.py`, `sft.py`, `fim.py`, `--init-from`, `bundle.py`), and `final` in the run's
report describes it, while `last` records where the run stopped. `--resume` continues from the last
step, kept apart in `<run>.last.safetensors` with the optimizer state. Checkpoints written before
2026-12-26 have only `<run>.safetensors`, which is their last step; they still resume. Because the
same held-out text picks the weights and then scores them, the figure is very slightly optimistic.
`sft.py` and `fim.py` keep their last step: one has no validation split, and the other is judged on
two losses at once.

For a large model, add `--precision bfloat16`. It does the arithmetic with 16-bit numbers instead of
32-bit ones, while the weights, the optimizer state and the checkpoints stay 32-bit. Measured on a
104M-parameter model (M2, batch 8, context 512; one 2,000-step run each, same seed and text order):

| arithmetic | time per step ↓ | peak memory ↓ | held-out loss at step 2,000 ↓ |
|---|---:|---:|---:|
| `float32` (default) | 1.90 s | 7.3 GB | 5.3737 |
| `bfloat16` | 1.56 s | 4.7 GB | 5.3772 |

The 16-bit run was slightly behind at every check from step 600 on, by 0.003 to 0.007.

**Sharing the machine.** A long run can leave room for other work:

```bash
taskpolicy -b python src/train.py --config latin-lii --gpu-share 0.5
```

Measured on the M2 with a 52M model (dim 640, 10 layers, batch 8):

| setting | what it does | cost in training time ↓ | what other work gets back ↑ |
|---|---|---:|---|
| `--cache-limit 1` (default) | caps memory MLX keeps for reuse between steps | +3% | held memory 5.5 → 1.6 GB |
| `--cache-limit 0` | keeps none | +7% | held memory 5.5 → 0.6 GB |
| `--gpu-share 0.5` | rests after each step as long as the step took | ×2 | a GPU job beside it ran at 79% of its own speed, against 57% beside a full-speed run |
| `taskpolicy -b` | lowest processor and disk priority, efficiency cores | +3% | processor and disk |

A step still peaks at what it needs, 4.9 GB here; only a smaller batch or `--precision bfloat16`
lowers that. To give the machine back entirely, stop the run and continue later with `--resume`;
it loses at most the steps since the last checkpoint. None of these settings changes what the model
learns: weights differed by 3×10⁻⁷ between full and half share, and by 4×10⁻⁷ between two identical
runs.

`sft.py` fine-tunes a base model on question-and-answer pairs that `dialogue.py` mines from the
corpus itself: drama, catechisms, letters. It teaches turn-taking, stopping and register. It does
not teach facts: expect an interlocutor, not an assistant. `fim.py` continues a checkpoint so it
can fill a gap given the text on both sides.

## Evaluation

```bash
python src/evaluate.py --self-test                    # check the instruments themselves
python src/evaluate.py --baselines --corpus corpus    # the floor
python src/evaluate.py --memorization samples.txt     # is it reciting?
```

- **Perplexity** is roughly how many tokens the model is torn between at each step. Lower is
  better.
- **The floor** is a simple word-pair (bigram) model scored on the same held-out text. "8.73× its
  floor" means 8.73 times lower perplexity. Scores compare only when corpus *and* tokenizer match;
  `compare.py` refuses to print a ratio otherwise.
- **Memorisation** is the share of 12-word windows in generated text found verbatim in training.
  Genuine unseen Latin is scored as a control, since scripture and formula recur.

## Publishing a model

```bash
python src/bundle.py --name latin-vii                 # -> dist/latin-vii/
hf upload vincent-b/latin-vii dist/latin-vii . --repo-type model
```

`bundle.py` assembles weights, tokenizer, config, loader, attribution and model card, filling every
figure from a report. It refuses Track B models, and any floor whose fingerprints do not match.
`--research-only` builds a local Track B bundle in `dist/research/`, marked do-not-redistribute.

## Layout

```
manifest/   sources.yaml (what may enter, under what licence) · authorities.yaml (dating)
            genres.yaml · fetch.lock.json (pinned versions; commit it)
src/        corpus:   pipeline, fetch, extract, enrich, normalize, dedupe, build, tokenizer,
                      provenance, encoding, token_growth
            models:   train, sft, dialogue, fim, sample, hf_loader, bundle
            measure:  evaluate, score, compare
configs/    training recipes
reports/    generated results, committed
tests/      pytest suite
data/  checkpoints/  dist/    gitignored, rebuildable
```

## Known limitations

- **CSEL is machine-corrected OCR.** Some Greek was misread as Latin-letter gibberish that
  script-based filters cannot see.
- **A little apparatus survives as bare text** where a source gives no markup to key on.
- **About 40% of Track A's words have no period**, mostly anonymous Wikisource text. They train untagged.
- **DigilibLT:** only the text layer is used. Its annotation layer is NonCommercial, so do not
  start using it without revisiting the licence.
- **The models write Latin, not sense.** Syntax holds across long clauses; arguments do not.
