# LATIN-LII in an OCR pipeline built on Tesseract

A design proposal, written 2026-09-24. **Nothing here is built or measured
at scale yet.** The facts in section 1 were checked against Tesseract's
documentation, its issue tracker, and by running Tesseract 5.5.3 on one real
archive.org page (*A First Latin Reader*, 1912, item
`firstlatinreader00nuttrich`, page n40).

It builds on what `ocr/` has measured (see `docs/ocr-explainer.html`):
repairing text *after* OCR removes 14–17% of character errors, while a better
OCR reading removes 50–90% on post-1850 print. The idea here is to let
LATIN-LII choose among the readings **Tesseract itself was unsure about**,
where the page image has already narrowed the options. The post-OCR repairer
stays, for the errors Tesseract's alternatives cannot express.

In every table: ↑ higher is better, ↓ lower is better.

*An earlier draft of this document was built on PyLaia. It was dropped:
PyLaia's last release pins Python 3.9–3.10, torch 1.13 and torchaudio 0.13,
and its language-model path runs through a torchaudio decoder that is being
removed.*

---

## 1. The facts the design has to respect

| Fact | How it was checked | Consequence |
|---|---|---|
| Tesseract is maintained: 5.5.3 released 2026-07-24, commits in September 2026. Installed here via Homebrew as a normal binary. | GitHub API, `tesseract --version` | No pinned Python environment. The pipeline runs in this repo's own process and calls `tesseract` as a subprocess. |
| Tesseract does page layout and line finding itself. | Sample page | No separate line segmenter, unlike PyLaia. |
| An official **Latin model** exists (`lat.traineddata` in `tessdata_best`, 9.7 MB). It includes word, punctuation and number **dictionaries** (`lstm-word-dawg` etc.). | Downloaded; unpacked with `combine_tessdata -u` | Usable as-is for modern print. Its dictionaries also matter two rows down. |
| **No plugin mechanism.** The only language-side controls are word lists (`--user-words`, `--user-patterns`, the model's dictionaries) and penalty parameters. | Manual page | LATIN-LII cannot be plugged *into* Tesseract's search without forking its C++. It works *on Tesseract's output* instead. |
| `lstm_choice_mode=2` writes, into the hOCR output, **the alternatives for each character, with a confidence** (`x_confs`). Each word also carries a box and a word confidence (`x_wconf`). | Sample page | This is the evidence post-OCR repair lacks: which characters the image left in doubt, and what else they could be. |
| The alternatives only appear when the model **has dictionaries** (open issue #3291). | Issue tracker; `lat` has them | Any model we fine-tune must keep its dictionaries, or the alternatives disappear. |
| The character groups do **not** line up one-to-one with the word's letters. Each word starts with a group for the preceding space, and some groups come out **empty**: in `palude`, the groups for `p` and `a` are blank. | Sample page | The parser must align groups to the word's text, not assume position *n* is letter *n*. |
| On the sample page, **73 of 253 words (29%)** had a runner-up character at ≥ 1% confidence. Most were accent ambiguities: the book prints long-vowel marks, which `lat` reads as `é`/`ü` (`cepit`: `e` 88.3 vs `é` 74.6; `palude`: `u` 87.0 vs `ü` 62.6). | Sample page | `src/normalize.py` removes diacritics, so many alternatives **collapse to the same word** after normalising and need no decision at all. |
| The alternatives are **substitutions** only. They cannot express an extra or missing letter, a split, or a join. On the sample page: `postréemo` has an extra `e`; the margin line number `10` was read as `i10.`. | Sample page | The post-OCR proposer (edits, splits, joins) is still needed, for exactly those errors. |
| The confidences are **not probabilities**: `à` 95, `a` 40, `á` 10 at one position. | Sample page | Treat them as scores. Their weight against LATIN-LII is fitted on a dev split, not assumed. |
| Speed: 2.8–7.0 s per page on this Mac's CPU, with or without alternatives. | Timed | OCR is not the bottleneck. LATIN-LII scoring (~4.7 s per 60 words today) is, until model calls are batched. |
| For early print, `lat` is not enough. **GT4HistOCR** offers 313,173 line image/transcription pairs, including an Early Modern Latin corpus, under CC-BY 4.0, in the line format Tesseract's training (`tesstrain`) uses. UB Mannheim publishes Tesseract models trained for historical print. | Dataset paper; UB Mannheim documentation | Fine-tuning is feasible without transcribing anything ourselves. Which published models include Latin still needs checking. |
| archive.org's own recent OCR *is* Tesseract 5: the item metadata of several re-read books names it. | `ocr/ia-candidates.json` | Tier 3's `current` split is, for those books, already a Tesseract baseline to beat. |

---

## 2. The pipeline at a glance

```mermaid
flowchart TD
    A[Page image<br/>archive.org / Commons scan] --> T[Tesseract 5<br/>layout, lines, LSTM, dictionaries<br/>lstm_choice_mode=2]
    T --> H[hOCR: words, boxes, word confidence,<br/>per-character alternatives]
    H --> P[Parser<br/>align character groups to the word]
    P --> N{{Normalise readings<br/>merge accent-only variants}}
    N -->|still ambiguous| E[Candidate pool per word]
    N -->|one word left| K[Keep: no decision needed]
    P -->|low word confidence| X[Post-OCR proposer<br/>ocr/repairers.py: edits, splits, joins]
    X --> E
    E --> G{{LATIN-LII chooser<br/>one score, one decision rule,<br/>one harm budget}}
    K --> PG
    G --> PG[Page pass<br/>hyphenation, repeated words]
    PG --> Q{{Quality gate<br/>estimated error rate per page}}
    Q -->|under threshold| C[(Corpus<br/>provenance: ocr-repaired)]
    Q -->|over threshold| R[Proofreading queue<br/>suspicious words flagged]

    classDef model fill:#e2ecf1,stroke:#235a75,color:#16191c
    classDef store fill:#e6eee2,stroke:#4a6b3d,color:#16191c
    class G,Q model
    class C store
```

LATIN-LII appears in three roles:
- **the chooser (G):** which reading of an uncertain word is right;
- **the page pass:** context that spans lines;
- **the quality gate (Q):** how damaged is this page.

---

## 3. One process, no service split

```mermaid
flowchart LR
    subgraph Repo["This repo — Python 3.14, one process"]
        direction TB
        W[page worker pool] -->|subprocess, per page| TS[[tesseract CLI<br/>-l lat or a fine-tuned model<br/>-c lstm_choice_mode=2<br/>-c tessedit_create_hocr=1]]
        TS -->|hOCR file| PR[ocr/tess.py<br/>parse + build readings]
        PR --> CH[chooser<br/>LATIN-LII on MLX + Rule]
        CH --> OUT[(page JSONL:<br/>printed text, normalised text,<br/>decisions, suspicion)]
    end
```

Tesseract is a binary, so the interface is a file: hOCR in, parsed words out.
The heavy part, LATIN-LII, stays where it already runs. `ocr/tess.py` is a
proposed module name.

A parsed word, with the real values from the sample page (line `line_1_11`):

```json
{"page": "firstlatinreader00nuttrich/n40", "line": "line_1_11",
 "text": "cepit", "box": [355, 1430, 503, 1495], "conf": 76,
 "chars": [["c", 94.2],
           [["e", 88.3], ["é", 74.6]],
           ["p", 95.2], ["i", 95.2], ["t", 95.2]]}
```

Only positions with a runner-up above a threshold keep their alternatives.
Here both readings normalise to `cepit`, so nothing needs deciding: the
normalising step removes the decision before the model is ever called.

---

## 4. The chooser: from character alternatives to a word decision

```mermaid
flowchart TD
    W[word from hOCR] --> U{any position with a<br/>runner-up ≥ τ?}
    U -->|no| L{word confidence<br/>below threshold?}
    U -->|yes| B[build readings:<br/>top 2–3 at up to k uncertain positions,<br/>at most 16 readings]
    B --> Z[normalise each reading,<br/>merge duplicates]
    Z --> O{more than one<br/>distinct word?}
    O -->|no| KEEP[keep Tesseract's word]
    O -->|yes| POOL[candidate pool]
    L -->|yes| PROP[proposer: edits, splits, joins] --> POOL
    L -->|no| KEEP
    POOL --> S[score each candidate<br/>in its left and right context]
    S --> D{Rule: does the best beat<br/>Tesseract's word by the margin<br/>for this kind of change?}
    D -->|yes| CHANGE[change]
    D -->|no| KEEP
```

The score for a candidate combines:

```text
total(c) = w_vis · visual(c)             # Tesseract's log confidences for the characters in c
         + w_lm  · latin_lii(c | ctx)    # how well c fits the Latin around it (normalised)
         + w_ch  · channel(c → read)     # only for proposer candidates: noise-model likelihood
```

The decision is the **existing rule** (`Rule`/`decide` in
`ocr/repairers.py`): a change must beat leaving the word alone by a margin that
depends on the kind of change, and numerals are never touched. The weights
and margins are tuned once, on a dev split, for the **whole pipeline's**
harm.

Why one pooled chooser rather than "Tesseract's dictionary, then LATIN-LII,
then the repairer": each would judge with its own idea of what is Latin, later
passes would mostly agree with earlier ones, and each would spend its own
harm budget. One chooser with one budget sees every candidate once.

---

## 5. Ways to connect LATIN-LII to Tesseract, compared

| Option | What it is | Work | Sees the image? | Verdict |
|---|---|---|---|---|
| **0. Better dictionary** | Rebuild `lat`'s word dictionary from the corpus lexicon, in printed spellings as well as normalised (`vera` and `uera`, `iam` and `jam`) | Small: `wordlist2dawg`, `combine_tessdata` | Yes (inside Tesseract) | **A cheap baseline arm.** No LATIN-LII involved |
| **A. Rescoring alternatives** | Parse `lstm_choice_mode=2`, build readings, let LATIN-LII + `Rule` choose | Parser + reading builder | Yes, through the confidences | **Start here** |
| **B. Pooled chooser** | A, plus proposer candidates for low-confidence words | A + reuse `ocr/repairers.py` | Yes | **Target design** |
| **C. Fork Tesseract** | Call LATIN-LII from inside Tesseract's LSTM beam search | C++ fork, a bridge from C++ to a Python/MLX model, called for every beam at every step | Fully | **Not recommended**: permanent maintenance of a fork, for an unproven gain |

On the dictionary in option 0: a dictionary in the corpus's normalised
spelling alone would push Tesseract away from what is printed (`vera` becomes
"not a word"). It has to list the printed forms too.

---

## 6. The page pass and the gate

```mermaid
flowchart LR
    subgraph Page["Page pass (LATIN-LII, whole page)"]
        direction TB
        P1[rejoin words broken<br/>at line ends] --> P2[same word printed<br/>correctly elsewhere<br/>on the page]
        P2 --> P3[re-decide only words<br/>still marked uncertain]
    end
    subgraph Gate["Quality gate"]
        direction TB
        G1[share of words LATIN-LII<br/>finds suspicious] --> G4[estimated<br/>characters wrong]
        G2[share of words<br/>not in the lexicon] --> G4
        G3[Tesseract word<br/>confidences] --> G4
    end
    Page --> Gate
    G4 -->|≤ threshold| C[(corpus)]
    G4 -->|> threshold| Q[proofreading queue]
```

- **The page pass** is the one second look that adds something different:
  context across lines. The page-level clues already exist in `Rule`
  (`repeated`, `seen`) but have sat idle on 60-word passages. Tesseract's
  hOCR gives the line structure they need.
- **The gate** does not correct anything; it decides admission. It has to be
  calibrated on pages with proofread text, where the true error rate is
  known, before its threshold means anything.

---

## 7. What has to be built or trained

| Piece | Source | Status |
|---|---|---|
| Tesseract 5.5 + `lat` | Homebrew, `tessdata_best` | **Ready** |
| hOCR parser and reading builder | New: `ocr/tess.py` (proposed); must handle the space group and empty groups | To write. Small |
| LATIN-LII / latin-lii-fim, proposer, noise model, `Rule` | `ocr/repairers.py`, `ocr/channel.py` | Ready. Noise model to be refitted on Tesseract's errors |
| Corpus dictionary for option 0 | Corpus lexicon, printed and normalised spellings | Straightforward |
| Early-print model | Fine-tune `lat` with `tesstrain` on GT4HistOCR's Early Modern Latin lines (CC-BY 4.0), or start from a UB Mannheim model | **The biggest unknown.** Must keep dictionaries (issue #3291) |
| Page images for evaluation | Tier 2 / Tier 3 pages, from Commons and archive.org | Available. Pages are matched to the transcription by content, as `ocr/ia.py` already does for text |

---

## 8. How to measure it

The benchmarks already exist: proofread Wikisource pages for scans on
Commons and archive.org, so both page images and truth are at hand. The same
rules apply: Tier 2's test books stay untouched until the exam, and everything
is tuned on dev.

```mermaid
flowchart TD
    I[Tier 2/3 page images<br/>+ proofread truth] --> T0[arm 0: Tesseract lat]
    T0 --> T1[arm 1: + corpus dictionary]
    T0 --> T2[arm 2: + LATIN-LII rescoring of alternatives]
    T0 --> T3[arm 3: then post-OCR repair, as today]
    T0 --> T4[arm 4: pooled chooser]
    T4 --> T5[arm 5: + page pass]
    T0 -.->|same arms| F[fine-tuned early-print model]
    T0 & T1 & T2 & T3 & T4 & T5 --> M[same metrics as ocr/bench.py:<br/>chars wrong ↓, recall ↑, broken /1,000 ↓]
```

| Question | Arms compared |
|---|---|
| Does our own Tesseract run beat archive.org's current OCR on these scans? | arm 0 vs Tier 3 `current` |
| Does a better dictionary alone help? | arm 1 vs arm 0 |
| Does LATIN-LII add anything over Tesseract's own choice? | arm 2 vs arm 0 (and vs arm 1) |
| Is pooling better than repair after the fact? | arm 4 vs arm 3 |
| Does whole-page context pay? | arm 5 vs arm 4 |
| Does fine-tuning on early print change the picture? | each arm, `lat` vs fine-tuned |

**First experiment, before any engineering: the ceiling.** On dev pages, when
Tesseract's word is wrong, how often can the true word be built from its
alternatives at up to k positions? And how many of its doubts disappear on
normalising? This is the same measure as `ocr/tune.py ceiling`. If the right
word is rarely reachable, options A and B cannot help much, and the effort
belongs in the optical model (fine-tuning) instead. The sample page already
shows one limit: extra or missing letters are never reachable this way.

---

## 9. Risks, honestly

- **The optical model decides everything upstream.** `lat` was not trained on
  early printed type. Without a fine-tuned model, early-modern books will
  reach the chooser with the right word missing from the alternatives.
- **Alternatives only cover substitutions.** Insertions, deletions, splits and
  joins need the proposer, which is text-only and less safe.
- **Confidences are uncalibrated.** Fit their weight on dev. Do not read them
  as probabilities.
- **Output quirks to guard.** Alternatives vanish for models without
  dictionaries (issue #3291), and character groups can be empty or offset by
  the space group. Tests should check the parser against real hOCR.
- **Double counting.** Tesseract's dictionary and LATIN-LII both favour known
  Latin words. Tune `w_lm` with the dictionary in place, or run Tesseract with
  a neutral dictionary and let LATIN-LII carry the language.
- **Speed.** Tesseract takes 3–7 s per page. LATIN-LII scoring is the
  bottleneck until batched (`docs/ocr-explainer.html`, next step 5).
  Normalising first removes many decisions before the model is ever called.
- **Training on its own choices.** Text chosen by LATIN-LII that enters the
  corpus will slightly favour what LATIN-LII already believes. Keep the
  provenance tag and the cap (`build.py`), as for the OCR-derived CSEL text.

---

## Sources

- Tesseract 5.5.3, run locally on archive.org item `firstlatinreader00nuttrich`, page n40, with `tessdata_best/lat.traineddata`
- [Tesseract releases](https://github.com/tesseract-ocr/tesseract/releases) and commit history (via the GitHub API)
- [Tesseract manual page (tesseract.1.asc)](https://github.com/tesseract-ocr/tesseract/blob/main/doc/tesseract.1.asc)
- [Tesseract API examples (lstm_choice_mode)](https://tesseract-ocr.github.io/tessdoc/APIExample.html)
- [Issue #3291: output of LSTM choices only works when model has dicts](https://github.com/tesseract-ocr/tesseract/issues/3291)
- [tessdata_best](https://github.com/tesseract-ocr/tessdata_best)
- [Ground Truth for training OCR engines on historical documents in German Fraktur and Early Modern Latin (GT4HistOCR)](https://arxiv.org/abs/1809.05501)
- [UB Mannheim Tesseract documentation](https://ub-mannheim.github.io/Tesseract_Dokumentation/Tesseract_Doku_Linux.html)
- [tesstrain](https://github.com/tesseract-ocr/tesstrain)
