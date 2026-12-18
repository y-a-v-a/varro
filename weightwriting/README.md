# weightwriting — can a copy ability be written into LATIN-VII by hand?

**Yes. It works, but the same idea written as ordinary code works better.** On six authors
the design never saw, a circuit written into the weights with no training lowers perplexity
by 5.0%, and a few dozen lines of code doing the same job lower it by 8.8%. Perplexity is roughly
how many tokens the model is torn between at each step, so lower is better. Temperature alone,
which softens overconfidence and adds no ability, gives 1.7%.

<!-- table:test-results -->
| version | perplexity ↓ | change from unedited ↓ | 95% interval |
| --- | ---: | ---: | ---: |
| Unedited | 73.10 | – | – |
| Temperature alone | 71.84 | -1.7% | -1.9% to -1.6% |
| First circuit + temperature | 70.96 | -2.9% | -3.2% to -2.6% |
| Parallel circuit, boost 1 + temperature | 70.40 | -3.7% | -4.0% to -3.4% |
| Parallel circuit, boost 3 + temperature | 69.46 | -5.0% | -5.7% to -4.3% |
| Rule in code + temperature | 66.69 | -8.8% | -9.6% to -7.9% |
<!-- /table:test-results -->

Scored over 354,048 tokens, with settings frozen and committed before the first score; reruns
only confirm the number. Intervals describe these authors' text, not what a further author would
do. In every table in this file, ↑ means higher is better and ↓ means lower is better.

**Use it to score text, not to write it.** Copying feeds itself when a model samples: at boost
3 a word doubles 27% of the time, against 0.08% in real Latin. The rule does the same, but it
can be switched off when sampling. A weights file cannot, so boost 1 exists: −3.7%, with
a word doubling 0.88% of the time.

**Recommendation.** Where code can run, use the rule when scoring and leave it off when
sampling. Keep a written model for when a single self-contained weights file is what matters,
and accept that it costs more than the rule (file 29 MB → 52 MB) and gains less. Nothing here
has been wired into `src/`, and no published artifact has changed.

The idea comes from
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/),
which finds that "editing weights could remove an obstacle that hid an ability, but it could not
add an ability the model lacked". That held for edits in place: scaling LATIN-VII's existing heads
did nothing, because no copy head exists to scale. What got round it was adding new heads and
dimensions, which the article's in-place edits did not do.

```bash
source .venv/bin/activate
pip install -r weightwriting/requirements.txt

python weightwriting/copy_circuit.py lock      # choose and hash the test authors; no model
python weightwriting/copy_circuit.py survey    # what the unedited weights show
python weightwriting/copy_circuit.py dev       # tune on the development authors; freeze settings
python weightwriting/copy_circuit.py effects   # grammar, recitation, generated text
python weightwriting/copy_circuit.py build     # write checkpoints/latin-vii-copy.safetensors
python weightwriting/copy_circuit.py test      # one run on the locked authors: the number to quote
python weightwriting/copy_circuit.py tables    # regenerate this file's tables from the reports
pytest tests/test_weightwriting.py             # the arithmetic, on a tiny untrained model
```

| file | what it is |
|---|---|
| `copy_circuit.py` | All the code: widening, both circuits, the rule, scoring, every report. |
| `test.lock.json` | The six test authors, each text's hash, and why every other candidate was refused. |
| `requirements.txt` | numpy, which only this directory needs. |
| `../reports/weightwriting-*.json` | What each command measured. Generated; every number below comes from these. |

## On the test authors

<!-- table:test-authors -->
| author | unedited ↓ | temperature ↓ | first circuit ↓ | parallel, boost 1 ↓ | parallel, boost 3 ↓ | rule ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tertullian (Christian apologetic) | 138.8 | 131.5 | 130.7 | 130.1 | 130.0 | 120.8 |
| Varro (farming) | 91.1 | 89.8 | 88.9 | 88.1 | 87.2 | 83.2 |
| Pomponius Mela (geography) | 86.6 | 84.5 | 84.4 | 83.7 | 84.8 | 81.1 |
| *Rhetorica ad Herennium* (rhetoric) | 76.8 | 75.8 | 74.1 | 73.7 | 71.9 | 67.7 |
| Frontinus (stratagems, aqueducts) | 68.7 | 67.8 | 66.1 | 65.4 | 62.9 | 60.9 |
| Manilius (astrological verse) | 37.4 | 37.3 | 37.3 | 37.0 | 37.0 | 36.9 |
<!-- /table:test-authors -->

What was stated before the run, and what happened. All differences below are in perplexity, on
the same windows.

| stated test | result | held? |
|---|---|---|
| Parallel circuit, boost 3, beats temperature: interval below zero, at least 4 of 6 authors | −3.3% (−3.9% to −2.8%), better on 5 of 6 | yes |
| Parallel circuit, boost 1, beats temperature on the same terms | −2.0% (−2.2% to −1.8%), better on 6 of 6 | yes |
| Parallel circuit, boost 3, beats the first circuit: interval below zero | −2.1% (−2.5% to −1.7%) | yes |
| Parallel circuit, boost 3, is level with the rule: interval within ±0.5% | rule ahead by 4.2% (3.9% to 4.5%) | no |

So the rule stays more than 0.5% ahead, and the recommendation stated in advance applies.

The test agrees closely with the development authors (5.3% and 9.0% for the same two versions),
so there is no sign the design overfitted them. No single author carries the gain: removing any
one leaves the parallel circuit between −4.0% and −5.9%, and the rule between −8.0% and −10.4%.
Manilius, the one verse author, barely moves under any version. At boost 3 Pomponius Mela does
slightly worse than temperature alone.

### What this does not show

- **It needs context to work.** Every score here has at least 256 tokens behind it. A short
  passage has little to copy, which is probably why the grammar checks below barely move.
- **Thirteen authors in all.** Intervals resample windows within them and say nothing about the
  spread across authors in general.
- **The rule has only been measured on perplexity, the grammar checks and generated text.** Its
  effect on the other demos and on OCR repair has not been measured, and those are where it would
  be used.
- **No fix for repetition was tried.** Boost 1 only turns the problem down.
- **The 36-number limit on the circuit is my reading, not a measurement** (see *On the development
  authors*).

## If you want to use any of this

- **The rule** needs a few dozen lines where the demos read the model's scores (`rule_tables` and
  `RuleModel` in `copy_circuit.py`). The frozen setting is temperature 1.2, copy bonus 2, seen bonus
  0.75, with the copy bonus shared across matches. This is not done: changing how the scoring tools
  behave is a decision for its own commit.
- **Temperature 1.1** is a one-number gain of 1.7% for scoring, with nothing else changed.
- **The written model** is `checkpoints/latin-vii-copy.safetensors`, built by `build` at boost 3.
  `build --writing` writes the boost 1 version beside it, as `latin-vii-copy-writing.safetensors`.
  Both load through the unmodified `GPT` class as `GPT(4000, 396, 6, 11, 512)`. Neither is a published
  artifact. Publishing one would need its own name and model card, because "trained from random
  initialization" stops being true of it. No licence changes, since the circuit uses nothing from LATIN-LII or any
  other NonCommercial source. Grafting from LATIN-LII would carry its NonCommercial term into the
  weights, which is why this was written from scratch.

### Reproducibility

Every command checks that `checkpoints/latin-vii.safetensors` is the checkpoint these results
describe (`45aa40fb…`). On MLX 0.32.0, the version the reports record, a rebuild is byte-identical
and a rerun of `test` gives identical numbers. On MLX 0.32.4, in a fresh environment built only from
the requirements files, the edited weights differ in their last digits and the scores agree to
about 1 part in 100,000, so `test` still reports them the same. The whole sequence takes about 50
minutes on an M2, most of it in `dev` and `effects`.

## The question, and what counts as an answer

> Can a copy ability be written into LATIN-VII's weights, with no training, so that
> it predicts authors it has never seen better than temperature alone, without
> harming anything else? And is that worth doing, compared with the same idea
> written as ordinary code?

*Perplexity* is the score throughout: roughly how many tokens the model is torn
between at each step. *Temperature* divides the model's scores by a constant, which
softens overconfidence; it adds no ability, so it is the baseline to beat.

### Three groups of text, kept apart

| group | used for | why |
|---|---|---|
| `classical.train` | LayerNorm scales for the circuits, and the first circuit's decoder. | The model has already memorised much of it, so it cannot show the value of copying. |
| **Development authors**: `classical.validation` without Caesar | Designing the circuit and tuning its settings. | Seven authors. I redesigned the circuit while watching them, so numbers here are optimistic even when settings are cross-fitted (chosen on one group of authors and scored on the other). |
| **Test authors**: six, locked below | Scored once, with settings already frozen. | Nothing about the design has been chosen by looking at them, so this is the number to quote. |

Caesar is excluded from development because *De Bello Civili* 1 is also in training
under "Julius Caesar" (see `survey`). This also means the model's published 70.1 is
slightly flattered. That is a corpus bug, and fixing it needs a rebuild.

### How the test authors were chosen

From text alone, with no model loaded (`lock`). Candidates are every record in
`classical-b`, the Track B classical corpus, whose author appears in neither
`classical.train` nor `classical.validation`. A candidate is refused if:

- it is a Greek author in later Latin translation (Aristotle, Euclid, Galen,
  Herodotus, Hesiod, Homer, Plato);
- it is a training author under another name (Seneca, Terence);
- more than 1% of its 16-token runs appear verbatim in training (this also
  catches Fronto, at 23.94%);
- it has fewer than 20,000 tokens.

That leaves Frontinus, Varro, Manilius, the *Rhetorica ad Herennium*, Pomponius
Mela and Tertullian: 356,076 tokens. At most 0.061% of any one author's 16-token
runs are in training, and none are in the development authors.

They are NonCommercial Track B text, so they are only ever scored. Their licence
cannot travel to the weights, because nothing from them reaches the weights: the
circuit comes from `classical.train`, and its settings from `classical.validation`.
This is why the test can use them while LATIN-VII stays redistributable.

One disclosure. The grammar benchmark in `effects` draws 200 passages from
`corpus-b.validation`, and one of them is from Manilius. It was run on the first
circuit before the authors were chosen. No design decision read individual passages.

### What is compared

Each version runs with one setting, frozen in `reports/weightwriting-dev.json` as
the best on all development authors:

- **Unedited** LATIN-VII.
- **Temperature alone.**
- **First circuit + temperature**: the first design, reproduced here.
- **Parallel circuit, boost 3 + temperature**: the second design, below, at its best
  scoring setting.
- **Parallel circuit, boost 1 + temperature**: the same circuit with a weaker boost. Added
  after `effects` showed that boost 3 cannot write (see *Side effects*). Chosen from generated
  text on the development side, before any model scored the test authors.
- **Rule in code + temperature**: the same idea with no weight changes. After the
  model produces its scores, add a bonus to tokens that followed the current token
  earlier in the window, and a smaller one to any token seen in the window. It gets
  the same freedom to tune as the circuit, so the comparison is fair.

### How it will be judged, stated before the run

Scores are per window of 512 tokens, over the 256 tokens in its second half, so
every scored token has at least 256 tokens behind it. Intervals are 95%, paired
(every version scores the same windows), resampling windows within each author.

1. **The parallel circuit beats temperature alone** if the interval on the difference
   lies wholly below zero *and* it improves at least 4 of the 6 authors. Judged separately
   at boost 3 and boost 1.
2. **The parallel circuit beats the first circuit** if the interval on that
   difference lies wholly below zero.
3. **The parallel circuit is level with the rule** if the interval on that difference
   comes within ±0.5%.

The recommendation follows from those. If the rule stays more than 0.5% ahead, use
the rule wherever code can run, and keep a written model only for when a single
self-contained weights file is what matters. If the circuit is level or ahead, the
weights route needs no such excuse.

Rerunning `test` compares against the recorded report and leaves it alone, so a
rerun can confirm the number but cannot replace it. The authors' text is checked
against the lock, and a mismatch stops the run.

Up to here this section is as committed in `3ad79db`, before any model scored the test authors.

## How the parallel circuit works

The trained model keeps its 288 dimensions, and none of its entries change except
LayerNorm's compensation for the widening (below) and temperature. Widening adds 108
dimensions in three groups, called buses here, and three heads to every block. The
circuit uses one new head in the first block and one in the last.

```
at each position t
  embedding      token[t] brings its code into CURRENT and into OUTPUT
  block 0        head 8 looks at position t-1 and copies the code there to PREVIOUS
  blocks 0-5     the trained model runs in its own 288 dimensions, undisturbed
  block 5        head 8 asks: which earlier positions have PREVIOUS equal to my CURRENT?
                 it reads CURRENT at those positions, which is what came next last time,
                 and writes that to OUTPUT
  final scores   every token's score += its code . (OUTPUT - CURRENT)
```

A *token code* is a random list of 36 numbers, one list per token. No two lists are
quite alike, so comparing two tells you whether they are the same token. Three things
make it work, and the first design had none of them:

- **Codes go straight into the embedding table.** The embedding is shared between
  reading tokens in and scoring tokens out, so a new column does both jobs. The first
  design had to decode each token back out of the model's hidden state, which is noisy.
- **Opposite signs cancel the echo.** Because of that sharing, a token's own code would
  read straight back out as "repeat me". CURRENT and OUTPUT hold the same code and are
  read with opposite signs, so the scores only ever see what a head wrote to OUTPUT.
- **Soft attention instead of silence machinery.** When nothing matches, soft attention
  spreads across the window and its output averages towards nothing. The first design
  needed a second head to cancel a fallback, which added noise of its own.

Widening needs one correction. LayerNorm divides by a standard deviation across all
dimensions, and zero padding shrinks that, so its weights on the old dimensions are
scaled by sqrt(288/396). The unmodified `GPT` class in `src/train.py` then loads the
file as a 396-dimension, 11-head model.

## What the unedited weights show

**It has no copy ability.** The test is a random string of common tokens, written out
three times. The order is random, so the only way to improve on later passes is to copy.

<!-- table:repeat -->
| model | 1st pass ↓ | 2nd pass ↓ | 3rd pass ↓ |
| --- | ---: | ---: | ---: |
| LATIN-VII, unedited | 17.92 | 17.69 | 17.59 |
| LATIN-VII, first circuit | 17.91 | 17.14 | 16.85 |
| LATIN-VII, parallel circuit, boost 3 | 17.92 | 15.62 | 14.85 |
| LATIN-XXV-2, trained (bigger) | 16.97 | 12.18 | 10.76 |
| LATIN-LII, trained (biggest) | 14.68 | 8.20 | 6.14 |
<!-- /table:repeat -->

The LATIN-VII rows are shown without temperature. The first pass has nothing to copy, so
a circuit should leave it alone, and both do. LATIN-VII's best head puts 0.012 of its
attention on the token to copy, about what spreading attention evenly would give. The
written head reaches 0.41, inside the 0.22-0.55 the article reports for copying heads, though
the article measures on a string repeated twice rather than three times. Even so, the circuit
copies far less well than the larger trained models.

**Training had little reason to build one.** The best copy bonus is worth 0.0037 nats
per token on training text and 0.0294 on unseen authors, about eight times more. The
model has memorised enough of its training text that copying adds little there.

**Nothing was hidden to reveal.** Scaling the three most copy-like heads by 0.5, 1.5, 2
or 3 reaches 69.78 at best, against 69.76 unedited. This is the article's limit: an edit
can uncover an ability, but not create one.

**There is no spare room inside it.** Clearing even the quietest directions costs more
than any circuit gains, while widening costs almost nothing:

<!-- table:room -->
| making room | perplexity ↓ |
| --- | ---: |
| Unedited | 69.76 |
| Clear the 16 quietest directions | 73.75 |
| Clear the 36 quietest directions | 81.21 |
| Clear the 108 quietest directions | 179.03 |
| Widen to 396 dimensions, all new connections zero | 69.80 |
<!-- /table:room -->

**The held-out split leaks one author.** This is a bug in the corpus and it is not
fixed here, because fixing it needs a rebuild:

<!-- table:leak -->
| held-out author | 16-token runs found verbatim in training, % ↓ |
| --- | ---: |
| Caesar | 31.00 |
| Sallust | 0.10 |
| Catullus, C. Valerius | 0.05 |
| Horace | 0.01 |
| Gaius | 0.00 |
| Juvenal | 0.00 |
| Persius | 0.00 |
| Vitruvius Pollio | 0.00 |
<!-- /table:leak -->

`tesserae/caesar.de_bello_civili.part.1` (author "Caesar") is in validation, and the same
work is in training as `perseus-canonical-latinLit/phi0448.phi002.perseus-lat3` (author
"Julius Caesar"). Scored the same way, the split gives 68.41 with Caesar and 69.87
without, so the published 70.1 is flattered by about 2%. The model card's "no author in
the validation set appears anywhere in training" is false for this record.

## On the development authors

Settings are cross-fitted here: each group of authors is scored with the settings that
did best on the other group. These numbers are still optimistic, because the design
itself was changed while watching these authors. That is what the test set is for.

<!-- table:dev-results -->
| version | perplexity ↓ | change from unedited ↓ | 95% interval |
| --- | ---: | ---: | ---: |
| Unedited | 69.87 | – | – |
| Temperature alone | 68.57 | -1.9% | -1.9% to -1.8% |
| First circuit + temperature | 67.91 | -2.8% | -3.0% to -2.6% |
| Parallel circuit, boost 3 + temperature | 66.17 | -5.3% | -5.6% to -5.0% |
| Rule in code + temperature | 63.57 | -9.0% | -9.4% to -8.7% |
<!-- /table:dev-results -->

<!-- table:dev-authors -->
| author | unedited ↓ | temperature ↓ | first circuit ↓ | parallel, boost 3 ↓ | rule ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaius (law) | 108.2 | 105.6 | 100.3 | 92.9 | 81.2 |
| Vitruvius (architecture) | 83.2 | 81.3 | 79.0 | 75.7 | 71.4 |
| Sallust (history) | 73.1 | 72.6 | 72.1 | 71.1 | 70.6 |
| Persius (verse) | 61.7 | 59.9 | 60.1 | 60.0 | 59.0 |
| Horace (verse) | 54.6 | 53.6 | 54.5 | 54.6 | 53.7 |
| Catullus (verse) | 51.2 | 50.2 | 49.6 | 48.5 | 47.1 |
| Juvenal (verse) | 50.7 | 49.9 | 51.0 | 50.8 | 51.3 |
<!-- /table:dev-authors -->

The gain is largest in repetitive technical prose. Most verse gains little or loses, with Catullus
the exception.

**What held the first circuit back was not what I first thought.** I expected its
failure to stay silent to be the main loss. Forcing it perfectly silent wherever nothing
matches moves it only from 67.52 to 67.36 on half the windows. Rebuilding it so it never touches
the old dimensions moved far more: 67.91 to 66.17 on all of them.

**The rule's lead comes from a second idea.** A copy bonus alone reaches 66.81, slightly behind
the parallel circuit. Adding a bonus for any token seen in the window, and sharing
the copy bonus out across earlier matches, takes it to 63.57. So what LATIN-VII misses most
is not only exact repetition but that a passage keeps using its own vocabulary. My reading,
not a measurement, is that the weights cannot follow it there: 36 numbers can point at one
token or a few, but not at everything seen in a 512-token window.

## Side effects

The grammar instruments in `demos/paria.py`, unchanged. The rule and the circuits are not
expected to help much here, since these passages are too short to have much to copy. What
matters is that nothing breaks.

<!-- table:grammar -->
| check | unedited | temperature | first circuit | parallel, boost 1 | parallel, boost 3 | rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grammar pairs right, of 21 ↑ | 15 | 15 | 15 | 15 | 16 | 16 |
| Median margin, bits ↑ | 3.83 | 2.95 | 2.95 | 2.99 | 3.64 | 2.81 |
| Word swapped, true text preferred, % (n=136) ↑ | 68.4 | 69.1 | 71.3 | 69.9 | 69.9 | 69.9 |
| Ending changed, true text preferred, % (n=73) ↑ | 75.3 | 76.7 | 76.7 | 75.3 | 72.6 | 79.5 |
| Passage shuffled, true text preferred, % (n=200) ↑ | 97.5 | 98.0 | 97.5 | 98.5 | 99.5 | 98.5 |
<!-- /table:grammar -->

A few percent on these samples is a handful of passages, so none of these differences is
much evidence either way. Recitation is unaffected: no version reproduces a 12-word window
from training text (`reports/weightwriting-effects.json`).

### Generated text: copying feeds itself

This is the main cost, and it was not visible in any score. When a model samples its own
text, a repeated word makes repeating it again likelier, and the boost feeds on its own
output. At the scoring setting, sampled text collapses into repetition. The rule does too.

200 samples of 180 tokens with `src/sample.py`'s defaults, temperature 0.8 and top-k 40.
Every version sees the old scores at the same heat, so only the copying differs. Brackets are
95% intervals.

<!-- table:generation -->
| measure | real unseen text | unedited | first circuit | parallel, boost 3 | rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Invented words, % ↓ | 3.53 | 7.63 (6.78–8.59) | 7.67 (6.86–8.52) | 8.23 (6.89–9.76) | 9.55 (8.03–11.20) |
| Same word twice running, % ↓ | 0.08 | 0.40 (0.29–0.52) | 0.63 (0.45–0.84) | 27.23 (21.45–33.35) | 21.73 (17.04–26.64) |
| Repeated three-word runs, % (closer to real is better) | 0.10 | 0.38 (0.19–0.63) | 0.48 (0.30–0.67) | 31.21 (25.25–37.08) | 29.32 (24.66–34.00) |
| Distinct words, % (closer to real is better) | 90.61 | 75.00 (73.45–76.52) | 74.63 (73.31–75.97) | 44.94 (40.76–49.22) | 38.81 (35.60–42.09) |
<!-- /table:generation -->

A sample at boost 3, from the start of a document:

> P. TERENTIAE M. TERENTIAE PROCTIAE PROCTIAE ADicaeensi in ea PROCOS PROCOS PROCOS PROCOS SOS
> PROCOS En in ea Militi causa adducta est.

The boost is a dial between scoring and writing, measured on half the development windows
with sharpness and temperature held fixed:

<!-- table:boost-tradeoff -->
| boost, nats | perplexity ↓ | word doubled, % ↓ | repeated 3-word runs, % ↓ | distinct words, % ↑ | invented words, % ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 68.51 | 0.36 | 0.38 | 74.8 | 7.46 |
| 0.5 | 67.65 | 0.56 | 0.56 | 74.0 | 8.05 |
| 1.0 | 66.94 | 0.88 | 1.02 | 72.7 | 7.74 |
| 1.5 | 66.38 | 3.16 | 3.21 | 69.5 | 8.07 |
| 2.25 | 65.84 | 10.45 | 10.39 | 60.0 | 8.31 |
| 3.0 | 65.66 | 27.23 | 31.21 | 44.9 | 8.23 |
| real unseen text | – | 0.08 | 0.10 | 90.6 | 3.53 |
<!-- /table:boost-tradeoff -->

At boost 1 and below the repetition is modest, though it is already above the unedited model's
own. Above that it climbs fast. That is why boost 1 is a separate version in the test.

A rule in code avoids the problem entirely, because it can simply be switched off when sampling.
A weights file cannot switch anything off.

Invented words do not separate the versions: their intervals overlap throughout. An earlier,
smaller run suggested the first circuit raised them from 6.4% to 7.9%. With five times the samples
and the same heat, that is no real change.
