"""train.py — the guard that stops a stale bigram floor being quoted.

Skipped where MLX is absent: train.py imports it at module level, and the rest
of the suite deliberately runs without it.
"""

import json
import pathlib

import pytest

pytest.importorskip("mlx.core", reason="train.py requires MLX")

import train  # noqa: E402


SUMMARY = {"track": "A", "records": 909, "words": 17_256_637,
           "train_words": 16_401_214, "validation_words": 855_423,
           "group_by": "author", "seed": 20260815, "period_filter": None,
           "sources": {"perseus-canonical-latinLit": 284}}


@pytest.fixture
def paths(tmp_path, monkeypatch):
    processed, reports = tmp_path / "processed", tmp_path / "reports"
    tokenizers = processed / "tokenizers"
    processed.mkdir()
    reports.mkdir()
    tokenizers.mkdir()
    monkeypatch.setattr(train, "PROCESSED", processed)
    monkeypatch.setattr(train, "REPORTS", reports)
    monkeypatch.setattr(train, "TOKENIZERS", tokenizers)
    (tokenizers / "latin-bpe-4000.json").write_text('{"merges": []}',
                                                    encoding="utf-8")
    return processed, reports


def write_summary(processed, corpus="corpus", **overrides):
    (processed / f"{corpus}.summary.json").write_text(
        json.dumps({**SUMMARY, **overrides}), encoding="utf-8")


def write_baseline(reports, corpus="corpus", fingerprint=SUMMARY,
                   perplexity=195.2, corpus_name="corpus"):
    payload = {"baselines": {"overall_perplexity": perplexity},
               "corpus": {k: fingerprint.get(k) for k in train.FINGERPRINT_KEYS}}
    if corpus_name is not None:
        payload["corpus_name"] = corpus_name
    (reports / f"baselines-{corpus}.json").write_text(json.dumps(payload),
                                                      encoding="utf-8")


def test_fingerprint_drops_fields_that_do_not_identify_a_build(paths):
    processed, _ = paths
    write_summary(processed)
    assert train.corpus_fingerprint("corpus") == {
        k: SUMMARY[k] for k in train.FINGERPRINT_KEYS}
    assert "sources" not in train.corpus_fingerprint("corpus")


def test_no_baseline_is_not_a_stale_baseline(paths):
    processed, _ = paths
    write_summary(processed)
    assert train.read_floor("corpus", 4000) == (None, "")


def test_matching_fingerprint_is_quotable(paths):
    processed, reports = paths
    write_summary(processed)
    write_baseline(reports)
    assert train.read_floor("corpus", 4000) == (195.2, "")


def test_grown_corpus_makes_the_floor_unquotable(paths):
    """The case this exists for: a source lands, the name does not change."""
    processed, reports = paths
    write_summary(processed, words=78_975_089, train_words=75_043_813,
                  records=10_192)
    write_baseline(reports)
    floor, reason = train.read_floor("corpus", 4000)
    assert floor == 195.2
    assert "words: 17256637 -> 78975089" in reason
    assert "records" in reason and "train_words" in reason


def test_regrouped_split_makes_the_floor_unquotable(paths):
    """Same text, different held-out authors — the perplexities do not compare."""
    processed, reports = paths
    write_summary(processed, group_by="work")
    _, reason = train.read_floor("corpus", 4000)
    assert reason == ""  # no baseline yet
    write_baseline(reports)
    assert "group_by: 'author' -> 'work'" in train.read_floor("corpus", 4000)[1]


def test_baseline_stamped_with_another_corpus_is_rejected(paths):
    """The bug as it was: baselines-classical.json stamped with the full corpus."""
    processed, reports = paths
    write_summary(processed, corpus="classical", records=203,
                  words=4_539_515, period_filter=["CLASSICAL"])
    write_baseline(reports, corpus="classical", perplexity=158.8,
                   corpus_name="corpus")
    floor, reason = train.read_floor("classical", 4000)
    assert floor == 158.8
    assert "corpus_name='corpus'" in reason


def test_retrained_tokenizer_makes_the_floor_unquotable(paths):
    """The case the corpus fingerprint cannot see.

    Between the 2026-08-17 and 2026-08-18 builds the classical corpus moved by
    three words while its floor moved 158.8 -> 149.8, because the 4k vocabulary
    had been retrained on a corpus 4.6x larger. Corpus identical, floor not.
    """
    processed, reports = paths
    write_summary(processed)
    write_baseline(reports)
    stale_tok = {"vocab": 4000, "sha256": "0123456789abcdef"}
    report = json.loads((reports / "baselines-corpus.json").read_text())
    report["tokenizer"] = stale_tok
    (reports / "baselines-corpus.json").write_text(json.dumps(report),
                                                   encoding="utf-8")
    _, reason = train.read_floor("corpus", 4000)
    assert "tokenizer:" in reason
    assert "0123456789abcdef" in reason


def test_matching_tokenizer_stamp_stays_quotable(paths):
    processed, reports = paths
    write_summary(processed)
    write_baseline(reports)
    report = json.loads((reports / "baselines-corpus.json").read_text())
    report["tokenizer"] = train.tokenizer_fingerprint(4000)
    (reports / "baselines-corpus.json").write_text(json.dumps(report),
                                                   encoding="utf-8")
    assert train.read_floor("corpus", 4000) == (195.2, "")


def test_absent_tokenizer_file_fingerprints_as_none_not_a_crash(paths):
    _, _ = paths
    assert train.tokenizer_fingerprint(64000) == {"vocab": 64000,
                                                  "sha256": None}


def test_unstamped_legacy_report_falls_back_to_fingerprint_drift(paths):
    """Reports written before corpus_name existed are still checked."""
    processed, reports = paths
    write_summary(processed, corpus="classical", records=203)
    write_baseline(reports, corpus="classical", corpus_name=None)
    _, reason = train.read_floor("classical", 4000)
    assert "records: 909 -> 203" in reason


# --- reporting blocks -------------------------------------------------------

def block_sizes(steps, eval_every):
    """Sizes of the blocks the training loop averages train loss over."""
    sizes, since = [], 0
    for step in range(steps):
        since += 1
        if train.is_report_step(step, steps, eval_every):
            sizes.append(since)
            since = 0
    return sizes


def test_blocks_tile_the_run_exactly():
    for steps, every in ((5000, 250), (74700, 500), (3500, 250), (7, 3), (1, 500)):
        assert sum(block_sizes(steps, every)) == steps


def test_final_block_is_short_when_steps_is_not_a_multiple():
    """The case that corrupted LATIN-XXV's reported train/val gap.

    74,700 steps at eval_every 500 leaves a 200-step tail. Dividing that tail
    by 500 scaled the final train loss to 0.4x — 3.12 was reported as 1.25,
    and the train/val gap as 7.25x where the truth was 1.12x.
    """
    sizes = block_sizes(74_700, 500)
    assert sizes[-1] == 200
    assert all(s == 500 for s in sizes[:-1])


def test_exact_multiple_has_no_short_tail():
    """Why every run before LATIN-XXV escaped this: 5000/250, 16000/250, 1750/250."""
    assert set(block_sizes(5000, 250)) == {250}
    assert set(block_sizes(1750, 250)) == {250}


# --- recipes ----------------------------------------------------------------
#
# A recipe states EPOCHS, never steps. A step count means something different
# every time the corpus changes — 74,700 steps was four passes over 153M
# tokens, and on a corpus half again as large it is 2.7 passes with nothing
# to say the model is now undertrained.

def test_steps_are_derived_from_epochs_and_the_corpus_in_hand():
    assert train.steps_for_epochs(4.0, 152_985_050, 16, 512) == 74_700
    assert train.steps_for_epochs(3.0, 9_562_431, 16, 512) == 3_502


def test_the_same_recipe_asks_for_more_steps_on_a_bigger_corpus():
    """The property that makes a recipe survive corpus growth."""
    small = train.steps_for_epochs(4.0, 100_000_000, 16, 512)
    large = train.steps_for_epochs(4.0, 200_000_000, 16, 512)
    assert large == 2 * small


def test_a_bigger_batch_needs_proportionally_fewer_steps():
    assert train.steps_for_epochs(4.0, 152_985_050, 32, 512) == \
        train.steps_for_epochs(4.0, 152_985_050, 16, 512) // 2


def test_epochs_never_round_down_to_nothing():
    assert train.steps_for_epochs(0.0001, 1000, 16, 512) == 1


def recipe(tmp_path, body):
    (tmp_path / "r.yaml").write_text(body, encoding="utf-8")
    return str(tmp_path / "r.yaml")


RECIPE = """
name: demo
defaults:
  dim: 512
  heads: 8
  batch: 16
phases:
  - name: phase-one
    corpus: corpus
    epochs: 4.0
    lr: 2.5e-4
  - name: phase-two
    corpus: classical
    init_from: phase-one
    epochs: 3.0
    batch: 8
"""


def test_defaults_merge_into_each_phase(tmp_path):
    settings, name = train.load_recipe(recipe(tmp_path, RECIPE), "phase-one")
    assert name == "phase-one"
    assert settings["dim"] == 512 and settings["heads"] == 8
    assert settings["corpus"] == "corpus" and settings["epochs"] == 4.0


def test_a_phase_overrides_the_defaults_it_disagrees_with(tmp_path):
    settings, _ = train.load_recipe(recipe(tmp_path, RECIPE), "phase-two")
    assert settings["batch"] == 8        # phase wins
    assert settings["dim"] == 512        # default carries through
    assert settings["init_from"] == "phase-one"


def test_first_phase_is_the_default(tmp_path):
    _, name = train.load_recipe(recipe(tmp_path, RECIPE), None)
    assert name == "phase-one"


def test_unknown_phase_names_the_alternatives(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        train.load_recipe(recipe(tmp_path, RECIPE), "phase-three")
    assert "phase-one" in str(excinfo.value) and "phase-two" in str(excinfo.value)


def test_a_recipe_with_no_phases_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        train.load_recipe(recipe(tmp_path, "name: empty\nphases: []\n"), None)


def test_missing_recipe_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        train.load_recipe(str(tmp_path / "absent.yaml"), None)


def test_shipped_recipes_reproduce_the_runs_that_were_actually_made():
    """configs/ is the record of what produced the checkpoints in reports/."""
    settings, name = train.load_recipe("latin-xxv", "latin-xxv-latinitas")
    assert name == "latin-xxv-latinitas"
    assert settings["dim"] == 512 and settings["layers"] == 8
    assert settings["batch"] == 16 and settings["epochs"] == 4.0
    assert train.steps_for_epochs(settings["epochs"], 152_985_050,
                                  settings["batch"], settings["context"]) == 74_700

    second, _ = train.load_recipe("latin-xxv", "latin-xxv")
    assert second["init_from"] == "latin-xxv-latinitas"
    assert second["corpus"] == "classical"


# --- token loading ----------------------------------------------------------
#
# `load_tokens` hands the tokenizer whole batches so the BPE runs across every
# core; encoding one record at a time used one, and held the entire corpus as
# a Python list of ints while it did. What must not change is the token stream
# itself — a different stream silently invalidates every checkpoint and every
# perplexity measured through it.

class Encoded:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    """Ids are derived from word length, so an expected stream can be written out."""

    SPECIALS = {"<|endoftext|>": 1, "<CLASSICAL>": 2, "<LATE>": 3,
                "<MEDIEVAL>": 4, "<NEOLATIN>": 5}

    def __init__(self, vocab_size=4000):
        self._vocab_size = vocab_size
        self.batches = []

    def token_to_id(self, token):
        return self.SPECIALS.get(token)

    def get_vocab_size(self):
        return self._vocab_size

    def encode(self, text):
        return Encoded([10 + len(word) for word in text.split()])

    def encode_batch(self, texts):
        self.batches.append(len(texts))
        return [self.encode(text) for text in texts]


def write_split(processed, corpus, split, records):
    path = processed / f"{corpus}.{split}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return path


def serial_stream(records, tok, period_tags=True):
    """The pre-batching implementation, kept as the reference to match."""
    stream = []
    for rec in records:
        if period_tags:
            tag = tok.token_to_id(train.PERIOD_TOKENS.get(rec.get("period") or "", ""))
            if tag is not None:
                stream.append(tag)
        stream.extend(tok.encode(rec["text"]).ids)
        stream.append(tok.token_to_id("<|endoftext|>"))
    return stream


RECORDS = [
    {"text": "arma uirumque cano", "period": "CLASSICAL"},
    {"text": "gallia est omnis diuisa in partes tres", "period": "CLASSICAL"},
    {"text": "confessionum liber primus", "period": "LATE"},
    {"text": "sic transit gloria mundi", "period": "MEDIEVAL"},
    {"text": "nouum organum scientiarum", "period": "NEOLATIN"},
    {"text": "an untagged record", "period": None},
]


def test_chunk_records_groups_by_characters_not_by_record_count():
    lines = [json.dumps({"text": "x" * 40}) for _ in range(10)]
    chunks = list(train.chunk_records(lines, budget=100))
    assert [len(c) for c in chunks] == [3, 3, 3, 1]
    assert sum(len(c) for c in chunks) == 10


def test_chunk_records_yields_the_trailing_partial_batch():
    """A tail shorter than the budget is still corpus and must not be dropped."""
    lines = [json.dumps({"text": "abc"}) for _ in range(5)]
    assert sum(len(c) for c in train.chunk_records(lines, budget=1_000_000)) == 5


def test_a_record_larger_than_the_budget_is_still_emitted():
    """The budget bounds memory; it must never silently discard a long work."""
    lines = [json.dumps({"text": "x" * 5000})]
    assert [len(c) for c in train.chunk_records(lines, budget=100)] == [1]


def test_chunk_records_never_splits_a_record_across_batches():
    lines = [json.dumps({"text": f"record {i}"}) for i in range(7)]
    seen = [rec["text"] for chunk in train.chunk_records(lines, budget=20)
            for rec in chunk]
    assert seen == [f"record {i}" for i in range(7)]


def test_batched_loading_reproduces_the_serial_token_stream(paths, monkeypatch):
    """The property the whole change rests on: same corpus, same tokens.

    A stream that differs by one token re-keys every embedding and makes every
    recorded perplexity incomparable, and nothing would report it.
    """
    processed, _ = paths
    write_split(processed, "demo", "train", RECORDS)
    tok = FakeTokenizer()
    arr = train.load_tokens("demo", "train", tok, cache=False)
    assert arr.tolist() == serial_stream(RECORDS, tok)


def test_the_stream_is_unchanged_when_the_batching_actually_splits(paths):
    """Same answer whether the corpus arrives in one batch or several.

    The chunk boundary is an implementation detail of how much memory the
    tokenizer is allowed to hold, and it must not be visible in the output.
    """
    processed, _ = paths
    write_split(processed, "demo", "train", RECORDS)
    one, many = FakeTokenizer(), FakeTokenizer()
    whole = train.load_tokens("demo", "train", one, cache=False)
    split = train.load_tokens("demo", "train", many, cache=False, chunk_chars=20)
    assert one.batches == [len(RECORDS)]      # one batch covered the corpus
    assert len(many.batches) > 1              # and this one genuinely split
    assert split.tolist() == whole.tolist()


def test_untagged_loading_omits_the_period_tokens(paths):
    processed, _ = paths
    write_split(processed, "demo", "train", RECORDS)
    tok = FakeTokenizer()
    arr = train.load_tokens("demo", "train", tok, cache=False, period_tags=False)
    assert arr.tolist() == serial_stream(RECORDS, tok, period_tags=False)
    assert not set(arr.tolist()) & {2, 3, 4, 5}


def test_a_record_with_no_period_gets_no_tag(paths):
    """`period: null` is 27% of Track B; it must pass through, not crash."""
    processed, _ = paths
    write_split(processed, "demo", "train", [{"text": "sine tempore", "period": None}])
    arr = train.load_tokens("demo", "train", FakeTokenizer(), cache=False)
    assert arr.tolist() == [10 + 4, 10 + 7, 1]


def test_token_width_comes_from_the_vocabulary_not_from_the_stream(paths):
    """Ids are bounded by the vocabulary, so the width is known before reading."""
    import mlx.core as mx
    processed, _ = paths
    write_split(processed, "demo", "train", RECORDS)
    assert train.load_tokens("demo", "train", FakeTokenizer(4000),
                             cache=False).dtype == mx.uint16
    assert train.load_tokens("demo", "train", FakeTokenizer(70_000),
                             cache=False).dtype == mx.int32


def test_an_empty_split_is_an_error_not_an_empty_corpus(paths):
    processed, _ = paths
    write_split(processed, "demo", "train", [])
    with pytest.raises(SystemExit):
        train.load_tokens("demo", "train", FakeTokenizer(), cache=False)


def test_a_missing_split_names_the_stage_that_builds_it(paths):
    with pytest.raises(SystemExit) as excinfo:
        train.load_tokens("absent", "train", FakeTokenizer(), cache=False)
    assert "build.py" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Resuming through the wrong vocabulary
#
# --resume re-reads `latin-bpe-{vocab}.json` by name, and that name is not
# stable: retraining the tokenizer overwrites it, which happened on 2026-08-20.
# Resuming across that feeds ids from one vocabulary into embeddings keyed to
# another. Nothing crashes; the loss keeps printing.
# ---------------------------------------------------------------------------

class Recorder:
    """Enough of a model and an optimizer for the checkpoint round-trip."""

    def __init__(self):
        self.loaded = None
        self.state = {}

    def save_weights(self, path):
        pathlib.Path(path).write_text("weights", encoding="utf-8")

    def load_weights(self, path):
        self.loaded = path

    def parameters(self):
        return {}


@pytest.fixture
def checkpoints(tmp_path, monkeypatch):
    d = tmp_path / "checkpoints"
    monkeypatch.setattr(train, "CHECKPOINTS", d)
    return d


def save(name, tokenizer):
    train.save_checkpoint(name, Recorder(), Recorder(), 500, [], tokenizer)


def test_a_resume_through_a_different_vocabulary_is_refused(checkpoints):
    save("latin-xxv", {"vocab": 4000, "sha256": "24d1515e65807859"})
    with pytest.raises(SystemExit) as excinfo:
        train.load_checkpoint("latin-xxv", Recorder(), Recorder(),
                              {"vocab": 4000, "sha256": "f1086bbe7f1fd140"})
    message = str(excinfo.value)
    assert "24d1515e65807859" in message and "f1086bbe7f1fd140" in message


def test_the_matching_vocabulary_resumes(checkpoints):
    fingerprint = {"vocab": 4000, "sha256": "24d1515e65807859"}
    save("latin-xxv", fingerprint)
    step, history, best = train.load_checkpoint("latin-xxv", Recorder(), Recorder(),
                                                fingerprint)
    assert step == 500 and history == [] and best is None


def test_a_checkpoint_written_before_fingerprinting_resumes_but_says_so(
        checkpoints, capsys):
    """Refusing these would strand every checkpoint already on disk."""
    save("latin-xxv", None)
    step, _, _ = train.load_checkpoint("latin-xxv", Recorder(), Recorder(),
                                       {"vocab": 4000, "sha256": "24d1515e65807859"})
    assert step == 500
    assert "unverified" in capsys.readouterr().err


def test_the_refusal_happens_before_any_weights_are_touched(checkpoints):
    """A refusal that has already half-loaded a model is not a refusal."""
    save("latin-xxv", {"vocab": 4000, "sha256": "24d1515e65807859"})
    model = Recorder()
    with pytest.raises(SystemExit):
        train.load_checkpoint("latin-xxv", model, Recorder(),
                              {"vocab": 4000, "sha256": "deadbeefdeadbeef"})
    assert model.loaded is None



# --- which weights a run leaves behind ---------------------------------------
#
# <run>.safetensors is what every other tool loads, so it must be the best
# weights, not merely the last: latin-lii-romanitas got worse over its final
# phase (27.3 -> 30.2) and the last step is what it handed on. Resuming needs
# the last step, which lives apart in <run>.last.safetensors.

def history_of(*losses, every=100):
    return [{"step": every * (i + 1), "val_loss": v} for i, v in enumerate(losses)]


def test_resume_state_does_not_overwrite_the_kept_weights(checkpoints):
    train.save_best("run", Recorder())
    (checkpoints / "run.safetensors").write_text("best", encoding="utf-8")
    train.save_checkpoint("run", Recorder(), Recorder(), 500, [], None,
                          {"step": 300, "val_loss": 4.1})
    assert (checkpoints / "run.safetensors").read_text(encoding="utf-8") == "best"
    assert (checkpoints / "run.last.safetensors").exists()


def test_a_resume_restores_the_best_and_loads_the_last_step(checkpoints):
    best = {"step": 300, "val_loss": 4.1}
    train.save_best("run", Recorder())
    train.save_checkpoint("run", Recorder(), Recorder(), 500, history_of(4.5, 4.3, 4.1),
                          None, best)
    model = Recorder()
    step, history, restored = train.load_checkpoint("run", model, Recorder())
    assert (step, restored, len(history)) == (500, best, 3)
    assert model.loaded.endswith("run.last.safetensors")


def test_a_checkpoint_from_before_the_split_resumes_from_its_only_weights(
        checkpoints, capsys):
    """Then <run>.safetensors was the last step, and the best is not on disk."""
    checkpoints.mkdir()
    (checkpoints / "run.safetensors").write_text("last", encoding="utf-8")
    (checkpoints / "run.state.json").write_text(json.dumps(
        {"step": 500, "history": history_of(4.5, 4.3), "tokenizer": None}),
        encoding="utf-8")
    model = Recorder()
    step, _, best = train.load_checkpoint("run", model, Recorder())
    assert step == 500 and best is None
    assert model.loaded.endswith("run.safetensors")
    assert "predates keeping the best" in capsys.readouterr().err


def test_only_a_lower_validation_loss_counts_as_better():
    assert train.is_improvement(5.0, None)
    assert train.is_improvement(4.0, {"step": 100, "val_loss": 4.1})
    assert not train.is_improvement(4.1, {"step": 100, "val_loss": 4.1})
    assert not train.is_improvement(4.2, {"step": 100, "val_loss": 4.1})


def test_the_report_describes_the_kept_step_not_the_last():
    history = history_of(4.5, 4.1, 4.3)
    assert train.kept_entry(history, {"step": 200, "val_loss": 4.1}) == history[1]


def test_without_a_best_the_report_falls_back_to_the_last_step():
    history = history_of(4.5, 4.3)
    assert train.kept_entry(history, None) == history[-1]
    assert train.kept_entry([], None) == {}


def test_the_kept_weights_are_the_ones_with_the_lowest_validation_loss():
    """The loop's rule, applied to the overfitting curve of latin-lii-romanitas."""
    best = None
    for entry in history_of(3.31, 3.29, 3.33, 3.38, 3.41):
        if train.is_improvement(entry["val_loss"], best):
            best = {"step": entry["step"], "val_loss": entry["val_loss"]}
    assert best == {"step": 200, "val_loss": 3.29}


# --- precision --------------------------------------------------------------

def tiny_step(precision):
    """One optimizer step on a tiny model: (loss, gradients, model)."""
    mx, nn = train.mx, train.nn
    mx.random.seed(0)
    model = train.GPT(50, 32, 2, 2, 16)
    x = mx.random.randint(0, 50, (2, 17))
    loss, grads = nn.value_and_grad(model, train.loss_at(precision))(model, x[:, :-1], x[:, 1:])
    optimizer = train.optim.AdamW(learning_rate=1e-5)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss, grads)
    return loss.item(), grads, model


def test_half_precision_computes_in_bfloat16(monkeypatch):
    seen = []
    plain = train.loss_fn
    monkeypatch.setattr(train, "loss_fn", lambda m, x, y: (
        seen.append(m.embed.weight.dtype), plain(m, x, y))[1])
    tiny_step("bfloat16")
    tiny_step("float32")
    assert seen == [train.mx.bfloat16, train.mx.float32]


def test_half_precision_leaves_weights_and_gradients_in_float32():
    _, grads, model = tiny_step("bfloat16")
    for tree in (grads, model.parameters()):
        assert {v.dtype for _, v in train.tree_flatten(tree)} == {train.mx.float32}


def test_half_precision_takes_nearly_the_same_step():
    mx = train.mx
    full_loss, full, _ = tiny_step("float32")
    half_loss, half, _ = tiny_step("bfloat16")
    assert abs(full_loss - half_loss) < 0.02
    a, b = (mx.concatenate([v.reshape(-1) for _, v in train.tree_flatten(g)])
            for g in (full, half))
    cosine = (a * b).sum() / (mx.linalg.norm(a) * mx.linalg.norm(b))
    assert cosine.item() > 0.999


def test_a_small_step_still_moves_the_weights():
    """The reason the weights are not bfloat16: a late, small step would vanish."""
    mx = train.mx
    mx.random.seed(0)
    before = train.GPT(50, 32, 2, 2, 16).ln_f.weight      # all ones
    _, _, model = tiny_step("bfloat16")
    assert mx.any(model.ln_f.weight != before).item()
    assert mx.all(model.ln_f.weight.astype(mx.bfloat16) == before).item()


# --- sharing the machine ------------------------------------------------------

def test_flat_out_never_rests():
    assert train.pause_for_share(1.2, 1.0) == 0.0


def test_half_share_rests_as_long_as_it_worked():
    assert train.pause_for_share(1.2, 0.5) == pytest.approx(1.2)


def test_a_quarter_share_rests_three_times_as_long():
    assert train.pause_for_share(0.4, 0.25) == pytest.approx(1.2)
