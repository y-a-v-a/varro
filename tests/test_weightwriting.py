"""Tests for the LATIN-VII copy circuit.

Scope: the arithmetic that decides what gets written and what a report says. The
circuit's parts are checked on a tiny untrained model, because the parallel circuit
does not depend on anything training put in the weights. That makes "does it copy?"
a question a random model can answer in a second, with no checkpoint needed.

numpy is a dependency of weightwriting/ alone, so this file skips on a machine that
has installed only requirements.txt, and the model tests skip where MLX has no wheel.
"""

import json
import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "weightwriting"))

import copy_circuit as cc  # noqa: E402

TINY = cc.Shape(vocab=60, context=64, layers=2, old_dim=32, head_dim=8)


def tiny_params():
    """Weights of the shape LATIN-VII has, full of small random numbers."""
    rng = np.random.default_rng(1)

    def random(*shape, scale=0.1):
        return (scale * rng.standard_normal(shape)).astype(np.float32)

    dim = TINY.old_dim
    params = {"embed.weight": random(TINY.vocab, dim), "pos.weight": random(TINY.context, dim),
              "ln_f.weight": np.ones(dim, dtype=np.float32), "ln_f.bias": np.zeros(dim, dtype=np.float32)}
    for layer in range(TINY.layers):
        block = f"blocks.{layer}"
        for norm in ("ln1", "ln2"):
            params[f"{block}.{norm}.weight"] = np.ones(dim, dtype=np.float32)
            params[f"{block}.{norm}.bias"] = np.zeros(dim, dtype=np.float32)
        for part in ("query", "key", "value", "out"):
            params[f"{block}.attn.{part}_proj.weight"] = random(dim, dim, scale=0.2)
        params[f"{block}.fc1.weight"] = random(4 * dim, dim, scale=0.2)
        params[f"{block}.fc2.weight"] = random(dim, 4 * dim, scale=0.2)
    return params


# ---------------------------------------------------------------------------
# Widening
# ---------------------------------------------------------------------------

def test_widen_keeps_every_old_weight_and_zeroes_every_new_connection():
    old, wide = tiny_params(), cc.widen(tiny_params(), TINY)
    d = TINY.old_dim
    for name in ("blocks.0.attn.query_proj.weight", "blocks.1.attn.out_proj.weight"):
        assert (wide[name][:d, :d] == old[name]).all()
        assert not wide[name][d:].any() and not wide[name][:, d:].any()
    assert (wide["embed.weight"][:, :d] == old["embed.weight"]).all()
    assert not wide["embed.weight"][:, d:].any()
    assert not wide["blocks.0.fc1.weight"][:, d:].any()
    assert not wide["blocks.0.fc2.weight"][d:].any()


def test_widen_compensates_layernorm_on_old_dimensions_only():
    wide = cc.widen(tiny_params(), TINY)
    gain = math.sqrt(TINY.old_dim / TINY.new_dim)
    assert wide["ln_f.weight"][:TINY.old_dim] == pytest.approx(gain)
    assert (wide["ln_f.weight"][TINY.old_dim:] == 1).all()


def test_widen_does_not_mutate_its_input():
    params = tiny_params()
    before = {k: v.copy() for k, v in params.items()}
    cc.widen(params, TINY)
    assert all((params[k] == before[k]).all() for k in params)


def test_latin_vii_shape_is_what_the_report_says():
    assert (cc.LATIN_VII.new_dim, cc.LATIN_VII.old_heads, cc.LATIN_VII.new_heads) == (396, 8, 11)


# ---------------------------------------------------------------------------
# The building blocks
# ---------------------------------------------------------------------------

def test_shift_matrix_steps_the_position_code_back_exactly():
    code, shift = cc.position_code(64, 8)
    assert np.allclose(code[1:] @ shift.T, code[:-1], atol=1e-9)


def test_position_code_is_unit_length_so_self_match_is_one():
    code, _ = cc.position_code(64, 8)
    assert np.allclose((code * code).sum(1), 1.0)


def test_centring_cannot_see_an_all_ones_offset():
    reader = cc.centring(8)
    assert np.allclose(reader @ np.ones(8), 0.0, atol=1e-6)


def test_token_codes_are_unit_vectors_with_no_all_ones_part():
    code = cc.token_codes(TINY)
    assert code.shape == (TINY.vocab, TINY.head_dim)
    assert np.allclose(np.linalg.norm(code, axis=1), 1.0, atol=1e-5)
    assert np.allclose(code.sum(1), 0.0, atol=1e-5)


def test_token_codes_do_not_depend_on_run_order():
    assert (cc.token_codes(TINY) == cc.token_codes(TINY)).all()


def test_input_code_reads_out_with_opposite_signs():
    """The cancellation that stops the input reading straight back as 'repeat me'."""
    prepared = cc.prepare_parallel(cc.widen(tiny_params(), TINY), cc.token_codes(TINY), TINY)
    current, output = TINY.bus(1), TINY.bus(2)
    assert (prepared["embed.weight"][:, current] == prepared["embed.weight"][:, output]).all()
    assert (prepared["ln_f.weight"][current] == -prepared["ln_f.weight"][output]).all()


SCALES = {"first": 0.5, "last": 0.5, "final": 0.5}


def written(boost=2.0, sharpness=8.0):
    widened = cc.widen(tiny_params(), TINY)
    prepared = cc.prepare_parallel(widened, cc.token_codes(TINY), TINY)
    return widened, prepared, cc.write_parallel(prepared, SCALES, TINY, boost, sharpness)


def test_parallel_circuit_leaves_every_old_entry_alone():
    widened, _, params = written()
    d = TINY.old_dim
    for name, value in params.items():
        if name.startswith("ln_f"):
            assert (value[:d] == widened[name][:d]).all()
        elif value.ndim == 1:
            assert (value == widened[name]).all()
        elif name in ("embed.weight", "pos.weight") or ".fc1." in name:
            assert (value[:, :d] == widened[name][:, :d]).all()
        elif ".fc2." in name:
            assert (value == widened[name]).all()
        else:
            assert (value[:d, :d] == widened[name][:d, :d]).all()


def test_parallel_circuit_uses_one_new_head_in_two_blocks():
    _, prepared, params = written()
    head = TINY.head(TINY.old_heads)
    for layer in (0, TINY.last):
        assert params[f"blocks.{layer}.attn.out_proj.weight"][:, head].any()
    other = TINY.head(TINY.old_heads + 1)
    for layer in range(TINY.layers):
        for part in ("query", "key", "value", "out"):
            matrix = params[f"blocks.{layer}.attn.{part}_proj.weight"]
            assert not (matrix[other] if part != "out" else matrix[:, other]).any()


def test_writing_does_not_mutate_what_it_was_given():
    _, prepared, _ = written()
    fresh = cc.prepare_parallel(cc.widen(tiny_params(), TINY), cc.token_codes(TINY), TINY)
    assert all((prepared[k] == fresh[k]).all() for k in prepared)


def test_temperature_divides_only_the_final_layernorm():
    params = cc.widen(tiny_params(), TINY)
    hot = cc.with_temperature(params, 2.0)
    assert (hot["ln_f.weight"] == params["ln_f.weight"] / 2).all()
    assert hot["pos.weight"] is params["pos.weight"]


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def test_rule_favours_what_followed_the_current_token_before():
    #                 0  1  2  3  4
    chunk = np.array([[5, 7, 5, 9, 5]])
    copied, normalised, seen = cc.rule_tables(chunk, 4, 12)
    # the current token is 5; it was followed by 7 and by 9
    assert set(np.nonzero(copied[0, 0])[0]) == {7, 9}
    assert normalised[0, 0, 7] == pytest.approx(0.5) and normalised[0, 0, 9] == pytest.approx(0.5)
    assert set(np.nonzero(seen[0, 0])[0]) == {5, 7, 9}


def test_rule_favours_nothing_when_the_current_token_is_new():
    chunk = np.array([[1, 2, 3, 4]])
    copied, normalised, seen = cc.rule_tables(chunk, 3, 6)
    assert not copied.any() and not normalised.any()
    assert set(np.nonzero(seen[0, 0])[0]) == {1, 2, 3, 4}


def test_rule_never_reads_ahead():
    """The token being predicted must not affect its own bonus."""
    a = cc.rule_tables(np.array([[5, 7, 5, 9]]), 2, 12)
    b = cc.rule_tables(np.array([[5, 7, 5, 11]]), 2, 12)
    for x, y in zip(a, b):
        assert (x[0, 0] == y[0, 0]).all()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

AUTHORS = np.array(["a"] * 50 + ["b"] * 50)


def test_no_difference_reports_no_change():
    values = np.random.default_rng(0).normal(4.0, 0.5, 100)
    change = cc.stratified_change(values, values, AUTHORS, draws=200)
    assert change == {"percent": 0.0, "low": 0.0, "high": 0.0}


def test_a_uniform_shift_is_reported_exactly():
    values = np.random.default_rng(0).normal(4.0, 0.5, 100)
    change = cc.stratified_change(values - 0.1, values, AUTHORS, draws=200)
    expected = 100 * (math.exp(-0.1) - 1)
    assert change["percent"] == pytest.approx(expected)
    assert change["low"] == pytest.approx(expected) and change["high"] == pytest.approx(expected)


def test_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    old = rng.normal(4.0, 0.5, 100)
    change = cc.stratified_change(old + rng.normal(-0.05, 0.2, 100), old, AUTHORS, draws=500)
    assert change["low"] < change["percent"] < change["high"]


def test_leave_one_out_removes_the_author_that_carries_the_gain():
    old = np.full(100, 4.0)
    new = old.copy()
    new[:50] -= 0.2
    out = cc.leave_one_out(new, old, AUTHORS)
    assert out["a"] == pytest.approx(0.0)
    assert out["b"] == pytest.approx(100 * (math.exp(-0.2) - 1))


def test_crossfit_never_scores_a_fold_with_its_own_best_setting():
    authors = np.array(list(cc.FOLD_A[:1]) * 2 + list(cc.FOLD_B[:1]) * 2)
    table = np.array([[1.0, 9.0], [1.0, 9.0], [9.0, 1.0], [9.0, 1.0]])
    scores, picks = cc.crossfit(table, authors)
    # fold A's best is setting 0, but it is scored with fold B's best, setting 1
    assert picks == [1, 0]
    assert (scores == 9.0).all()


def test_overlap_finds_a_verbatim_run_and_only_that():
    tokens = np.arange(40, dtype=np.int32)
    known = np.unique(cc.rolling_hash(tokens[:20]))
    assert cc.overlap_percent(tokens[:20], known) == 100.0
    assert cc.overlap_percent(tokens[20:], known) == 0.0
    assert cc.rolling_hash(tokens[:5]).size == 0


def test_generated_text_health_counts():
    rows = cc.generated_text_health(["et et arma uirum arma uirum xq"], {"et", "arma", "uirum"})
    assert rows == [{"words": 7, "invented": 1, "doubled": 1, "trigrams": 5,
                     "repeated_trigrams": 0, "distinct": 4}]


def test_health_summary_interval_contains_the_rate():
    rows = cc.generated_text_health(["et arma uirum xq"] * 5 + ["et arma"] * 5, {"et", "arma", "uirum"})
    out = cc.health_summary(rows, draws=200)
    assert out["invented_low"] <= out["invented"] <= out["invented_high"]
    assert out["invented"] == pytest.approx(100 * 5 / 30)


# ---------------------------------------------------------------------------
# The real circuit, on a tiny untrained model
# ---------------------------------------------------------------------------

def _model(params):
    pytest.importorskip("mlx.core")
    return cc.build_model(params, TINY)


def test_the_unmodified_gpt_class_loads_a_written_model():
    _, _, params = written()
    model = _model(params)
    import mlx.core as mx
    assert model(mx.array(np.zeros((1, 8), dtype=np.int32))).shape == (1, 8, TINY.vocab)


def test_temperature_in_the_weights_divides_every_logit():
    import_mlx = pytest.importorskip("mlx.core")
    params = cc.widen(tiny_params(), TINY)
    x = import_mlx.array(np.arange(10, dtype=np.int32)[None])
    plain = np.array(_model(params)(x))
    hot = np.array(_model(cc.with_temperature(params, 1.25))(x))
    assert np.allclose(hot, plain / 1.25, atol=1e-5)


def test_widening_barely_moves_an_untrained_model():
    mx = pytest.importorskip("mlx.core")
    x = mx.array(np.random.default_rng(2).integers(0, TINY.vocab, (2, 32)).astype(np.int32))
    before = np.array(_model(tiny_params())(x))
    after = np.array(_model(cc.widen(tiny_params(), TINY))(x))
    assert np.corrcoef(before.ravel(), after.ravel())[0, 1] > 0.98


def _repeated_string(length=20, seed=3):
    rng = np.random.default_rng(seed)
    return np.tile(rng.choice(TINY.vocab, length, replace=False), 3).astype(np.int32)[None], length


def _gain_on_copy_target(boost):
    """Logit of the true next token relative to the average logit, per pass of the string."""
    mx = pytest.importorskip("mlx.core")
    widened, prepared, _ = written()
    model = _model(cc.write_parallel(prepared, _measured(prepared), TINY, boost, 8.0))
    string, length = _repeated_string()
    logits = np.array(model(mx.array(string)))[0, :-1]
    relative = logits - logits.mean(-1, keepdims=True)
    picked = relative[np.arange(relative.shape[0]), string[0, 1:]]
    return picked[:length - 1].mean(), picked[length:].mean()


def _measured(prepared):
    rng = np.random.default_rng(4)
    chunks = rng.integers(0, TINY.vocab, (8, TINY.context)).astype(np.int32)
    return cc.measure_scales(_model(prepared), chunks)[0]


def test_a_written_untrained_model_copies():
    """The whole point, on a model that has learned nothing."""
    first_without, later_without = _gain_on_copy_target(0.0)
    first_with, later_with = _gain_on_copy_target(4.0)
    assert later_with - later_without > 1.0, "the copy target gained little on a repeat"
    assert later_with - later_without > 3 * abs(first_with - first_without), \
        "the first pass, with nothing to copy, moved nearly as much"


def test_boost_zero_leaves_the_widened_model_nearly_unchanged():
    """The input code must not read back out through the tied embedding."""
    mx = pytest.importorskip("mlx.core")
    widened, prepared, _ = written()
    model = _model(cc.write_parallel(prepared, _measured(prepared), TINY, 0.0, 8.0))
    x = mx.array(np.random.default_rng(2).integers(0, TINY.vocab, (2, 32)).astype(np.int32))
    idle = np.array(model(x))
    wide = np.array(_model(widened)(x))
    assert np.corrcoef(idle.ravel(), wide.ravel())[0, 1] > 0.98


def test_the_input_code_does_not_read_back_as_repeat_the_current_token():
    """Tied embeddings would otherwise raise each token's own logit at every position."""
    mx = pytest.importorskip("mlx.core")
    widened, prepared, _ = written()
    model = _model(cc.write_parallel(prepared, _measured(prepared), TINY, 0.0, 8.0))
    tokens = np.random.default_rng(2).integers(0, TINY.vocab, (4, 32)).astype(np.int32)
    x = mx.array(tokens)
    idle, wide = np.array(model(x)), np.array(_model(widened)(x))
    relative = (idle - idle.mean(-1, keepdims=True)) - (wide - wide.mean(-1, keepdims=True))
    own = np.take_along_axis(relative, tokens[..., None], -1)
    assert abs(own.mean()) < 0.02, "a token's own logit moved with the boost at zero"


def test_copy_head_attends_to_the_token_after_the_last_occurrence():
    mx = pytest.importorskip("mlx.core")
    _, prepared, _ = written()
    model = _model(cc.write_parallel(prepared, _measured(prepared), TINY, 1.0, 12.0))
    string, length = _repeated_string()
    maps = cc.attention_maps(model, mx.array(string))
    targets = np.arange(length, 3 * length)
    address = maps[0][0, TINY.old_heads, np.arange(1, 3 * length), np.arange(0, 3 * length - 1)].mean()
    match = maps[TINY.last][0, TINY.old_heads, targets, targets - length + 1].mean()
    assert address > 0.5, "the first head should look at t-1"
    assert match > 0.1, "the last head should look just after the earlier occurrence"


# ---------------------------------------------------------------------------
# The protocol
# ---------------------------------------------------------------------------

def _lock():
    if not cc.LOCK.exists():
        pytest.skip("no test.lock.json")
    return json.loads(cc.LOCK.read_text(encoding="utf-8"))


def test_locked_authors_obey_the_stated_rule():
    lock = _lock()
    for author, row in lock["chosen"].items():
        assert author not in cc.FOLD_A and author not in cc.FOLD_B and author != cc.LEAKED_AUTHOR
        assert author not in cc.TEST_ALIASES and author not in cc.TEST_TRANSLATIONS
        assert row["overlap_with_train_percent"] <= cc.TEST_MAX_OVERLAP_PERCENT
        assert row["tokens"] >= cc.TEST_MIN_TOKENS
        assert all(len(r["sha256"]) == 64 for r in row["records"])


def test_the_lock_records_why_each_candidate_was_refused():
    lock = _lock()
    assert not set(lock["chosen"]) & set(lock["excluded"])
    assert all(lock["excluded"].values())


def test_the_test_run_used_exactly_the_settings_frozen_on_dev():
    dev, test = cc.REPORTS / "weightwriting-dev.json", cc.REPORTS / "weightwriting-test.json"
    if not (dev.exists() and test.exists()):
        pytest.skip("reports not generated yet")
    assert json.loads(test.read_text())["frozen"] == json.loads(dev.read_text())["frozen"]


def test_a_rerun_tolerates_the_last_digits_of_a_float_and_nothing_else():
    recorded = {"perplexity": 69.46, "authors": ["a", "b"], "verdict": {"better": True}}
    assert cc.agrees(recorded, {"perplexity": 69.46001, "authors": ["a", "b"], "verdict": {"better": True}})
    assert not cc.agrees(recorded, {"perplexity": 69.6, "authors": ["a", "b"], "verdict": {"better": True}})
    assert not cc.agrees(recorded, {"perplexity": 69.46, "authors": ["a", "c"], "verdict": {"better": True}})
    assert not cc.agrees(recorded, {"perplexity": 69.46, "authors": ["a", "b"], "verdict": {"better": False}})


# ---------------------------------------------------------------------------
# The README's numbers come from the reports
# ---------------------------------------------------------------------------

def test_insert_tables_replaces_only_what_is_between_the_markers():
    text = "before\n<!-- table:a -->\nold\n<!-- /table:a -->\nafter\n<!-- table:b -->\nkeep\n<!-- /table:b -->\n"
    out = cc.insert_tables(text, {"a": "new", "unused": "ignored"})
    assert out == "before\n<!-- table:a -->\nnew\n<!-- /table:a -->\nafter\n<!-- table:b -->\nkeep\n<!-- /table:b -->\n"


def test_insert_tables_is_stable_when_run_twice():
    text = "<!-- table:a -->\n<!-- /table:a -->\n"
    once = cc.insert_tables(text, {"a": "| x |"})
    assert cc.insert_tables(once, {"a": "| x |"}) == once


def test_markdown_table_right_aligns_the_numeric_columns():
    table = cc.markdown_table(["name", "value ↓"], [["a", "1.0"]])
    assert table.splitlines() == ["| name | value ↓ |", "| --- | ---: |", "| a | 1.0 |"]


def test_the_readme_tables_match_the_reports():
    needed = [cc.REPORTS / f"weightwriting-{n}.json" for n in ("survey", "dev", "build", "effects")]
    if not all(p.exists() for p in needed) or not cc.README.exists():
        pytest.skip("reports not generated yet")
    text = cc.README.read_text(encoding="utf-8")
    assert cc.insert_tables(text, cc.render_tables()) == text, \
        "a table in the README has drifted from its report; run `copy_circuit.py tables`"
