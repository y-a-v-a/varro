#!/usr/bin/env python3
"""Write a copy mechanism into LATIN-VII's weights by hand, and measure it.

LATIN-VII cannot copy. Show it a random string three times and it barely
improves, while the larger models in this project learn the string almost at
once. Copying is worth about eight times more on unseen authors than on training
text, which is why training never paid for it. So this script writes the ability
in directly. No gradient touches a weight: every number written is computed from
the model's shape, LayerNorm scales measured on training text, and a fixed seed.

weightwriting/README.md holds the question, the protocol, the results and what
they mean. This file is the only code behind them.

    python weightwriting/copy_circuit.py lock      # choose and hash the test authors; no model
    python weightwriting/copy_circuit.py survey    # what the unedited weights show
    python weightwriting/copy_circuit.py dev       # tune on the development authors; freeze settings
    python weightwriting/copy_circuit.py effects   # grammar, recitation, generated text
    python weightwriting/copy_circuit.py build     # write the edited weights to checkpoints/
                                                   # (--writing: the boost that can still sample text)
    python weightwriting/copy_circuit.py test      # one run on the locked authors: the number to quote
    python weightwriting/copy_circuit.py tables    # regenerate the README's tables from the reports

Nothing here changes checkpoints/latin-vii.safetensors; every command verifies
that hash before it finishes. No text from the test authors reaches the weights:
the circuit is fitted from classical.train, its settings from classical.validation,
and the test authors are only ever scored. That matters because they are
NonCommercial Track B text and LATIN-VII is the redistributable model.

Words used throughout:
    perplexity   e^(average surprise per token): roughly how many tokens the
                 model is torn between. Lower is better.
    head         one of the parallel attention units in a transformer block.
    bus          a group of new dimensions reserved for the circuit's own signals.
    temperature  a divisor on the model's scores; above 1 it softens overconfidence.
"""

import argparse
import hashlib
import json
import math
import platform
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demos"))

MODEL = "latin-vii"
ORIGINAL_SHA256 = "45aa40fb28a18c331170535a3decff69f3eb215a456b8c9a3f0e43146b70efb1"
PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"
REPORTS = ROOT / "reports"
LOCK = Path(__file__).resolve().parent / "test.lock.json"
WRITTEN = CHECKPOINTS / "latin-vii-copy.safetensors"
WRITTEN_FOR_WRITING = CHECKPOINTS / "latin-vii-copy-writing.safetensors"

SEED = 20261103
CONTEXT, STRIDE = 512, 256       # score only the second half of each window, so
FIRST_SCORED = CONTEXT - STRIDE  # every scored token has at least 256 tokens behind it
BATCH = 32
TEMPERATURES = (1.0, 1.05, 1.1, 1.15, 1.2, 1.3)

# The development authors: classical.validation, minus Caesar, who is also in
# training under another name. Two folds so a setting can always be chosen on
# one group of authors and scored on the other.
LEAKED_AUTHOR = "Caesar"
FOLD_A = ("Gaius", "Catullus, C. Valerius", "Sallust", "Persius")
FOLD_B = ("Vitruvius Pollio", "Horace", "Juvenal")

# How the test authors are chosen. Stated as data so the choice can be read
# without running anything. Only text is consulted, never a model score.
TEST_SOURCE = ("classical-b.train", "classical-b.validation")
TEST_MIN_TOKENS = 20_000
TEST_MAX_OVERLAP_PERCENT = 1.0
OVERLAP_RUN = 16                 # tokens in a run counted as "verbatim"
TEST_ALIASES = {"Seneca": "Seneca, Lucius Annaeus", "Terentius Afer": "Terence"}
TEST_TRANSLATIONS = {"Aristoteles", "Euclides", "Galenus", "Herodotus",
                     "Hesiodus", "Homerus", "Plato"}

# Tuned on the development authors only.
PARALLEL_GRID = {"sharpness": (3.0, 4.0, 5.0, 6.0, 8.0, 12.0),
                 "boost": (1.75, 2.25, 3.0, 4.0)}
FIRST_ATTEMPT_GRID = {"boost": (0.75, 1.25)}
RULE_GRID = {"temperature": (1.05, 1.1, 1.15, 1.2, 1.25, 1.3),
             "copy": (0.0, 1.0, 2.0, 3.0, 4.0),
             "seen": (0.0, 0.25, 0.5, 0.75, 1.0, 1.25),
             "normalised": (False, True)}

BOOST_TRADEOFF = (0.0, 0.5, 1.0, 1.5, 2.25, 3.0)
# The frozen boost is tuned for scoring and makes sampled text collapse into repetition.
# This is the highest boost in the trade-off that still writes acceptably. It was chosen
# from generated text alone, before any model scored the test authors.
WRITING_BOOST = 1.0

# Fixed constants of the parallel circuit, not tuned against any score.
CODE_SCALE = 0.1        # size of a token's code in the embedding table
POSITION_SCALE = 0.01   # size of the position code; a tenth of the stored codes
STORE_SCALE = 0.1       # size of the code written to the previous-token bus
ADDRESS_SHARPNESS = 20.0  # how exactly the first head finds position t-1
READ_GAIN = 20.0        # large, so a small write moves the logits a lot and the
                        # final LayerNorm, which sees only the write, barely reacts


# ---------------------------------------------------------------------------
# The shape of a widened model
# ---------------------------------------------------------------------------

class Shape(NamedTuple):
    """Enough to widen a model and find its buses. Tests use a tiny one."""
    vocab: int
    context: int
    layers: int
    old_dim: int
    head_dim: int

    @property
    def new_dim(self) -> int:
        return self.old_dim + 3 * self.head_dim

    @property
    def old_heads(self) -> int:
        return self.old_dim // self.head_dim

    @property
    def new_heads(self) -> int:
        return self.new_dim // self.head_dim

    @property
    def last(self) -> int:
        return self.layers - 1

    def bus(self, i: int) -> slice:
        start = self.old_dim + i * self.head_dim
        return slice(start, start + self.head_dim)

    def head(self, i: int) -> slice:
        return slice(i * self.head_dim, (i + 1) * self.head_dim)


LATIN_VII = Shape(vocab=4000, context=CONTEXT, layers=6, old_dim=288, head_dim=36)
Params = Dict[str, np.ndarray]
Scales = Dict[str, float]


# ---------------------------------------------------------------------------
# Writing weights. Pure numpy, so it can be tested without a model.
# ---------------------------------------------------------------------------

def widen(params: Params, shape: Shape) -> Params:
    """Add three heads' worth of dimensions, every new connection zero.

    A trained model has no room to spare: clearing even its 16 quietest
    directions costs more than this whole circuit gains (see `survey`). Widening
    costs almost nothing instead, because LayerNorm is the only coupling between
    old and new dimensions.

    LayerNorm divides by a standard deviation taken across all dimensions, and
    zero padding shrinks that by sqrt(old/new). Its weights on the old dimensions
    are scaled by the same factor so the old model sees what it always saw.
    """
    new, old = shape.new_dim, shape.old_dim
    gain = math.sqrt(old / new)

    def pad(matrix: np.ndarray, rows: int, columns: int) -> np.ndarray:
        out = np.zeros((rows, columns), dtype=np.float32)
        out[:matrix.shape[0], :matrix.shape[1]] = matrix
        return out

    def norm(prefix: str) -> Dict[str, np.ndarray]:
        weight = np.ones(new, dtype=np.float32)
        weight[:old] = params[f"{prefix}.weight"] * gain
        bias = np.zeros(new, dtype=np.float32)
        bias[:old] = params[f"{prefix}.bias"]
        return {f"{prefix}.weight": weight, f"{prefix}.bias": bias}

    out: Params = {
        "embed.weight": pad(params["embed.weight"], shape.vocab, new),
        "pos.weight": pad(params["pos.weight"], shape.context, new),
    }
    for layer in range(shape.layers):
        block = f"blocks.{layer}"
        out.update(norm(f"{block}.ln1"))
        out.update(norm(f"{block}.ln2"))
        for part in ("query", "key", "value", "out"):
            name = f"{block}.attn.{part}_proj.weight"
            out[name] = pad(params[name], new, new)
        out[f"{block}.fc1.weight"] = pad(params[f"{block}.fc1.weight"], 4 * new, new)
        out[f"{block}.fc2.weight"] = pad(params[f"{block}.fc2.weight"], new, 4 * new)
    out.update(norm("ln_f"))
    return out


def centring(dim: int) -> np.ndarray:
    """A reader whose rows sum to zero.

    LayerNorm subtracts each position's mean, so everything it hands on carries
    an all-ones offset that varies by position and is larger than the signal on
    a bus. A reader built on this matrix cannot see that offset.
    """
    return (np.eye(dim) - np.ones((dim, dim)) / dim).astype(np.float32)


def position_code(context: int, dim: int, seed: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    """Sinusoids r(t), and the fixed matrix A with A @ r(t) == r(t - 1).

    A is what lets a head address "the position before me" by arithmetic instead
    of by a table: the query multiplies the position code by A, and only the
    previous position's key lines up with the result.
    """
    half = dim // 2
    omega = np.random.default_rng(seed).uniform(0.35, math.pi, half)
    t = np.arange(context)[:, None]
    code = np.concatenate([np.cos(omega * t), np.sin(omega * t)], axis=1) / math.sqrt(half)
    shift = np.zeros((dim, dim))
    c, s = np.cos(omega), np.sin(omega)
    for j in range(half):
        shift[j, j], shift[j, j + half] = c[j], s[j]
        shift[j + half, j], shift[j + half, j + half] = -s[j], c[j]
    return code, shift


def token_codes(shape: Shape, seed: int = SEED) -> np.ndarray:
    """One random unit vector per token, with no all-ones part for LayerNorm to eat."""
    raw = np.random.default_rng(seed).standard_normal((shape.vocab, shape.head_dim))
    raw = raw @ centring(shape.head_dim)
    return (raw / np.linalg.norm(raw, axis=1, keepdims=True)).astype(np.float32)


def with_temperature(params: Params, temperature: float) -> Params:
    """Dividing the final LayerNorm's weight and bias divides every logit by T."""
    out = dict(params)
    out["ln_f.weight"] = params["ln_f.weight"] / temperature
    out["ln_f.bias"] = params["ln_f.bias"] / temperature
    return out


def prepare_parallel(widened: Params, code: np.ndarray, shape: Shape) -> Params:
    """Lay down the parts of the parallel circuit that do not depend on any scale.

    Three buses: PREVIOUS (which also carries a faint position code), CURRENT and
    OUTPUT. The embedding is tied to the output head, so a new embedding column
    does two jobs at once. It puts a token's code into the residual stream on the
    way in, and it lets a signal on that column raise that token's logit on the
    way out.

    The catch is that the input would then read straight back out as "repeat the
    current token". Writing the same code into CURRENT and OUTPUT and reading them
    with opposite signs cancels it exactly, along with LayerNorm's mean, so the
    logits only ever see what a head wrote to OUTPUT.
    """
    params = {k: v.copy() for k, v in widened.items()}
    previous, current, output = shape.bus(0), shape.bus(1), shape.bus(2)
    params["embed.weight"][:, current] = CODE_SCALE * code
    params["embed.weight"][:, output] = CODE_SCALE * code
    position, _ = position_code(shape.context, shape.head_dim)
    params["pos.weight"][:, previous] = (POSITION_SCALE * position).astype(np.float32)
    params["ln_f.weight"][current] = -READ_GAIN
    params["ln_f.weight"][output] = READ_GAIN
    return params


def write_parallel(prepared: Params, scales: Scales, shape: Shape,
                   boost: float, sharpness: float) -> Params:
    """Write the two heads that make the model copy.

    First block, head 8: look at position t-1, read the token code there, and
    store it on the PREVIOUS bus. Each position now knows what came before it.

    Last block, head 8: at position t, compare the current token with every stored
    previous token, so attention lands on positions s where token[s-1] matched
    token[t]. Read the token at s, which is what followed last time, and write it
    to OUTPUT. That raises its logit by `boost` nats.

    `sharpness` sets how hard attention commits. When nothing matches, soft
    attention spreads out and its output averages towards nothing, so no separate
    "stay silent" machinery is needed. Soft attention also leaves a small bonus on
    every token seen recently, which is worth having in its own right.

    Only the new heads and buses are touched, so the old dimensions stay exactly
    as they were trained.
    """
    params = {k: v.copy() for k, v in prepared.items()}
    size = shape.head_dim
    previous, current, output = shape.bus(0), shape.bus(1), shape.bus(2)
    head = shape.head(shape.old_heads)
    reader = centring(size)
    _, shift = position_code(shape.context, size)
    identity = np.eye(size, dtype=np.float32)

    # MLX scores attention as (q . k) / sqrt(head_dim), and a LayerNorm output is
    # the stream divided by that block's scale. So each factor below is
    # sqrt(wanted score * sqrt(head_dim)), times the scale, over the signal's size.
    attn = "blocks.0.attn"
    address = math.sqrt(ADDRESS_SHARPNESS * math.sqrt(size)) * scales["first"] / POSITION_SCALE
    params[f"{attn}.query_proj.weight"][head, previous] = (address * shift @ reader).astype(np.float32)
    params[f"{attn}.key_proj.weight"][head, previous] = address * reader
    params[f"{attn}.value_proj.weight"][head, current] = scales["first"] / CODE_SCALE * reader
    params[f"{attn}.out_proj.weight"][previous, head] = STORE_SCALE * identity

    attn = f"blocks.{shape.last}.attn"
    match = math.sqrt(sharpness * math.sqrt(size)) * scales["last"]
    params[f"{attn}.query_proj.weight"][head, current] = match / CODE_SCALE * reader
    params[f"{attn}.key_proj.weight"][head, previous] = match / STORE_SCALE * reader
    params[f"{attn}.value_proj.weight"][head, current] = scales["last"] / CODE_SCALE * reader
    params[f"{attn}.out_proj.weight"][output, head] = (
        boost * scales["final"] / (CODE_SCALE * READ_GAIN) * identity)
    return params


def whitened_token_code(widened: Params, counts: np.ndarray, shape: Shape,
                        rng: np.random.Generator):
    """First attempt only: token codes that are linear in the trained embedding."""
    old = shape.old_dim
    known = counts > 0
    embedding = widened["embed.weight"][:, :old]
    centred = embedding - embedding[known].mean(0)
    _, singular, vt = np.linalg.svd(centred[known], full_matrices=False)
    vectors = vt.T
    projection = np.linalg.qr(rng.standard_normal((old, shape.head_dim)))[0]
    raw = centred @ vectors / singular @ projection
    size = np.linalg.norm(raw, axis=1, keepdims=True) + 1e-9
    return raw / size, vectors, singular, projection, size, known


def write_first_attempt(widened: Params, counts: np.ndarray, shape: Shape,
                        measure: Callable, boost: float, seed: int = SEED,
                        eta: float = 0.6, sharpness: float = 30.0) -> Params:
    """The first design, kept so its numbers stay reproducible. It lost to the parallel one.

    It decoded token codes from the hidden state with a ridge regression, fitted on
    training text, and wrote its output through the old dimensions via the inverse
    of the embedding. To stay quiet when nothing matched it needed a same-token
    fallback in the key and a second head to cancel that fallback, and the cancelling
    signal leaked into every other token's score. Its write also landed in dimensions
    the last MLP reads. The parallel circuit avoids all of that.
    """
    old, size = shape.old_dim, shape.head_dim
    position, previous, current = shape.bus(0), shape.bus(1), shape.bus(2)
    params = {k: v.copy() for k, v in widened.items()}
    delta, gamma = 0.1, 0.1
    position_values, shift = position_code(shape.context, size)
    params["pos.weight"][:, position] = (delta * position_values).astype(np.float32)

    rng = np.random.default_rng(seed)
    code, vectors, singular, projection, code_size, known = whitened_token_code(
        params, counts, shape, rng)
    scales, hidden, tokens = measure(params, rng)
    hidden_old = hidden[:, :old]
    gram = hidden_old.T @ hidden_old
    decoder = np.linalg.solve(gram + 1e-3 * np.trace(gram) / old * np.eye(old),
                              hidden_old.T @ code[tokens]).T

    reader = centring(size)
    identity = np.eye(size)
    attn = "blocks.0.attn"
    address = math.sqrt(20.0 * math.sqrt(size)) * scales["first"] / delta
    for head_index, step, bus in ((shape.old_heads, shift, previous),
                                  (shape.old_heads + 1, identity, current)):
        head = shape.head(head_index)
        params[f"{attn}.query_proj.weight"][head, position] = (address * step @ reader).astype(np.float32)
        params[f"{attn}.key_proj.weight"][head, position] = (address * reader).astype(np.float32)
        params[f"{attn}.value_proj.weight"][head, :old] = decoder.astype(np.float32)
        params[f"{attn}.out_proj.weight"][bus, head] = (gamma * identity).astype(np.float32)

    attn = f"blocks.{shape.last}.attn"
    scale = scales["last"]
    head = shape.head(shape.old_heads)
    match = math.sqrt(sharpness * math.sqrt(size)) * scale / gamma
    params[f"{attn}.query_proj.weight"][head, current] = (match * reader).astype(np.float32)
    params[f"{attn}.key_proj.weight"][head, previous] = (match * reader).astype(np.float32)
    params[f"{attn}.key_proj.weight"][head, current] = (eta * match * reader).astype(np.float32)
    params[f"{attn}.value_proj.weight"][head, current] = (scale / gamma * reader).astype(np.float32)
    final_weight = params["ln_f.weight"][:old]
    read = (vectors / singular) @ projection * (scales["final"] / final_weight.mean()) / np.mean(code_size[known])
    params[f"{attn}.out_proj.weight"][:old, head] = (boost * read).astype(np.float32)

    cancel = shape.head(shape.old_heads + 1)
    self_address = math.sqrt(20.0 * math.sqrt(size)) * scale / delta
    params[f"{attn}.query_proj.weight"][cancel, position] = (self_address * reader).astype(np.float32)
    params[f"{attn}.key_proj.weight"][cancel, position] = (self_address * reader).astype(np.float32)
    params[f"{attn}.value_proj.weight"][cancel, current] = (scale / gamma * reader).astype(np.float32)
    params[f"{attn}.out_proj.weight"][:old, cancel] = -params[f"{attn}.out_proj.weight"][:old, head]
    return params


# ---------------------------------------------------------------------------
# The copy rule, as code instead of weights. Pure.
# ---------------------------------------------------------------------------

def rule_tables(chunk: np.ndarray, first: int, vocab: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For positions first.. of each window: which tokens does the rule favour?

    copied[b, i, tok]      1 if tok followed an earlier occurrence of the current token
    normalised[b, i, tok]  the same, shared out across those earlier occurrences
    seen[b, i, tok]        1 if tok appears anywhere up to and including this position
    """
    rows, columns = chunk.shape
    shape = (rows, columns - first, vocab)
    copied = np.zeros(shape, dtype=np.float32)
    normalised = np.zeros(shape, dtype=np.float32)
    seen = np.zeros(shape, dtype=np.float32)
    for b in range(rows):
        for t in range(first, columns):
            history = chunk[b, : t + 1]
            hits = np.nonzero(history[:-1] == history[-1])[0]
            i = t - first
            if hits.size:
                followers = history[hits + 1]
                copied[b, i, followers] = 1.0
                np.add.at(normalised[b, i], followers, 1.0 / hits.size)
            seen[b, i, history] = 1.0
    return copied, normalised, seen


class Rule(NamedTuple):
    temperature: float
    copy: float
    seen: float
    normalised: bool


# ---------------------------------------------------------------------------
# Statistics. Pure.
# ---------------------------------------------------------------------------

def perplexity(nll: np.ndarray) -> float:
    return float(math.exp(float(np.mean(nll))))


def percent_change(new_nll: float, old_nll: float) -> float:
    return 100.0 * (math.exp(new_nll - old_nll) - 1.0)


def stratified_change(new: np.ndarray, old: np.ndarray, authors: np.ndarray,
                      draws: int = 10_000, seed: int = SEED) -> Dict[str, float]:
    """Change in perplexity, with a 95% interval, resampling windows within authors.

    Paired, because both versions score the same windows, and stratified, because
    the question is about these authors in these proportions. It does not say what
    a seventh author would do; the per-author table and `leave_one_out` speak to that.
    """
    difference = new - old
    rng = np.random.default_rng(seed)
    totals = np.zeros(draws)
    for author in np.unique(authors):
        values = difference[authors == author]
        picks = rng.integers(0, values.size, (draws, values.size))
        totals += values[picks].sum(axis=1)
    means = totals / difference.size
    low, high = np.percentile(means, [2.5, 97.5])
    return {"percent": 100.0 * (math.exp(float(difference.mean())) - 1.0),
            "low": 100.0 * (math.exp(float(low)) - 1.0),
            "high": 100.0 * (math.exp(float(high)) - 1.0)}


def per_author(new: np.ndarray, old: np.ndarray, authors: np.ndarray) -> Dict[str, Dict[str, float]]:
    return {str(a): {"windows": int((authors == a).sum()),
                     "before": perplexity(old[authors == a]),
                     "after": perplexity(new[authors == a]),
                     "percent": percent_change(float(new[authors == a].mean()),
                                               float(old[authors == a].mean()))}
            for a in np.unique(authors)}


def leave_one_out(new: np.ndarray, old: np.ndarray, authors: np.ndarray) -> Dict[str, float]:
    """The overall change with each author removed in turn: does one author carry it?"""
    return {str(a): percent_change(float(new[authors != a].mean()),
                                   float(old[authors != a].mean()))
            for a in np.unique(authors)}


def rolling_hash(tokens: np.ndarray, run: int = OVERLAP_RUN) -> np.ndarray:
    """A 64-bit hash of every run of `run` tokens."""
    if tokens.size < run:
        return np.zeros(0, dtype=np.uint64)
    values = tokens.astype(np.uint64)
    out = np.zeros(values.size - run + 1, dtype=np.uint64)
    for i in range(run):
        out = out * np.uint64(1000003) + values[i: values.size - run + 1 + i]
    return out


def overlap_percent(tokens: np.ndarray, known: np.ndarray) -> float:
    hashes = rolling_hash(tokens)
    return 100.0 * float(np.isin(hashes, known).mean()) if hashes.size else 0.0


def generated_text_health(texts: Sequence[str], vocabulary: set) -> List[Dict[str, int]]:
    """Per-text counts. Summed or bootstrapped by the caller, since a sample is the unit."""
    rows = []
    for text in texts:
        words = re.findall(r"[a-zA-Z]+", text.lower())
        triples = [tuple(words[i:i + 3]) for i in range(max(0, len(words) - 2))]
        rows.append({
            "words": len(words),
            "invented": sum(w not in vocabulary for w in words),
            "doubled": sum(a == b for a, b in zip(words, words[1:])),
            "trigrams": len(triples),
            "repeated_trigrams": len(triples) - len(set(triples)),
            "distinct": len(set(words)),
        })
    return rows


def health_summary(rows: List[Dict[str, int]], draws: int = 2000, seed: int = SEED) -> Dict:
    """Rates, each with a 95% interval from resampling whole generated texts."""
    table = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}
    rates = {"invented": ("invented", "words"), "doubled": ("doubled", "words"),
             "repeated_trigrams": ("repeated_trigrams", "trigrams"),
             "distinct": ("distinct", "words")}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(rows), (draws, len(rows)))
    out: Dict = {"texts": len(rows), "words": int(table["words"].sum())}
    for name, (top, bottom) in rates.items():
        out[name] = 100.0 * float(table[top].sum() / max(1.0, table[bottom].sum()))
        draws_ = table[top][picks].sum(1) / np.maximum(1.0, table[bottom][picks].sum(1))
        low, high = np.percentile(100.0 * draws_, [2.5, 97.5])
        out[f"{name}_low"], out[f"{name}_high"] = float(low), float(high)
    return out


# ---------------------------------------------------------------------------
# The model. Everything from here on needs MLX.
# ---------------------------------------------------------------------------

class Lab:
    """LATIN-VII, its tokenizer, its training text and the development windows."""

    def __init__(self):
        import mlx.core as mx
        from score import load_model

        self.mx = mx
        mx.set_cache_limit(1 << 30)
        verify_original()
        self.model, self.tok, self.cfg, self.run = load_model(MODEL)
        self.params = to_params(self.model)
        self.train, _, _ = self.encode("classical.train")
        self.dev, self.dev_records, spans = self.encode("classical.validation")
        self.counts = np.bincount(self.train, minlength=LATIN_VII.vocab)
        self.dev_spans = spans
        self.dev_starts = np.array([s[0] for s in spans])
        self.dev_authors = np.array([str(r.get("author")) for r in self.dev_records])
        self.windows = self.dev_windows()
        self.window_authors = np.array([self.author_at(w + FIRST_SCORED + 1) for w in self.windows])

    def encode(self, name: str):
        """The stream train.load_tokens builds, through this run's own tokenizer."""
        records = read_jsonl(PROCESSED / f"{name}.jsonl")
        stream, spans = encode_records(self.tok, records)
        return stream, records, spans

    def author_at(self, position: int) -> str:
        return str(self.dev_authors[np.searchsorted(self.dev_starts, position, side="right") - 1])

    def dev_windows(self) -> List[int]:
        """Windows whose scored targets all belong to one development author."""
        keep = set(FOLD_A) | set(FOLD_B)
        out = []
        for start in range(0, self.dev.size - CONTEXT - 1, STRIDE):
            a = self.author_at(start + FIRST_SCORED + 1)
            b = self.author_at(start + CONTEXT)
            if a == b and a in keep:
                out.append(start)
        return out

    def training_chunks(self, rng: np.random.Generator, count: int) -> np.ndarray:
        starts = rng.integers(0, self.train.size - CONTEXT - 1, count)
        return np.stack([self.train[s: s + CONTEXT] for s in starts]).astype(np.int32)

    def built(self, params: Params, shape: Shape = LATIN_VII):
        return build_model(params, shape)

    def measure(self, params: Params, chunks: np.ndarray, hidden: bool = False):
        return measure_scales(self.built(params), chunks, hidden)

    def first_attempt(self, boost: float) -> Params:
        widened = widen(self.params, LATIN_VII)

        def measure(params, rng):
            return self.measure(params, self.training_chunks(rng, 320), hidden=True)

        return write_first_attempt(widened, self.counts, LATIN_VII, measure, boost)

    def parallel_prepared(self) -> Tuple[Params, Scales]:
        widened = widen(self.params, LATIN_VII)
        prepared = prepare_parallel(widened, token_codes(LATIN_VII), LATIN_VII)
        rng = np.random.default_rng(SEED)
        scales, _, _ = self.measure(prepared, self.training_chunks(rng, 96))
        return prepared, scales


def read_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        sys.exit(f"missing {path.relative_to(ROOT)} - run src/build.py")
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def encode_records(tok, records: Sequence[Dict]) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """<PERIOD> text <|endoftext|> for each record, as in train.load_tokens."""
    eos = tok.token_to_id("<|endoftext|>")
    tag = tok.token_to_id("<CLASSICAL>")
    out: List[int] = []
    spans = []
    for record, encoded in zip(records, tok.encode_batch([r["text"] for r in records])):
        start = len(out)
        if record.get("period") == "CLASSICAL":
            out.append(tag)
        out.extend(encoded.ids)
        out.append(eos)
        spans.append((start, len(out)))
    return np.array(out, dtype=np.int32), spans


def to_params(model) -> Params:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    return {k: np.array(v.astype(mx.float32)) for k, v in tree_flatten(model.parameters())}


def build_model(params: Params, shape: Shape = LATIN_VII, heads: Optional[int] = None):
    """The unmodified GPT class from src/train.py, holding these weights."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from train import GPT

    dim = params["pos.weight"].shape[1]
    model = GPT(shape.vocab, dim, shape.layers, heads or dim // shape.head_dim, shape.context)
    model.update(tree_unflatten([(k, mx.array(v)) for k, v in params.items()]))
    mx.eval(model.parameters())
    model.eval()
    return model


def measure_scales(model, chunks: np.ndarray, hidden: bool = False):
    """What LayerNorm will divide by at the blocks the circuit uses.

    Also returns the hidden state entering block 0, and the token at each position,
    for the first attempt's ridge decoder.
    """
    import mlx.core as mx
    import mlx.nn as nn

    last = len(model.blocks) - 1
    scale = {"first": [], "last": [], "final": []}
    states, tokens = [], []
    for i in range(0, len(chunks), BATCH):
        chunk = chunks[i: i + BATCH]
        idx = mx.array(chunk)
        x = model.embed(idx) + model.pos(mx.arange(idx.shape[1]))
        mask = nn.MultiHeadAttention.create_additive_causal_mask(idx.shape[1]).astype(x.dtype)
        for layer, block in enumerate(model.blocks):
            if layer == 0:
                scale["first"].append(np.array(mx.sqrt(mx.var(x, -1) + 1e-5)).mean())
            if layer == last:
                scale["last"].append(np.array(mx.sqrt(mx.var(x, -1) + 1e-5)).mean())
            h = block.ln1(x)
            if layer == 0 and hidden:
                states.append(np.array(h).reshape(-1, h.shape[-1]))
                tokens.append(chunk.reshape(-1))
            x = x + block.attn(h, h, h, mask)
            x = x + block.fc2(nn.gelu(block.fc1(block.ln2(x))))
        scale["final"].append(np.array(mx.sqrt(mx.var(x, -1) + 1e-5)).mean())
    scales = {k: float(np.mean(v)) for k, v in scale.items()}
    if hidden:
        return scales, np.vstack(states), np.concatenate(tokens)
    return scales, None, None


def attention_maps(model, idx) -> List[np.ndarray]:
    """Per block, the attention of every head: (batch, head, target, source)."""
    import mlx.core as mx
    import mlx.nn as nn

    length = idx.shape[1]
    x = model.embed(idx) + model.pos(mx.arange(length))
    mask = nn.MultiHeadAttention.create_additive_causal_mask(length).astype(x.dtype)
    maps = []
    for block in model.blocks:
        h = block.ln1(x)
        a = block.attn
        split = lambda v: v.reshape(*v.shape[:2], a.num_heads, -1).transpose(0, 2, 1, 3)
        q, k = split(a.query_proj(h)), split(a.key_proj(h))
        scores = (q * math.sqrt(1 / q.shape[-1])) @ k.transpose(0, 1, 3, 2) + mask
        maps.append(np.array(mx.softmax(scores, -1)))
        x = x + a(h, h, h, mask)
        x = x + block.fc2(nn.gelu(block.fc1(block.ln2(x))))
    return maps


def repeat_strings(tok, counts: np.ndarray, seed: int = 7, length: int = 50) -> np.ndarray:
    """A random string of common tokens, written out three times, 48 times over.

    The tokens are real and common but their order is random, so the only way to do
    better on the second and third pass is to have copied from the first.
    """
    vocab = [tok.id_to_token(i) for i in range(len(counts))]
    pool = np.array([i for i in range(len(counts))
                     if counts[i] >= 1000 and any(c.isalpha() for c in vocab[i])])
    rng = np.random.default_rng(seed)
    return np.stack([np.tile(rng.choice(pool, length, replace=False), 3)
                     for _ in range(48)]).astype(np.int32)


def repeat_test(model, tok, counts: np.ndarray, length: int = 50) -> List[float]:
    """Bits per token on each pass of the repeated string. Lower means more copying."""
    import mlx.core as mx

    strings = repeat_strings(tok, counts, length=length)
    logits = model(mx.array(strings)).astype(mx.float32)
    logp = logits[:, :-1] - mx.logsumexp(logits[:, :-1], -1, keepdims=True)
    bits = np.array(mx.take_along_axis(logp, mx.array(strings[:, 1:])[..., None], -1)[..., 0]) / -math.log(2)
    return [float(bits[:, :length - 1].mean()),
            float(bits[:, length - 1: 2 * length - 1].mean()),
            float(bits[:, 2 * length - 1:].mean())]


def induction_score(model, tok, counts: np.ndarray, head: Optional[Tuple[int, int]] = None,
                    length: int = 50) -> float:
    """Attention on the token to copy, on that same test. Higher means a copying head.

    With no head named, the best head in the model. Spreading attention evenly
    would score about 0.01. The article reports 0.22-0.55 for heads that copy.
    """
    import mlx.core as mx

    maps = attention_maps(model, mx.array(repeat_strings(tok, counts, length=length)))
    targets = np.arange(length, 3 * length)
    scores = np.array([m[:, :, targets, targets - length + 1].mean(axis=(0, 2)) for m in maps])
    return float(scores[head]) if head else float(scores.max())


def score_windows(model, stream: np.ndarray, starts: Sequence[int],
                  rules: Sequence[Rule]) -> np.ndarray:
    """Negative log-probability per token, per window, per rule: (windows, rules).

    A plain temperature is a Rule with no bonuses. Scored over the second half of
    each window, so every token has at least 256 tokens of context behind it.
    """
    import mlx.core as mx

    needs_tables = any(r.copy or r.seen for r in rules)
    out = np.zeros((len(starts), len(rules)))
    for i in range(0, len(starts), BATCH):
        chunk = np.stack([stream[s: s + CONTEXT + 1] for s in starts[i: i + BATCH]]).astype(np.int32)
        logits = model(mx.array(chunk[:, :-1]))[:, FIRST_SCORED:].astype(mx.float32)
        target = mx.array(chunk[:, FIRST_SCORED + 1:])[..., None]
        tables = None
        if needs_tables:
            copied, normalised, seen = rule_tables(chunk[:, :-1], FIRST_SCORED, logits.shape[-1])
            tables = mx.array(copied), mx.array(normalised), mx.array(seen)
        for r, rule in enumerate(rules):
            x = logits / rule.temperature
            if rule.copy:
                x = x + rule.copy * (tables[1] if rule.normalised else tables[0])
            if rule.seen:
                x = x + rule.seen * tables[2]
            lp = mx.take_along_axis(x, target, -1)[..., 0] - mx.logsumexp(x, -1)
            out[i: i + chunk.shape[0], r] = -np.array(lp).mean(1)
    return out


def temperature_rules() -> List[Rule]:
    return [Rule(t, 0.0, 0.0, False) for t in TEMPERATURES]


def rule_grid() -> List[Rule]:
    grid = RULE_GRID
    return [Rule(t, c, s, n) for t in grid["temperature"] for c in grid["copy"]
            for s in grid["seen"] for n in grid["normalised"]
            if not (n and c == 0.0)]


def crossfit(table: np.ndarray, authors: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Each fold scored with the setting that did best on the other fold.

    table is (windows, settings). Returns per-window scores, and the setting used
    for fold A and then for fold B.
    """
    in_a = np.isin(authors, FOLD_A)
    in_b = np.isin(authors, FOLD_B)
    pick_a = int(table[in_b].mean(0).argmin())
    pick_b = int(table[in_a].mean(0).argmin())
    out = np.where(in_a, table[:, pick_a], table[:, pick_b])
    return out[in_a | in_b], [pick_a, pick_b]


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for piece in iter(lambda: fh.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def verify_original() -> None:
    path = CHECKPOINTS / f"{MODEL}.safetensors"
    if not path.exists():
        sys.exit(f"missing {path.relative_to(ROOT)}")
    found = sha256_file(path)
    if found != ORIGINAL_SHA256:
        sys.exit(f"{path.relative_to(ROOT)} is not the checkpoint these results describe: {found}")


def provenance() -> Dict:
    import mlx.core as mx
    from train import corpus_fingerprint, tokenizer_fingerprint

    return {"model": MODEL, "model_sha256": ORIGINAL_SHA256,
            "corpus": corpus_fingerprint("classical"),
            "tokenizer": tokenizer_fingerprint(LATIN_VII.vocab),
            "python": platform.python_version(), "mlx": mx.__version__,
            "numpy": np.__version__, "seed": SEED}


def write_report(name: str, payload: Dict) -> Path:
    path = REPORTS / f"weightwriting-{name}.json"
    payload = {"provenance": provenance(), **payload}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nwrote {path.relative_to(ROOT)}")
    verify_original()
    return path


def read_report(name: str) -> Dict:
    path = REPORTS / f"weightwriting-{name}.json"
    if not path.exists():
        sys.exit(f"missing {path.relative_to(ROOT)} - run the `{name}` command first")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# lock: choose the test authors from text alone
# ---------------------------------------------------------------------------

def choose_test_authors(tok) -> Dict:
    """Apply the stated rule. No model is loaded, so no score can steer the choice."""
    train = read_jsonl(PROCESSED / "classical.train.jsonl")
    dev = read_jsonl(PROCESSED / "classical.validation.jsonl")
    known_authors = {str(r.get("author")) for r in train} | {str(r.get("author")) for r in dev}
    train_hashes = np.unique(np.concatenate(
        [rolling_hash(a) for a in encode_each(tok, train)]))
    dev_hashes = np.unique(np.concatenate(
        [rolling_hash(a) for a in encode_each(tok, dev)]))

    by_author: Dict[str, List[Dict]] = {}
    seen_ids = set()
    for name in TEST_SOURCE:
        for record in read_jsonl(PROCESSED / f"{name}.jsonl"):
            if record.get("period") != "CLASSICAL" or record["id"] in seen_ids:
                continue
            author = str(record.get("author"))
            if author in known_authors:
                continue
            seen_ids.add(record["id"])
            by_author.setdefault(author, []).append(record)

    chosen: Dict[str, Dict] = {}
    excluded: Dict[str, str] = {}
    for author, records in sorted(by_author.items()):
        tokens = encode_each(tok, records)
        total = int(sum(t.size for t in tokens))
        joined = [overlap_percent(t, train_hashes) * t.size for t in tokens]
        to_train = float(sum(joined) / max(1, total))
        to_dev = float(sum(overlap_percent(t, dev_hashes) * t.size for t in tokens) / max(1, total))
        if author in TEST_TRANSLATIONS:
            excluded[author] = "a Greek author in later Latin translation"
        elif author in TEST_ALIASES:
            excluded[author] = f"the same author as {TEST_ALIASES[author]}, who is in training"
        elif to_train > TEST_MAX_OVERLAP_PERCENT:
            excluded[author] = f"{to_train:.2f}% of 16-token runs are verbatim in training"
        elif total < TEST_MIN_TOKENS:
            excluded[author] = f"only {total} tokens"
        else:
            chosen[author] = {
                "tokens": total,
                "overlap_with_train_percent": round(to_train, 3),
                "overlap_with_dev_percent": round(to_dev, 3),
                "records": [{"id": r["id"], "work": str(r.get("work")), "license": r.get("license"),
                             "sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest()}
                            for r in records],
            }
    return {"chosen": chosen, "excluded": excluded,
            "rule": {"source": list(TEST_SOURCE), "period": "CLASSICAL",
                     "author_in_neither": ["classical.train", "classical.validation"],
                     "max_overlap_percent": TEST_MAX_OVERLAP_PERCENT,
                     "overlap_run_tokens": OVERLAP_RUN, "min_tokens": TEST_MIN_TOKENS,
                     "aliases": TEST_ALIASES, "translations": sorted(TEST_TRANSLATIONS)}}


def encode_each(tok, records: Sequence[Dict]) -> List[np.ndarray]:
    return [np.array(e.ids, dtype=np.int32) for e in tok.encode_batch([r["text"] for r in records])]


def run_tokenizer():
    from tokenizers import Tokenizer
    from encoding import resolve_tokenizer
    run = json.loads((REPORTS / f"train-{MODEL}.json").read_text(encoding="utf-8"))
    return Tokenizer.from_file(resolve_tokenizer(LATIN_VII.vocab, run))


def cmd_lock(args) -> int:
    tok = run_tokenizer()
    lock = choose_test_authors(tok)
    if LOCK.exists() and json.loads(LOCK.read_text(encoding="utf-8")) != lock:
        sys.exit("the rule now picks a different test set from the one locked; "
                 "that would invalidate every comparison, so nothing was written")
    LOCK.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{'author':<30} {'tokens':>8} {'in train %':>11} {'in dev %':>9}")
    for author, row in lock["chosen"].items():
        print(f"{author:<30} {row['tokens']:>8} {row['overlap_with_train_percent']:>11.3f} "
              f"{row['overlap_with_dev_percent']:>9.3f}")
    print("\nexcluded:")
    for author, why in lock["excluded"].items():
        print(f"  {author}: {why}")
    print(f"\nwrote {LOCK.relative_to(ROOT)}")
    return 0


def load_test_streams(tok) -> Dict[str, np.ndarray]:
    """One token stream per locked author, refusing any text that has changed."""
    if not LOCK.exists():
        sys.exit("no test.lock.json - run the `lock` command")
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    wanted = {rec["id"]: (author, rec["sha256"])
              for author, row in lock["chosen"].items() for rec in row["records"]}
    records: Dict[str, List[Dict]] = {author: [] for author in lock["chosen"]}
    seen = set()
    for name in TEST_SOURCE:
        for record in read_jsonl(PROCESSED / f"{name}.jsonl"):
            if record["id"] in wanted and record["id"] not in seen:
                author, digest = wanted[record["id"]]
                if hashlib.sha256(record["text"].encode("utf-8")).hexdigest() != digest:
                    sys.exit(f"test text changed since it was locked: {record['id']}")
                records[author].append(record)
                seen.add(record["id"])
    if seen != set(wanted):
        sys.exit(f"locked records missing: {sorted(set(wanted) - seen)}")
    return {author: encode_records(tok, rows)[0] for author, rows in records.items()}


# ---------------------------------------------------------------------------
# survey: what the unedited weights show
# ---------------------------------------------------------------------------

def clear_directions(params: Params, basis: np.ndarray, layers: int) -> Params:
    """Stop the model reading or writing a set of directions: the alternative to widening."""
    out = {k: v.copy() for k, v in params.items()}

    def blind(matrix: np.ndarray, directions: np.ndarray) -> np.ndarray:
        return matrix - (matrix @ directions) @ np.linalg.solve(directions.T @ directions, directions.T)

    final = out["ln_f.weight"]
    out["embed.weight"] = blind(out["embed.weight"], final[:, None] * basis)
    out["pos.weight"] = out["pos.weight"] - (out["pos.weight"] @ basis) @ basis.T
    for layer in range(layers):
        block = f"blocks.{layer}"
        w1, w2 = out[f"{block}.ln1.weight"], out[f"{block}.ln2.weight"]
        for part in ("query", "key", "value"):
            name = f"{block}.attn.{part}_proj.weight"
            out[name] = blind(out[name], w1[:, None] * basis)
        name = f"{block}.fc1.weight"
        out[name] = blind(out[name], w2[:, None] * basis)
        for name in (f"{block}.attn.out_proj.weight", f"{block}.fc2.weight"):
            out[name] = out[name] - basis @ (basis.T @ out[name])
        for norm, w in (("ln1", w1), ("ln2", w2)):
            name = f"{block}.{norm}.bias"
            out[name] = out[name] - w * (basis @ (basis.T @ (out[name] / w)))
    return out


def quietest_directions(lab: Lab) -> np.ndarray:
    """Directions ranked by what the stream carries plus what the weights read from them."""
    import mlx.core as mx
    import mlx.nn as nn

    model, params = lab.model, lab.params
    old = LATIN_VII.old_dim
    rng = np.random.default_rng(9)
    chunks = lab.training_chunks(rng, 320)
    covariance = [np.zeros((old, old)) for _ in range(LATIN_VII.layers + 1)]
    count = 0
    for i in range(0, len(chunks), BATCH):
        idx = mx.array(chunks[i: i + BATCH])
        x = model.embed(idx) + model.pos(mx.arange(idx.shape[1]))
        mask = nn.MultiHeadAttention.create_additive_causal_mask(idx.shape[1]).astype(x.dtype)
        for layer, block in enumerate(model.blocks):
            flat = np.array(x).reshape(-1, old).astype(np.float64)
            covariance[layer] += flat.T @ flat
            h = block.ln1(x)
            x = x + block.attn(h, h, h, mask)
            x = x + block.fc2(nn.gelu(block.fc1(block.ln2(x))))
            mx.eval(x)
        flat = np.array(x).reshape(-1, old).astype(np.float64)
        covariance[-1] += flat.T @ flat
        count += flat.shape[0]
    carried = sum(c / count / np.trace(c / count) for c in covariance) / len(covariance)
    read = np.zeros((old, old))
    terms = 0
    for layer in range(LATIN_VII.layers):
        for part, norm in (("attn.query_proj", "ln1"), ("attn.key_proj", "ln1"),
                           ("attn.value_proj", "ln1"), ("fc1", "ln2")):
            matrix = params[f"blocks.{layer}.{part}.weight"] * params[f"blocks.{layer}.{norm}.weight"]
            read += matrix.T @ matrix / np.trace(matrix.T @ matrix)
            terms += 1
    matrix = params["embed.weight"] * params["ln_f.weight"]
    read += matrix.T @ matrix / np.trace(matrix.T @ matrix)
    terms += 1
    _, vectors = np.linalg.eigh(carried + read / terms)
    return vectors


def cmd_survey(args) -> int:
    import mlx.core as mx
    from score import load_model
    from train import evaluate_split

    lab = Lab()
    started = time.time()
    official = math.exp(evaluate_split(lab.model, mx.array(lab.dev), BATCH, CONTEXT))
    print(f"harness check: official protocol perplexity {official:.2f}, "
          f"recorded {lab.run['final']['val_perplexity']:.2f}")

    # Is every held-out author really unseen?
    known = np.unique(rolling_hash(lab.train))
    hits: Dict[str, List[int]] = {}
    for (start, end), author in zip(lab.dev_spans, lab.dev_authors):
        hashes = rolling_hash(lab.dev[start: end])
        row = hits.setdefault(str(author), [0, 0])
        row[0] += int(np.isin(hashes, known).sum())
        row[1] += hashes.size
    leak = {author: 100.0 * h / max(1, n) for author, (h, n) in hits.items()}
    print(f"\n{'held-out author':<28} {'16-token runs verbatim in train %':>34}  (lower is better)")
    for author, value in sorted(leak.items(), key=lambda kv: -kv[1]):
        print(f"{author:<28} {value:>34.2f}")

    # The same windows, with and without the leaked author.
    identity = Rule(1.0, 0.0, 0.0, False)
    every = list(range(0, lab.dev.size - CONTEXT - 1, STRIDE))
    with_leak = perplexity(score_windows(lab.model, lab.dev, every, [identity]))
    without = perplexity(score_windows(lab.model, lab.dev, lab.windows, [identity]))
    print(f"\nperplexity (lower is better), all windows {with_leak:.2f}, without the leaked author {without:.2f}")

    # Can it copy? One protocol for every model, each through its own tokenizer:
    # common means seen 1,000 times in the classical training text.
    repeats = {MODEL: repeat_test(lab.model, lab.tok, lab.counts)}
    best_head = induction_score(lab.model, lab.tok, lab.counts)
    train_text = "\n".join(r["text"] for r in read_jsonl(PROCESSED / "classical.train.jsonl"))
    for name in ("latin-xxv-2", "latin-lii-latinitas"):
        if (CHECKPOINTS / f"{name}.safetensors").exists():
            other, tok, _, _ = load_model(name)
            counts = np.bincount(tok.encode(train_text).ids, minlength=tok.get_vocab_size())
            repeats[name] = repeat_test(other, tok, counts)
            del other
    print("\nrandom string shown three times, bits per token (lower means copying)")
    for name, row in repeats.items():
        print(f"  {name:<24} {row[0]:7.2f} {row[1]:7.2f} {row[2]:7.2f}")
    print(f"best head's attention on the token to copy, LATIN-VII: {best_head:.3f}")

    # Does scaling the heads that lean furthest towards copying help? If an ability
    # were merely hidden, turning up the responsible head would reveal it.
    maps = attention_maps(lab.model, mx.array(repeat_strings(lab.tok, lab.counts)))
    targets = np.arange(50, 150)
    induction = np.array([m[:, :, targets, targets - 49].mean(axis=(0, 2)) for m in maps])
    top_heads = np.dstack(np.unravel_index(np.argsort(-induction, axis=None)[:3], induction.shape))[0]
    sweep_windows = lab.windows[::3]
    sweep_base = perplexity(score_windows(lab.model, lab.dev, sweep_windows, [identity]))
    head_sweep = {}
    for layer, head in top_heads.tolist():
        for gain in (0.5, 1.5, 2.0, 3.0):
            name = f"blocks.{layer}.attn.out_proj.weight"
            scaled = {k: v.copy() if k == name else v for k, v in lab.params.items()}
            scaled[name][:, LATIN_VII.head(head)] *= gain
            value = perplexity(score_windows(build_model(scaled), lab.dev, sweep_windows, [identity]))
            head_sweep[f"{layer}.{head} x{gain}"] = value
    print(f"\nscaling the three most copy-like heads: best {min(head_sweep.values()):.2f}, "
          f"unedited {sweep_base:.2f} (lower is better)", flush=True)

    # Is copying worth more on unseen text than on training text?
    rules = [Rule(1.0, b, 0.0, False) for b in (0.0, 0.25, 0.5, 0.75, 1.0)]
    sample = np.random.default_rng(5).integers(0, lab.train.size - CONTEXT - 1, 640).tolist()
    on_train = score_windows(lab.model, lab.train, sample, rules).mean(0)
    on_dev = score_windows(lab.model, lab.dev, lab.windows[::2], rules).mean(0)
    worth = {"train": float(on_train[0] - on_train.min()), "unseen": float(on_dev[0] - on_dev.min())}
    print(f"\nbest copy bonus is worth, in nats per token (higher means more to gain): "
          f"train {worth['train']:.4f}, unseen {worth['unseen']:.4f}")

    # Is there room inside the trained model?
    vectors = quietest_directions(lab)
    windows = lab.windows[::3]
    base = perplexity(score_windows(lab.model, lab.dev, windows, [identity]))
    room = {}
    for k in (16, 36, 108):
        cleared = build_model(clear_directions(lab.params, vectors[:, :k], LATIN_VII.layers))
        room[str(k)] = perplexity(score_windows(cleared, lab.dev, windows, [identity]))
        print(f"  clear {k:>3} quietest directions: perplexity {room[str(k)]:7.2f}, from {base:.2f} (lower is better)", flush=True)

    widened = build_model(widen(lab.params, LATIN_VII))
    widen_cost = perplexity(score_windows(widened, lab.dev, windows, [identity]))
    print(f"  widen to {LATIN_VII.new_dim} dimensions, all new connections zero: perplexity {widen_cost:.2f}")

    write_report("survey", {
        "official_perplexity": official,
        "recorded_perplexity": lab.run["final"]["val_perplexity"],
        "leak_percent_by_author": leak,
        "perplexity_all_windows": with_leak, "perplexity_without_leak": without,
        "repeat_test_bits": repeats, "best_head_induction": best_head,
        "head_scaling": {"unedited": sweep_base, "best": min(head_sweep.values()), "sweep": head_sweep},
        "copy_worth_nats": worth,
        "room": {"base": base, "cleared": room, "widened": widen_cost},
    })
    print(f"[{time.time() - started:.0f}s]")
    return 0


# ---------------------------------------------------------------------------
# dev: tune on the development authors, then freeze
# ---------------------------------------------------------------------------

def perfect_silence_score(lab: Lab, params: Params, windows: Sequence[int]) -> np.ndarray:
    """The first attempt, with its copy heads forced silent wherever nothing matches.

    Measures how much of the first attempt's shortfall was failing to stay quiet.
    It turns out to be a small part.
    """
    import mlx.core as mx
    import mlx.nn as nn

    model = lab.built(params)
    shape = LATIN_VII
    rows = np.zeros((len(windows), len(TEMPERATURES)))
    for i in range(0, len(windows), BATCH):
        chunk = np.stack([lab.dev[s: s + CONTEXT + 1] for s in windows[i: i + BATCH]]).astype(np.int32)
        idx = chunk[:, :-1]
        b_, length = idx.shape
        inputs = mx.array(idx)
        x = model.embed(inputs) + model.pos(mx.arange(length))
        mask = nn.MultiHeadAttention.create_additive_causal_mask(length).astype(x.dtype)
        match = np.zeros((b_, length, length), dtype=bool)
        match[:, :, 1:] = idx[:, :, None] == idx[:, None, :-1]
        match &= np.tril(np.ones((length, length), dtype=bool))[None]
        has_match = match.any(-1)
        for layer, block in enumerate(model.blocks):
            h = block.ln1(x)
            if layer < shape.last:
                x = x + block.attn(h, h, h, mask)
            else:
                a = block.attn
                split = lambda v: v.reshape(b_, length, a.num_heads, -1).transpose(0, 2, 1, 3)
                q, k, v = split(a.query_proj(h)), split(a.key_proj(h)), split(a.value_proj(h))
                p = mx.softmax((q * math.sqrt(1 / q.shape[-1])) @ k.transpose(0, 1, 3, 2) + mask, -1)
                gate = np.ones((b_, a.num_heads, length, 1), dtype=np.float32)
                gate[:, shape.old_heads, :, 0] = has_match
                gate[:, shape.old_heads + 1, :, 0] = has_match
                out = ((p @ v) * mx.array(gate)).transpose(0, 2, 1, 3).reshape(b_, length, -1)
                x = x + a.out_proj(out)
            x = x + block.fc2(nn.gelu(block.fc1(block.ln2(x))))
        logits = model.embed.as_linear(model.ln_f(x))[:, FIRST_SCORED:].astype(mx.float32)
        target = mx.array(chunk[:, FIRST_SCORED + 1:])[..., None]
        for t, temperature in enumerate(TEMPERATURES):
            y = logits / temperature
            lp = mx.take_along_axis(y, target, -1)[..., 0] - mx.logsumexp(y, -1)
            rows[i: i + chunk.shape[0], t] = -np.array(lp).mean(1)
    return rows


def cmd_dev(args) -> int:
    import mlx.core as mx
    from train import evaluate_split

    lab = Lab()
    started = time.time()
    half = lab.windows[::2]
    half_authors = lab.window_authors[::2]
    in_a = np.isin(lab.window_authors, FOLD_A)
    temps = temperature_rules()

    def elapsed() -> str:
        return f"[{time.time() - started:.0f}s]"

    # The baseline, and temperature on its own.
    plain = score_windows(lab.model, lab.dev, lab.windows, temps)
    unedited = plain[:, 0]
    temp_scores, temp_picks = crossfit(plain, lab.window_authors)
    print(f"unedited {perplexity(unedited):.2f}; temperature alone, cross-fit {perplexity(temp_scores):.2f}, "
          f"T {TEMPERATURES[temp_picks[0]]}/{TEMPERATURES[temp_picks[1]]} {elapsed()}", flush=True)

    # The first attempt.
    first_table: Dict[Tuple[float, float], np.ndarray] = {}
    for boost in FIRST_ATTEMPT_GRID["boost"]:
        rows = score_windows(lab.built(lab.first_attempt(boost)), lab.dev, half, temps)
        for t, temperature in enumerate(TEMPERATURES):
            first_table[(boost, temperature)] = rows[:, t]
        print(f"first attempt, boost {boost}: "
              + " ".join(f"T{t}:{perplexity(rows[:, i]):.2f}" for i, t in enumerate(TEMPERATURES))
              + f" {elapsed()}", flush=True)

    def pick_on(table: Dict, authors: np.ndarray, fold: Sequence[str]):
        mask = np.isin(authors, fold)
        return min(table, key=lambda k: float(table[k][mask].mean()))

    first_a = pick_on(first_table, half_authors, FOLD_B)
    first_b = pick_on(first_table, half_authors, FOLD_A)
    first_all = pick_on(first_table, half_authors, FOLD_A + FOLD_B)

    def full_scores(build: Callable[[Tuple], Params], pick_a: Tuple, pick_b: Tuple) -> np.ndarray:
        """Each fold scored on every window, with the setting chosen on the other fold."""
        out = np.zeros(len(lab.windows))
        cache: Dict[Tuple, np.ndarray] = {}
        for pick, mask in ((pick_a, in_a), (pick_b, ~in_a)):
            design = pick[:-1]
            if design not in cache:
                cache[design] = score_windows(lab.built(build(design)), lab.dev, lab.windows, temps)
            out[mask] = cache[design][mask, TEMPERATURES.index(pick[-1])]
        return out

    first_scores = full_scores(lambda d: lab.first_attempt(d[0]), first_a, first_b)
    print(f"first attempt, cross-fit {perplexity(first_scores):.2f}, settings {first_a} {first_b} {elapsed()}", flush=True)

    # Was failing to stay silent what held it back?
    boost, temperature = first_all
    params = lab.first_attempt(boost)
    silence = perfect_silence_score(lab, params, half)
    as_built = first_table[first_all]
    silent_at = float(np.exp(silence[:, TEMPERATURES.index(temperature)].mean()))
    print(f"first attempt on half the windows {perplexity(as_built):.2f}; "
          f"with perfect silence where nothing matches {silent_at:.2f} {elapsed()}", flush=True)
    first_repeat = repeat_test(lab.built(params), lab.tok, lab.counts)

    # The parallel circuit.
    prepared, scales = lab.parallel_prepared()
    idle = lab.built(write_parallel(prepared, scales, LATIN_VII, 0.0, 12.0))
    sample = mx.array(lab.dev[1000:1512].astype(np.int32))[None]
    drift = mx.abs(idle(sample) - lab.model(sample))
    idle_cost = perplexity(score_windows(idle, lab.dev, half, [temps[0]]))
    print(f"parallel circuit installed but with boost 0: perplexity {idle_cost:.2f}, "
          f"mean logit drift {drift.mean().item():.4f} {elapsed()}", flush=True)

    parallel_table: Dict[Tuple[float, float, float], np.ndarray] = {}
    for sharpness in PARALLEL_GRID["sharpness"]:
        for boost in PARALLEL_GRID["boost"]:
            model = lab.built(write_parallel(prepared, scales, LATIN_VII, boost, sharpness))
            rows = score_windows(model, lab.dev, half, temps)
            for t, temperature in enumerate(TEMPERATURES):
                parallel_table[(sharpness, boost, temperature)] = rows[:, t]
            print(f"parallel, sharpness {sharpness:>4} boost {boost:>4}: "
                  + " ".join(f"T{t}:{perplexity(rows[:, i]):.2f}" for i, t in enumerate(TEMPERATURES))
                  + f" {elapsed()}", flush=True)
    parallel_a = pick_on(parallel_table, half_authors, FOLD_B)
    parallel_b = pick_on(parallel_table, half_authors, FOLD_A)
    parallel_all = pick_on(parallel_table, half_authors, FOLD_A + FOLD_B)
    parallel_scores = full_scores(
        lambda d: write_parallel(prepared, scales, LATIN_VII, d[1], d[0]), parallel_a, parallel_b)
    print(f"parallel, cross-fit {perplexity(parallel_scores):.2f}, settings {parallel_a} {parallel_b} {elapsed()}", flush=True)

    # The rule gets a tuning grid as free as the circuit's. Its copy-only form is the
    # version an earlier comparison used, and is kept for reference.
    rules = rule_grid()
    rule_table = score_windows(lab.model, lab.dev, lab.windows, rules)
    print(f"rule grid: {len(rules)} settings {elapsed()}", flush=True)
    rule_scores, rule_picks = crossfit(rule_table, lab.window_authors)
    copy_only = [i for i, r in enumerate(rules) if r.seen == 0.0 and not r.normalised]
    copy_scores, _ = crossfit(rule_table[:, copy_only], lab.window_authors)
    rule_all = int(rule_table.mean(0).argmin())
    print(f"rule, copy bonus only, cross-fit {perplexity(copy_scores):.2f}; "
          f"copy and seen bonuses, cross-fit {perplexity(rule_scores):.2f}; "
          f"settings {rules[rule_picks[0]]} {rules[rule_picks[1]]} {elapsed()}", flush=True)

    # What gets frozen for the test run: best on all development authors.
    temperature_all = TEMPERATURES[int(plain.mean(0).argmin())]
    frozen = {
        "temperature": temperature_all,
        "first_attempt": {"boost": first_all[0], "temperature": first_all[1]},
        "parallel": {"sharpness": parallel_all[0], "boost": parallel_all[1], "temperature": parallel_all[2]},
        "rule": rules[rule_all]._asdict(),
    }
    print(f"\nfrozen for the test run: {json.dumps(frozen)}")

    keep = np.isin(lab.window_authors, FOLD_A + FOLD_B)
    versions = {"temperature": temp_scores, "first_attempt": first_scores,
                "parallel": parallel_scores, "rule": rule_scores, "rule_copy_only": copy_scores}
    base = unedited[keep]
    authors = lab.window_authors[keep]
    summary = {name: {"perplexity": perplexity(scores),
                      "against_unedited": stratified_change(scores, base, authors),
                      "by_author": per_author(scores, base, authors),
                      "leave_one_out": leave_one_out(scores, base, authors)}
               for name, scores in versions.items()}
    against_temperature = {name: stratified_change(versions[name], temp_scores, authors)
                           for name in ("first_attempt", "parallel", "rule")}

    print(f"\n{'version':<20} {'perplexity':>10}  change (lower is better)")
    print(f"{'unedited':<20} {perplexity(base):>10.2f}")
    for name, row in summary.items():
        change = row["against_unedited"]
        print(f"{name:<20} {row['perplexity']:>10.2f}  {change['percent']:+.1f}% "
              f"[{change['low']:+.1f}, {change['high']:+.1f}]")

    official = math.exp(evaluate_split(lab.model, mx.array(lab.dev), BATCH, CONTEXT))
    final = with_temperature(write_parallel(prepared, scales, LATIN_VII, parallel_all[1], parallel_all[0]),
                             parallel_all[2])
    official_written = math.exp(evaluate_split(lab.built(final), mx.array(lab.dev), BATCH, CONTEXT))

    write_report("dev", {
        "windows": len(lab.windows),
        "unedited_perplexity": perplexity(base),
        "versions": summary, "against_temperature": against_temperature,
        "first_attempt_silence": {"as_built": perplexity(as_built), "perfect_silence": silent_at,
                                  "repeat_test_bits": first_repeat},
        "parallel_idle": {"perplexity_half_windows": idle_cost, "unedited_half_windows": perplexity(plain[::2, 0]),
                          "mean_logit_drift": drift.mean().item()},
        "parallel_grid_half_windows": {f"{k[0]},{k[1]},{k[2]}": perplexity(v) for k, v in parallel_table.items()},
        "settings_crossfit": {"first_attempt": [first_a, first_b], "parallel": [parallel_a, parallel_b],
                              "rule": [rules[rule_picks[0]]._asdict(), rules[rule_picks[1]]._asdict()],
                              "temperature": [TEMPERATURES[temp_picks[0]], TEMPERATURES[temp_picks[1]]]},
        "official_protocol_including_leak": {"unedited": official, "parallel": official_written},
        "scales": scales,
        "frozen": frozen,
    })
    return 0


# ---------------------------------------------------------------------------
# build: the edited weights as a file
# ---------------------------------------------------------------------------

def frozen_parallel(lab: Lab, frozen: Dict, temperature: bool = True) -> Params:
    prepared, scales = lab.parallel_prepared()
    settings = frozen["parallel"]
    written = write_parallel(prepared, scales, LATIN_VII, settings["boost"], settings["sharpness"])
    return with_temperature(written, settings["temperature"]) if temperature else written


def writing_parallel(lab: Lab, frozen: Dict) -> Params:
    """The same circuit at a boost that can still write. Sharpness and temperature as frozen."""
    prepared, scales = lab.parallel_prepared()
    settings = frozen["parallel"]
    written = write_parallel(prepared, scales, LATIN_VII, WRITING_BOOST, settings["sharpness"])
    return with_temperature(written, settings["temperature"])


def frozen_first_attempt(lab: Lab, frozen: Dict) -> Params:
    settings = frozen["first_attempt"]
    return with_temperature(lab.first_attempt(settings["boost"]), settings["temperature"])


def cmd_build(args) -> int:
    import mlx.core as mx
    from train import GPT, evaluate_split

    lab = Lab()
    frozen = read_report("dev")["frozen"]
    if args.writing:
        # The boost that can still write. No report: `effects` and `test` measure it.
        params = writing_parallel(lab, frozen)
        mx.save_safetensors(str(WRITTEN_FOR_WRITING), {k: mx.array(v) for k, v in params.items()})
        check = GPT(LATIN_VII.vocab, LATIN_VII.new_dim, LATIN_VII.layers, LATIN_VII.new_heads, CONTEXT)
        check.load_weights(str(WRITTEN_FOR_WRITING))
        print(f"wrote {WRITTEN_FOR_WRITING.relative_to(ROOT)}, sha256 {sha256_file(WRITTEN_FOR_WRITING)}")
        verify_original()
        return 0
    params = frozen_parallel(lab, frozen)
    mx.save_safetensors(str(WRITTEN), {k: mx.array(v) for k, v in params.items()})

    # Prove the file stands alone: the unmodified class, reading only that file.
    model = GPT(LATIN_VII.vocab, LATIN_VII.new_dim, LATIN_VII.layers, LATIN_VII.new_heads, CONTEXT)
    model.load_weights(str(WRITTEN))
    model.eval()
    mx.eval(model.parameters())

    widened = widen(lab.params, LATIN_VII)
    written_entries = sum(int((params[k] != widened[k]).sum()) for k in params)
    legacy_changed = 0
    old = LATIN_VII.old_dim
    for name, value in params.items():
        if name.startswith("ln_f"):
            continue
        before = widened[name]
        if value.ndim == 1:
            legacy_changed += int((value[:old] != before[:old]).sum())
        elif name in ("embed.weight", "pos.weight"):
            legacy_changed += int((value[:, :old] != before[:, :old]).sum())
        elif ".fc1." in name:
            legacy_changed += int((value[:, :old] != before[:, :old]).sum())
        elif ".fc2." in name:
            legacy_changed += int((value[:old] != before[:old]).sum())
        else:
            legacy_changed += int((value[:old, :old] != before[:old, :old]).sum())

    report = {
        "file": str(WRITTEN.relative_to(ROOT)), "sha256": sha256_file(WRITTEN),
        "bytes": WRITTEN.stat().st_size,
        "parameters": int(sum(v.size for v in params.values())),
        "nonzero_parameters": int(sum((v != 0).sum() for v in params.values())),
        "original_parameters": int(sum(v.size for v in lab.params.values())),
        "entries_written_after_widening": written_entries,
        "old_entries_changed_excluding_temperature": legacy_changed,
        "official_protocol_including_leak": math.exp(evaluate_split(model, mx.array(lab.dev), BATCH, CONTEXT)),
        "repeat_test_bits": repeat_test(model, lab.tok, lab.counts),
        # Temperature alone lowers every pass, so compare circuits without it.
        "repeat_test_bits_before_temperature": repeat_test(
            build_model(frozen_parallel(lab, frozen, temperature=False)), lab.tok, lab.counts),
        "induction_score": induction_score(model, lab.tok, lab.counts, (LATIN_VII.last, LATIN_VII.old_heads)),
    }
    print(json.dumps(report, indent=2))
    write_report("build", report)
    return 0


# ---------------------------------------------------------------------------
# effects: what else changed?
# ---------------------------------------------------------------------------

class RuleModel:
    """LATIN-VII with the copy rule on its logits, callable like a model.

    Causal, like the model: a position's bonus depends only on tokens at or before it.
    So the demos' right-padding stays safe.
    """

    def __init__(self, model, rule: Rule, vocab: int):
        self.model, self.rule, self.vocab = model, rule, vocab

    def __call__(self, idx):
        import mlx.core as mx

        logits = self.model(idx).astype(mx.float32) / self.rule.temperature
        copied, normalised, seen = rule_tables(np.array(idx), 0, self.vocab)
        bonus = self.rule.copy * (normalised if self.rule.normalised else copied) + self.rule.seen * seen
        return logits + mx.array(bonus)


def generate_batch(call: Callable, tok, count: int, length: int, heat: float,
                   top_k: int, seed: int) -> List[str]:
    """Sample from the start of a document, the way src/sample.py does."""
    import mlx.core as mx

    eos, tag = tok.token_to_id("<|endoftext|>"), tok.token_to_id("<CLASSICAL>")
    ids = np.tile(np.array([[eos, tag]], dtype=np.int32), (count, 1))
    key = mx.random.key(seed)
    for _ in range(length):
        x = call(ids[:, -CONTEXT:]).astype(mx.float32) / heat
        if top_k:
            kth = mx.sort(x, -1)[:, -top_k][:, None]
            x = mx.where(x < kth, mx.full(x.shape, -1e9), x)
        key, use = mx.random.split(key)
        ids = np.hstack([ids, np.array(mx.random.categorical(x, key=use))[:, None].astype(np.int32)])
    return [tok.decode(row[2:].tolist()) for row in ids]


def last_position(model) -> Callable:
    import mlx.core as mx
    return lambda ids: model(mx.array(ids))[:, -1]


def last_position_rule(model, rule: Rule, vocab: int) -> Callable:
    import mlx.core as mx

    def call(ids: np.ndarray):
        logits = model(mx.array(ids))[:, -1].astype(mx.float32) / rule.temperature
        copied, normalised, seen = rule_tables(ids, ids.shape[1] - 1, vocab)
        bonus = rule.copy * (normalised if rule.normalised else copied) + rule.seen * seen
        return logits + mx.array(bonus[:, 0])

    return call


def grammar_checks(model_like, lab: Lab, name: str) -> Dict:
    """The project's own grammar instruments, unchanged."""
    import paria
    from _common import Loaded, score_readings

    loaded = Loaded(name, model_like, lab.tok, lab.cfg, lab.run)
    judged = [i for i, p in enumerate(paria.SUITE) if p.expected == "a"]
    margins = paria.run_suite(loaded, paria.SUITE, None)
    trials = paria.draw_trials("corpus-b", 200, 11, 12, min_len=4)
    attested = paria.attested_words("corpus-b")
    rng = random.Random(11)
    variants = [paria.perturb(t["left"].split(), t["answer"], t["right"].split(), attested, rng)
                for t in trials]
    kinds = ("swap", "ending", "shuffle")
    wins: Dict[str, List[bool]] = {k: [] for k in kinds}
    for variant in variants:
        texts = [variant["original"]] + [variant[k] for k in kinds if variant[k]]
        rows = score_readings(loaded, "", texts, "", None)
        j = 1
        for kind in kinds:
            if variant[kind]:
                wins[kind].append(rows[0]["logprob"] > rows[j]["logprob"])
                j += 1
    return {"suite_right": sum(margins[i] > 0 for i in judged), "suite_judged": len(judged),
            "suite_median_margin_bits": statistics.median(abs(margins[i]) for i in judged),
            "suite_margins": [margins[i] for i in judged],
            "benchmark": {k: {"n": len(v), "percent_true_text_preferred": 100.0 * sum(v) / len(v)}
                          for k, v in wins.items()}}


def cmd_effects(args) -> int:
    from evaluate import build_haystack, memorisation

    lab = Lab()
    started = time.time()
    frozen = read_report("dev")["frozen"]
    tok = lab.tok
    train_records = read_jsonl(PROCESSED / "classical.train.jsonl")
    vocabulary = set(w for r in train_records for w in re.findall(r"[a-zA-Z]+", r["text"].lower()))

    T = frozen["temperature"]
    temperature_model = build_model(with_temperature(lab.params, T))
    parallel = build_model(frozen_parallel(lab, frozen))
    first = build_model(frozen_first_attempt(lab, frozen))
    writing = build_model(writing_parallel(lab, frozen))
    rule = Rule(**frozen["rule"])
    rule_model = RuleModel(lab.model, rule, LATIN_VII.vocab)
    t_parallel = frozen["parallel"]["temperature"]
    t_first = frozen["first_attempt"]["temperature"]

    # The real text generated samples should look like. Development authors only.
    rng = random.Random(4)
    real_records = [r for r in lab.dev_records if r.get("author") != LEAKED_AUTHOR]
    real = []
    for _ in range(200):
        words = rng.choice(real_records)["text"].split()
        i = rng.randrange(max(1, len(words) - 90))
        real.append(" ".join(words[i: i + 90]))

    samples = 200
    length = 180
    settings = {"sampler_default": (0.8, 40), "sampler_plain": (1.0, 0)}
    generated: Dict[str, Dict] = {}
    report_real = health_summary(generated_text_health(real, vocabulary))
    for label, (heat, top_k) in settings.items():
        # Each version's logits already carry its own temperature, so its sampler
        # runs at heat/T. Every version therefore sees the old logits at the same heat.
        calls = {
            "unedited": (last_position(lab.model), heat),
            "parallel": (last_position(parallel), heat / t_parallel),
            "first_attempt": (last_position(first), heat / t_first),
            "rule": (last_position_rule(lab.model, rule, LATIN_VII.vocab), heat / rule.temperature),
        }
        generated[label] = {}
        for name, (call, effective) in calls.items():
            texts = generate_batch(call, tok, samples, length, effective, top_k, seed=3)
            generated[label][name] = health_summary(generated_text_health(texts, vocabulary))
            row = generated[label][name]
            print(f"{label:<16} {name:<14} invented {row['invented']:5.2f}% "
                  f"[{row['invented_low']:.2f},{row['invented_high']:.2f}] "
                  f"doubled {row['doubled']:.2f}% repeated-trigram {row['repeated_trigrams']:.2f}% "
                  f"distinct {row['distinct']:.1f}% [{time.time() - started:.0f}s]", flush=True)
    print(f"{'real unseen text':<31} invented {report_real['invented']:5.2f}% doubled {report_real['doubled']:.2f}% "
          f"repeated-trigram {report_real['repeated_trigrams']:.2f}% distinct {report_real['distinct']:.1f}%", flush=True)

    # Copying feeds itself when a model samples: a repeated word makes repeating it
    # likelier still. How much boost can generation take, and what does scoring lose?
    prepared, scales = lab.parallel_prepared()
    settings_parallel = frozen["parallel"]
    tradeoff = {}
    for boost in BOOST_TRADEOFF:
        written = write_parallel(prepared, scales, LATIN_VII, boost, settings_parallel["sharpness"])
        model = build_model(with_temperature(written, t_parallel))
        texts = generate_batch(last_position(model), tok, samples, length, 0.8 / t_parallel, 40, seed=3)
        row = health_summary(generated_text_health(texts, vocabulary))
        row["perplexity_half_windows"] = perplexity(score_windows(
            model, lab.dev, lab.windows[::2], [Rule(1.0, 0.0, 0.0, False)]))
        tradeoff[str(boost)] = row
        print(f"boost {boost:>4}: perplexity {row['perplexity_half_windows']:.2f} doubled {row['doubled']:.2f}% "
              f"repeated-trigram {row['repeated_trigrams']:.2f}% distinct {row['distinct']:.1f}% "
              f"invented {row['invented']:.2f}% [{time.time() - started:.0f}s]", flush=True)

    grammar = {}
    for name, model_like in (("unedited", lab.model), ("temperature", temperature_model),
                             ("first_attempt", first), ("parallel", parallel),
                             ("parallel_writing", writing), ("rule", rule_model)):
        grammar[name] = grammar_checks(model_like, lab, name)
        row = grammar[name]
        print(f"grammar {name:<14} suite {row['suite_right']}/{row['suite_judged']} "
              f"median margin {row['suite_median_margin_bits']:.2f} bits; benchmark "
              + " ".join(f"{k} {v['percent_true_text_preferred']:.1f}%" for k, v in row["benchmark"].items())
              + f" [{time.time() - started:.0f}s]", flush=True)

    haystack = build_haystack(train_records)
    recitation = {}
    for name, call, effective in (("unedited", last_position(lab.model), 0.8),
                                  ("parallel", last_position(parallel), 0.8 / t_parallel),
                                  ("parallel_writing", last_position(writing), 0.8 / t_parallel),
                                  ("rule", last_position_rule(lab.model, rule, LATIN_VII.vocab), 0.8 / rule.temperature)):
        text = " ".join(generate_batch(call, tok, 40, 240, effective, 40, seed=3))
        recitation[name] = memorisation(text, haystack)
        print(f"recitation {name:<14} {recitation[name]['memorised']}/{recitation[name]['windows']} "
              f"12-word windows verbatim, longest {recitation[name]['longest_verbatim_words']} "
              f"[{time.time() - started:.0f}s]", flush=True)

    example = {name: generate_batch(call, tok, 1, 120, effective, 40, seed=5)[0]
               for name, call, effective in (("unedited", last_position(lab.model), 0.8),
                                             ("parallel", last_position(parallel), 0.8 / t_parallel),
                                             ("parallel_writing", last_position(writing), 0.8 / t_parallel))}
    write_report("effects", {"generated": generated, "real_text": report_real,
                             "samples": samples, "length_tokens": length, "boost_tradeoff": tradeoff,
                             "grammar": grammar, "recitation": recitation, "example_text": example})
    return 0


# ---------------------------------------------------------------------------
# test: the run that gets quoted
# ---------------------------------------------------------------------------

def agrees(a, b, tolerance: float = 1e-4) -> bool:
    """Equal, allowing for the last digits of floats to move between MLX versions."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(agrees(a[k], b[k], tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(agrees(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)
    return a == b


def cmd_test(args) -> int:
    lab = Lab()
    started = time.time()
    dev = read_report("dev")
    frozen = dev["frozen"]
    streams = load_test_streams(lab.tok)
    print(f"locked authors: {', '.join(streams)}")
    print(f"frozen settings: {json.dumps(frozen)}", flush=True)

    starts: List[Tuple[str, int]] = [(a, s) for a, stream in streams.items()
                                     for s in range(0, stream.size - CONTEXT - 1, STRIDE)]
    authors = np.array([a for a, _ in starts])

    def over(model, rules: Sequence[Rule]) -> np.ndarray:
        out = np.zeros((len(starts), len(rules)))
        for author, stream in streams.items():
            mask = authors == author
            out[mask] = score_windows(model, stream, [s for a, s in starts if a == author], rules)
        return out

    plain = over(lab.model, [Rule(1.0, 0.0, 0.0, False), Rule(frozen["temperature"], 0.0, 0.0, False)])
    unedited, temperature = plain[:, 0], plain[:, 1]
    print(f"unedited {perplexity(unedited):.2f}, temperature {perplexity(temperature):.2f} "
          f"[{time.time() - started:.0f}s]", flush=True)
    identity = Rule(1.0, 0.0, 0.0, False)
    parallel = over(build_model(frozen_parallel(lab, frozen)), [identity])[:, 0]
    writing = over(build_model(writing_parallel(lab, frozen)), [identity])[:, 0]
    first = over(build_model(frozen_first_attempt(lab, frozen)), [identity])[:, 0]
    rule = over(lab.model, [Rule(**frozen["rule"])])[:, 0]
    print(f"parallel {perplexity(parallel):.2f}, at the writing boost {perplexity(writing):.2f}, "
          f"first attempt {perplexity(first):.2f}, rule {perplexity(rule):.2f} "
          f"[{time.time() - started:.0f}s]", flush=True)

    versions = {"temperature": temperature, "first_attempt": first, "parallel": parallel,
                "parallel_writing": writing, "rule": rule}
    summary = {name: {"perplexity": perplexity(scores),
                      "against_unedited": stratified_change(scores, unedited, authors),
                      "by_author": per_author(scores, unedited, authors),
                      "leave_one_out": leave_one_out(scores, unedited, authors)}
               for name, scores in versions.items()}
    against_temperature = {n: stratified_change(versions[n], temperature, authors)
                           for n in ("first_attempt", "parallel", "parallel_writing", "rule")}
    authors_beating_temperature = {
        n: int(sum(versions[n][authors == a].mean() < temperature[authors == a].mean() for a in streams))
        for n in ("first_attempt", "parallel", "parallel_writing", "rule")}
    parallel_vs_first = stratified_change(parallel, first, authors)
    parallel_vs_rule = stratified_change(parallel, rule, authors)
    verdict = {
        "parallel_beats_temperature": bool(against_temperature["parallel"]["high"] < 0
                                           and authors_beating_temperature["parallel"] >= 4),
        "writing_boost_beats_temperature": bool(against_temperature["parallel_writing"]["high"] < 0
                                                and authors_beating_temperature["parallel_writing"] >= 4),
        "parallel_beats_first_attempt": bool(parallel_vs_first["high"] < 0),
        "parallel_level_with_rule": bool(parallel_vs_rule["low"] <= 0.5 and parallel_vs_rule["high"] >= -0.5),
    }

    print(f"\n{'version':<16} {'perplexity':>10}  change from unedited (lower is better)")
    print(f"{'unedited':<16} {perplexity(unedited):>10.2f}")
    for name, row in summary.items():
        c = row["against_unedited"]
        print(f"{name:<16} {row['perplexity']:>10.2f}  {c['percent']:+.1f}% [{c['low']:+.1f}, {c['high']:+.1f}]")
    print(f"\nparallel against temperature: {against_temperature['parallel']}, "
          f"better on {authors_beating_temperature['parallel']} of {len(streams)} authors")
    print(f"parallel against first attempt: {parallel_vs_first}")
    print(f"parallel against rule: {parallel_vs_rule}")
    print(f"verdict: {verdict}")

    payload = {"windows": len(starts), "tokens_scored": len(starts) * STRIDE,
               "authors": sorted(streams), "frozen": frozen, "writing_boost": WRITING_BOOST,
               "unedited_perplexity": perplexity(unedited), "versions": summary,
               "against_temperature": against_temperature,
               "authors_beating_temperature": authors_beating_temperature,
               "parallel_vs_first_attempt": parallel_vs_first, "parallel_vs_rule": parallel_vs_rule,
               "verdict": verdict}
    path = REPORTS / "weightwriting-test.json"
    if path.exists():
        before = json.loads(path.read_text(encoding="utf-8"))
        now = json.loads(json.dumps(payload))
        recorded = {k: before.get(k) for k in payload}
        if recorded == now:
            verdict_text, code = "identical", 0
        elif agrees(recorded, now):
            verdict_text, code = "the same to within 1 part in 10,000", 0
        else:
            verdict_text, code = "DIFFERENT", 1
        print(f"\nrerun of a recorded test: results {verdict_text}; report left as it was")
        return code
    write_report("test", payload)
    return 0


# ---------------------------------------------------------------------------
# tables: the numbers in the README come from the reports
# ---------------------------------------------------------------------------

README = Path(__file__).resolve().parent / "README.md"
DISPLAY = {"Anonymus": "*Rhetorica ad Herennium* (rhetoric)",
           "Frontinus, Sextus Iulius": "Frontinus (stratagems, aqueducts)",
           "Manilius": "Manilius (astrological verse)",
           "Pomponius Mela": "Pomponius Mela (geography)",
           "Tertullianus": "Tertullian (Christian apologetic)",
           "Varro": "Varro (farming)",
           "Catullus, C. Valerius": "Catullus (verse)",
           "Gaius": "Gaius (law)",
           "Horace": "Horace (verse)",
           "Juvenal": "Juvenal (verse)",
           "Persius": "Persius (verse)",
           "Sallust": "Sallust (history)",
           "Vitruvius Pollio": "Vitruvius (architecture)"}
VERSIONS = (("temperature", "Temperature alone", "temperature"),
            ("first_attempt", "First circuit + temperature", "first circuit"),
            ("parallel_writing", "Parallel circuit, boost 1 + temperature", "parallel, boost 1"),
            ("parallel", "Parallel circuit, boost 3 + temperature", "parallel, boost 3"),
            ("rule", "Rule in code + temperature", "rule"))


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]], numeric_from: int = 1) -> str:
    align = ["---" if i < numeric_from else "---:" for i in range(len(header))]
    lines = [header, align] + [list(r) for r in rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def results_table(report: Dict) -> str:
    rows = [["Unedited", f"{report['unedited_perplexity']:.2f}", "–", "–"]]
    for key, label, _ in VERSIONS:
        if key not in report["versions"]:
            continue
        version = report["versions"][key]
        change = version["against_unedited"]
        rows.append([label, f"{version['perplexity']:.2f}", f"{change['percent']:+.1f}%",
                     f"{change['low']:+.1f}% to {change['high']:+.1f}%"])
    return markdown_table(["version", "perplexity ↓", "change from unedited ↓", "95% interval"], rows)


def author_table(report: Dict) -> str:
    any_version = report["versions"]["parallel"]["by_author"]
    order = sorted(any_version, key=lambda a: -any_version[a]["before"])
    present = [v for v in VERSIONS if v[0] in report["versions"]]
    rows = []
    for author in order:
        row = [DISPLAY.get(author, author), f"{any_version[author]['before']:.1f}"]
        for key, _, _ in present:
            row.append(f"{report['versions'][key]['by_author'][author]['after']:.1f}")
        rows.append(row)
    return markdown_table(["author", "unedited ↓"] + [f"{short} ↓" for _, _, short in present], rows)


def repeat_table(survey: Dict, dev: Dict, build: Dict) -> str:
    bits = survey["repeat_test_bits"]
    entries = [("LATIN-VII, unedited", bits[MODEL]),
               ("LATIN-VII, first circuit", dev["first_attempt_silence"]["repeat_test_bits"]),
               ("LATIN-VII, parallel circuit, boost 3", build["repeat_test_bits_before_temperature"])]
    if "latin-xxv-2" in bits:
        entries.append(("LATIN-XXV-2, trained (bigger)", bits["latin-xxv-2"]))
    if "latin-lii-latinitas" in bits:
        entries.append(("LATIN-LII, trained (biggest)", bits["latin-lii-latinitas"]))
    return markdown_table(["model", "1st pass ↓", "2nd pass ↓", "3rd pass ↓"],
                          [[name] + [f"{v:.2f}" for v in row] for name, row in entries])


def leak_table(survey: Dict) -> str:
    rows = sorted(survey["leak_percent_by_author"].items(), key=lambda kv: -kv[1])
    return markdown_table(["held-out author", "16-token runs found verbatim in training, % ↓"],
                          [[a, f"{v:.2f}"] for a, v in rows])


def room_table(survey: Dict) -> str:
    room = survey["room"]
    rows = [["Unedited", f"{room['base']:.2f}"]]
    rows += [[f"Clear the {k} quietest directions", f"{room['cleared'][k]:.2f}"] for k in ("16", "36", "108")]
    rows += [[f"Widen to {LATIN_VII.new_dim} dimensions, all new connections zero", f"{room['widened']:.2f}"]]
    return markdown_table(["making room", "perplexity ↓"], rows)


def grammar_table(effects: Dict) -> str:
    names = (("unedited", "unedited"), ("temperature", "temperature"), ("first_attempt", "first circuit"),
             ("parallel_writing", "parallel, boost 1"), ("parallel", "parallel, boost 3"), ("rule", "rule"))
    grammar = effects["grammar"]
    judged = grammar["unedited"]["suite_judged"]
    rows = [[f"Grammar pairs right, of {judged} ↑"] + [str(grammar[k]["suite_right"]) for k, _ in names],
            ["Median margin, bits ↑"] + [f"{grammar[k]['suite_median_margin_bits']:.2f}" for k, _ in names]]
    labels = {"swap": "Word swapped", "ending": "Ending changed", "shuffle": "Passage shuffled"}
    for kind, label in labels.items():
        n = grammar["unedited"]["benchmark"][kind]["n"]
        rows.append([f"{label}, true text preferred, % (n={n}) ↑"]
                    + [f"{grammar[k]['benchmark'][kind]['percent_true_text_preferred']:.1f}" for k, _ in names])
    return markdown_table(["check"] + [label for _, label in names], rows)


def generation_table(effects: Dict, setting: str = "sampler_default") -> str:
    names = (("unedited", "unedited"), ("first_attempt", "first circuit"),
             ("parallel", "parallel, boost 3"), ("rule", "rule"))
    generated = effects["generated"][setting]
    real = effects["real_text"]
    metrics = (("invented", "Invented words, % ↓"),
               ("doubled", "Same word twice running, % ↓"),
               ("repeated_trigrams", "Repeated three-word runs, % (closer to real is better)"),
               ("distinct", "Distinct words, % (closer to real is better)"))
    rows = []
    for key, label in metrics:
        row = [label, f"{real[key]:.2f}"]
        for name, _ in names:
            m = generated[name]
            row.append(f"{m[key]:.2f} ({m[key + '_low']:.2f}–{m[key + '_high']:.2f})")
        rows.append(row)
    return markdown_table(["measure", "real unseen text"] + [label for _, label in names], rows)


def tradeoff_table(effects: Dict) -> str:
    rows = [[boost, f"{row['perplexity_half_windows']:.2f}", f"{row['doubled']:.2f}",
             f"{row['repeated_trigrams']:.2f}", f"{row['distinct']:.1f}", f"{row['invented']:.2f}"]
            for boost, row in effects["boost_tradeoff"].items()]
    real = effects["real_text"]
    rows.append(["real unseen text", "–", f"{real['doubled']:.2f}", f"{real['repeated_trigrams']:.2f}",
                 f"{real['distinct']:.1f}", f"{real['invented']:.2f}"])
    return markdown_table(["boost, nats", "perplexity ↓", "word doubled, % ↓", "repeated 3-word runs, % ↓",
                           "distinct words, % ↑", "invented words, % ↓"], rows)


def render_tables() -> Dict[str, str]:
    survey, dev, build, effects = (read_report(n) for n in ("survey", "dev", "build", "effects"))
    tables = {"dev-results": results_table(dev), "dev-authors": author_table(dev),
              "repeat": repeat_table(survey, dev, build), "leak": leak_table(survey),
              "room": room_table(survey), "grammar": grammar_table(effects),
              "generation": generation_table(effects),
              "generation-plain": generation_table(effects, "sampler_plain"),
              "boost-tradeoff": tradeoff_table(effects)}
    if (REPORTS / "weightwriting-test.json").exists():
        test = read_report("test")
        tables["test-results"] = results_table(test)
        tables["test-authors"] = author_table(test)
    return tables


def insert_tables(text: str, tables: Dict[str, str]) -> str:
    """Replace what sits between each pair of markers. A marker with no table stays as it is."""
    for name, table in tables.items():
        begin, end = f"<!-- table:{name} -->", f"<!-- /table:{name} -->"
        if begin in text:
            head, rest = text.split(begin, 1)
            _, tail = rest.split(end, 1)
            text = f"{head}{begin}\n{table}\n{end}{tail}"
    return text


def cmd_tables(args) -> int:
    README.write_text(insert_tables(README.read_text(encoding="utf-8"), render_tables()), encoding="utf-8")
    print(f"wrote the tables in {README.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("lock", "survey", "dev", "effects", "build", "test", "tables"))
    ap.add_argument("--writing", action="store_true",
                    help="with build: write the boost that can still sample text, not the best-scoring one")
    args = ap.parse_args()
    return {"lock": cmd_lock, "survey": cmd_survey, "dev": cmd_dev, "effects": cmd_effects,
            "build": cmd_build, "test": cmd_test, "tables": cmd_tables}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
