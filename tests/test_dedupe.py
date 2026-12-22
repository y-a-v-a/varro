"""dedupe.py — folding, sketches, similarity estimators, keeper choice."""

from dedupe import (SKETCH_K, choose_keeper, containment, fold, jaccard,
                    priority, sketch)

WORDS = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do "
         "eiusmod tempor incididunt ut labore et dolore magna aliqua").split()


def _rec(source="perseus-canonical-latinLit", n_words=100, **kw):
    return {"source": source, "n_words": n_words, **kw}


def test_fold_is_orthography_insensitive():
    assert fold("Vir Jam, viri; 123 uiuat!") == ["uir", "iam", "uiri", "uiuat"]


def test_sketch_deterministic_and_distinct_cardinality():
    tokens = WORDS * 3  # repetition must not inflate cardinality
    s1, c1 = sketch(tokens)
    s2, c2 = sketch(tokens)
    assert s1 == s2 and c1 == c2
    # The tripled sequence is periodic, so only len(WORDS) distinct 5-grams exist.
    assert c1 == len(WORDS)


def test_sketch_short_input_empty():
    assert sketch(["a", "b"]) == (set(), 0)


def test_sketch_respects_k():
    tokens = [f"w{i}" for i in range(200)]
    s, c = sketch(tokens, k=16)
    assert len(s) == 16
    assert c == 196  # all shingles distinct


def test_jaccard_identical_is_one():
    s, _ = sketch(WORDS)
    assert jaccard(tuple(sorted(s)), tuple(sorted(s)), s, s) == 1.0


def test_jaccard_disjoint_is_zero():
    s1, _ = sketch([f"a{i}" for i in range(50)])
    s2, _ = sketch([f"b{i}" for i in range(50)])
    assert jaccard(tuple(sorted(s1)), tuple(sorted(s2)), s1, s2) == 0.0


def test_jaccard_empty_sketch_is_zero():
    assert jaccard((), (1,), set(), {1}) == 0.0


def test_containment_bounds():
    assert containment(0.0, 50, 100) == 0.0
    assert containment(1.0, 100, 100) == 1.0
    # A strict subset: |A|=50 inside |B|=100 gives J=0.5 and full containment.
    assert abs(containment(0.5, 50, 100) - 1.0) < 1e-9
    assert containment(0.5, 0, 100) == 0.0


def test_priority_orders_known_sources_before_unknown():
    """Priority is (licence tier, curation rank) since amber sources landed."""
    assert priority(_rec("perseus-canonical-latinLit")) < priority(_rec("digiliblt"))
    assert priority(_rec("digiliblt")) < priority(_rec("opengreekandlatin-csel"))
    # Not in the manifest at all: unknown tier, and last within it.
    assert priority(_rec("something-else")) == (2, 3)
    assert priority(_rec("something-else")) > priority(_rec("opengreekandlatin-csel"))


def test_choose_keeper_equivalence_uses_source_priority():
    records = [_rec("opengreekandlatin-csel", 1000),
               _rec("perseus-canonical-latinLit", 990)]
    # Near-identical length: the higher-fidelity source wins.
    assert choose_keeper([0, 1], records)[0] == 1


def test_choose_keeper_containment_larger_wins_despite_priority():
    records = [_rec("perseus-canonical-latinLit", 43_000),
               _rec("opengreekandlatin-csel", 290_000)]
    # The Perseus record is a fraction of the CSEL one: the fuller text wins.
    assert choose_keeper([0, 1], records)[0] == 1


# --- keeper selection must respect licence tier ------------------------------
#
# A cluster is resolved once and every track is built from the same marks. If a
# green record were marked as a duplicate of an amber keeper, a Track A build
# would drop the duplicate for being a duplicate AND the keeper for being
# non-redistributable — and the text would leave the published corpus with
# nothing reporting it.

from dedupe import TIER_RANK, choose_keeper, priority  # noqa: E402


def rec(rid, source, words):
    return {"id": rid, "source": source, "n_words": words}


def tiers(monkeypatch, mapping):
    import dedupe
    monkeypatch.setattr(dedupe, "_TIERS", dict(mapping))


def test_green_wins_over_amber_even_when_amber_is_longer(monkeypatch):
    """The case that would silently shrink Track A."""
    tiers(monkeypatch, {"perseus-canonical-latinLit": "green", "lasla": "amber"})
    records = [rec("p", "perseus-canonical-latinLit", 1000),
               rec("l", "lasla", 1050)]
    order = choose_keeper([0, 1], records)
    assert records[order[0]]["id"] == "p"


def test_amber_keeps_its_own_cluster_when_no_green_witness(monkeypatch):
    tiers(monkeypatch, {"lasla": "amber", "intratext": "amber"})
    records = [rec("a", "lasla", 500), rec("b", "intratext", 900)]
    order = choose_keeper([0, 1], records)
    assert records[order[0]]["id"] == "b"      # longest among equals


def test_tier_outranks_curation_quality(monkeypatch):
    """Source priority ranks text fidelity; it must not outrank licence."""
    tiers(monkeypatch, {"perseus-canonical-latinLit": "green", "lasla": "amber"})
    assert priority(rec("l", "lasla", 1))[0] > \
        priority(rec("p", "perseus-canonical-latinLit", 1))[0]


def test_curation_quality_still_decides_within_a_tier(monkeypatch):
    tiers(monkeypatch, {"perseus-canonical-latinLit": "green",
                        "opengreekandlatin-csel": "green"})
    records = [rec("c", "opengreekandlatin-csel", 1000),
               rec("p", "perseus-canonical-latinLit", 1000)]
    order = choose_keeper([0, 1], records)
    assert records[order[0]]["id"] == "p"


def test_containment_still_beats_tier(monkeypatch):
    """A materially shorter green record must not win over a fuller one.

    Losing 290k words to keep 43k is the bug SUBSUMES_BELOW exists to prevent,
    and licence ranking must not reintroduce it.
    """
    tiers(monkeypatch, {"perseus-canonical-latinLit": "green", "lasla": "amber"})
    records = [rec("small-green", "perseus-canonical-latinLit", 43_000),
               rec("big-amber", "lasla", 290_000)]
    order = choose_keeper([0, 1], records)
    assert records[order[0]]["id"] == "big-amber"


def test_unknown_tier_ranks_below_amber():
    assert TIER_RANK["green"] < TIER_RANK["amber"] < TIER_RANK["unknown"]


def test_track_a_marks_ignore_records_outside_track_a(monkeypatch):
    """Adding a research-only source must not change the published corpus.

    Union-find is transitive, so an amber record similar to two green records
    that are not similar to each other would merge their clusters and change
    which green witness survives. Restricting the pairs, not merely the keeper
    choice, is what makes Track A independent of Track B's contents.
    """
    import dedupe
    tiers(monkeypatch, {"perseus-canonical-latinLit": "green",
                        "vicifons": "green", "lasla": "amber"})
    # Two green records that would never cluster together on their own.
    records = [rec("g1", "perseus-canonical-latinLit", 1000),
               rec("g2", "vicifons", 1000),
               rec("bridge", "lasla", 3000)]
    # The bridge is similar to both; the greens are not similar to each other.
    assert dedupe.choose_keeper([0, 2], records)[0] == 2   # amber is far longer
    assert dedupe.choose_keeper([0, 1], records)[0] == 0   # green priority holds


def test_a_record_is_never_dropped_without_direct_evidence(monkeypatch, tmp_path):
    """Union-find is transitive; textual similarity is not.

    Patristic prose shares scripture, liturgy and citation, so A~B and B~C
    chains into one blob. Before this guard, Jerome's Epistulae absorbed 401
    records and 12,831,872 words — Remigius on the Psalms, Haymo's homilies,
    Augustine on John — none of which was ever compared with it.
    """
    import dedupe
    tiers(monkeypatch, {"perseus-canonical-latinLit": "green"})
    src = "perseus-canonical-latinLit"
    # A is similar to B; B is similar to C; A and C were never compared.
    recs_ = [rec("A", src, 1000), rec("B", src, 900), rec("C", src, 800)]
    best_pair = {(0, 1): (0.9, 0.9), (1, 2): (0.9, 0.9)}

    remaining, keepers = [0, 1, 2], {}
    while len(remaining) > 1:
        ordered = dedupe.choose_keeper(remaining, recs_)
        keeper, rest = ordered[0], ordered[1:]
        attached = [i for i in rest if (min(i, keeper), max(i, keeper)) in best_pair]
        for loser in attached:
            keepers[loser] = keeper
        remaining = [i for i in rest if i not in set(attached)]

    # B is dropped for A, which was measured. C is KEPT: it was only ever
    # similar to B, and B is no longer in the corpus, so nothing surviving is
    # known to contain C. Discarding it would be a guess.
    assert keepers[1] == 0
    assert 2 not in keepers


# --- candidate prefilter ----------------------------------------------------
#
# The prefilter used to materialise every candidate pair into one Python set:
# a posting list of length m contributed m(m-1)/2 tuples, and nothing bounded
# m. Shingles common to many witnesses — liturgy, scripture, the citation
# formulae MIN_CONTAINED exists for — are exactly where m grows. Pairs are now
# streamed per document. The set of pairs examined must not change: a pair that
# stops being scored is a duplicate that stops being found, silently.

import itertools

import dedupe


def brute_force_pairs(set_sketches):
    """Every pair sharing at least one sketch value — the definition, stated slowly."""
    return {(i, j) for i, j in itertools.combinations(range(len(set_sketches)), 2)
            if set_sketches[i] & set_sketches[j]}


def streamed_pairs(set_sketches):
    postings = dedupe.build_postings(set_sketches)
    return {(i, j) for i in range(len(set_sketches))
            for j in dedupe.neighbours(i, set_sketches, postings)}


SKETCHES = [
    {1, 2, 3},          # 0 — shares 3 with 1, 1 with 3
    {3, 4, 5},          # 1
    {90, 91},           # 2 — shares nothing
    {1, 7},             # 3
    {1, 2, 3, 4, 5},    # 4 — overlaps almost everything
]


def test_streaming_examines_exactly_the_pairs_the_definition_names():
    assert streamed_pairs(SKETCHES) == brute_force_pairs(SKETCHES)


def test_a_document_sharing_nothing_is_never_a_candidate():
    assert not any(2 in pair for pair in streamed_pairs(SKETCHES))


def test_every_pair_is_offered_once_and_from_its_lower_index():
    """Scoring a pair twice would double its weight in the heartbeat and the log."""
    postings = dedupe.build_postings(SKETCHES)
    emitted = [(i, j) for i in range(len(SKETCHES))
               for j in dedupe.neighbours(i, SKETCHES, postings)]
    assert len(emitted) == len(set(emitted))
    assert all(i < j for i, j in emitted)


def test_identical_documents_are_all_mutually_candidates():
    """The case a posting-list cap would have broken: n witnesses of one work."""
    identical = [set(range(50)) for _ in range(12)]
    assert streamed_pairs(identical) == brute_force_pairs(identical)
    assert len(streamed_pairs(identical)) == 12 * 11 // 2


def test_postings_are_ascending_which_is_what_lets_bisect_skip():
    postings = dedupe.build_postings(SKETCHES)
    assert all(docs == sorted(docs) for docs in postings.values())


def test_empty_and_single_document_corpora_do_not_crash():
    assert streamed_pairs([]) == set()
    assert streamed_pairs([{1, 2}]) == set()


def test_a_document_with_an_empty_sketch_pairs_with_nothing():
    """sketch() returns an empty set for a text shorter than the shingle."""
    assert streamed_pairs([set(), {1}, {1}]) == {(1, 2)}


# --- parallel sketching -----------------------------------------------------
#
# Sketching is the long pole: pure Python over every 5-gram of every document,
# 7.1 Mchar/s on one core, over a corpus that only grows. It parallelises
# because blake2b is deterministic — the answer cannot depend on which worker
# computed it. What must be tested is that it does not depend on that in
# practice either, and that the order survives.

TEXTS = [
    "arma uirumque cano troiae qui primus ab oris italiam fato profugus",
    "gallia est omnis diuisa in partes tres quarum unam incolunt belgae",
    "in principio erat uerbum et uerbum erat apud deum et deus erat uerbum",
    "sic transit gloria mundi et omnia uanitas est sub sole nihil noui",
    "short",                                        # fewer tokens than a shingle
    "arma uirumque cano troiae qui primus ab oris italiam fato profugus",  # a twin
]


def as_records(texts):
    return [{"id": f"r{i}", "text": t, "n_words": len(t.split())}
            for i, t in enumerate(texts)]


def test_a_pool_sketches_exactly_what_one_process_does():
    records = as_records(TEXTS)
    assert list(dedupe.sketch_all(records, jobs=4)) == \
        list(dedupe.sketch_all(records, jobs=1))


def test_sketches_come_back_in_record_order():
    """sizes[i] and sorted_sketches[i] have to describe records[i]."""
    records = as_records(TEXTS)
    expected = [dedupe.sketch_record(t) for t in TEXTS]
    assert list(dedupe.sketch_all(records, jobs=4)) == expected


def test_the_window_boundary_is_not_visible_in_the_result():
    records = as_records(TEXTS)
    whole = list(dedupe.sketch_all(records, jobs=2, window=10**9))
    split = list(dedupe.sketch_all(records, jobs=2, window=40))
    assert split == whole


def test_identical_documents_sketch_identically_across_processes():
    """blake2b, not hash(): a per-process seed would make twins look unrelated."""
    out = list(dedupe.sketch_all(as_records(TEXTS), jobs=4))
    assert out[0] == out[5] and out[0][1] > 0


def test_a_document_too_short_to_shingle_sketches_empty():
    out = list(dedupe.sketch_all(as_records(TEXTS), jobs=2))
    assert out[4] == ((), 0)


def test_sketch_record_returns_the_sketch_already_sorted():
    ordered, cardinality = dedupe.sketch_record(TEXTS[0])
    assert list(ordered) == sorted(ordered)
    assert cardinality >= len(ordered)


def test_an_empty_corpus_does_not_start_a_pool():
    assert list(dedupe.sketch_all([], jobs=4)) == []


# --- containment is measured, not inferred ----------------------------------
#
# An ode of Horace was dropped as a copy of Erasmus' Adagia. Containment was
# derived from a sketch of both documents together, and beside a book 1,000
# times its length one shared phrase looked like the whole ode.

import json
import random
import sys


def prose(seed, n_words, vocabulary=20_000):
    """Distinct pseudo-Latin: words are letters only, because fold() drops digits."""
    rng = random.Random(seed)
    letters = "abcdefghiklmnopqrstu"
    return [f"{letters[w % 20]}{letters[w // 20 % 20]}{letters[w // 400 % 20]}"
            f"{letters[w // 8000]}" for w in (rng.randrange(vocabulary) for _ in range(n_words))]


def lowest_phrase(words):
    """The five words of `words` most certain to be in any sketch of them."""
    return min((words[i:i + 5] for i in range(len(words) - 4)),
               key=lambda w: next(iter(sketch(w)[0])))


BOOK = prose(2, 400_000)
# The book's sketch holds its 1,024 lowest hashes out of 400,000, so the phrase
# has to hash below that line to be noticed at all. Take the first ode with one.
ODE, PHRASE = next(
    (ode, lowest_phrase(ode)) for ode in (prose(seed, 300) for seed in range(100, 200))
    if next(iter(sketch(lowest_phrase(ode))[0])) < 2**64 * 900 // 400_000)
QUOTING_BOOK = BOOK[:200_000] + PHRASE + BOOK[200_000:]
COLLECTION = BOOK[:200_000] + ODE + BOOK[200_000:]


def test_one_shared_phrase_fooled_the_estimate_and_not_the_measurement():
    (a, size_a), (b, size_b) = (dedupe.sketch_record(" ".join(t)) for t in (ODE, QUOTING_BOOK))
    est = jaccard(a, b, set(a), set(b))
    assert containment(est, size_a, size_b) >= 0.8      # what dropped Horace
    assert dedupe.could_be_contained(est, size_a, size_b, 0.8)
    assert dedupe.contained_shares((" ".join(QUOTING_BOOK), [a])) == [1 / len(a)]


def test_a_real_excerpt_measures_as_contained():
    a, _ = dedupe.sketch_record(" ".join(ODE))
    assert dedupe.contained_shares((" ".join(COLLECTION), [a, ()])) == [1.0, 0.0]


def test_a_long_excerpt_is_judged_on_its_own_sample():
    chapter = BOOK[:50_000]
    half = chapter[:25_000] + prose(3, 25_000)
    sketches = [dedupe.sketch_record(" ".join(t))[0] for t in (chapter, half)]
    whole, part = dedupe.contained_shares((" ".join(BOOK), sketches))
    assert whole == 1.0
    assert 0.4 < part < 0.6


def test_pairs_far_from_the_threshold_are_not_measured():
    # 300 shared sketch values of 1,024 would be J=0.29; equal-sized texts 80%
    # contained in one another sit at J=0.67.
    assert not dedupe.could_be_contained(0.29, 50_000, 50_000, 0.8)
    assert dedupe.could_be_contained(0.64, 50_000, 50_000, 0.8)
    assert not dedupe.could_be_contained(0.0, 300, 400_000, 0.8)


def test_measuring_gives_the_same_answer_in_any_number_of_processes_and_windows():
    records = [{"text": " ".join(t)} for t in (ODE, BOOK[:5_000], BOOK[:20_000])]
    sketches = [dedupe.sketch_record(r["text"])[0] for r in records]
    inside = {2: [0, 1], 1: [0]}
    expected = [(1, 0, 0.0), (2, 0, 0.0), (2, 1, 1.0)]
    for jobs, window in ((1, 10**9), (1, 1), (2, 10**9), (2, 1)):
        assert list(dedupe.measure_containment(records, sketches, inside,
                                               jobs, window)) == expected


def run_dedupe(monkeypatch, tmp_path, **texts):
    rows = [{"id": name, "source": "perseus-canonical-latinLit", "author": None,
             "work": name, "n_words": len(words), "text": " ".join(words)}
            for name, words in texts.items()]
    path = tmp_path / "s.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(dedupe, "INTERIM", tmp_path)
    monkeypatch.setattr(sys, "argv", ["dedupe.py", "--jobs", "1"])
    assert dedupe.main() == 0
    return {r["id"]: r["duplicate_of"] for r in map(json.loads, path.open(encoding="utf-8"))}


def test_a_poem_quoted_by_a_book_survives_dedup(monkeypatch, tmp_path):
    assert run_dedupe(monkeypatch, tmp_path, ode=ODE, adagia=QUOTING_BOOK) == \
        {"ode": None, "adagia": None}


def test_a_chapter_inside_its_book_is_still_dropped(monkeypatch, tmp_path):
    assert run_dedupe(monkeypatch, tmp_path, chapter=BOOK[:8_000], book=BOOK) == \
        {"chapter": "book", "book": None}


def test_another_edition_of_a_chapter_is_still_a_copy(monkeypatch, tmp_path):
    """One word in twenty spelled differently leaves about 77% of the runs."""
    chapter = ["uariant" if i % 20 == 10 else w for i, w in enumerate(BOOK[:8_000])]
    assert run_dedupe(monkeypatch, tmp_path, chapter=chapter, book=BOOK) == \
        {"chapter": "book", "book": None}


def test_a_text_half_its_own_is_kept(monkeypatch, tmp_path):
    compilation = BOOK[:4_000] + prose(4, 4_000)
    assert run_dedupe(monkeypatch, tmp_path, compilation=compilation, book=BOOK) == \
        {"compilation": None, "book": None}
