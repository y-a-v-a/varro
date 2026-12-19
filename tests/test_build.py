"""build.py — held-out split selection: deterministic, grouped, budgeted."""

import pathlib

from build import choose_validation


def corpus(n_authors=100, works_per_author=1, words=3000, period="CLASSICAL"):
    records = []
    for a in range(n_authors):
        for w in range(works_per_author):
            records.append({
                "id": f"auth{a}/work{w}",
                "author": f"Auctor {a}",
                "period": period,
                "n_words": words,
            })
    return records


def test_split_is_deterministic():
    records = corpus()
    assert choose_validation(records, 0.05) == choose_validation(records, 0.05)


def test_authors_are_never_split_across_train_and_validation():
    records = corpus(n_authors=60, works_per_author=3, words=1000)
    chosen = choose_validation(records, 0.05)
    by_author = {}
    for rec in records:
        by_author.setdefault(rec["author"], []).append(rec["id"])
    for ids in by_author.values():
        held = {i for i in ids if i in chosen}
        assert held in (set(), set(ids)), "author partially held out"


def test_budget_respected():
    records = corpus()
    total = sum(r["n_words"] for r in records)
    chosen = choose_validation(records, 0.05)
    held = sum(r["n_words"] for r in records if r["id"] in chosen)
    assert 0 < held <= total * 0.05


def test_grouping_by_work_holds_out_individual_works():
    records = corpus(n_authors=10, works_per_author=5, words=2500)
    chosen = choose_validation(records, 0.10, group_by="work")
    authors_partial = 0
    by_author = {}
    for rec in records:
        by_author.setdefault(rec["author"], []).append(rec["id"])
    for ids in by_author.values():
        held = {i for i in ids if i in chosen}
        if held and held != set(ids):
            authors_partial += 1
    assert chosen and authors_partial > 0


def test_oversized_groups_are_ineligible():
    records = corpus(n_authors=40, words=3000)
    # One colossal author: must never be chosen, it would blow the budget cap.
    records += [{"id": "livy/0", "author": "Livius", "period": "CLASSICAL",
                 "n_words": 515_000}]
    chosen = choose_validation(records, 0.05)
    assert "livy/0" not in chosen


# --- text provenance --------------------------------------------------------
#
# Not a licence question and not a quality one: whether a later model would be
# learning from an earlier model's output. The corpus already contains
# OCR-derived text (CSEL), so the classes describe what is there, not only what
# might arrive.

from build import PROVENANCE_CLASSES, apportion, drop_order  # noqa: E402


def rec(rid, words, provenance="transcribed"):
    return {"id": rid, "n_words": words, "text_provenance": provenance}


def test_no_caps_is_a_no_op():
    records = [rec("a", 100), rec("b", 50, "ocr")]
    kept, dropped = apportion(records, {}, seed=1)
    assert kept == records and dropped == {}


def test_a_class_under_its_cap_is_untouched():
    records = [rec("a", 900), rec("b", 100, "model-corrected")]
    kept, dropped = apportion(records, {"model-corrected": 0.15}, seed=1)
    assert len(kept) == 2 and not dropped


def test_a_class_over_its_cap_is_reduced_to_it():
    """The guard that keeps a feedback loop from growing quietly."""
    records = [rec("keep", 500)] + [rec(f"m{i}", 100, "model-corrected")
                                    for i in range(5)]
    kept, dropped = apportion(records, {"model-corrected": 0.20}, seed=1)
    held = sum(r["n_words"] for r in kept if r["text_provenance"] == "model-corrected")
    total = sum(r["n_words"] for r in kept)
    assert held / total <= 0.20 + 1e-9
    assert dropped["model-corrected"] > 0


def test_other_classes_are_never_dropped_to_make_room():
    records = [rec("t", 100)] + [rec(f"m{i}", 100, "model-corrected")
                                 for i in range(9)]
    kept, _ = apportion(records, {"model-corrected": 0.10}, seed=1)
    assert any(r["id"] == "t" for r in kept)
    assert all(r["text_provenance"] == "model-corrected"
               for r in records if r["id"] not in {k["id"] for k in kept})


def test_apportioning_is_deterministic():
    records = [rec(f"m{i}", 10 + i, "ocr") for i in range(20)] + [rec("t", 100)]
    first, _ = apportion(records, {"ocr": 0.3}, seed=7)
    second, _ = apportion(records, {"ocr": 0.3}, seed=7)
    assert [r["id"] for r in first] == [r["id"] for r in second]


def test_a_zero_cap_removes_the_class_entirely():
    records = [rec("t", 100), rec("m", 50, "model-corrected")]
    kept, dropped = apportion(records, {"model-corrected": 0.0}, seed=1)
    assert [r["id"] for r in kept] == ["t"]
    assert dropped["model-corrected"] == 50


def test_caps_on_several_classes_apply_together():
    records = ([rec("t", 400)]
               + [rec(f"o{i}", 100, "ocr") for i in range(4)]
               + [rec(f"m{i}", 100, "model-corrected") for i in range(4)])
    kept, dropped = apportion(records, {"ocr": 0.2, "model-corrected": 0.1}, seed=3)
    total = sum(r["n_words"] for r in kept)
    by = {}
    for r in kept:
        by[r["text_provenance"]] = by.get(r["text_provenance"], 0) + r["n_words"]
    assert by.get("ocr", 0) / total <= 0.2 + 1e-9
    assert by.get("model-corrected", 0) / total <= 0.1 + 1e-9


def test_unknown_is_a_class_so_it_can_be_excluded_too():
    """sources.md says the Latin Library's provenance is inconsistent."""
    assert "unknown" in PROVENANCE_CLASSES
    records = [rec("t", 100), rec("u", 60, "unknown")]
    kept, _ = apportion(records, {"unknown": 0.0}, seed=1)
    assert [r["id"] for r in kept] == ["t"]


def test_a_record_with_no_provenance_field_counts_as_unknown():
    """Records written before the field existed must not read as None here
    while reading as "unknown" in the filter and the report — a cap on
    `unknown` matched nothing at all until these agreed."""
    records = [{"id": "old", "n_words": 100},          # no field at all
               {"id": "t", "n_words": 100, "text_provenance": "transcribed"}]
    kept, dropped = apportion(records, {"unknown": 0.0}, seed=1)
    assert [r["id"] for r in kept] == ["t"]
    assert dropped["unknown"] == 100


# --- which records get shed ---------------------------------------------------
#
# The sort is by length, so only ties are actually a choice. A seeded shuffle
# before a stable sort reached nothing else, and the generator was re-seeded
# inside the loop, so it read as randomising the choice while randomising tie
# order at most. The tiebreak is now a hash of the record id under the seed.


def tied(n, words=100, provenance="ocr"):
    return [{"id": f"r{i}", "n_words": words, "text_provenance": provenance}
            for i in range(n)]


def test_shorter_records_are_shed_before_longer_ones():
    """400 ocr words against 1000 clean, capped at 25%: budget is 333, so the
    100-word record goes and the 300-word one stays."""
    records = [{"id": "big", "n_words": 300, "text_provenance": "ocr"},
               {"id": "small", "n_words": 100, "text_provenance": "ocr"},
               {"id": "clean", "n_words": 1000, "text_provenance": "transcribed"}]
    kept, dropped = apportion(records, {"ocr": 0.25}, seed=1)
    assert {r["id"] for r in kept} == {"big", "clean"}
    assert dropped["ocr"] == 100


def test_tie_breaking_does_not_depend_on_the_order_records_were_read():
    """load() walks data/interim in filename order; the cap must not inherit it."""
    records = tied(10) + [{"id": "clean", "n_words": 1000,
                           "text_provenance": "transcribed"}]
    forward, _ = apportion(records, {"ocr": 0.3}, seed=5)
    backward, _ = apportion(list(reversed(records)), {"ocr": 0.3}, seed=5)
    assert {r["id"] for r in forward} == {r["id"] for r in backward}


def test_the_same_seed_sheds_the_same_records():
    records = tied(10) + [{"id": "clean", "n_words": 1000,
                           "text_provenance": "transcribed"}]
    first, _ = apportion(records, {"ocr": 0.3}, seed=5)
    second, _ = apportion(records, {"ocr": 0.3}, seed=5)
    assert [r["id"] for r in first] == [r["id"] for r in second]


def test_a_different_seed_can_shed_different_records():
    """Otherwise the seed is decoration and the tiebreak is really file order."""
    records = tied(20) + [{"id": "clean", "n_words": 1000,
                           "text_provenance": "transcribed"}]
    by_seed = {seed: frozenset(r["id"] for r in apportion(
        records, {"ocr": 0.3}, seed=seed)[0]) for seed in range(6)}
    assert len(set(by_seed.values())) > 1


def test_drop_order_is_length_first_then_the_seeded_hash():
    short = {"id": "z", "n_words": 10}
    long = {"id": "a", "n_words": 11}
    assert drop_order(short, 1) < drop_order(long, 1)


def test_drop_order_is_stable_across_processes():
    """PYTHONHASHSEED must not reach it, or two runs of one build disagree.

    This is why the tiebreak is blake2b and not hash(): Python randomises
    string hashing per process, and a seed that only holds within one run is
    not a seed.
    """
    import subprocess
    import sys as _sys

    import build
    src = str(pathlib.Path(build.__file__).resolve().parent)
    code = (f"import sys; sys.path.insert(0, {src!r}); from build import drop_order; "
            "print(drop_order({'id': 'x', 'n_words': 1}, 7)[1])")
    seen = set()
    for n in (0, 1, 2):
        out = subprocess.run([_sys.executable, "-c", code], capture_output=True,
                             text=True, env={"PYTHONHASHSEED": str(n)})
        assert out.returncode == 0, out.stderr
        seen.add(out.stdout.strip())
    assert len(seen) == 1


# --- leaks that names do not show --------------------------------------------
#
# On the 2026-08-27 build the split was clean by author name and still had 60%
# of its validation words in records partly present in training: Pliny held
# out as an anonymous Wikisource chapter, Pliny trained on as Perseus' Pliny.

import random  # noqa: E402

from build import MAX_VERBATIM, group_key, sampled_runs, verbatim_overlap  # noqa: E402


def latin(seed, words=3000):
    rng = random.Random(seed)
    return " ".join("".join(rng.choices("abcdeilmnorstu", k=6)) for _ in range(words))


def text_rec(rid, text, author=None, **extra):
    return dict({"id": rid, "text": text, "author": author, "period": "CLASSICAL",
                 "n_words": len(text.split())}, **extra)


def test_one_person_under_two_names_is_one_group():
    a = text_rec("p/1", "x", "Julius Caesar", author_canonical="Caesar")
    b = text_rec("t/1", "x", "Caesar", author_canonical="Caesar")
    assert group_key(a) == group_key(b)


def test_anonymous_chapters_of_one_work_are_one_group():
    assert group_key(text_rec("vicifons/De_gubernatione_Dei/II", "x")) == \
        group_key(text_rec("vicifons/De_gubernatione_Dei/III", "x"))
    assert group_key(text_rec("vicifons/Alia", "x")) != \
        group_key(text_rec("vicifons/De_gubernatione_Dei/II", "x"))


def test_a_chapter_copied_from_a_longer_work_is_found_and_never_held_out():
    pliny = latin("pliny", 40_000)
    chapter = " ".join(pliny.split()[9_000:12_000])
    records = [text_rec("perseus/pliny", pliny, "Pliny"),
               text_rec("vicifons/Naturalis_Historia/XIII", chapter)]
    records += [text_rec(f"a/{i}", latin(i), f"Auctor {i}") for i in range(60)]
    overlap = verbatim_overlap(records)
    copied = group_key(records[1])
    assert overlap[copied] == 1.0
    assert 0 < overlap["pliny"] < 0.2
    assert overlap["auctor 7"] == 0.0

    ineligible = {k for k, share in overlap.items() if share > MAX_VERBATIM}
    for fraction in (0.1, 0.2, 0.5):
        chosen = choose_validation(records, fraction, ineligible=ineligible)
        assert chosen and records[1]["id"] not in chosen


def test_sharing_text_within_a_group_is_not_a_leak():
    """Two editions by one author move together, so they cannot leak."""
    same = latin("same")
    overlap = verbatim_overlap([text_rec("p/1", same, "Cicero"),
                                text_rec("l/1", same, "Cicero")])
    assert overlap == {"cicero": 0.0}


def test_the_sample_finds_a_passage_wherever_it_starts():
    passage = latin("passage", 600)
    inside = set(sampled_runs(latin("before", 137) + " " + passage))
    assert set(sampled_runs(passage)) <= inside
    assert sampled_runs(passage)


def test_a_text_too_short_to_compare_does_not_divide_by_zero():
    assert verbatim_overlap([text_rec("a/1", "arma uirumque cano")]) == {"~anon~a/1": 0.0}


from build import uncertain_names  # noqa: E402


def named(*authors):
    return [text_rec(f"s/{i}", "x", a) for i, a in enumerate(authors)]


def test_a_name_inside_another_name_may_be_the_same_person():
    assert uncertain_names(named("Petrarca", "Francesco Petrarca", "Dante")) == \
        {"petrarca", "francesco petrarca"}
    assert uncertain_names(named("Coluccio Salutati", "Salutati, Coluccio")) == \
        {"coluccio salutati", "salutati, coluccio"}


def test_popes_of_one_name_are_different_people():
    assert uncertain_names(named("Gregorius I", "Gregorius II", "Gregorius IX")) == set()


def test_a_pseudonymous_author_is_not_the_author():
    assert uncertain_names(named("Caesar", "Ps.-Caesar", "Pseudo-Cyprian", "Cyprian")) == set()
    assert uncertain_names(named("Ps.-Theodorus Priscianus", "Theodorus Priscianus (Ps.)"))


def test_one_author_with_many_works_is_not_uncertain():
    assert uncertain_names(named("Cicero", "Cicero", "cicero ")) == set()


def test_anonymous_works_have_no_name_to_be_unsure_of():
    assert uncertain_names([text_rec("a/Vita", "x"), text_rec("a/Vita_Martini", "x")]) == set()
