from auto_ontology.retrieval.fetch.formula_search import Entry, search, stem

ENTRIES = [
    Entry(0, "Warranty Claim Ratio (WCR)", "Share of returns with a warranty claim."),
    Entry(1, "Recovery Value", "Money recovered from a return."),
    Entry(2, "Days Lapsed", "Days since the sale."),
    Entry(
        3, "Recovery Rate per Day (RRD)", builds_on=["Recovery Value", "Days Lapsed"]
    ),
    Entry(4, "Return Value", "Value of a return."),
]


def test_word_forms_meet() -> None:
    assert stem("claims") == stem("claim") == stem("claimed")
    assert stem("recovered") == stem("recovery")[: len(stem("recovered"))]


def test_a_formula_is_found_by_most_of_its_name_and_brings_its_parts() -> None:
    hits = search("What is the recovery rate for each day since sale?", ENTRIES)

    assert {h.id for h in hits} == {1, 2, 3}
    assert (
        next(h for h in hits if h.id == 2).why == "part of Recovery Rate per Day (RRD)"
    )


def test_an_abbreviation_alone_finds_its_formula() -> None:
    assert [h.id for h in search("Show the WCR per method.", ENTRIES)] == [0]


def test_a_word_every_name_shares_does_not_choose_one() -> None:
    assert search("What is the value of the portfolio?", ENTRIES) == []
