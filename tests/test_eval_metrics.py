from eval.src.metrics import em, f1, strip_citations, table_match


def test_citation_markers_are_not_answer_values():
    assert table_match("There are 7 courses #[3].", ["3"]) == 0.0
    assert table_match("I could not find it #[1] #[2]", ["2"]) == 0.0
    assert table_match("There are 3 courses #[1].", ["3"]) == 1.0


def test_span_metrics_ignore_citations():
    assert em("Paris #[1]", ["Paris"]) == 1.0
    assert f1("Paris #[1] #[2]", ["Paris"]) == 1.0
    assert strip_citations("a #[12] b").split() == ["a", "b"]


def test_table_match_skips_null_gold_cells():
    answer = "Left-handed (L): 487. Right-handed (R): 5,028. Unknown (U): 14,193. Missing: 954."
    gold = ["954", "", "487", "L", "5028", "R", "14193", "U"]

    assert table_match(answer, gold) == 1.0
    assert table_match("Only 487 L.", gold) == 0.0
