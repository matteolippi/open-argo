"""Robust grade parsing from free-form judge output."""

from open_argo.judge.parsing import parse_grade


def test_explicit_tag_wins_and_takes_last():
    assert parse_grade("I think GRADE: 3 ... actually GRADE: 7") == 7.0


def test_score_and_rating_synonyms():
    assert parse_grade("Score = 8") == 8.0
    assert parse_grade("Final rating: 5") == 5.0


def test_fraction_scaled_to_scale_max():
    assert parse_grade("Overall 4/5", scale_max=10) == 8.0


def test_fallback_to_last_number():
    assert parse_grade("the answer covers 3 points and rates around 6") == 6.0


def test_clamped_to_range():
    assert parse_grade("GRADE: 42", scale_max=10) == 10.0
    assert parse_grade("GRADE: -3", scale_max=10) == 0.0


def test_none_when_no_number():
    assert parse_grade("no numeric content here") is None
    assert parse_grade("") is None
