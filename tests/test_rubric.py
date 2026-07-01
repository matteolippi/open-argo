"""Rubric (de)serialization, rendering, compaction, and stable fingerprinting."""

from open_argo.rubric import Criterion, Rubric


def _rubric():
    return Rubric(
        criteria=[
            Criterion(name="correctness", description="Is the answer right?", weight=2.0),
            Criterion(name="clarity", description="Is it easy to follow?"),
        ],
        scoring_scheme="Average the criteria into a 0-10 grade.",
    )


def test_roundtrip_json():
    r = _rubric()
    restored = Rubric.model_validate_json(r.model_dump_json())
    assert restored == r


def test_render_contains_criteria_and_scale():
    text = _rubric().render(scale_max=10)
    assert "correctness" in text
    assert "clarity" in text
    assert "0 to 10" in text
    assert "weight: 2" in text  # explicit weight rendered


def test_compact_is_short_and_lists_names():
    compact = _rubric().compact()
    assert "correctness" in compact
    assert "clarity" in compact
    assert "\n" not in compact  # single-line-ish for the OPRO trajectory


def test_fingerprint_is_stable_and_content_addressed():
    r1 = _rubric()
    r2 = _rubric()
    assert r1.fingerprint() == r2.fingerprint()

    different = Rubric(
        criteria=[Criterion(name="x", description="y")],
        scoring_scheme="grade 0-10",
    )
    assert different.fingerprint() != r1.fingerprint()


def test_rubric_is_frozen():
    r = _rubric()
    try:
        r.scoring_scheme = "mutated"
    except Exception:
        return
    raise AssertionError("Rubric should be immutable (frozen)")
