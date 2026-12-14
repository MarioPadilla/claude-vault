from claude_vault.privacy import (
    SCANNED,
    STALE,
    UNSCANNED,
    Policy,
    evaluate,
    scan_state,
    summarize,
    vault_summary,
)

V = "v1"


def _meta(**kw):
    base = {"pii_scanned": True, "pii_detector": V}
    base.update(kw)
    return base


def test_scan_state_distinguishes_clean_never_scanned_and_stale():
    assert scan_state(_meta(), V) == SCANNED
    assert scan_state({}, V) == UNSCANNED
    assert scan_state({"pii_scanned": False}, V) == UNSCANNED
    assert scan_state(_meta(pii_detector="old"), V) == STALE


def test_unscanned_and_stale_are_withheld_by_default():
    assert not evaluate({}, V).allowed
    assert not evaluate(_meta(pii_detector="old"), V).allowed


def test_unscanned_can_be_allowed_explicitly():
    assert evaluate({}, V, Policy(allow_unscanned=True)).allowed
    assert evaluate(_meta(pii_detector="old"), V, Policy(allow_stale=True)).allowed


def test_clean_scanned_conversation_is_allowed():
    verdict = evaluate(_meta(), V)
    assert verdict.allowed and verdict.reason is None and not verdict.flagged


def test_risk_above_ceiling_is_withheld_but_low_is_shown():
    low = evaluate(_meta(pii_detected=True, risk_level="low"), V)
    assert low.allowed and low.flagged
    high = evaluate(_meta(pii_detected=True, risk_level="high"), V)
    assert not high.allowed and high.reason == "high risk"
    assert not evaluate(_meta(pii_detected=True, risk_level="medium"), V).allowed


def test_ceiling_can_be_raised():
    meta = _meta(pii_detected=True, risk_level="medium")
    assert evaluate(meta, V, Policy(max_risk="medium")).allowed


def test_detection_without_a_risk_level_is_treated_as_high():
    assert not evaluate(_meta(pii_detected=True), V).allowed
    assert not evaluate(_meta(pii_detected=True, risk_level="bogus"), V).allowed


def test_summarize_counts_and_explains_withheld():
    counts = summarize(
        [
            evaluate(_meta(), V),
            evaluate({}, V),
            evaluate(_meta(pii_detector="old"), V),
            evaluate(_meta(pii_detected=True, risk_level="high"), V),
        ]
    )
    assert counts == {
        "total": 4,
        SCANNED: 2,
        UNSCANNED: 1,
        STALE: 1,
        "flagged": 1,
        "withheld": 3,
    }


def test_vault_summary_reads_files_and_survives_bad_ones(tmp_path):
    (tmp_path / "a.md").write_text(
        f"---\nuuid: a\npii_scanned: true\npii_detector: {V}\n---\nbody\n"
    )
    (tmp_path / "b.md").write_text("---\nuuid: b\n---\nbody\n")
    (tmp_path / "c.md").write_bytes(b"\xff\xfe not frontmatter")
    counts = vault_summary(tmp_path, V)
    assert counts["total"] == 3
    assert counts[SCANNED] == 1 and counts[UNSCANNED] == 2
    assert counts["withheld"] == 2


def test_vault_summary_of_missing_dir_is_empty(tmp_path):
    assert vault_summary(tmp_path / "nope", V)["total"] == 0
