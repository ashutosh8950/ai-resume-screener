from resume_screener.ui_helpers import build_analysis_notices, build_evidence_table_html


def test_build_analysis_notices_reports_unheaded_and_unmatched_evidence():
    assert build_analysis_notices({
        "resume_sections_detected": False,
        "no_eligible_evidence": True,
    }) == (
        "No section headings (e.g. Summary, Skills, Experience) were detected, so the whole "
        "resume was treated as experience text. Adding headings can improve evidence matching.",
        "No resume evidence could be matched to the requirements, so every requirement is "
        "shown as a gap and the score may be understated.",
    )


def test_build_analysis_notices_is_empty_for_detected_headings_and_eligible_evidence():
    assert build_analysis_notices({
        "resume_sections_detected": True,
        "no_eligible_evidence": False,
    }) == (None, None)


def test_evidence_table_html_is_compact_safe_and_complete():
    rendered = build_evidence_table_html("Strong", [{
        "requirement": "<Python>",
        "status": "Strong",
        "score": 0.96,
        "section": "Experience",
        "evidence": "Built <APIs>",
        "status_reason": "Great",
        "raw_score": 0.96,
    }])

    assert "\n" not in rendered
    assert "  <" not in rendered
    assert rendered.startswith('<div class="evidence-table-wrap"><table class="evidence-table">')
    assert "<table" in rendered and "</table></div>" in rendered
    assert "&lt;Python&gt;" in rendered
    assert "&lt;APIs&gt;" in rendered
    assert "width:96.0%" in rendered
    assert "<th>Note</th>" in rendered
