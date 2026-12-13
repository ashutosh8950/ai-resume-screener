import resume_screener.ui_helpers as ui_helpers
from resume_screener.config import MATCH_THRESHOLDS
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
        "optional": True,
    }])

    assert "\n" not in rendered
    assert "  <" not in rendered
    assert rendered.startswith('<div class="evidence-list"><div class="evidence-row">')
    assert '<div class="evidence-row-main">' in rendered
    assert "&lt;Python&gt;" in rendered
    assert "&lt;APIs&gt;" in rendered
    assert "STRONG 96%" in rendered
    assert "section: Experience" in rendered
    assert "Great. cosine 0.96" in rendered
    assert "Optional · weight 0.5" in rendered
    assert (
        '<span class="evidence-scale-marker evidence-scale-marker-strong" '
        'style="left:96.0%"></span>'
    ) in rendered
    assert rendered.count('evidence-scale-marker-strong') == 1


def test_evidence_marker_uses_status_colour_class_and_skill_gate_label():
    rendered = build_evidence_table_html("Partial", [{
        "requirement": "Python",
        "status": "Partial",
        "score": 0.56,
        "section": "Experience",
        "evidence": "Python developer",
        "status_reason": "Capped to Partial: SQL not found in resume",
        "raw_score": 0.56,
    }])

    assert 'evidence-scale-marker evidence-scale-marker-partial' in rendered
    assert '<span class="evidence-skill-gate">skill gate</span>' in rendered


def test_evidence_marker_position_uses_lite_thresholds(monkeypatch):
    lite = MATCH_THRESHOLDS["lite"]
    monkeypatch.setattr(ui_helpers, "PARTIAL_MATCH_THRESHOLD", lite["partial"])
    monkeypatch.setattr(ui_helpers, "STRONG_MATCH_THRESHOLD", lite["strong"])

    rendered = build_evidence_table_html("Partial", [{
        "requirement": "Python",
        "status": "Partial",
        "score": 0.56,
        "section": "Experience",
        "evidence": "Python developer",
        "status_reason": "Partial",
        "raw_score": 0.56,
    }])

    partial_left = lite["partial"] * 100
    strong_left = lite["strong"] * 100
    marker_left = 0.56 * 100

    assert partial_left < strong_left < marker_left
    assert f'left:{partial_left:.1f}%' in rendered
    assert f'left:{strong_left:.1f}%' in rendered
    assert (
        f'<span class="evidence-scale-marker evidence-scale-marker-partial" '
        f'style="left:{marker_left:.1f}%"></span>'
    ) in rendered
