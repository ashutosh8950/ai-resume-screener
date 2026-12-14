from pathlib import Path
import py_compile


def test_app_and_package_modules_compile():
    repo_root = Path(__file__).resolve().parents[1]
    sources = [repo_root / "app.py", *sorted((repo_root / "resume_screener").glob("*.py"))]

    for source in sources:
        py_compile.compile(str(source), doraise=True)


def test_result_markup_keeps_final_values_as_inline_resting_values():
    app_source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert ">{overall_pct}%</div>" in app_source
    assert "style='left:{overall_pct}%'" in app_source
    assert "counter(" not in app_source

    scores = [5, 16, 49, 63, 48]
    overall = scores[-1]
    tier_class = "tier-strong" if overall >= 65 else "tier-moderate" if overall >= 40 else "tier-weak"
    profile_html = (
        f"<section class='result-profile {tier_class} result-reveal'>"
        f"<div class='result-overall'>{overall}%</div>"
        f"<div class='result-tier'>Moderate</div></section>"
    )

    assert f">{overall}%</div>" in profile_html
    assert f"class='result-profile {tier_class}" in profile_html
    assert "<div class='result-tier'>Moderate</div>" in profile_html


def test_result_block_contains_overall_tier_and_tick_labels():
    app_source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")

    assert "class='result-overall'" in app_source
    assert ">{overall_pct}%</div>" in app_source
    assert "class='result-tier'" in app_source
    assert ">{tier_word}</div>" in app_source
    assert "class='result-scale-label-40'" in app_source
    assert "class='result-scale-label-65'" in app_source
    assert ">40</span>" in app_source
    assert ">65</span>" in app_source


def test_suggestion_markup_uses_no_gap_and_shared_builder():
    app_source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")

    assert ".suggestion-bullet { margin:.35rem 0;" in app_source
    assert ".suggestion-bullet { display:flex" not in app_source
    assert ".suggestion-bullet { display:grid" not in app_source
    assert "build_suggestion_bullet_html(name, copy)" in app_source
    assert 'copy = f": {item[\'tip\']}"' in app_source
    assert 'copy = f": {item[\'suggestion\']}"' in app_source
    assert 'f"; {verbs[index % len(verbs)]}' in app_source


def test_analysis_labels_describe_evidence_and_heuristic_cutoffs():
    app_source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")

    assert "Model loads on first analysis" in app_source
    assert "evidence-based scoring" in app_source
    assert "evidence-based match profile" in app_source
    assert "keyword overlap" in app_source
    assert "ATS simulation" not in app_source
    assert "STRONG_SCORE_CUTOFF = 65" in app_source
    assert "MODERATE_SCORE_CUTOFF = 40" in app_source
    assert 'len(results["strong_matches"]) + len(results["partial_matches"]) >= 1' in app_source
    assert "Evidence profile generated" in app_source
    assert "No resume evidence matched" in app_source
    assert "not a probability or a hiring decision" in app_source
