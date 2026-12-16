"""Small HTML builders used by the Streamlit presentation layer."""

import html

from resume_screener.config import PARTIAL_MATCH_THRESHOLD, STRONG_MATCH_THRESHOLD
from resume_screener.text_utils import redact_contact_info


def build_analysis_notices(analysis: dict) -> tuple[str | None, str | None]:
    heading_notice = None
    evidence_notice = None
    if analysis.get("resume_sections_detected") is False:
        heading_notice = (
            "No section headings (e.g. Summary, Skills, Experience) were detected, so the whole "
            "resume was treated as experience text. Adding headings can improve evidence matching."
        )
    if analysis.get("no_eligible_evidence", False):
        evidence_notice = (
            "No resume evidence could be matched to the requirements, so every requirement is "
            "shown as a gap and the score may be understated."
        )
    return heading_notice, evidence_notice


def _optional_skills_text(skills: list[str]) -> str:
    return html.escape(", ".join(str(skill) for skill in skills))


def redact_evidence_pairs(rows: list[dict]) -> list[dict]:
    return [
        {
            **pair,
            "requirement": redact_contact_info(str(pair.get("requirement") or "")),
            "evidence": redact_contact_info(str(pair.get("evidence") or "")),
        }
        for pair in rows
    ]


def build_resume_preview_text(text: str, max_chars: int = 800) -> str:
    redacted = redact_contact_info(text)
    return redacted[:max_chars] + ("..." if len(redacted) > max_chars else "")


def build_suggestion_bullet_html(name: str, copy: str) -> str:
    """Build one escaped suggestion bullet with punctuation adjacent to its name."""
    name = redact_contact_info(name)
    copy = redact_contact_info(copy)
    return (
        '<div class="suggestion-bullet">'
        f'<strong class="suggestion-name">{html.escape(name)}</strong>'
        f'<span class="suggestion-copy">{html.escape(copy)}</span></div>'
    )


def build_missing_skills_html(
    missing_skills: list[str],
    optional_missing_skills: list[str] | None = None,
) -> str:
    """Build escaped required-missing tags plus an optional-missing note."""
    optional_missing_skills = optional_missing_skills or []
    required_tags = " ".join(
        f"<span class='tag-missing'>{html.escape(str(skill))}</span>"
        for skill in missing_skills
    )
    optional_note = ""
    if optional_missing_skills:
        optional_note = (
            "<div class='optional-note'>Optional, not counted: "
            f"{_optional_skills_text(optional_missing_skills)}</div>"
        )
    if required_tags:
        return required_tags + optional_note
    if optional_missing_skills:
        return (
            "<span class='tag-matched'>All required skills covered</span>"
            + optional_note
        )
    return "<span class='tag-matched'>All covered!</span>"


def build_evidence_table_html(title: str, rows: list[dict]) -> str:
    """Build compact, safe HTML requirement rows for ``st.markdown``."""
    status_colors = {
        "Strong": "var(--strong)",
        "Partial": "var(--partial)",
        "Gaps": "var(--gap)",
    }
    color = status_colors.get(title, "var(--accent)")
    marker_status = {"Strong": "strong", "Partial": "partial", "Gaps": "gap"}.get(
        title, "accent"
    )
    partial_left = PARTIAL_MATCH_THRESHOLD * 100
    strong_left = STRONG_MATCH_THRESHOLD * 100
    rendered_rows = []
    for index, pair in enumerate(redact_evidence_pairs(rows)):
        note_parts = [pair.get("status_reason", ""), f"cosine {pair['raw_score']:.2f}"]
        if pair.get("optional"):
            note_parts.insert(0, "Optional · weight 0.5")
        note = ". ".join(part.strip().rstrip(".") for part in note_parts if part.strip())
        skill_gate_label = (
            '<span class="evidence-skill-gate">skill gate</span>'
            if "not found" in note.lower()
            else ""
        )
        cosine = max(0, min(1, pair["raw_score"]))
        marker_left = cosine * 100
        scale_labels = ""
        if index == 0:
            scale_labels = (
                '<div class="evidence-scale-labels">'
                '<span class="evidence-scale-label-0">0</span>'
                f'<span class="evidence-scale-label-partial" style="left:{partial_left:.1f}%">'
                f'{PARTIAL_MATCH_THRESHOLD:.2f}</span>'
                f'<span class="evidence-scale-label-strong" style="left:{strong_left:.1f}%">'
                f'{STRONG_MATCH_THRESHOLD:.2f}</span>'
                '<span class="evidence-scale-label-1">1</span></div>'
            )
        rendered_rows.append(
            '<div class="evidence-row">'
            '<div class="evidence-row-main">'
            f'<div class="evidence-requirement">{html.escape(str(pair["requirement"]))}</div>'
            f'<div class="evidence-status" style="color:{color}">'
            f'{html.escape(str(pair["status"]).upper())} {pair["score"]:.0%}'
            f'{skill_gate_label}</div>'
            '</div>'
            '<div class="evidence-scale" aria-label="Cosine score scale from 0 to 1">'
            '<div class="evidence-scale-track">'
            f'<span class="evidence-scale-tick evidence-scale-tick-partial" style="left:{partial_left:.1f}%"></span>'
            f'<span class="evidence-scale-tick evidence-scale-tick-strong" style="left:{strong_left:.1f}%"></span>'
            f'<span class="evidence-scale-marker evidence-scale-marker-{marker_status}" '
            f'style="left:{marker_left:.1f}%"></span>'
            '</div>'
            f'{scale_labels}</div>'
            '<div class="evidence-detail">'
            f'<span class="evidence-section">section: {html.escape(str(pair["section"]))}</span>'
            f'<span class="evidence-best">{html.escape(str(pair["evidence"] or "No eligible resume evidence"))}</span>'
            f'<span class="evidence-note">{html.escape(note)}</span>'
            '</div></div>'
        )
    return '<div class="evidence-list">' + ''.join(rendered_rows) + '</div>'


def build_batch_card_html(
    row: dict,
    rank: int,
    strong_cutoff: int,
    moderate_cutoff: int,
) -> str:
    """Build one escaped ranked JD card with an instrument scale."""
    overall = int(row["overall"])
    if overall >= strong_cutoff:
        color = "var(--strong)"
        verdict = "Strong Match"
    elif overall >= moderate_cutoff:
        color = "var(--partial)"
        verdict = "Moderate"
    else:
        color = "var(--gap)"
        verdict = "Weak Match"
    title = html.escape(str(row["title"]))
    optional_missing_skills = row.get("optional_missing_skills") or []
    optional_tag = ""
    if optional_missing_skills:
        optional_tag = (
            "<span class='batch-optional'>optional: "
            f"{_optional_skills_text(optional_missing_skills)}</span>"
        )
    return (
        '<article class="batch-row">'
        '<div class="batch-row-main">'
        f'<div class="batch-rank">#{rank}</div>'
        f'<div class="batch-title">{title}</div>'
        f'<div class="batch-overall" style="color:{color}">{overall}%</div>'
        f'<div class="batch-verdict" style="color:{color}">{verdict}</div>'
        '</div>'
        '<div class="batch-scale" aria-label="Overall score scale from 0 to 100">'
        '<div class="batch-scale-track">'
        f'<span class="batch-scale-fill" style="width:{overall}%;background:{color}"></span>'
        '<span class="batch-scale-tick batch-scale-tick-40" style="left:40%"></span>'
        '<span class="batch-scale-tick batch-scale-tick-65" style="left:65%"></span>'
        f'<span class="batch-scale-marker" style="left:{overall}%;background:{color}"></span>'
        '</div>'
        '<div class="batch-scale-labels">'
        '<span class="batch-scale-label-0">0</span>'
        '<span class="batch-scale-label-40" style="left:40%">40</span>'
        '<span class="batch-scale-label-65" style="left:65%">65</span>'
        '<span class="batch-scale-label-100">100</span>'
        '</div></div>'
        '<div class="batch-metrics">'
        f'<span>TF-IDF <b>{row["tfidf"]}%</b></span>'
        f'<span>Keywords <b>{row["kw"]}%</b></span>'
        f'<span>Semantic <b>{row["semantic"]}%</b></span>'
        f'<span>Skill coverage <b>{row["skill_coverage"]}%</b></span>'
        f'<span>Matched skills <b>{row["matched"]}</b></span>'
        f'<span>Missing <b>{row["missing"]}</b></span>'
        f'{optional_tag}'
        '</div></article>'
    )


def build_leaderboard_html(rows: list[dict]) -> str:
    """Build a compact, escaped bulk leaderboard row list."""
    rendered_rows = []
    for row in rows:
        overall = int(row["overall_pct"])
        color = "var(--strong)" if overall >= 65 else "var(--partial)" if overall >= 40 else "var(--gap)"
        tier = "Strong" if overall >= 65 else "Moderate" if overall >= 40 else "Weak"
        missing = [skill.strip() for skill in row.get("top_missing_skills", "").split(",") if skill.strip()]
        missing_chips = " ".join(
            f"<span class='leaderboard-chip missing'>{html.escape(skill)}</span>" for skill in missing
        ) or "<span class='leaderboard-chip'>None</span>"
        optional_missing_skills = row.get("optional_missing_skills") or []
        optional_tag = ""
        if optional_missing_skills:
            optional_tag = (
                "<span class='leaderboard-chip optional'>optional: "
                f"{_optional_skills_text(optional_missing_skills)}</span>"
            )
        rendered_rows.append(
            '<article class="leaderboard-row">'
            '<div class="leaderboard-row-main">'
            f'<div class="leaderboard-rank">#{row["rank"]}</div>'
            f'<div class="leaderboard-name">{html.escape(str(row["file_name"]))}</div>'
            f'<div class="leaderboard-score" style="color:{color}">{overall}%</div>'
            f'<div class="leaderboard-tier" style="color:{color}">{tier}</div>'
            '</div>'
            '<div class="leaderboard-scale" aria-label="Overall score scale from 0 to 100">'
            '<div class="leaderboard-scale-track">'
            f'<span class="leaderboard-scale-fill" style="width:{overall}%;background:{color}"></span>'
            '<span class="leaderboard-scale-tick" style="left:40%"></span>'
            '<span class="leaderboard-scale-tick" style="left:65%"></span>'
            f'<span class="leaderboard-scale-marker" style="left:{overall}%;background:{color}"></span>'
            '</div>'
            '<div class="leaderboard-scale-labels">'
            '<span class="leaderboard-scale-label-0">0</span>'
            '<span style="left:40%">40</span>'
            '<span style="left:65%">65</span>'
            '<span class="leaderboard-scale-label-100">100</span>'
            '</div></div>'
            '<div class="leaderboard-ledger">'
            f'<span>Semantic <b>{row["semantic_pct"]}%</b></span>'
            f'<span>Skills <b>{row["skill_coverage_pct"]}%</b></span>'
            f'<span>Strong <b>{row["strong_count"]}</b></span>'
            f'<span>Partial <b>{row["partial_count"]}</b></span>'
            f'<span>Gaps <b>{row["gaps_count"]}</b></span>'
            '</div>'
            f'<div class="leaderboard-missing">{missing_chips}{optional_tag}</div>'
            '</article>'
        )
    return '<div class="leaderboard-list">' + ''.join(rendered_rows) + '</div>'
