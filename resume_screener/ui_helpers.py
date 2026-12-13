"""Small HTML builders used by the Streamlit presentation layer."""

import html

from resume_screener.config import PARTIAL_MATCH_THRESHOLD, STRONG_MATCH_THRESHOLD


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
    for index, pair in enumerate(rows):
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


def build_leaderboard_html(rows: list[dict]) -> str:
    """Build the complete bulk leaderboard as one compact HTML string."""
    rendered_rows = []
    for row in rows:
        overall = int(row["overall_pct"])
        color = "#6ee7b7" if overall >= 65 else "#fbbf24" if overall >= 40 else "#f472b6"
        tier = "Strong" if overall >= 65 else "Moderate" if overall >= 40 else "Weak"
        missing = [skill.strip() for skill in row.get("top_missing_skills", "").split(",") if skill.strip()]
        missing_chips = " ".join(
            f"<span class='leaderboard-chip missing'>{html.escape(skill)}</span>" for skill in missing
        ) or "<span class='leaderboard-chip'>None</span>"
        metrics = " ".join([
            f"<span class='leaderboard-chip'>Semantic {row['semantic_pct']}%</span>",
            f"<span class='leaderboard-chip'>Skills {row['skill_coverage_pct']}%</span>",
            f"<span class='leaderboard-chip'>Strong {row['strong_count']}</span>",
            f"<span class='leaderboard-chip'>Partial {row['partial_count']}</span>",
            f"<span class='leaderboard-chip'>Gaps {row['gaps_count']}</span>",
        ])
        rendered_rows.append(
            f'<tr><td class="leaderboard-rank">#{row["rank"]}</td>'
            f'<td class="leaderboard-name">{html.escape(str(row["file_name"]))}</td>'
            f'<td class="leaderboard-score"><div style="color:{color}">{overall}% '
            f'<span style="font-size:.68rem;font-weight:600">{tier}</span></div>'
            f'<div class="leaderboard-score-bar"><span style="width:{max(0, min(100, overall))}%;background:{color}"></span></div></td>'
            f'<td>{metrics}</td><td>{missing_chips}</td></tr>'
        )
    return (
        '<div class="leaderboard-wrap"><table class="leaderboard-table">'
        '<thead><tr><th>Rank</th><th>Resume</th><th>Overall</th><th>Coverage and evidence</th><th>Top missing skills</th></tr></thead>'
        '<tbody>' + ''.join(rendered_rows) + '</tbody></table></div>'
    )
