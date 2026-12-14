from resume_screener.visualizer import (
    MATCHED_COLOR,
    METRIC_COLORS,
    MISSING_COLOR,
    plot_batch_chart,
    plot_score_breakdown,
    plot_skill_chart,
)


def test_plot_skill_chart_shows_message_when_no_technical_skills_are_detected():
    figure = plot_skill_chart([], [])

    assert not figure.data
    assert figure.layout.annotations[0].text == (
        "No technical skills detected in the job description"
    )


def test_plot_skill_chart_has_transparent_paper_and_hides_zero_slice_label():
    figure = plot_skill_chart(["Python"], [])

    assert figure.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert figure.layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert figure.data[0].marker.line.width == 0
    assert figure.data[0].hole == 0.72
    assert figure.data[0].marker.colors == (MATCHED_COLOR, MISSING_COLOR)
    assert figure.data[0].texttemplate == ("%{label}<br>%{percent}", "")


def test_metric_charts_use_muted_neutral_accent_palette():
    score_figure = plot_score_breakdown(70, 60, 50, 80)
    batch_figure = plot_batch_chart([{
        "title": "Backend @ Example",
        "tfidf": 70,
        "kw": 60,
        "semantic": 50,
        "skill_coverage": 40,
        "overall": 80,
    }])

    assert score_figure.data[0].marker.color == (
        METRIC_COLORS["tfidf"],
        METRIC_COLORS["keyword"],
        METRIC_COLORS["semantic"],
        METRIC_COLORS["overall"],
    )
    assert [trace.marker.color for trace in batch_figure.data] == [
        METRIC_COLORS["tfidf"],
        METRIC_COLORS["keyword"],
        METRIC_COLORS["semantic"],
        METRIC_COLORS["skill_coverage"],
        METRIC_COLORS["overall"],
    ]
    assert len(set(METRIC_COLORS.values())) == len(METRIC_COLORS)
    assert score_figure.layout.yaxis.automargin is True
    assert score_figure.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert batch_figure.layout.paper_bgcolor == "rgba(0,0,0,0)"
