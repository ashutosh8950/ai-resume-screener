from resume_screener.visualizer import plot_skill_chart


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
    assert figure.data[0].texttemplate == ("%{label}<br>%{percent}", "")
