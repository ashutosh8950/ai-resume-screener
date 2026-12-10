from resume_screener.visualizer import plot_skill_chart


def test_plot_skill_chart_shows_message_when_no_technical_skills_are_detected():
    figure = plot_skill_chart([], [])

    assert not figure.data
    assert figure.layout.annotations[0].text == (
        "No technical skills detected in the job description"
    )
