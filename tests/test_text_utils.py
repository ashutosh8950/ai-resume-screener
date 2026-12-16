import pytest

from resume_screener.text_utils import clean_jd_text, redact_contact_info


def test_clean_jd_text_replaces_bullets_and_removes_controls():
    source = "\uf0b7 Python\n\u2022 APIs\n\u25aa Testing\n\x00 Hidden\ue123 marker"

    assert clean_jd_text(source) == "-  Python\n-  APIs\n-  Testing\n Hidden marker"


def test_clean_jd_text_preserves_normal_whitespace_and_text():
    source = "Build models\n\tShip APIs\r\n"

    assert clean_jd_text(source) == source


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Email: rahul.sample@example.com", "Email: [contact removed]"),
        ("Site: https://example.com/rahul.", "Site: [contact removed]."),
        ("Site: http://example.com/rahul", "Site: [contact removed]"),
        ("Site: www.example.com", "Site: [contact removed]"),
        ("LinkedIn: linkedin.com/in/rahul-sample", "LinkedIn: [contact removed]"),
        ("GitHub: github.com/rahul-sample", "GitHub: [contact removed]"),
        ("Portfolio: example.org/rahul-sample", "Portfolio: [contact removed]"),
        ("Phone: +91 90000 00000", "Phone: [contact removed]"),
        ("Phone: (123) 456-7890", "Phone: [contact removed]"),
        ("Phone: 123-456-7890", "Phone: [contact removed]"),
        ("Phone: 123.456.7890", "Phone: [contact removed]"),
        ("Phone: 98765 43210", "Phone: [contact removed]"),
        (
            "Links: linkedin.com/in/rahul-sample github.com/rahul-sample www.example.com",
            "Links: [contact removed]",
        ),
    ],
)
def test_redact_contact_info_removes_email_urls_and_phones(source, expected):
    assert redact_contact_info(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "2019-2023",
        "06/2021 - 08/2022",
        "Python 3.11",
        "v1.2.3",
        "92.5%",
        "10+ years",
        "GPA 3.8/4.0",
        "10,000 users",
        "node.js",
        "next.js",
        "ci/cd",
        "asp.net",
        "scikit-learn",
        "Rahul Sample, 12 Example Road",
    ],
)
def test_redact_contact_info_preserves_non_contact_resume_text(source):
    assert redact_contact_info(source) == source
