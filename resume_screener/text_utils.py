"""Small text-normalization helpers used at UI input boundaries."""

import re


_BULLET_REPLACEMENTS = {
    ord(character): "- "
    for character in (
        "\uf0b7", "\uf0a7", "\u2022", "\u25aa", "\u25ab", "\u25cf",
        "\u2023", "\u2043", "\u2219", "\u25e6", "\u2023", "\u27a2",
    )
}
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]")
_EMAIL_RE = re.compile(
    r"(?<![\w.+-])[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,}",
    re.IGNORECASE,
)
_URL_RE = re.compile(
    r"(?ix)\b(?:https?://|www\.)[^\s<>\"']+"
    r"|(?<![\w@.-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}/[^\s<>\"']+"
)
_PHONE_RE = re.compile(r"(?<![\w/])\+?\(?\d(?:[ .()-]*\d){9,}\)?(?![\w/%])")
_CONTACT_PLACEHOLDER = "[contact removed]"


def clean_jd_text(text: str) -> str:
    """Normalize copied or extracted job-description text without changing words."""
    normalized = text.translate(_BULLET_REPLACEMENTS)
    normalized = _CONTROL_RE.sub("", normalized)
    return _PRIVATE_USE_RE.sub("", normalized)


def redact_contact_info(text: str) -> str:
    """Best-effort redact email addresses, URLs, and phone numbers for display or sharing."""
    text = _EMAIL_RE.sub(_CONTACT_PLACEHOLDER, text)

    def replace_url(match: re.Match) -> str:
        value = match.group(0)
        suffix = ""
        while value and value[-1] in ".,;:!?":
            suffix = value[-1] + suffix
            value = value[:-1]
        return _CONTACT_PLACEHOLDER + suffix

    text = _URL_RE.sub(replace_url, text)
    text = _PHONE_RE.sub(_CONTACT_PLACEHOLDER, text)
    text = re.sub(
        rf"(?:{re.escape(_CONTACT_PLACEHOLDER)}[ \t]*){{2,}}",
        _CONTACT_PLACEHOLDER + " ",
        text,
    )
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+([,;:])", r"\1", text)
    return re.sub(r"(?m)^[ \t]+|[ \t]+$", "", text)
