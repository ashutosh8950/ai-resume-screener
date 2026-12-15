import numpy as np
import pytest

from resume_screener import analyzer as analyzer_module, embeddings
from resume_screener.analyzer import ResumeAnalyzer
from resume_screener.config import (
    FALLBACK_KEYWORD_WEIGHT,
    FALLBACK_SKILL_WEIGHT,
    FALLBACK_TFIDF_WEIGHT,
    KEYWORD_WEIGHT,
    SKILL_WEIGHT,
    SEMANTIC_WEIGHT,
    TFIDF_WEIGHT,
)
from resume_screener.skills import extract_skills
from resume_screener.visualizer import plot_skill_chart


def test_tokenize_keeps_complete_punctuation_tokens():
    tokens = ResumeAnalyzer().tokenize("JavaScript, Java, C++, C#, .NET, Node.js")

    assert tokens == ["javascript", "java", "c++", "c#", ".net", "node.js"]


def test_keyword_score_uses_whole_tokens():
    analyzer = ResumeAnalyzer()

    assert analyzer.keyword_score("javascript developer", "java") == 0.0
    assert analyzer.keyword_score("java developer", "java") == 1.0


def test_tfidf_similarity_returns_similarity_for_matching_text():
    score = ResumeAnalyzer().tfidf_similarity("Python data analysis", "Python data analysis")

    assert abs(score - 1.0) < 1e-12


def test_extract_skills_supports_punctuation_and_aliases():
    skills = extract_skills("C++, C#, .NET, Node.js, JS, ML and JavaScript")

    assert "c++" in skills
    assert "c#" in skills
    assert ".net" in skills
    assert "node.js" in skills
    assert "javascript" in skills
    assert "machine learning" in skills
    assert "java" not in skills


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Must know Docker, Kubernetes and AWS.", [["docker"], ["kubernetes"], ["aws"]]),
        ("Experience with AWS, GCP, or Azure", [["aws", "gcp", "azure"]]),
        ("React/Vue", [["react", "vue"]]),
        ("Python or Java", [["python", "java"]]),
        ("Python and SQL", [["python"], ["sql"]]),
        ("Python, Java", [["python"], ["java"]]),
        ("Python or Java and SQL", [["python", "java"], ["sql"]]),
    ],
)
def test_technical_skill_groups_only_group_explicit_alternatives(text, expected):
    assert embeddings.technical_skill_groups(text) == expected


def test_example_lists_are_alternative_groups():
    assert embeddings.technical_skill_groups(
        "Experience with cloud platforms (e.g., AWS, GCP, Azure)"
    ) == [["aws", "gcp", "azure"]]
    assert embeddings.technical_skill_groups(
        "tools such as Docker, Kubernetes"
    ) == [["docker", "kubernetes"]]


def test_and_or_is_an_alternative_group():
    assert embeddings.technical_skill_groups(
        "Experience with Docker and/or Kubernetes"
    ) == [["docker", "kubernetes"]]


def test_fallback_example_list_skills_do_not_create_gaps(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", False)
    result = ResumeAnalyzer().analyze(
        "Backend developer. Used AWS and Python.",
        "Experience with cloud platforms (e.g., AWS, GCP, Azure)\nPython required.",
    )

    assert result["skill_coverage"] == 1.0
    assert result["missing_skills"] == []


def test_optional_missing_skill_does_not_change_required_coverage(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", False)
    result = ResumeAnalyzer().analyze(
        "Python developer. Built REST APIs with FastAPI and Flask. Used Docker and Git "
        "for deployment and teamwork. Skills: Python, SQL, Docker, Git",
        "Requirements:\nPython and SQL.\nExperience building REST APIs.\n"
        "Docker for deployment.\nPreferred: Kubernetes.",
    )

    assert result["optional_missing_skills"] == ["kubernetes"]
    assert result["missing_skills"] == []
    assert result["skill_coverage"] == 1.0
    assert result["overall_score"] == 0.7469


def test_extract_skills_loads_categories_and_does_not_confuse_cpp_with_c():
    skills = extract_skills("C++, C#, .NET, Python, teamwork")

    assert "c++" in skills
    assert "c#" in skills
    assert ".net" in skills
    assert "python" in skills
    assert "teamwork" in skills
    assert "c" not in skills


def test_split_sentences_cleans_bullets_and_odd_symbols():
    sentences = embeddings.split_sentences(
        "• Built APIs.\n▯ Improved uptime.\n- Led delivery teams"
    )

    assert sentences == ["Built APIs.", "Improved uptime.", "Led delivery teams"]


def test_text_preprocessing_preserves_accents_dashes_punctuation_and_repairs_linkedin_space():
    cleaned = ResumeAnalyzer().preprocess(
        "Artificial Intelligence – end-to-end systems; Café, EngineerLinkedIn"
    )

    assert "artificial" in cleaned
    assert "–" in cleaned
    assert "end-to-end" in cleaned
    assert "café," in cleaned
    assert "engineer linkedin" in cleaned


def test_shared_normalizer_repairs_reported_pdf_and_paste_artifacts():
    text = embeddings.normalize_text(
        "Developer T ools | Python|Coding NinjasLink\n"
        "Languages:Python\n–Built REST API with Django\n"
        "Artificial Intelligence — Café. PyTorch FastAPI OpenCV MongoDB PostgreSQL MySQL GridFS"
    )

    assert "Developer Tools" in text
    assert "Python\nCoding Ninjas Link" in text
    assert "Languages: Python" in text
    assert "Built REST API" in text
    assert "Artificial Intelligence — Café." in text
    assert "PyTorch FastAPI OpenCV MongoDB PostgreSQL MySQL GridFS" in text


def test_job_description_filter_keeps_requirement_sections_and_reports_ignored_lines():
    requirements, ignored = embeddings.filter_job_description(
        """About Our Company:
We build helpful software for teams around the world.
Responsibilities:
- Build and maintain Django services for production teams.
Requirements:
- Strong communication and problem solving skills.
Benefits:
- Health insurance and paid vacation days.
Location: New York City office
Python, Django, PostgreSQL
"""
    )

    assert requirements == [
        {"text": "Build and maintain Django services for production teams.", "optional": False,
         "skill_groups": [["django"]], "examples": []},
        {"text": "Strong communication and problem solving skills.", "optional": False,
         "skill_groups": [], "examples": []},
    ]
    ignored_text = [item["line"] for item in ignored]
    assert "About Our Company:" in ignored_text
    assert "Health insurance and paid vacation days." in ignored_text
    assert "Python, Django, PostgreSQL" in ignored_text


def test_resume_segmentation_labels_sections_and_excludes_headings():
    segments = embeddings.segment_resume(
        """SUMMARY
Software engineer with five years of experience.
TECHNICAL SKILLS
Python, Django, Flask, SQL
EXPERIENCE
• Built Django APIs for internal teams
with Python and PostgreSQL.
EDUCATION
Bachelor of Engineering, 2022-2026
"""
    )

    assert all(item["text"] not in {"SUMMARY", "TECHNICAL SKILLS", "EXPERIENCE", "EDUCATION"} for item in segments)
    skills_line = next(item for item in segments if item["skills_only"])
    assert skills_line["section"] == "TECHNICAL SKILLS"
    experience = next(item for item in segments if "Built Django APIs" in item["text"])
    assert experience["section"] == "EXPERIENCE"
    assert "with Python and PostgreSQL" in experience["text"]


def test_unheaded_resume_uses_body_segments_and_provides_eligible_evidence(monkeypatch):
    class MockEmbeddingModel:
        def embed(self, texts):
            for _ in texts:
                yield [1.0, 0.0]

    resume = (
        "Backend developer, 3 years. Built REST APIs with Python and FastAPI.\n"
        "Deployed services with Docker on AWS. Used PostgreSQL and Redis.\n"
        "Set up CI/CD pipelines with GitHub Actions."
    )
    jd = (
        "We need a backend engineer with Python and FastAPI experience.\n"
        "Must know Docker, Kubernetes and AWS. PostgreSQL required.\n"
        "Experience with CI/CD pipelines is a plus."
    )
    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: MockEmbeddingModel())
    requirements, _ = embeddings.filter_job_description(jd)

    segments = embeddings.segment_resume(resume)
    matched = embeddings.match_requirements(resume, jd, requirements=requirements)

    assert segments
    assert all(segment["section"] == "Experience" for segment in segments)
    assert all(not segment["skills_only"] and not segment["certifications_only"] for segment in segments)
    assert not matched["no_eligible_evidence"]
    assert all(pair["evidence"] for pair in matched["raw_match_scores"])


def test_resume_with_recognized_headings_keeps_existing_three_segments():
    resume = (
        "SUMMARY\nBackend developer, 3 years. Built REST APIs with Python and FastAPI.\n"
        "SKILLS\nDeployed services with Docker on AWS. Used PostgreSQL and Redis.\n"
        "EXPERIENCE\nSet up CI/CD pipelines with GitHub Actions."
    )

    segments = embeddings.segment_resume(resume)

    assert len(segments) == 3
    assert [segment["section"] for segment in segments] == ["SUMMARY", "SKILLS", "EXPERIENCE"]


def test_analyze_uses_mocked_semantic_evidence_for_unheaded_resume(monkeypatch):
    class MockEmbeddingModel:
        def embed(self, texts):
            for _ in texts:
                yield [1.0, 0.0]

    resume = (
        "Backend developer, 3 years. Built REST APIs with Python and FastAPI.\n"
        "Deployed services with Docker on AWS. Used PostgreSQL and Redis.\n"
        "Set up CI/CD pipelines with GitHub Actions."
    )
    jd = (
        "We need a backend engineer with Python and FastAPI experience.\n"
        "Must know Docker, Kubernetes and AWS. PostgreSQL required.\n"
        "Experience with CI/CD pipelines is a plus."
    )
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", True)
    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: MockEmbeddingModel())

    result = ResumeAnalyzer().analyze(resume, jd)

    assert result["semantic_score"] > 0
    assert result["resume_sections_detected"] is False
    assert result["no_eligible_evidence"] is False


def test_empty_resume_reports_no_eligible_evidence_without_loading_model(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", True)
    monkeypatch.setattr(
        embeddings,
        "get_embedding_model",
        lambda: pytest.fail("model should not load when there are no eligible passages"),
    )

    result = ResumeAnalyzer().analyze("", "Python backend development experience required.")

    assert result["resume_sections_detected"] is False
    assert result["no_eligible_evidence"] is True


def test_fallback_skill_coverage_requires_each_comma_or_and_skill(monkeypatch):
    resume = (
        "Backend developer, 3 years. Built REST APIs with Python and FastAPI.\n"
        "Deployed services with Docker on AWS. Used PostgreSQL and Redis.\n"
        "Set up CI/CD pipelines with GitHub Actions."
    )
    jd = (
        "We need a backend engineer with Python and FastAPI experience.\n"
        "Must know Docker, Kubernetes and AWS. PostgreSQL required.\n"
        "Experience with CI/CD pipelines is a plus."
    )
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", False)

    result = ResumeAnalyzer().analyze(resume, jd)

    assert len(result["required_technical_skill_groups"]) == 7
    assert "kubernetes" in result["missing_skills"]
    assert result["skill_coverage"] == pytest.approx(6 / 7)
    assert result["skill_coverage"] < 1.0
    assert result["scoring_mode"] == "tfidf_keyword_fallback"


def test_skills_list_evidence_is_only_eligible_for_skill_requirements(monkeypatch):
    class MockEmbeddingModel:
        def embed(self, texts):
            for _ in texts:
                yield [1.0, 0.0]

    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: MockEmbeddingModel())
    result = embeddings.match_requirements(
        "Skills:\nPython, Django, Flask, SQL\n"
        "Experience:\n• Coordinated project timelines across design and delivery teams.",
        "Requirements:\nCoordinate project timelines across delivery teams effectively.\n"
        "Demonstrate Python programming experience for backend development.",
    )

    evidence_by_requirement = {
        item["requirement"]: item
        for item in result["general_expectations"] + result["strong_matches"]
    }
    assert evidence_by_requirement[
        "Coordinate project timelines across delivery teams effectively."
    ]["section"] == "Experience"
    assert evidence_by_requirement[
        "Demonstrate Python programming experience for backend development."
    ]["section"] == "Skills"


def test_requirement_matching_uses_best_resume_evidence(monkeypatch):
    embedded_texts = []
    monkeypatch.setattr(embeddings, "EMBEDDING_PROFILE", "full")

    class MockEmbeddingModel:
        def embed(self, texts):
            for text in texts:
                embedded_texts.append(text)
                lowered = text.lower()
                if "cloud security" in lowered:
                    yield [0.0, 1.0, 0.0]
                elif "kubernetes" in lowered:
                    yield [-1.0, 0.0, 0.0]
                else:
                    yield [1.0, 0.0, 0.0]

    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: MockEmbeddingModel())
    matched = embeddings.match_requirements(
        "Experience:\n• Built Python APIs for production teams.\n"
        "• Designed cloud security controls for enterprise systems.",
        "Requirements:\n- Python development experience required.\n"
        "- Cloud security engineering experience.\n"
        "- Kubernetes deployment experience required.",
    )

    assert abs(matched["semantic_score"] - (2 / 3)) < 1e-12
    assert len(matched["strong_matches"]) == 1
    assert matched["strong_matches"][0]["evidence"].startswith("Built Python APIs")
    assert matched["general_expectations"][0]["evidence"].startswith("Designed cloud security")
    assert matched["strong_matches"][0]["section"] == "Experience"
    assert len(matched["gaps"]) == 1
    assert matched["gaps"][0]["requirement"] == "Kubernetes deployment experience required."
    assert embedded_texts[0].startswith(embeddings.BGE_QUERY_PREFIX)
    assert all(not text.startswith(embeddings.BGE_QUERY_PREFIX) for text in embedded_texts[3:])


def test_skill_gate_marks_absent_framework_as_gap_even_with_high_cosine(monkeypatch):
    class MockEmbeddingModel:
        def embed(self, texts):
            for _ in texts:
                yield [1.0, 0.0]

    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: MockEmbeddingModel())
    result = embeddings.match_requirements(
        "Experience:\n• Built Flask REST APIs for internal services.",
        "Requirements:\n- Django REST Framework development experience required.",
    )

    assert result["strong_matches"] == []
    assert result["partial_matches"] == []
    assert result["gaps"][0]["missing_skills"] == ["django"]
    assert result["gaps"][0]["raw_score"] == 1.0


def test_soft_skills_do_not_cap_present_git_github_requirement(monkeypatch):
    class MockEmbeddingModel:
        def embed(self, texts):
            for _ in texts:
                yield [1.0, 0.0]

    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: MockEmbeddingModel())
    result = embeddings.match_requirements(
        "Experience:\n• Used Git and GitHub to review and merge team code.",
        "Requirements:\nUse Git and GitHub for team collaboration and code review.",
    )

    assert len(result["strong_matches"]) == 1
    assert result["strong_matches"][0]["missing_skills"] == []


def test_github_skills_are_detected_independently_of_github_copilot():
    from resume_screener.skills import extract_skills

    skills = extract_skills(
        "Tools: Git, GitHub, Docker. Used GitHub Copilot to speed up development."
    )

    assert "github" in skills
    assert "github copilot" in skills


def test_github_copilot_alone_does_not_report_github():
    from resume_screener.skills import extract_skills

    skills = extract_skills("Used GitHub Copilot to speed up development.")

    assert "github copilot" in skills
    assert "github" not in skills


def test_standalone_github_does_not_report_github_copilot():
    from resume_screener.skills import extract_skills

    skills = extract_skills("Tools: GitHub")

    assert "github" in skills
    assert "github copilot" not in skills


def test_similarity_thresholds_group_strong_partial_and_gap():
    from resume_screener.config import PARTIAL_MATCH_THRESHOLD, STRONG_MATCH_THRESHOLD

    assert embeddings.classify_similarity(STRONG_MATCH_THRESHOLD) == "Strong"
    assert embeddings.classify_similarity(PARTIAL_MATCH_THRESHOLD) == "Partial"
    assert embeddings.classify_similarity(PARTIAL_MATCH_THRESHOLD - 0.01) == "Gap"
    assert embeddings.coverage_credit(PARTIAL_MATCH_THRESHOLD - 0.01, "Gap") == 0.0
    assert embeddings.coverage_credit(PARTIAL_MATCH_THRESHOLD, "Partial") == 0.40
    assert embeddings.coverage_credit(STRONG_MATCH_THRESHOLD, "Strong") == 0.80
    assert embeddings.coverage_credit(STRONG_MATCH_THRESHOLD + 0.15, "Strong") == 1.0


def test_embedding_batches_are_limited_and_float32():
    batch_sizes = []

    class MockEmbeddingModel:
        def embed(self, texts):
            batch_sizes.append(len(texts))
            for index, _ in enumerate(texts):
                yield [float(index), 1.0]

    vectors = embeddings._embed_texts(MockEmbeddingModel(), [str(i) for i in range(17)])

    assert batch_sizes == [8, 8, 1]
    assert vectors.dtype == "float32"
    assert vectors.shape == (17, 2)


def test_embedding_reloads_once_after_initial_attribute_error(monkeypatch):
    loader_calls = []

    class FailingModel:
        def embed(self, texts):
            raise AttributeError("tokenizer is not initialized")

    class WorkingModel:
        def embed(self, texts):
            for _ in texts:
                yield [1.0, 0.0]

    models = [FailingModel(), WorkingModel()]

    def load_model():
        loader_calls.append(None)
        return models.pop(0)

    monkeypatch.setattr(embeddings, "_embedding_model", None)
    monkeypatch.setattr(embeddings, "get_embedding_model", load_model)
    initial_model = load_model()

    vectors = embeddings._embed_texts(initial_model, ["resume text"])

    assert vectors.tolist() == [[1.0, 0.0]]
    assert len(loader_calls) == 2


def test_always_failing_model_uses_analyzer_fallback(monkeypatch):
    loader_calls = []

    class FailingModel:
        def embed(self, texts):
            raise AttributeError("tokenizer is not initialized")

    def load_model():
        loader_calls.append(None)
        return FailingModel()

    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", True)
    monkeypatch.setattr(embeddings, "_embedding_model", None)
    monkeypatch.setattr(embeddings, "get_embedding_model", load_model)

    results = ResumeAnalyzer().analyze(
        "Experience:\nPython developer with SQL experience.",
        "Requirements:\nBuild Python services and optimize SQL queries.",
    )

    assert results["scoring_mode"] == "tfidf_keyword_fallback"
    assert results["embeddings_used"] is False
    assert len(loader_calls) == 2


def test_successfully_loaded_model_is_cached_after_warmup(monkeypatch):
    import sys
    from types import SimpleNamespace

    constructor_calls = []
    embedded_texts = []

    class MockTextEmbedding:
        def __init__(self, **kwargs):
            constructor_calls.append(kwargs)

        def embed(self, texts):
            embedded_texts.extend(texts)
            yield [1.0, 0.0]

    monkeypatch.setattr(embeddings, "_embedding_model", None)
    monkeypatch.setattr(embeddings, "get_available_memory_mb", lambda: 512.0)
    monkeypatch.setitem(
        sys.modules, "fastembed", SimpleNamespace(TextEmbedding=MockTextEmbedding)
    )

    model = embeddings.get_embedding_model()

    assert model is embeddings.get_embedding_model()
    assert len(constructor_calls) == 1
    assert embedded_texts == ["warmup"]


def test_embed_and_match_paths_build_identical_truncated_queries(monkeypatch):
    monkeypatch.setattr(embeddings, "EMBEDDING_PROFILE", "full")
    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: object())
    monkeypatch.setattr(
        embeddings,
        "segment_resume",
        lambda _resume: [{
            "text": "Worked across product delivery teams.",
            "section": "Experience",
            "skills_only": False,
            "certifications_only": False,
        }],
    )
    embedded_text_batches = []

    def capture_embedding_texts(_model, texts):
        embedded_text_batches.append(texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    monkeypatch.setattr(embeddings, "_embed_texts", capture_embedding_texts)
    requirements = [{
        "text": "Requirements: " + "product delivery experience " * 60,
        "optional": False,
        "skill_groups": [],
        "examples": [],
    }]

    embeddings.embed_requirements(requirements)
    embedded_query_strings = embedded_text_batches.pop(0)
    embeddings.match_requirements(
        "Experience:\nWorked across product delivery teams.",
        "",
        requirements=requirements,
    )
    matched_query_strings = embedded_text_batches[0]

    assert embedded_query_strings == matched_query_strings
    assert len(embedded_query_strings[0]) == embeddings.MAX_EMBEDDING_CHARS
    assert embedded_query_strings[0].startswith(embeddings.BGE_QUERY_PREFIX)


def test_mismatched_prepared_query_vectors_are_ignored_and_recomputed(monkeypatch):
    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: object())
    monkeypatch.setattr(
        embeddings,
        "segment_resume",
        lambda _resume: [{
            "text": "Worked across product delivery teams.",
            "section": "Experience",
            "skills_only": False,
            "certifications_only": False,
        }],
    )
    embedded_text_batches = []
    warnings = []

    def capture_embedding_texts(_model, texts):
        embedded_text_batches.append(texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    monkeypatch.setattr(embeddings, "_embed_texts", capture_embedding_texts)
    monkeypatch.setattr(embeddings.logger, "warning", warnings.append)
    requirements = [{
        "text": "Coordinate product delivery with teams effectively.",
        "optional": False,
        "skill_groups": [],
        "examples": [],
    }]

    embeddings.match_requirements(
        "Experience:\nWorked across product delivery teams.",
        "",
        requirements=requirements,
        prepared_query_vectors=np.ones((2, 2), dtype=np.float32),
    )

    assert embedded_text_batches[0] == embeddings._build_query_strings(requirements)
    assert len(embedded_text_batches) == 2
    assert warnings and "row count" in warnings[0]


def test_partial_cosine_is_preserved_for_general_expectations(monkeypatch):
    from resume_screener import config

    monkeypatch.setattr(embeddings, "EMBEDDING_PROFILE", "full")
    monkeypatch.setattr(
        embeddings, "PARTIAL_MATCH_THRESHOLD", config.MATCH_THRESHOLDS["full"]["partial"]
    )
    monkeypatch.setattr(
        embeddings, "STRONG_MATCH_THRESHOLD", config.MATCH_THRESHOLDS["full"]["strong"]
    )

    class MockEmbeddingModel:
        def embed(self, texts):
            for text in texts:
                if text.startswith(embeddings.BGE_QUERY_PREFIX):
                    yield [1.0, 0.0]
                else:
                    yield [0.62, (1 - 0.62**2) ** 0.5]

    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: MockEmbeddingModel())
    result = embeddings.match_requirements(
        "Experience:\n• Coordinate work across product groups and support organizations.",
        "Requirements:\n- Collaborate with product stakeholders and support teams.",
    )

    assert result["strong_matches"] == []
    assert result["partial_matches"] == []
    assert len(result["general_expectations"]) == 1
    assert result["general_expectations"][0]["status"] == "Partial"
    assert result["general_expectations"][0]["score"] > 0


def test_soft_and_cultural_requirements_are_not_scored_as_gaps(monkeypatch):
    class MockEmbeddingModel:
        def embed(self, texts):
            for _ in texts:
                yield [1.0, 0.0]

    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: MockEmbeddingModel())
    requirements = [
        "Continuously learn new technologies.",
        "Work with senior developers.",
        "We believe modern developers learn together.",
    ]
    result = embeddings.match_requirements(
        "Experience:\nBuilt and maintained production services.",
        "Requirements:\n" + "\n".join(f"- {line}" for line in requirements),
    )

    assert result["gaps"] == []
    assert {item["requirement"] for item in result["general_expectations"]} == set(requirements)
    assert result["semantic_score"] == 1.0
    assert result["gaps"] == []


def test_analyze_empty_input_is_safe(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", False)
    results = ResumeAnalyzer().analyze("", "")

    assert results["overall_score"] == 0.0
    assert results["embeddings_used"] is False
    assert results["scoring_mode"] == "tfidf_keyword_fallback"


def test_analyze_disabled_embeddings_uses_fallback_weights(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", False)
    results = ResumeAnalyzer().analyze("Python developer with SQL", "Python and SQL required")

    assert results["tfidf_score"] > 0
    assert results["keyword_score"] > 0
    assert results["overall_score"] == round(
        results["skill_coverage"] * FALLBACK_SKILL_WEIGHT
        + results["tfidf_score"] * FALLBACK_TFIDF_WEIGHT
        + results["keyword_score"] * FALLBACK_KEYWORD_WEIGHT,
        4,
    )
    assert results["embeddings_used"] is False
    assert "disabled" in results["embedding_message"]
    assert results["scoring_mode"] == "tfidf_keyword_fallback"


def test_analyze_embedding_failure_falls_back_cleanly(monkeypatch):
    def fail_matching(_resume, _jd, **_kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", True)
    monkeypatch.setattr(analyzer_module.embeddings, "match_requirements", fail_matching)
    results = ResumeAnalyzer().analyze(
        "Python developer", "Python role development experience required"
    )

    assert results["overall_score"] == round(
        results["skill_coverage"] * FALLBACK_SKILL_WEIGHT
        + results["tfidf_score"] * FALLBACK_TFIDF_WEIGHT
        + results["keyword_score"] * FALLBACK_KEYWORD_WEIGHT,
        4,
    )
    assert results["scoring_mode"] == "tfidf_keyword_fallback"
    assert "could not be loaded or run" in results["embedding_message"]


def test_profile_selects_lite_and_full_models(monkeypatch):
    monkeypatch.setattr(embeddings, "EMBEDDING_MODEL_LITE", "mock/lite")
    monkeypatch.setattr(embeddings, "EMBEDDING_MODEL", "mock/full")

    assert embeddings.get_embedding_model_name("lite") == "mock/lite"
    assert embeddings.get_embedding_model_name("full") == "mock/full"


def test_profile_switch_loads_one_mocked_model(monkeypatch):
    import sys
    from types import SimpleNamespace

    constructor_calls = []

    class MockTextEmbedding:
        def __init__(self, **kwargs):
            constructor_calls.append(kwargs)

        def embed(self, texts):
            for _ in texts:
                yield [1.0, 0.0]

    monkeypatch.setattr(embeddings, "EMBEDDING_PROFILE", "lite")
    monkeypatch.setattr(embeddings, "_embedding_model", None)
    monkeypatch.setattr(embeddings, "get_available_memory_mb", lambda: 512.0)
    monkeypatch.setitem(
        sys.modules, "fastembed", SimpleNamespace(TextEmbedding=MockTextEmbedding)
    )

    model = embeddings.get_embedding_model()

    assert model is embeddings.get_embedding_model()
    assert constructor_calls == [{
        "model_name": embeddings.EMBEDDING_MODEL_LITE,
        "threads": 1,
        "providers": ["CPUExecutionProvider"],
        "lazy_load": True,
    }]


def test_low_memory_uses_fallback_with_clear_notice(monkeypatch):
    import sys
    from types import SimpleNamespace

    constructor_calls = []

    class MockTextEmbedding:
        def __init__(self, **kwargs):
            constructor_calls.append(kwargs)

    monkeypatch.setitem(
        sys.modules, "fastembed", SimpleNamespace(TextEmbedding=MockTextEmbedding)
    )
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", True)
    monkeypatch.setattr(embeddings, "_embedding_model", None)
    monkeypatch.setattr(embeddings, "get_available_memory_mb", lambda: 32.0)
    results = ResumeAnalyzer().analyze(
        "EXPERIENCE\nPython developer with SQL experience.",
        "Requirements:\nBuild Python services and optimize SQL queries.",
    )

    assert results["embeddings_used"] is False
    assert results["scoring_mode"] == "tfidf_keyword_fallback"
    assert "only 32 MB" in results["embedding_message"]
    assert "fallback was used" in results["embedding_message"]
    assert constructor_calls == []


def test_analyze_uses_configured_embedding_weights(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", True)
    monkeypatch.setattr(
        analyzer_module.embeddings,
        "match_requirements",
        lambda _resume, _jd, requirements=None, ignored_lines=None: {
            "semantic_score": 0.6,
            "strong_matches": [{"requirement": "Python", "evidence": "Python work", "score": 0.6}],
            "partial_matches": [],
            "gaps": [],
            "general_expectations": [],
            "ignored_lines": ignored_lines or [],
            "requirements": requirements or [],
            "raw_match_scores": [],
        },
    )
    results = ResumeAnalyzer().analyze(
        "Python developer", "Python role development experience required"
    )

    assert results["overall_score"] == round(
        0.6 * SEMANTIC_WEIGHT
        + results["skill_coverage"] * SKILL_WEIGHT
        + results["keyword_score"] * KEYWORD_WEIGHT
        + results["tfidf_score"] * TFIDF_WEIGHT,
        4,
    )
    assert results["semantic_score"] == 0.6
    assert results["scoring_mode"] == "semantic_embeddings"


def test_prepared_job_description_embeddings_are_reused_for_each_resume(monkeypatch):
    requirement = {
        "text": "Python development experience required",
        "optional": False,
        "skill_groups": [],
        "examples": [],
    }
    query_vectors = object()
    embedding_calls = []
    match_calls = []
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", True)
    monkeypatch.setattr(
        analyzer_module.embeddings,
        "filter_job_description",
        lambda _jd: ([requirement], []),
    )
    monkeypatch.setattr(
        analyzer_module.embeddings,
        "embed_requirements",
        lambda requirements: embedding_calls.append(requirements) or query_vectors,
    )

    def fake_match(_resume, _jd, **kwargs):
        match_calls.append(kwargs)
        return {
            "semantic_score": 0.8,
            "strong_matches": [],
            "partial_matches": [],
            "gaps": [],
            "general_expectations": [],
            "ignored_lines": [],
            "raw_match_scores": [],
        }

    monkeypatch.setattr(analyzer_module.embeddings, "match_requirements", fake_match)
    analyzer = ResumeAnalyzer()
    prepared = analyzer.prepare_job_description("Python role", precompute_embeddings=True)

    analyzer.analyze("Python engineer", "Python role", prepared)
    analyzer.analyze("Another Python engineer", "Python role", prepared)

    assert len(embedding_calls) == 1
    assert [call["prepared_query_vectors"] for call in match_calls] == [
        query_vectors,
        query_vectors,
    ]


def test_analyze_scores_only_filtered_requirement_text(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", False)
    analyzer = ResumeAnalyzer()
    scored_jd = {}

    def capture_tfidf(_resume, jd):
        scored_jd["tfidf"] = jd
        return 0.25

    def capture_keyword(_resume, jd):
        scored_jd["keyword"] = jd
        return 0.5

    monkeypatch.setattr(analyzer, "tfidf_similarity", capture_tfidf)
    monkeypatch.setattr(analyzer, "keyword_score", capture_keyword)
    results = analyzer.analyze(
        "Python developer with Django experience",
        "About Us:\nWe make great software for millions.\n"
        "Requirements:\nBuild reliable Python web applications for customers.\n"
        "Benefits:\nUnlimited vacation and health insurance provided.",
    )

    assert scored_jd["tfidf"] == scored_jd["keyword"]
    assert scored_jd["tfidf"] == "Build reliable Python web applications for customers."
    assert results["requirement_count"] == 1
    assert results["raw_jd_token_count"] > results["jd_token_count"]


def test_pytest_is_recognised_in_job_description_and_resume(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", False)

    assert "pytest" in extract_skills("Wrote unit tests with pytest for the billing service.")
    result = ResumeAnalyzer().analyze(
        "Skills:\nPython, pytest, Docker",
        "Requirements:\nExperience writing tests with pytest.\nPython required.",
    )

    assert "pytest" in result["required_technical_skills"]
    assert "pytest" in result["matched_skills"]


def test_donut_counts_follow_analyzer_group_counts_for_or_group(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", False)
    result = ResumeAnalyzer().analyze(
        "Python developer. Built APIs with FastAPI and Flask. Used Docker.",
        "Requirements:\nPython required.\nExperience with FastAPI or Flask.\nKubernetes required.",
    )

    matched_groups = result["matched_skill_group_count"]
    required_groups = result["required_skill_group_count"]
    assert required_groups == 3
    assert matched_groups == 2
    assert result["skill_coverage"] == pytest.approx(matched_groups / required_groups)
    # Counting matched skill names would over-count the alternative group (3 names vs 2 groups).
    assert len(result["matched_skills"]) == 3

    figure = plot_skill_chart(matched_groups, required_groups - matched_groups)
    values = list(figure.data[0].values)
    assert values == [matched_groups, required_groups - matched_groups]
    assert values[0] / sum(values) == pytest.approx(result["skill_coverage"])
    assert figure.layout.annotations[0].text == f"{matched_groups}/{required_groups}"


def test_optional_skills_do_not_change_donut_counts(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EMBEDDINGS_ENABLED", False)
    resume = "Python developer with FastAPI experience."
    base = ResumeAnalyzer().analyze(
        resume,
        "Requirements:\nPython required.\nFastAPI or Flask experience.",
    )
    with_optional = ResumeAnalyzer().analyze(
        resume,
        "Requirements:\nPython required.\nFastAPI or Flask experience.\nPreferred: Kubernetes.",
    )

    assert "kubernetes" in with_optional["optional_missing_skills"]
    assert with_optional["required_skill_group_count"] == base["required_skill_group_count"]
    assert with_optional["matched_skill_group_count"] == base["matched_skill_group_count"]
    assert with_optional["skill_coverage"] == base["skill_coverage"]

    base_figure = plot_skill_chart(
        base["matched_skill_group_count"],
        base["required_skill_group_count"] - base["matched_skill_group_count"],
    )
    optional_figure = plot_skill_chart(
        with_optional["matched_skill_group_count"],
        with_optional["required_skill_group_count"] - with_optional["matched_skill_group_count"],
    )
    assert list(base_figure.data[0].values) == list(optional_figure.data[0].values)