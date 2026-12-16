[![CI](https://github.com/ashutosh8950/ai-resume-screener/actions/workflows/ci.yml/badge.svg)](https://github.com/ashutosh8950/ai-resume-screener/actions/workflows/ci.yml)

# AI Resume Screener

Compare a resume with a job description using local semantic embeddings, requirement-level evidence, skill coverage, keyword matching, and TF-IDF. The app runs locally; analysis does not require an API key, with Gemini available optionally.

[Live demo](https://ai-resume-screener-w6h3.onrender.com)

Deployed on Render's free tier (memory use on the 512 MB tier is not benchmarked in this repo). The instance may sleep when idle and take 1-2 minutes to wake.

Gemini suggestions are optional. Add a free Gemini API key in the sidebar for the current session; without a key, rule-based suggestions are available every time. A `GEMINI_API_KEY` environment variable is also supported.

## Features

- **Free semantic embeddings:** FastEmbed runs the lite MiniLM profile locally through ONNX Runtime, without a paid embedding API.
- **Requirement-to-evidence matching:** requirements are classified into Strong, Partial, and Gaps evidence rows with the best matching resume passage and match rationale.
- **Skill-gap analysis:** see required technical skills found in the resume and skills that appear to be missing.
- **Rule-based suggestions by default:** deterministic suggestions are available without Gemini and remain the fallback when a Gemini request fails. Optional Gemini suggestions use a key provided per session.
- **Batch Mode:** use one resume, pasted or uploaded once, against 2 to 6 job descriptions. The app ranks roles as cards by overall score and shows skill metrics; expand a role to inspect matched and missing skills.
- **Bulk Resumes:** upload up to 10 PDF resumes (5 MB each) against one job description to get ranked cards with overall and semantic scores, skill coverage, strong/partial/gap counts, and top missing skills; inspect per-resume evidence details and export CSV with spreadsheet-formula-injection protection.
- **PDF input:** upload a resume PDF up to the configured size and page limits, or paste resume text.
- **Memory-aware embedding fallback:** embeddings are skipped when the configured 192 MB free-memory guard is triggered; skill/keyword/TF-IDF fallback scoring is used.

### UI

- Newsreader serif display type and IBM Plex Mono support a restrained dark interface.
- The result profile pairs the overall score with a 0–100 scale and cutoff ticks at 40 and 65.
- Evidence rows show the best matching passage on a 0–1 cosine scale with markers for the configured Partial and Strong thresholds.
- Batch and Bulk results use ranked cards with compact metric ledgers; charts use a muted palette.
- The skill-gap panel notes missing skills from Preferred sections that are optional and not counted as required skills.

## How scoring works

When semantic embeddings are available, the overall score combines:

| Signal | Weight |
|---|---:|
| Semantic requirement coverage | 55% |
| Technical skill coverage | 30% |
| Keyword match | 7.5% |
| TF-IDF similarity | 7.5% |

Semantic matching compares job requirements with resume evidence. Skill coverage checks required technical skill groups, keyword matching measures shared terms, and TF-IDF measures term-weighted similarity over filtered job-description requirements. Batch Mode ranks jobs by unrounded overall score, then skill coverage, then semantic score.

If embeddings are disabled, unavailable, or skipped because of memory pressure, the app uses the fallback score:

| Signal | Fallback weight |
|---|---:|
| Technical skill coverage | 50% |
| Keyword match | 25% |
| TF-IDF similarity | 25% |

## Evaluation and limitations

- **No labelled evaluation.** The match score uses configured heuristic weights; it is not a probability or measured accuracy. This repo has no labelled resume-to-job benchmark, so accuracy, precision, and recall are not reported.
- **Weights and thresholds.** The configured weights (0.55 semantic, 0.30 skills, 0.075 keyword, 0.075 TF-IDF) are in `resume_screener/config.py`; their selection rationale is not recorded. `scripts/calibrate.py` contains 27 hand-written requirement/evidence pairs and a procedure for suggesting cosine thresholds from them, but it does not use a held-out set. No saved calibration run ties the configured threshold values to a particular output.
- **Strong / Moderate / Weak bands** use fixed overall-score cutoffs (65 / 40) in `app.py`. These are not validated hiring thresholds.
- **Score depends on named skills.** The score can depend on how many technical skills the job description names; for example, a job description naming a single technical skill gives skill coverage 1/1 = 100%, so a very short resume can still reach the Strong band (65+).
- **Evidence-based means passages.** When semantic matching is active and eligible resume passages exist, requirements are compared with those passages and the UI shows the best passage and cosine score. It does not explain the embedding model's internals.
- **Resume sections.** Semantic evidence is searched under recognised section headings such as Summary, Skills, or Experience. If no recognised heading exists, the whole non-empty resume is treated as an experience section. Text before the first recognised section heading is not used as semantic evidence, but it still counts in keyword, TF-IDF and skill metrics.
- **Contact redaction.** Displayed evidence snippets, suggestion bullets, PDF previews, debug match evidence, and Gemini summaries apply best-effort redaction to email addresses, phone numbers, and URLs. It does not remove names or street addresses.
- **Skill coverage** uses 122 technical entries from the fixed vocabulary (134 total entries in `skills.json`, including soft skills). Skills outside the technical vocabulary are not counted; Kafka and GraphQL are absent. Explicit `or`, `and/or`, and `/` connect alternatives, so any one alternative is enough. A list introduced by `e.g.`, `such as`, or `for example` is treated as one group of examples, but those example-list skills do not count toward skill coverage; these lines are optional (half weight) in semantic coverage. Commas and plain `and` make each listed skill separately required. In a mixed expression such as "Python or Java and SQL", the `and` ends the alternative group, leaving SQL separately required.
- **Language and files.** There is no language detection or multilingual evaluation; keyword matching and tokenization are English-oriented. Scanned/image-only PDFs are rejected because only selectable text is supported. Default limits are 5 MB, 10 pages, and 20,000 characters.
- **Gemini (optional).** When a key is provided, Gemini receives a short structured summary containing missing skills, partial requirement text with brief evidence snippets, gap requirement text, and the keyword score. The full resume and job description are not sent.
- **Tests.** The standard suite reports 162 passed and 1 skipped. The skipped test runs the real BGE model and is opt-in (`RUN_SLOW_TESTS=1`); CI does not set that variable. Fixture analyzer tests use mocked embedding vectors.
- **Hosting.** The live demo may sleep when idle; waking can take 1-2 minutes.

## Tech stack

- Python 3.11
- Streamlit
- FastEmbed and ONNX Runtime for local CPU embeddings
- scikit-learn for TF-IDF and cosine similarity
- pandas and Plotly for result tables and charts
- Gemini API via `requests` for optional suggestions
- pytest for automated tests
- ruff for lint checks (E9 and F rules only; see `ruff.toml`)

## Run locally

Clone the repository and create a virtual environment:

```powershell
git clone https://github.com/ashutosh8950/ai-resume-screener.git
cd ai-resume-screener
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate the environment with:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the application dependencies and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Run tests

Install the development dependencies and run pytest:

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest -q
```

CI runs the lint command before pytest. The suite currently has 162 passing tests and 1 skipped.

## Deployment (Render)

- Deploy settings live in the Render dashboard; this repository has no `render.yaml` or `Procfile`.
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Python version: 3.11.9. `.python-version` contains `3.11.9`, and `runtime.txt` contains `python-3.11.9`.
- Auto-deploy runs on each commit to `main`. Including `[skip render]` in the commit message skips the deploy.
- The free instance spins down when idle; the first request can take 50 seconds or more. Dashboard limits are 512 MB memory and 0.15 CPU, and memory use has not been benchmarked.

## Project structure

```text
app.py
resume_screener/
	__init__.py
	analyzer.py
	bulk.py  # Upload limits, ranking, and safe CSV export
	config.py
	embeddings.py
	llm.py
	logger.py
	pdf_parser.py
	skills.py
	suggestions.py
	text_utils.py
	ui_helpers.py
	visualizer.py
	skills.json
	suggestions.json
tests/
	fixtures/
	test_analyzer.py
	test_app_compiles.py
	test_bulk.py
	test_fixture_screener.py
	test_pdf_parser.py
	test_suggestions.py
	test_text_utils.py
	test_ui_helpers.py
	test_ui_helpers_leaderboard.py
	test_visualizer.py
scripts/
	calibrate.py
	measure_memory.py
.github/workflows/ci.yml
requirements.txt
requirements-dev.txt
ruff.toml
runtime.txt
.python-version
