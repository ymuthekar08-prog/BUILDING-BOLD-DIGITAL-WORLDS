# BUILDING-BOLD-DIGITAL-WORLDS
file:///C:/Users/yashm/AppData/Local/Temp/2d90ab08-161d-4a15-bf40-da2303b25ae2_yash_retro_portfolio.zip.ae2/index.html#levels

# CareerCompass AI

**CareerCompass AI** is an intelligent career guidance agent built with Python, Streamlit, Pandas, TF-IDF Cosine Similarity, Plotly, and SQLite. It helps students and job seekers across 10 diverse fields—IT, Engineering, Business, Finance, Healthcare, Design, Education, Law, Media, and Entrepreneurship—discover suitable careers, understand why they match, analyze skill gaps, and follow a 5-stage learning roadmap.

## Key Features

- **Guided Multi-Section Assessment:** Evaluates education, skills (1–5 proficiency), interests, strengths, and work preferences with graceful handling of optional fields.
- **Hybrid Recommendation Engine:** Combines a 5-factor rule-based engine (70%: Skills 35%, Interests 30%, Education 15%, Strengths 10%, Work Preferences 10%) with content-based TF-IDF + Cosine Similarity (30%).
- **Explainable Recommendations:** Shows matched skills, matched interests, relevant strengths, education alignment, and skills to improve.
- **30-Career Catalogue (`data/careers.json` & `data/skills.json`):** Covers 30 careers across 10 categories with 60 standardized skills.
- **Skill Gap Analysis:** Separates matched, developing, and missing skills while distinguishing *essential* from *useful* and *optional* requirements.
- **5-Stage Learning Roadmap:** Generates tasks across Foundations, Core Skills, Applied Practice, Portfolio Projects, and Career Preparation.
- **Local SQLite Persistence:** Saves assessments, recommendations, selected careers, and roadmap task completion locally.
- **Light & Dark Themes:** Minimal, responsive interface with persistent Light/Dark mode switching.

## Technology Stack

- **Language:** Python 3.11+
- **Frontend:** Streamlit
- **Data & ML:** Pandas, NumPy, Scikit-learn (`TfidfVectorizer`, `cosine_similarity` with NumPy fallback)
- **Visualization:** Plotly
- **Database:** SQLite (`sqlite3`)
- **Testing:** Unittest / Pytest

## Installation & Running Locally

```bash
cd CareerCompass-AI
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Running Tests

```bash
# Using Python unittest
python3 -m unittest discover -s tests -v

# Or using pytest
pytest -v
```

## Folder Structure

```text
CareerCompass-AI/
├── app.py
├── requirements.txt
├── README.md
├── PROJECT_PLAN.md
├── PROGRESS.md
├── ERROR_LOG.md
├── data/
│   ├── careers.json
│   └── skills.json
├── src/
│   ├── __init__.py
│   ├── profile_manager.py
│   ├── assessment.py
│   ├── recommendation_engine.py
│   ├── ml_similarity.py
│   ├── skill_gap_analyzer.py
│   ├── roadmap_generator.py
│   ├── database.py
│   └── ui_components.py
├── pages/
│   ├── 1_Assessment.py
│   ├── 2_Career_Matches.py
│   ├── 3_Career_Explorer.py
│   ├── 4_Skill_Gaps.py
│   ├── 5_Learning_Roadmap.py
│   ├── 6_My_Progress.py
│   └── 7_Settings_About.py
├── assets/styles/theme.css
├── tests/
├── reports/screenshots/
└── docs/project_report.md
```

## Limitations

- Match scores represent similarity to the 30-career catalogue, not probabilities of employment or future job performance.
- The initial version runs as a local single-user application without external job-market APIs.
- In offline environments without `streamlit` / `plotly` / `scikit-learn` pre-installed, backend logic, SQLite persistence, and the NumPy TF-IDF engine remain fully runnable and tested via `unittest`.
