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

streamlit>=1.36.0,<2.0.0
pandas>=2.2.0,<3.0.0
numpy>=1.26.0,<3.0.0
scikit-learn>=1.4.0,<2.0.0
plotly>=5.20.0,<6.0.0
pytest>=8.0.0,<9.0.0


"""CareerCompass AI — Live FastAPI Web Application (runs locally without Streamlit)."""

from __future__ import annotations

import html
from typing import Any

import uvicorn
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from src.assessment import build_assessment_profile
from src.database import (
    get_assessments,
    get_progress_records,
    get_roadmap_tasks,
    init_db,
    save_assessment,
    save_roadmap_tasks,
    update_selected_career,
    update_task_completion,
)
from src.profile_manager import (
    ACTIVITY_OPTIONS,
    COLLABORATION_OPTIONS,
    EDUCATION_LEVELS,
    ENVIRONMENT_OPTIONS,
    INTEREST_OPTIONS,
    STRENGTH_OPTIONS,
    get_skill_lookup,
    load_careers,
    load_skills,
)
from src.recommendation_engine import recommend_careers
from src.roadmap_generator import STAGE_NAMES, generate_learning_roadmap
from src.skill_gap_analyzer import analyze_skill_gaps

app = FastAPI(title="CareerCompass AI")


@app.on_event("startup")
def _startup() -> None:
    init_db()


def _get_session(request: Request) -> dict[str, Any]:
    theme = request.cookies.get("cc_theme", "Light")
    if theme not in ("Light", "Dark"):
        theme = "Light"
    aid_raw = request.cookies.get("cc_assessment_id", "")
    aid = int(aid_raw) if aid_raw.isdigit() else None
    cid = request.cookies.get("cc_career_id", "") or None
    try:
        rw = float(request.cookies.get("cc_rule_weight", "0.70"))
    except ValueError:
        rw = 0.70
    rw = max(0.0, min(1.0, rw))
    mw = round(1.0 - rw, 2)
    return {"theme": theme, "assessment_id": aid, "career_id": cid, "rule_weight": rw, "ml_weight": mw}


def _get_active_assessment(aid: int | None) -> dict[str, Any] | None:
    assessments = get_assessments()
    if not assessments:
        return None
    if aid is not None:
        for item in assessments:
            if item["assessment_id"] == aid:
                return item
    return assessments[0]


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def _render_layout(title: str, active_nav: str, body_html: str, session: dict[str, Any]) -> HTMLResponse:
    is_dark = session["theme"] == "Dark"
    theme_cls = "dark" if is_dark else "light"
    next_theme = "Light" if is_dark else "Dark"

    nav_items = [
        ("/", "Home", "home"),
        ("/assessment", "Assessment", "assessment"),
        ("/matches", "Career Matches", "matches"),
        ("/explorer", "Career Explorer", "explorer"),
        ("/skill-gaps", "Skill Gaps", "skill-gaps"),
        ("/roadmap", "Learning Roadmap", "roadmap"),
        ("/progress", "My Progress", "progress"),
        ("/settings", "Settings / About", "settings"),
    ]
    nav_links = "".join(
        f'<a href="{href}" class="nav-link {"active" if key == active_nav else ""}">{_esc(label)}</a>'
        for href, label, key in nav_items
    )

    page = f"""<!DOCTYPE html>
<html lang="en" class="{theme_cls}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{_esc(title)} — CareerCompass AI</title>
<style>
  :root {{
    --bg: #F5F5F7;
    --card: #FFFFFF;
    --card-alt: #FAFAFC;
    --text: #1D1D1F;
    --muted: #6E6E73;
    --border: #E5E5EA;
    --accent: #0071E3;
    --accent-soft: rgba(0, 113, 227, 0.10);
    --success: #248A3D;
    --success-bg: rgba(36, 138, 61, 0.10);
    --warn: #B25000;
    --warn-bg: rgba(178, 80, 0, 0.10);
    --danger: #D70015;
    --danger-bg: rgba(215, 0, 21, 0.10);
    --shadow: 0 2px 10px rgba(0,0,0,0.04);
  }}
  html.dark {{
    --bg: #161618;
    --card: #222226;
    --card-alt: #2A2A2E;
    --text: #F5F5F7;
    --muted: #A1A1A6;
    --border: #38383C;
    --accent: #2997FF;
    --accent-soft: rgba(41, 151, 255, 0.14);
    --success: #30D158;
    --success-bg: rgba(48, 209, 88, 0.14);
    --warn: #FF9F0A;
    --warn-bg: rgba(255, 159, 10, 0.14);
    --danger: #FF453A;
    --danger-bg: rgba(255, 69, 58, 0.14);
    --shadow: 0 4px 14px rgba(0,0,0,0.28);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .shell {{
    display: flex;
    min-height: 100vh;
  }}
  .sidebar {{
    width: 248px;
    flex-shrink: 0;
    background: var(--card);
    border-right: 1px solid var(--border);
    padding: 1.4rem 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
  }}
  .brand {{
    font-size: 1.12rem;
    font-weight: 700;
    padding: 0 0.6rem 0.75rem 0.6rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.5rem;
    letter-spacing: -0.01em;
  }}
  .nav-link {{
    display: block;
    padding: 0.55rem 0.75rem;
    border-radius: 10px;
    color: var(--muted);
    text-decoration: none;
    font-size: 0.94rem;
    font-weight: 500;
    transition: all 0.15s ease;
  }}
  .nav-link:hover {{ background: var(--accent-soft); color: var(--text); }}
  .nav-link.active {{ background: var(--accent); color: #FFFFFF; }}
  .theme-box {{
    margin-top: auto;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
  }}
  .content {{
    flex: 1;
    max-width: 1080px;
    padding: 2rem 2.2rem 3.5rem 2.2rem;
    margin: 0 auto;
    width: 100%;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
  }}
  .hero {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 2rem 2.2rem;
    box-shadow: var(--shadow);
    margin-bottom: 1.4rem;
  }}
  .hero h1 {{ margin: 0 0 0.5rem 0; font-size: 2rem; letter-spacing: -0.02em; }}
  h1, h2, h3, h4 {{ margin-top: 0; color: var(--text); }}
  .muted {{ color: var(--muted); font-size: 0.94rem; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.85rem; margin-bottom: 1rem; }}
  .metric {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.9rem 1rem;
  }}
  .metric-label {{ font-size: 0.8rem; color: var(--muted); }}
  .metric-value {{ font-size: 1.5rem; font-weight: 700; margin-top: 0.15rem; }}
  .btn {{
    display: inline-block;
    padding: 0.58rem 1.1rem;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    text-decoration: none;
    font-size: 0.92rem;
    font-weight: 500;
    cursor: pointer;
  }}
  .btn-primary {{ background: var(--accent); color: #FFFFFF; border: none; }}
  .btn-sm {{ padding: 0.42rem 0.85rem; font-size: 0.85rem; }}
  .badge {{
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: var(--accent-soft);
    color: var(--accent);
    margin-right: 0.35rem;
  }}
  .badge-essential {{ background: var(--danger-bg); color: var(--danger); }}
  .badge-useful {{ background: var(--warn-bg); color: var(--warn); }}
  .badge-optional {{ background: var(--card-alt); color: var(--muted); border: 1px solid var(--border); }}
  .badge-ok {{ background: var(--success-bg); color: var(--success); }}
  .notice {{
    background: var(--accent-soft);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    font-size: 0.9rem;
    margin-bottom: 1rem;
  }}
  .error-box {{
    background: var(--danger-bg);
    color: var(--danger);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
    font-weight: 500;
  }}
  input[type="text"], select {{
    width: 100%;
    padding: 0.55rem 0.75rem;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 0.94rem;
    margin-top: 0.25rem;
  }}
  label {{ font-size: 0.88rem; font-weight: 500; display: block; margin-bottom: 0.3rem; }}
  .chip-grid {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.4rem 0 0.8rem 0; }}
  .chip-check {{
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.4rem 0.75rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--card-alt);
    font-size: 0.86rem;
    cursor: pointer;
    margin: 0;
  }}
  .bar-track {{
    width: 100%;
    height: 10px;
    background: var(--border);
    border-radius: 999px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    background: var(--accent);
    border-radius: 999px;
  }}
  .topbar-mobile {{ display: none; }}
  @media (max-width: 900px) {{
    .shell {{ flex-direction: column; }}
    .sidebar {{ width: 100%; border-right: none; border-bottom: 1px solid var(--border); flex-direction: row; flex-wrap: wrap; align-items: center; padding: 0.8rem 1rem; }}
    .brand {{ border-bottom: none; margin-bottom: 0; padding: 0 0.6rem 0 0; }}
    .theme-box {{ margin-top: 0; margin-left: auto; border-top: none; padding-top: 0; }}
    .content {{ padding: 1.25rem 1rem; }}
    .grid-3, .grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  @media (max-width: 600px) {{
    .grid-3, .grid-2, .grid-4 {{ grid-template-columns: 1fr; }}
    .hero {{ padding: 1.3rem; }}
    .hero h1 {{ font-size: 1.6rem; }}
  }}
</style>
</head>
<body>
<div class="shell">
  <aside class="sidebar">
    <div class="brand">🧭 CareerCompass AI</div>
    {nav_links}
    <div class="theme-box">
      <form method="post" action="/theme">
        <input type="hidden" name="next_url" value="{_esc(request_path_placeholder(active_nav))}" />
        <input type="hidden" name="theme" value="{next_theme}" />
        <button type="submit" class="btn btn-sm" style="width:100%;">Switch to {next_theme} Mode</button>
      </form>
    </div>
  </aside>
  <main class="content">
    {body_html}
  </main>
</div>
</body>
</html>"""
    return HTMLResponse(content=page)


def request_path_placeholder(active_nav: str) -> str:
    mapping = {
        "home": "/",
        "assessment": "/assessment",
        "matches": "/matches",
        "explorer": "/explorer",
        "skill-gaps": "/skill-gaps",
        "roadmap": "/roadmap",
        "progress": "/progress",
        "settings": "/settings",
    }
    return mapping.get(active_nav, "/")


@app.post("/theme")
def toggle_theme(theme: str = Form("Light"), next_url: str = Form("/")):
    target = next_url if next_url.startswith("/") else "/"
    resp = RedirectResponse(url=target, status_code=303)
    resp.set_cookie("cc_theme", "Dark" if theme == "Dark" else "Light", max_age=86400 * 30)
    return resp


@app.get("/", response_class=HTMLResponse)
def home_page(request: Request):
    session = _get_session(request)
    body = """
    <div class="hero">
      <h1>CareerCompass AI</h1>
      <p class="muted">
        An intelligent career guidance agent that evaluates your education, skills, interests,
        strengths, and work preferences to recommend fitting career paths, uncover skill gaps,
        and generate a 5-stage learning roadmap.
      </p>
      <div style="display:flex; gap:0.75rem; flex-wrap:wrap; margin-top:1.1rem;">
        <a href="/assessment" class="btn btn-primary">Start Assessment</a>
        <a href="/explorer" class="btn">Explore 30 Careers</a>
      </div>
    </div>
    <h3>Core Capabilities</h3>
    <div class="grid-3">
      <div class="card">
        <h4>Hybrid Career Recommendations</h4>
        <p class="muted">Combines 70% weighted rule-based scoring with 30% TF-IDF cosine similarity across 30 careers in 10 fields.</p>
      </div>
      <div class="card">
        <h4>Skill Gap Analysis</h4>
        <p class="muted">Compares your proficiency (1–5) against target requirements and separates essential from useful/optional skills.</p>
      </div>
      <div class="card">
        <h4>5-Stage Learning Roadmap</h4>
        <p class="muted">Generates actionable tasks across Foundations, Core Skills, Applied Practice, Portfolio Projects, and Career Prep.</p>
      </div>
    </div>
    <div class="card">
      <h3>How CareerCompass AI Works</h3>
      <p class="muted" style="margin-bottom:0;">
        <strong>1. Rule-Based Scoring (70%):</strong> Skills (35%), Interests (30%), Education (15%), Strengths (10%), Work Preferences (10%).<br>
        <strong>2. Content-Based ML Similarity (30%):</strong> TF-IDF vectorization + cosine similarity between your profile and career descriptions.<br>
        <strong>3. Local Persistence:</strong> Assessments and roadmap progress are stored locally in SQLite without external API keys.
      </p>
    </div>
    <div class="notice">
      Match scores reflect similarity to our 30-career catalogue. They are exploratory guidance—not predictions of employment or future performance.
    </div>
    """
    return _render_layout("Home", "home", body, session)


@app.get("/assessment", response_class=HTMLResponse)
def assessment_page(request: Request, error: str = ""):
    session = _get_session(request)
    skills = load_skills()

    default_edu = "Undergraduate (Bachelor's)"
    edu_opts = "".join(
        f'<option value="{_esc(lvl)}" {"selected" if lvl == default_edu else ""}>{_esc(lvl)}</option>'
        for lvl in EDUCATION_LEVELS
    )
    interest_chips = "".join(
        f'<label class="chip-check"><input type="checkbox" name="interests" value="{_esc(i)}" /> {_esc(i)}</label>'
        for i in INTEREST_OPTIONS
    )
    strength_chips = "".join(
        f'<label class="chip-check"><input type="checkbox" name="strengths" value="{_esc(s)}" /> {_esc(s)}</label>'
        for s in STRENGTH_OPTIONS
    )

    skill_rows = []
    for s in skills:
        sid = s["skill_id"]
        skill_rows.append(
            f"""
            <div style="display:flex; align-items:center; justify-content:space-between; gap:0.75rem; padding:0.45rem 0.6rem; border:1px solid var(--border); border-radius:10px; background:var(--card-alt);">
              <label style="display:flex; align-items:center; gap:0.45rem; margin:0; cursor:pointer;">
                <input type="checkbox" name="selected_skills" value="{_esc(sid)}" />
                <span><strong>{_esc(s['name'])}</strong> <span class="muted">({_esc(s['category'])})</span></span>
              </label>
              <select name="prof_{_esc(sid)}" style="width:120px; margin:0;">
                <option value="1">1 - Beginner</option>
                <option value="2">2 - Elementary</option>
                <option value="3" selected>3 - Intermediate</option>
                <option value="4">4 - Advanced</option>
                <option value="5">5 - Expert</option>
              </select>
            </div>
            """
        )

    collab_opts = "".join(f'<option value="{_esc(o)}">{_esc(o)}</option>' for o in COLLABORATION_OPTIONS)
    env_opts = "".join(f'<option value="{_esc(o)}">{_esc(o)}</option>' for o in ENVIRONMENT_OPTIONS)
    act_opts = "".join(f'<option value="{_esc(o)}">{_esc(o)}</option>' for o in ACTIVITY_OPTIONS)
    err_html = f'<div class="error-box">{_esc(error)}</div>' if error else ""

    body = f"""
    <h1>Career Assessment</h1>
    <p class="muted">Complete the sections below. Optional fields can be left blank without breaking your recommendations.</p>
    {err_html}
    <form method="post" action="/assessment">
      <div class="card">
        <h3>1. Education (Optional)</h3>
        <div class="grid-2">
          <div>
            <label>Education Level<select name="education_level">{edu_opts}</select></label>
          </div>
          <div>
            <label>Degree or Course<input type="text" name="degree_or_course" placeholder="e.g., B.Tech CS, B.Com, B.Des, LL.B." /></label>
          </div>
          <div>
            <label>Academic Background / Stream<input type="text" name="academic_background" placeholder="e.g., Engineering, Commerce, Arts, Biology" /></label>
          </div>
          <div>
            <label>Relevant Subjects (comma-separated)<input type="text" name="relevant_subjects" placeholder="e.g., Statistics, Accounting, Design" /></label>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>2. Skills &amp; Proficiency (1–5)</h3>
        <p class="muted">Check any skills you have and choose your proficiency level.</p>
        <div class="grid-2" style="max-height:360px; overflow-y:auto; padding-right:0.25rem;">
          {''.join(skill_rows)}
        </div>
      </div>

      <div class="card">
        <h3>3. Interests</h3>
        <div class="chip-grid">{interest_chips}</div>
        <label>Other Relevant Interests (optional)<input type="text" name="other_interests" placeholder="e.g., Robotics, Public Health, Storytelling" /></label>
      </div>

      <div class="card">
        <h3>4. Strengths</h3>
        <div class="chip-grid">{strength_chips}</div>
      </div>

      <div class="card">
        <h3>5. Work Preferences</h3>
        <div class="grid-3">
          <div><label>Collaboration Style<select name="collaboration">{collab_opts}</select></label></div>
          <div><label>Work Environment<select name="environment">{env_opts}</select></label></div>
          <div><label>Primary Activity Focus<select name="activity_focus">{act_opts}</select></label></div>
        </div>
      </div>

      <button type="submit" class="btn btn-primary" style="width:100%; padding:0.8rem; font-size:1rem;">Submit Assessment &amp; Get Matches</button>
    </form>
    """
    return _render_layout("Assessment", "assessment", body, session)


@app.post("/assessment")
async def submit_assessment(request: Request):
    session = _get_session(request)
    form = await request.form()

    selected_skills = form.getlist("selected_skills")
    skills_dict: dict[str, int] = {}
    for sid in selected_skills:
        raw_val = form.get(f"prof_{sid}", "3")
        skills_dict[str(sid)] = int(raw_val)

    profile, errors = build_assessment_profile(
        education_level=str(form.get("education_level", "")),
        degree_or_course=str(form.get("degree_or_course", "")),
        academic_background=str(form.get("academic_background", "")),
        relevant_subjects=str(form.get("relevant_subjects", "")),
        skills=skills_dict,
        interests=[str(x) for x in form.getlist("interests")],
        other_interests=str(form.get("other_interests", "")),
        strengths=[str(x) for x in form.getlist("strengths")],
        collaboration=str(form.get("collaboration", "Flexible")),
        environment=str(form.get("environment", "Flexible")),
        activity_focus=str(form.get("activity_focus", "Balanced")),
    )

    if errors or profile is None:
        msg = "; ".join(errors) if errors else "Invalid assessment input."
        return RedirectResponse(url=f"/assessment?error={html.escape(msg)}", status_code=303)

    recs = recommend_careers(profile, rule_weight=session["rule_weight"], ml_weight=session["ml_weight"])
    top_cid = recs[0]["career_id"] if recs else ""
    aid = save_assessment(profile, recs[:10], selected_career_id=top_cid)

    resp = RedirectResponse(url="/matches", status_code=303)
    resp.set_cookie("cc_assessment_id", str(aid), max_age=86400 * 30)
    if top_cid:
        resp.set_cookie("cc_career_id", top_cid, max_age=86400 * 30)
    return resp


@app.get("/matches", response_class=HTMLResponse)
def matches_page(request: Request):
    session = _get_session(request)
    active = _get_active_assessment(session["assessment_id"])
    if not active:
        body = """
        <h1>Career Matches</h1>
        <div class="card">
          <p class="muted">No assessment found yet. Complete the guided assessment to see personalized career matches.</p>
          <a href="/assessment" class="btn btn-primary">Start Assessment</a>
        </div>
        """
        return _render_layout("Career Matches", "matches", body, session)

    recs = recommend_careers(active["profile"], rule_weight=session["rule_weight"], ml_weight=session["ml_weight"])[:10]

    bars = []
    cards = []
    for idx, rec in enumerate(recs, start=1):
        exp = rec["explanation"]
        comp = rec["component_scores"]
        bars.append(
            f"""
            <div style="margin-bottom:0.55rem;">
              <div style="display:flex; justify-content:space-between; font-size:0.86rem; margin-bottom:0.2rem;">
                <span><strong>#{idx} {_esc(rec['title'])}</strong> <span class="muted">({_esc(rec['category'])})</span></span>
                <span><strong>{rec['final_score']}%</strong></span>
              </div>
              <div class="bar-track"><div class="bar-fill" style="width:{min(100, max(0, rec['final_score']))}%;"></div></div>
            </div>
            """
        )
        cards.append(
            f"""
            <div class="card">
              <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap;">
                <div style="flex:1; min-width:240px;">
                  <h3 style="margin-bottom:0.25rem;">#{idx} {_esc(rec['title'])}</h3>
                  <div class="muted" style="margin-bottom:0.5rem;">
                    <span class="badge">{_esc(rec['category'])}</span>
                    Hybrid: <strong>{rec['final_score']}/100</strong> · Rule: {rec['rule_score']} · ML: {rec['ml_score']}
                  </div>
                  <p style="margin:0 0 0.5rem 0;">{_esc(rec['description'])}</p>
                  <p class="muted" style="margin:0;"><strong>Why it matches:</strong> {_esc(exp['summary'])}</p>
                </div>
                <div style="min-width:170px; text-align:right;">
                  <div style="font-size:1.65rem; font-weight:700; margin-bottom:0.4rem;">{rec['final_score']}%</div>
                  <form method="post" action="/select-career">
                    <input type="hidden" name="career_id" value="{_esc(rec['career_id'])}" />
                    <input type="hidden" name="next_url" value="/skill-gaps" />
                    <button type="submit" class="btn btn-primary btn-sm">Analyze Skill Gaps</button>
                  </form>
                </div>
              </div>
              <details style="margin-top:0.75rem; border-top:1px solid var(--border); padding-top:0.6rem;">
                <summary style="cursor:pointer; font-size:0.88rem; font-weight:500;">Score Breakdown &amp; Pathways</summary>
                <p class="muted" style="margin:0.5rem 0 0.25rem 0;">
                  Skills: {comp['skills']} · Interests: {comp['interests']} · Education: {comp['education']} · Strengths: {comp['strengths']} · Preferences: {comp['preferences']}
                </p>
                <p class="muted" style="margin:0;"><strong>Education Paths:</strong> {_esc(', '.join(rec['career']['education_paths']))}</p>
              </details>
            </div>
            """
        )

    body = f"""
    <h1>Career Matches</h1>
    <div class="notice">Match scores represent similarity to our 30-career catalogue, not guaranteed employment outcomes.</div>
    <div class="card">
      <h3>Top 10 Match Scores</h3>
      {''.join(bars)}
    </div>
    {''.join(cards)}
    """
    return _render_layout("Career Matches", "matches", body, session)


@app.post("/select-career")
def select_career(request: Request, career_id: str = Form(...), next_url: str = Form("/skill-gaps")):
    session = _get_session(request)
    if session["assessment_id"]:
        update_selected_career(session["assessment_id"], career_id)
    target = next_url if next_url.startswith("/") else "/skill-gaps"
    resp = RedirectResponse(url=target, status_code=303)
    resp.set_cookie("cc_career_id", career_id, max_age=86400 * 30)
    return resp


@app.get("/explorer", response_class=HTMLResponse)
def explorer_page(request: Request, q: str = "", category: str = "All Categories"):
    session = _get_session(request)
    careers = load_careers()
    skill_lookup = get_skill_lookup()
    categories = ["All Categories"] + sorted({c["category"] for c in careers})

    cat_opts = "".join(
        f'<option value="{_esc(c)}" {"selected" if c == category else ""}>{_esc(c)}</option>'
        for c in categories
    )

    q_lower = q.strip().lower()
    filtered = []
    for c in careers:
        if category != "All Categories" and c["category"] != category:
            continue
        if q_lower:
            skill_names = " ".join(skill_lookup.get(r["skill_id"], {}).get("name", "") for r in c["required_skills"])
            hay = f"{c['title']} {c['category']} {c['description']} {skill_names}".lower()
            if q_lower not in hay:
                continue
        filtered.append(c)

    cards = []
    for c in filtered:
        skill_badges = "".join(
            f'<span class="badge badge-{_esc(r["importance"])}">{_esc(skill_lookup.get(r["skill_id"], {}).get("name", r["skill_id"]))} ({_esc(r["importance"])})</span>'
            for r in c["required_skills"]
        )
        cards.append(
            f"""
            <div class="card">
              <h3 style="margin-bottom:0.2rem;">{_esc(c['title'])}</h3>
              <div class="muted" style="margin-bottom:0.5rem;"><span class="badge">{_esc(c['category'])}</span> {_esc(c['career_id'])}</div>
              <p>{_esc(c['description'])}</p>
              <div style="margin-bottom:0.6rem;">{skill_badges}</div>
              <p class="muted" style="margin:0 0 0.4rem 0;"><strong>Education:</strong> {_esc(', '.join(c['education_paths']))}</p>
              <p class="muted" style="margin:0 0 0.75rem 0;"><strong>Beginner Projects:</strong> {_esc(', '.join(c['beginner_projects']))}</p>
              <form method="post" action="/select-career">
                <input type="hidden" name="career_id" value="{_esc(c['career_id'])}" />
                <input type="hidden" name="next_url" value="/skill-gaps" />
                <button type="submit" class="btn btn-sm">View Skill Gaps</button>
              </form>
            </div>
            """
        )

    body = f"""
    <h1>Career Explorer</h1>
    <p class="muted">Browse all 30 careers across 10 fields.</p>
    <form method="get" action="/explorer" class="card">
      <div class="grid-3">
        <div style="grid-column: span 2;">
          <label>Search<input type="text" name="q" value="{_esc(q)}" placeholder="Search by title, skill, or keyword..." /></label>
        </div>
        <div>
          <label>Category<select name="category">{cat_opts}</select></label>
        </div>
      </div>
      <div style="margin-top:0.75rem;">
        <button type="submit" class="btn btn-primary btn-sm">Apply Filter</button>
        <a href="/explorer" class="btn btn-sm">Reset</a>
      </div>
    </form>
    <p class="muted">Showing <strong>{len(filtered)}</strong> of {len(careers)} careers</p>
    <div class="grid-2">{''.join(cards)}</div>
    """
    return _render_layout("Career Explorer", "explorer", body, session)


@app.get("/skill-gaps", response_class=HTMLResponse)
def skill_gaps_page(request: Request, career_id: str = ""):
    session = _get_session(request)
    careers = load_careers()
    career_map = {c["career_id"]: c for c in careers}
    cid = career_id or session["career_id"] or careers[0]["career_id"]
    if cid not in career_map:
        cid = careers[0]["career_id"]
    career = career_map[cid]

    active = _get_active_assessment(session["assessment_id"])
    user_skills = active["profile"].get("skills", {}) if active else {}
    gap = analyze_skill_gaps(user_skills, career, get_skill_lookup())

    career_opts = "".join(
        f'<option value="{_esc(c["career_id"])}" {"selected" if c["career_id"] == cid else ""}>{_esc(c["title"])} ({_esc(c["category"])})</option>'
        for c in careers
    )

    def render_list(items: list[dict[str, Any]], empty_msg: str, badge_cls: str) -> str:
        if not items:
            return f'<p class="muted">{_esc(empty_msg)}</p>'
        return "".join(
            f'<div style="margin-bottom:0.45rem;"><span class="badge {badge_cls}">{_esc(s["importance"])}</span> <strong>{_esc(s["name"])}</strong> <span class="muted">({s["current_proficiency"]}/{s["target_proficiency"]})</span></div>'
            for s in items
        )

    steps_html = "".join(
        f'<li><strong>[{_esc(st["priority"])} · {_esc(st["importance"].title())}]</strong> {_esc(st["recommendation"])}</li>'
        for st in gap["prioritized_steps"]
    ) or "<li>You already meet all listed skill targets for this career.</li>"

    body = f"""
    <h1>Skill Gap Analysis</h1>
    <form method="get" action="/skill-gaps" class="card" style="display:flex; gap:0.75rem; align-items:flex-end; flex-wrap:wrap;">
      <div style="flex:1; min-width:240px;">
        <label>Selected Career<select name="career_id">{career_opts}</select></label>
      </div>
      <button type="submit" class="btn btn-primary btn-sm">Analyze</button>
    </form>

    <div class="grid-4">
      <div class="metric"><div class="metric-label">Readiness Score</div><div class="metric-value">{gap['readiness_score']}%</div></div>
      <div class="metric"><div class="metric-label">Matched Skills</div><div class="metric-value">{len(gap['matched_skills'])}</div></div>
      <div class="metric"><div class="metric-label">Developing Skills</div><div class="metric-value">{len(gap['developing_skills'])}</div></div>
      <div class="metric"><div class="metric-label">Missing Skills</div><div class="metric-value">{len(gap['missing_skills'])}</div></div>
    </div>

    <div class="grid-3">
      <div class="card"><h3>Matched</h3>{render_list(gap['matched_skills'], 'No skills at target yet.', 'badge-ok')}</div>
      <div class="card"><h3>To Improve</h3>{render_list(gap['developing_skills'], 'No partially developed skills.', 'badge-useful')}</div>
      <div class="card"><h3>Missing</h3>{render_list(gap['missing_skills'], 'No missing skills!', 'badge-essential')}</div>
    </div>

    <div class="card">
      <h3>Prioritized Next Learning Steps</h3>
      <ul style="padding-left:1.2rem; margin:0 0 1rem 0;">{steps_html}</ul>
      <form method="post" action="/select-career">
        <input type="hidden" name="career_id" value="{_esc(cid)}" />
        <input type="hidden" name="next_url" value="/roadmap" />
        <button type="submit" class="btn btn-primary">Generate 5-Stage Learning Roadmap</button>
      </form>
    </div>
    """
    return _render_layout("Skill Gaps", "skill-gaps", body, session)


@app.get("/roadmap", response_class=HTMLResponse)
def roadmap_page(request: Request, career_id: str = ""):
    session = _get_session(request)
    careers = load_careers()
    career_map = {c["career_id"]: c for c in careers}
    cid = career_id or session["career_id"] or careers[0]["career_id"]
    if cid not in career_map:
        cid = careers[0]["career_id"]
    career = career_map[cid]

    active = _get_active_assessment(session["assessment_id"])
    aid = active["assessment_id"] if active else None
    user_skills = active["profile"].get("skills", {}) if active else {}
    gap = analyze_skill_gaps(user_skills, career, get_skill_lookup())
    tasks = generate_learning_roadmap(career, gap)

    if aid:
        save_roadmap_tasks(aid, cid, tasks)
        tasks = get_roadmap_tasks(aid, cid)

    done = sum(1 for t in tasks if t["completed"])
    total = len(tasks)
    pct = round((done / total) * 100.0, 1) if total else 0.0

    career_opts = "".join(
        f'<option value="{_esc(c["career_id"])}" {"selected" if c["career_id"] == cid else ""}>{_esc(c["title"])} ({_esc(c["category"])})</option>'
        for c in careers
    )

    stages_html = []
    for snum in range(1, 6):
        sname = STAGE_NAMES[snum]
        stasks = [t for t in tasks if t["stage_number"] == snum]
        sdone = sum(1 for t in stasks if t["completed"])
        rows = []
        for t in stasks:
            btn_label = "Completed ✓" if t["completed"] else "Mark Done"
            btn_cls = "btn btn-sm badge-ok" if t["completed"] else "btn btn-sm"
            next_state = "0" if t["completed"] else "1"
            toggle_form = ""
            if aid:
                toggle_form = f"""
                <form method="post" action="/roadmap/toggle" style="margin:0;">
                  <input type="hidden" name="assessment_id" value="{aid}" />
                  <input type="hidden" name="career_id" value="{_esc(cid)}" />
                  <input type="hidden" name="task_id" value="{_esc(t['task_id'])}" />
                  <input type="hidden" name="completed" value="{next_state}" />
                  <button type="submit" class="{btn_cls}">{btn_label}</button>
                </form>
                """
            rows.append(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.75rem; padding:0.65rem 0; border-top:1px solid var(--border);">
                  <div>
                    <div><strong>{_esc(t['title'])}</strong> <span class="badge">{_esc(t['priority'])}</span></div>
                    <div class="muted" style="font-size:0.86rem;">{_esc(t['description'])}</div>
                  </div>
                  {toggle_form}
                </div>
                """
            )
        stages_html.append(
            f"""
            <div class="card">
              <h3>Stage {snum}: {_esc(sname)} <span class="muted" style="font-size:0.9rem;">({sdone}/{len(stasks)} completed)</span></h3>
              {''.join(rows)}
            </div>
            """
        )

    note = "" if aid else '<div class="notice">Submit an assessment first to save task completion permanently in SQLite.</div>'

    body = f"""
    <h1>Personalized Learning Roadmap</h1>
    <form method="get" action="/roadmap" class="card" style="display:flex; gap:0.75rem; align-items:flex-end; flex-wrap:wrap;">
      <div style="flex:1; min-width:240px;">
        <label>Target Career<select name="career_id">{career_opts}</select></label>
      </div>
      <button type="submit" class="btn btn-primary btn-sm">Load Roadmap</button>
    </form>
    {note}
    <div class="card">
      <div style="display:flex; justify-content:space-between; margin-bottom:0.4rem;">
        <strong>Overall Progress — {_esc(career['title'])}</strong>
        <span>{done} / {total} tasks ({pct}%)</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:{pct}%;"></div></div>
    </div>
    {''.join(stages_html)}
    """
    return _render_layout("Learning Roadmap", "roadmap", body, session)


@app.post("/roadmap/toggle")
def toggle_roadmap_task(
    assessment_id: int = Form(...),
    career_id: str = Form(...),
    task_id: str = Form(...),
    completed: str = Form("1"),
):
    update_task_completion(assessment_id, career_id, task_id, completed == "1")
    return RedirectResponse(url=f"/roadmap?career_id={html.escape(career_id)}", status_code=303)


@app.get("/progress", response_class=HTMLResponse)
def progress_page(request: Request):
    session = _get_session(request)
    assessments = get_assessments()
    progress_records = get_progress_records()
    career_titles = {c["career_id"]: c["title"] for c in load_careers()}
    avg_pct = round(sum(p["completion_pct"] for p in progress_records) / len(progress_records), 1) if progress_records else 0.0

    prog_rows = "".join(
        f"""
        <div style="margin-bottom:0.65rem;">
          <div style="display:flex; justify-content:space-between; font-size:0.9rem; margin-bottom:0.2rem;">
            <span><strong>{_esc(career_titles.get(p['career_id'], p['career_id']))}</strong> (Assessment #{p['assessment_id']})</span>
            <span>{p['completed_count']}/{p['total_count']} ({p['completion_pct']}%)</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:{p['completion_pct']}%;"></div></div>
        </div>
        """
        for p in progress_records
    ) or '<p class="muted">No roadmap tasks tracked yet.</p>'

    history_cards = "".join(
        f"""
        <div class="card" style="display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;">
          <div>
            <h4 style="margin-bottom:0.2rem;">Assessment #{a['assessment_id']}</h4>
            <div class="muted">
              Selected: <strong>{_esc(career_titles.get(a['selected_career_id'], 'Not selected'))}</strong> ·
              Top Match: {_esc(a['recommendations'][0]['title'] if a['recommendations'] else 'N/A')} ·
              Skills: {len(a['profile'].get('skills', {}))}
            </div>
          </div>
          <form method="post" action="/progress/load">
            <input type="hidden" name="assessment_id" value="{a['assessment_id']}" />
            <input type="hidden" name="career_id" value="{_esc(a['selected_career_id'] or '')}" />
            <button type="submit" class="btn btn-sm">Load Assessment</button>
          </form>
        </div>
        """
        for a in assessments
    ) or '<div class="card"><p class="muted">No saved assessments yet.</p><a href="/assessment" class="btn btn-primary btn-sm">Start Assessment</a></div>'

    body = f"""
    <h1>My Progress</h1>
    <div class="grid-3">
      <div class="metric"><div class="metric-label">Saved Assessments</div><div class="metric-value">{len(assessments)}</div></div>
      <div class="metric"><div class="metric-label">Tracked Roadmaps</div><div class="metric-value">{len(progress_records)}</div></div>
      <div class="metric"><div class="metric-label">Average Completion</div><div class="metric-value">{avg_pct}%</div></div>
    </div>
    <div class="card"><h3>Roadmap Completion</h3>{prog_rows}</div>
    <h3>Assessment History</h3>
    {history_cards}
    """
    return _render_layout("My Progress", "progress", body, session)


@app.post("/progress/load")
def load_saved_assessment(assessment_id: int = Form(...), career_id: str = Form("")):
    resp = RedirectResponse(url="/matches", status_code=303)
    resp.set_cookie("cc_assessment_id", str(assessment_id), max_age=86400 * 30)
    if career_id:
        resp.set_cookie("cc_career_id", career_id, max_age=86400 * 30)
    return resp


@app.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request):
    session = _get_session(request)
    rule_pct = int(round(session["rule_weight"] * 100))
    ml_pct = 100 - rule_pct

    body = f"""
    <h1>Settings &amp; About</h1>
    <div class="card">
      <h3>Appearance</h3>
      <form method="post" action="/theme" style="display:flex; gap:0.75rem; align-items:center;">
        <input type="hidden" name="next_url" value="/settings" />
        <button type="submit" name="theme" value="Light" class="btn {'btn-primary' if session['theme'] == 'Light' else ''}">Light Mode</button>
        <button type="submit" name="theme" value="Dark" class="btn {'btn-primary' if session['theme'] == 'Dark' else ''}">Dark Mode</button>
      </form>
    </div>
    <div class="card">
      <h3>Hybrid Recommendation Weights</h3>
      <p class="muted">Current split: <strong>{rule_pct}% Rule-Based</strong> + <strong>{ml_pct}% TF-IDF Similarity</strong></p>
      <form method="post" action="/settings/weights" style="display:flex; gap:0.75rem; align-items:center; flex-wrap:wrap;">
        <label style="margin:0;">Rule-Based % <input type="number" name="rule_pct" min="0" max="100" step="5" value="{rule_pct}" style="width:90px; padding:0.4rem;" /></label>
        <button type="submit" class="btn btn-primary btn-sm">Save Weights</button>
      </form>
    </div>
    <div class="grid-2">
      <div class="card">
        <h3>Privacy Information</h3>
        <p class="muted">CareerCompass AI runs locally without external API keys. Assessments and progress are stored only in your local SQLite database.</p>
      </div>
      <div class="card">
        <h3>Limitations</h3>
        <p class="muted">Match scores reflect similarity to the 30-career catalogue and are exploratory guidance—not employment guarantees.</p>
      </div>
    </div>
    """
    return _render_layout("Settings & About", "settings", body, session)

"""CareerCompass AI — Home Page (Streamlit Entry Point)."""

import streamlit as st

from src.database import init_db
from src.ui_components import apply_theme, render_card, render_limitations_notice

st.set_page_config(
    page_title="CareerCompass AI",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
apply_theme()

st.markdown(
    """
    <div class="cc-hero">
        <h1>CareerCompass AI</h1>
        <p class="cc-muted">
            An intelligent career guidance agent that evaluates your education, skills, interests,
            strengths, and work preferences to recommend fitting career paths, uncover skill gaps,
            and generate a 5-stage learning roadmap.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

cta_col1, cta_col2, _ = st.columns([1.2, 1.2, 2.6])
with cta_col1:
    if st.button("Start Assessment", type="primary", use_container_width=True):
        st.switch_page("pages/1_Assessment.py")
with cta_col2:
    if st.button("Explore 30 Careers", use_container_width=True):
        st.switch_page("pages/3_Career_Explorer.py")

st.markdown("### Core Capabilities")
c1, c2, c3 = st.columns(3)
with c1:
    render_card(
        "Hybrid Career Recommendations",
        "70% Rule-Based + 30% TF-IDF Cosine Similarity",
        "<p class='cc-muted'>Scores 30 careers across 10 fields—including IT, Engineering, Business, Finance, Healthcare, Design, Education, Law, Media, and Entrepreneurship—with transparent explanations.</p>",
    )
with c2:
    render_card(
        "Skill Gap Analysis",
        "Essential vs. Useful & Optional Skills",
        "<p class='cc-muted'>Compares your current proficiency (1–5) against target career requirements to highlight strengths, developing skills, and priority gaps.</p>",
    )
with c3:
    render_card(
        "5-Stage Learning Roadmap",
        "From Foundations to Career Prep",
        "<p class='cc-muted'>Generates actionable tasks across Foundations, Core Skills, Applied Practice, Portfolio Projects, and Career Preparation with SQLite progress tracking.</p>",
    )

st.markdown("### How CareerCompass AI Works")
render_card(
    "Transparent Two-Part Matching",
    "Local, explainable, and API-key free",
    """
    <p class='cc-muted'>
        <strong>1. Rule-Based Scoring (70%):</strong> Evaluates five weighted dimensions—Skills (35%),
        Interests (30%), Education Relevance (15%), Strengths (10%), and Work Preferences (10%).<br>
        <strong>2. Content-Based ML Similarity (30%):</strong> Converts your profile and each career
        description into TF-IDF vectors and measures cosine similarity.<br>
        <strong>3. Actionable Guidance:</strong> Every recommendation explains which skills and interests
        matched, what to learn next, and saves your progress locally in SQLite.
    </p>
    """,
)

render_limitations_notice()

