"""ScamShield: paste a job post, get a scam-risk verdict.

Run from the project root:  streamlit run app/app.py
"""
from __future__ import annotations

import html
import json
import os
import re
import urllib.request
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.posts import EXAMPLES  # noqa: E402
from src.predict import analyze, analyze_many, load_bundle  # noqa: E402

st.set_page_config(page_title="ScamShield", page_icon="🛡️", layout="wide")
st.markdown(f"<style>{(ROOT / 'app' / 'style.css').read_text()}</style>", unsafe_allow_html=True)

CHECKLIST = [
    "Search the company name + 'scam' and check it has a real website and LinkedIn page.",
    "Never pay a 'registration', 'training' or 'equipment' fee to get a job.",
    "Real recruiters use a company email, not only WhatsApp or Telegram.",
    "Do not send ID copies or bank details before a signed contract.",
    "If the salary is far above the market for 'no experience', walk away.",
]
VERDICT = {
    "High": "Looks like a scam. Do not apply before verifying.",
    "Medium": "Some warning signs. Verify carefully.",
    "Low": "No strong scam signals found.",
}
COLOR = {"High": "var(--pink)", "Medium": "var(--amber)", "Low": "var(--safe)"}


API_URL = os.environ.get("SCAMSHIELD_API_URL")  # optional: UI -> API -> model


def score(post: dict, threshold: float) -> dict:
    """Call the FastAPI service if configured, otherwise use the model in-process."""
    if not API_URL:
        return analyze(post, threshold)
    req = urllib.request.Request(f"{API_URL}/predict?threshold={threshold}", method="POST",
                                 data=json.dumps(post).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def highlight(text: str, words: list[str]) -> str:
    safe = html.escape(text)
    for w in sorted(words, key=len, reverse=True):
        safe = re.sub(rf"\b({re.escape(html.escape(w))})\b", r'<mark class="sus">\1</mark>', safe, flags=re.I)
    return safe


# ---------- Header ----------
st.markdown(
    """<div class="hero"><p class="brand">ScamShield</p>
    <p>Paste a job post before you apply. ScamShield scores how likely it is to be fake
    and shows you why, so you can protect your time, money and identity.</p></div>""",
    unsafe_allow_html=True,
)

try:
    bundle = load_bundle()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

with st.sidebar:
    st.subheader("Sensitivity")
    mode = st.radio(
        "How strict should ScamShield be?",
        ["Strict (catch more scams)", "Balanced (recommended)", "Relaxed (fewer false alarms)"],
        index=1, key="mode",
    )
    base = bundle["threshold"]
    threshold = {"Strict": base * 0.6, "Balanced": base, "Relaxed": min(base * 1.4, 0.95)}[mode.split()[0]]
    st.caption(f"A post is 'High risk' above {threshold:.0%} scam probability.")
    st.divider()
    st.caption(f"Using experiment **{bundle.get('experiment', bundle['model_name'])}** "
               f"({bundle['model_name']}) | Test F1 on scams: **{bundle['test_metrics']['f1']:.2f}**")

tab_check, tab_batch, tab_model = st.tabs(["Check a post", "Check many posts", "How the model works"])

# ---------- Single post ----------
with tab_check:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        choice = st.selectbox("Start from an example (sample posts written for this demo)",
                              ["Paste my own"] + list(EXAMPLES), key="example")
        ex = EXAMPLES.get(choice, {})
        title = st.text_input("Job title", ex.get("title", ""), key=f"title_{choice}")
        description = st.text_area("Job description", ex.get("description", ""), height=180, key=f"description_{choice}")
        with st.expander("More details (optional, improves accuracy)", expanded=bool(ex)):
            company = st.text_area("Company profile", ex.get("company_profile", ""), height=80, key=f"company_{choice}")
            requirements = st.text_area("Requirements", ex.get("requirements", ""), height=80, key=f"requirements_{choice}")
            benefits = st.text_input("Benefits", ex.get("benefits", ""), key=f"benefits_{choice}")
            salary = st.text_input("Salary range", ex.get("salary_range", ""), key=f"salary_{choice}")
            c1, c2, c3 = st.columns(3)
            logo = c1.checkbox("Has company logo", bool(ex.get("has_company_logo", 0)), key=f"logo_{choice}")
            remote = c2.checkbox("Remote job", bool(ex.get("telecommuting", 0)), key=f"remote_{choice}")
            questions = c3.checkbox("Has screening questions", bool(ex.get("has_questions", 0)), key=f"questions_{choice}")
        go = st.button("Analyze post", type="primary", width="stretch", key="go")

    with right:
        if not (go or st.session_state.get("ran")) or not (title or description):
            st.markdown('<div class="card"><h3>Your result will appear here</h3>'
                        '<p class="muted">Pick an example or paste a post, then press <b>Analyze post</b>.</p></div>',
                        unsafe_allow_html=True)
        else:
            st.session_state["ran"] = True
            post = dict(title=title, description=description, company_profile=company,
                        requirements=requirements, benefits=benefits, salary_range=salary,
                        has_company_logo=int(logo), telecommuting=int(remote), has_questions=int(questions))
            r = score(post, threshold)
            pct = round(r["probability"] * 100)
            st.markdown(
                f"""<div class="card"><div class="gauge">
                <div class="ring" style="--p:{pct};--c:{COLOR[r['risk']]}"><div>
                <div class="score">{pct}%<small>scam probability</small></div></div></div>
                <div><span class="badge {r['risk']}">{r['risk']} risk</span>
                <p class="verdict">{VERDICT[r['risk']]}</p>
                <p class="muted">This is a statistical estimate, not a final judgement.</p></div>
                </div></div>""",
                unsafe_allow_html=True,
            )
            flags = "".join(f'<div class="flag"><b>!</b><span>{html.escape(f)}</span></div>' for f in r["flags"])
            chips = "".join(f'<span class="chip">{html.escape(w)}</span>' for w in r["suspicious_words"])
            st.markdown(
                f"""<div class="card"><h3>Why</h3>{flags or '<p class="muted">No rule-based warning signs.</p>'}
                <p class="muted" style="margin-top:12px">Words the model found suspicious:</p>
                {chips or '<p class="muted">None stood out.</p>'}</div>""",
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="card"><h3>The post, with suspicious words marked</h3>'
                f'<div class="post">{highlight(title + ". " + description, r["suspicious_words"])}</div></div>',
                unsafe_allow_html=True,
            )
            items = "".join(f"<li>{c}</li>" for c in CHECKLIST)
            st.markdown(f'<div class="card"><h3>Before you apply</h3><ul>{items}</ul></div>',
                        unsafe_allow_html=True)

# ---------- Batch ----------
with tab_batch:
    st.markdown("Upload a CSV with at least a **title** or **description** column. "
                "ScamShield ranks every post from most to least suspicious.")
    up = st.file_uploader("CSV file", type="csv", key="batch_file")
    if up is not None:
        df = pd.read_csv(up)
        if not {"title", "description"} & set(df.columns):
            st.error("The file needs a 'title' or 'description' column.")
        else:
            res = analyze_many(df, threshold)
            a, b, c = st.columns(3)
            a.metric("Posts checked", len(res))
            b.metric("High risk", int((res["risk"] == "High").sum()))
            c.metric("Share high risk", f"{(res['risk'] == 'High').mean():.0%}")
            st.dataframe(res, width="stretch", hide_index=True,
                         column_config={"scam_probability": st.column_config.ProgressColumn(
                             "Scam probability", min_value=0, max_value=1, format="%.2f")})
            st.download_button("Download results", res.to_csv(index=False), "scamshield_results.csv",
                               key="download")

# ---------- Model card ----------
with tab_model:
    metrics_file = ROOT / "models" / "metrics.json"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text())
        t = m["test"]
        st.markdown(f"#### Selected experiment: `{m['experiment']}` ({m['model']})")
        st.markdown("Results on posts the model never saw (test set):")
        a, b, c, d = st.columns(4)
        a.metric("Precision", f"{t['precision']:.2f}", help="Of posts flagged as scams, how many really were.")
        b.metric("Recall", f"{t['recall']:.2f}", help="Of all real scams, how many we caught.")
        c.metric("F1", f"{t['f1']:.2f}", help="Balance of precision and recall.")
        d.metric("Accuracy", f"{t['accuracy']:.2f}", help="Misleading here: 'always real' already scores ~0.95.")
        cm = t["confusion_matrix"]
        st.markdown("#### Confusion matrix")
        st.dataframe(pd.DataFrame(cm, index=["Actually real", "Actually scam"],
                                  columns=["Predicted real", "Predicted scam"]), width="stretch")
        st.markdown("#### All experiments (5-fold cross-validation on training data, best first)")
        board = pd.DataFrame(m["leaderboard"])
        board.insert(0, "selected", board["experiment"].eq(m["experiment"]).map({True: "Selected", False: ""}))
        st.dataframe(board.round(3), width="stretch", hide_index=True)
        st.caption("Run a new experiment notebook, then notebook 06, and the app switches to the new winner.")
    st.info("Responsible use: ScamShield is a learning project trained on public English job ads. "
            "It can be wrong, both ways. Treat it as a second opinion and always verify the employer yourself.")

st.markdown('<p class="foot">Built in the Syrian AI Community ML session. Data: EMSCAD public job-post dataset.</p>',
            unsafe_allow_html=True)
