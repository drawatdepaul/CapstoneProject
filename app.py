import streamlit as st
import json
import os

from multi_agent_basic import run_pipeline as run_multi


st.set_page_config(
    page_title="Vendor Risk Intelligence System",
    layout="wide"
)

# -----------------------------
# CUSTOM STYLING
# -----------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a 0%,
        #1e293b 45%,
        #312e81 100%
    );
    color: white;
}

h1, h2, h3 {
    color: #facc15;
    font-weight: 800;
}

label {
    color: white !important;
    font-weight: 700;
}

p, .stMarkdown {
    color: white !important;
}

div[data-baseweb="select"] span {
    color: #0f172a !important;
}

ul[role="listbox"] li {
    color: #0f172a !important;
    background-color: white !important;
}

.stSelectbox label,
.stTextArea label {
    color: white !important;
    font-weight: 700;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
    font-weight: 800;
}

.stButton > button {
    background-color: #facc15;
    color: #0f172a;
    border-radius: 10px;
    font-weight: 700;
    border: none;
    width: 100%;
}

.stButton > button:hover {
    background-color: #38bdf8;
    color: #0f172a;
}

textarea {
    background-color: white !important;
    color: black !important;
    border-radius: 10px !important;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------
# TITLE
# -----------------------------

st.title("Vendor Risk & Compliance Intelligence System")

st.caption(
    "TRUST-enhanced Multi-Agent Risk Analysis "
    "(Transparency, Reliability, Uncertainty, Supervision, and Traceability)"
)


# -----------------------------
# QUESTIONS FILE
# -----------------------------

QUESTIONS_FILE = "sample_questions.json"


def load_sample_questions():
    if not os.path.exists(QUESTIONS_FILE):
        return {
            "Simple Lookup Questions": [],
            "Medium Complexity Questions": [],
            "High Complexity Questions": []
        }

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_sample_questions(questions):
    with open(QUESTIONS_FILE, "w", encoding="utf-8") as file:
        json.dump(questions, file, indent=2)


sample_questions = load_sample_questions()


# -----------------------------
# SESSION STATE
# -----------------------------

if "multi_result" not in st.session_state:
    st.session_state["multi_result"] = None


# -----------------------------
# TRUST SCORECARD
# -----------------------------

def show_trust_scorecard(result):
    critic = result.get("critic_result", {})
    decision = result.get("decision_result", {})
    confidence = result.get("confidence_score", 0)

    grounding = critic.get("grounding_score", 0)
    completeness = critic.get("completeness_score", 0)
    contradiction = critic.get("contradiction_score", 0)

    reliability = round((grounding + completeness + contradiction) / 3, 1)

    if confidence >= 85:
        uncertainty = "Low"
    elif confidence >= 70:
        uncertainty = "Medium"
    else:
        uncertainty = "High"

    needs_review = (
        confidence < 80
        or decision.get("final_status") in ["reject", "abstain", "approve_with_warnings"]
        or len(critic.get("unsupported_claims", [])) > 0
    )

    st.subheader("TRUST Framework Check")

    c1, c2, c3 = st.columns(3)
    c1.metric("Transparency", "Yes")
    c2.metric("Reliability", f"{reliability}/10")
    c3.metric("Uncertainty", uncertainty)

    c4, c5, c6 = st.columns(3)
    c4.metric("Supervision", "Review" if needs_review else "Passed")
    c5.metric("Traceability", "Yes")
    c6.metric("Confidence", f"{confidence}%")

    if needs_review:
        st.warning("Human review recommended before using this answer.")
    else:
        st.success("Answer passed TRUST checks.")


# -----------------------------
# RESULT DISPLAY
# -----------------------------

def show_result(result):
    st.subheader("Final Answer")

    st.write(
        result.get(
            "user_facing_answer",
            "No answer returned."
        )
    )

    critic = result.get("critic_result", {})

    trust_col, eval_col = st.columns([1.15, 1.85], gap="large")

    with trust_col:
        show_trust_scorecard(result)

    with eval_col:
        if critic:
            question_complexity = critic.get("question_complexity", "N/A")
            unsupported_claims = critic.get("unsupported_claims", [])

            st.subheader("LLM-as-a-Judge Evaluation")

            c1, c2, c3 = st.columns(3)
            c1.metric("Grounding", critic.get("grounding_score", "N/A"))
            c2.metric("Completeness", critic.get("completeness_score", "N/A"))
            c3.metric("Contradiction", critic.get("contradiction_score", "N/A"))

            c4, c5, c6 = st.columns(3)
            c4.metric("Reasoning", critic.get("reasoning_score", "N/A"))
            c5.metric(
                "Cross-Source",
                critic.get("cross_source_synthesis_score", "N/A")
            )
            c6.metric(
                "Planner Quality",
                critic.get("planner_quality_score", "N/A")
            )

            st.write(f"**Question Complexity:** {question_complexity}")

            if unsupported_claims:
                st.subheader("Unsupported Claims")
                for claim in unsupported_claims:
                    st.warning(claim)

    guardrail = result.get("guardrail_result", {})

    if guardrail:
        st.subheader("Input Guardrail Status")
        st.write(f"Decision: **{guardrail.get('decision', 'N/A')}**")
        st.write(f"Reason: {guardrail.get('reason', 'N/A')}")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Explanation",
        "Evaluation Details",
        "Evaluation Reasoning",
        "Agent Details"
    ])

    with tab1:
        st.write(
            result.get(
                "explanation_summary",
                "No explanation summary available."
            )
        )

        with st.expander("View Full Explanation JSON"):
            st.json(
                result.get(
                    "explanation",
                    {}
                )
            )

    with tab2:
        with st.expander("View Evaluation JSON"):
            st.json(
                result.get(
                    "critic_result",
                    {}
                )
            )

    with tab3:
        evaluation_steps = critic.get("evaluation_steps", {})

        if evaluation_steps:
            with st.expander("View Evaluation Reasoning"):
                for step, explanation in evaluation_steps.items():
                    st.markdown(
                        f"**{step.replace('_', ' ').title()}**"
                    )
                    st.write(explanation)
        else:
            st.info("No evaluation reasoning returned.")

    with tab4:
        st.write("Selected Agents:")

        st.write(
            result.get(
                "selected_agents",
                []
            )
        )

        with st.expander("View Agent Output JSON"):
            st.json(
                result.get(
                    "agent_outputs",
                    {}
                )
            )


# -----------------------------
# MAIN UI
# -----------------------------

st.header("Multi-Agent System")

st.write(
    "Run the TRUST-enhanced multi-agent system for enterprise vendor risk analysis."
)

left, right = st.columns([3, 1])


# -----------------------------
# LEFT SIDE
# -----------------------------

with left:
    category = st.selectbox(
        "Select Question Category",
        list(sample_questions.keys())
    )

    selected_question = st.selectbox(
        "Choose a Sample Question",
        [""] + sample_questions.get(category, [])
    )

    multi_question = st.text_area(
        "Enter your question:",
        value=selected_question,
        height=100
    )

    if st.button("Run TRUST-Enhanced Multi-Agent System"):
        if multi_question.strip():
            with st.spinner("Running multi-agent system..."):
                st.session_state["multi_result"] = run_multi(
                    multi_question.strip()
                )
        else:
            st.warning("Please enter a question.")


# -----------------------------
# RIGHT SIDE
# -----------------------------

with right:
    st.subheader("Add Question")

    new_category = st.selectbox(
        "Category",
        list(sample_questions.keys()),
        key="save_category"
    )

    new_question = st.text_area(
        "New Question",
        height=120,
        key="new_question_box"
    )

    if st.button("Add Question"):
        question_to_add = new_question.strip()

        if question_to_add:
            if question_to_add not in sample_questions[new_category]:
                sample_questions[new_category].append(question_to_add)
                save_sample_questions(sample_questions)
                st.success("Question added.")
            else:
                st.info("Question already exists.")
        else:
            st.warning("Please enter a question.")


# -----------------------------
# SHOW RESULT
# -----------------------------

if st.session_state["multi_result"]:
    show_result(st.session_state["multi_result"])