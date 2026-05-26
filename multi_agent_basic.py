import os
os.environ["OPENAI_LOG"] = "error"

import logging
logging.basicConfig(level=logging.ERROR, force=True)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("llama_index").setLevel(logging.ERROR)

import csv
import sqlite3
import json
from llama_index.core import Settings
from llama_index.llms.openai import OpenAI

from rag_basic import (
    load_environment,
    configure_models,
    load_documents,
    get_or_create_index,
    create_query_engine
)

from langchain.chat_models import init_chat_model
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent

def build_financial_db():
    conn = sqlite3.connect("vendor_risk.db")
    cursor = conn.cursor()

    cursor.execute("DROP TABLE IF EXISTS vendor_financial_risk")

    cursor.execute("""
        CREATE TABLE vendor_financial_risk (
            vendor_id TEXT,
            vendor_name TEXT,
            country TEXT,
            annual_spend_usd REAL,
            late_payment_flag TEXT,
            contract_risk_flag TEXT,
            compliance_risk_flag TEXT,
            overall_risk_label TEXT,
            related_contract_id TEXT,
            contract_type TEXT,
            vendor_category TEXT,
            termination_clause_strength TEXT,
            payment_term_days INTEGER,
            late_payment_interest_flag TEXT,
            indemnity_flag TEXT,
            audit_rights_flag TEXT,
            data_privacy_flag TEXT,
            security_breach_notification_flag TEXT,
            anti_corruption_flag TEXT,
            subcontracting_restriction_flag TEXT,
            insurance_requirement_flag TEXT,
            background_check_flag TEXT,
            regulatory_compliance_flag TEXT,
            notes_from_contract TEXT
        )
    """)

    with open("data/structured/vendor_financial_risk_data_enriched.csv", "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            payment_term_days = row["Payment_Term_Days"].strip()
            payment_term_days = int(payment_term_days) if payment_term_days else None

            annual_spend = row["Annual_Spend_USD"].strip()
            annual_spend = float(annual_spend) if annual_spend else None

            cursor.execute("""
                INSERT INTO vendor_financial_risk (
                    vendor_id,
                    vendor_name,
                    country,
                    annual_spend_usd,
                    late_payment_flag,
                    contract_risk_flag,
                    compliance_risk_flag,
                    overall_risk_label,
                    related_contract_id,
                    contract_type,
                    vendor_category,
                    termination_clause_strength,
                    payment_term_days,
                    late_payment_interest_flag,
                    indemnity_flag,
                    audit_rights_flag,
                    data_privacy_flag,
                    security_breach_notification_flag,
                    anti_corruption_flag,
                    subcontracting_restriction_flag,
                    insurance_requirement_flag,
                    background_check_flag,
                    regulatory_compliance_flag,
                    notes_from_contract
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                row["Vendor_ID"],
                row["Vendor_Name"],
                row["Country"],
                annual_spend,
                row["Late_Payment_Flag"],
                row["Contract_Risk_Flag"],
                row["Compliance_Risk_Flag"],
                row["Overall_Risk_Label"],
                row["Related_Contract_ID"],
                row["Contract_Type"],
                row["Vendor_Category"],
                row["Termination_Clause_Strength"],
                payment_term_days,
                row["Late_Payment_Interest_Flag"],
                row["Indemnity_Flag"],
                row["Audit_Rights_Flag"],
                row["Data_Privacy_Flag"],
                row["Security_Breach_Notification_Flag"],
                row["Anti_Corruption_Flag"],
                row["Subcontracting_Restriction_Flag"],
                row["Insurance_Requirement_Flag"],
                row["Background_Check_Flag"],
                row["Regulatory_Compliance_Flag"],
                row["Notes_From_Contract"]
            ))

    conn.commit()
    conn.close()

    #print("Financial database created successfully from enriched CSV.")

def initialize_shared_query_engine():

    load_environment()
    configure_models()

    documents = load_documents()

    index = get_or_create_index(documents)

    query_engine = create_query_engine(index)

    return query_engine

def retrieve_evidence(query_engine, question, top_k=5):
    response = query_engine.query(question)

    evidence = []
    for node in response.source_nodes[:top_k]:
        metadata = node.node.metadata
        full_text = node.node.text
        evidence.append({
            "file": metadata.get("file_name"),
            "score": node.score,
            "snippet": full_text
        })

    return evidence

def format_evidence_for_prompt(evidence):
    parts = []

    for i, item in enumerate(evidence, start=1):
        parts.append(
            f"Source {i} | File: {item['file']} | Score: {round(item['score'], 4)}\n"
            f"Snippet: {item['snippet']}"
        )

    return "\n\n".join(parts)

def planner_agent(question: str):
    planner_prompt = f"""
You are a Planner Agent in a multi-agent vendor risk assessment system.

Your job is to decide which specialist agents should handle the user's question.

Available agents:

1. risk_agent
Use this agent for:
- contract clauses
- termination risk
- liability
- indemnification
- obligation imbalance
- contract-related vendor risk
- contractual penalties
- renewal or termination concerns

2. compliance_agent
Use this agent for:
- policies
- compliance rules
- violations
- controls
- regulations
- review thresholds
- exceptions
- onboarding/documentation gaps
- non-compliance indicators

3. financial_sql_agent
Use this agent for:
- exact vendor lists
- filtering structured vendor records
- counts
- totals / averages
- late payments
- high risk labels
- country filters
- contract type
- vendor category
- termination strength
- indemnity
- audit rights
- data privacy
- security breach notification
- anti-corruption
- subcontracting restrictions
- insurance requirements
- background checks
- regulatory compliance
- tabular questions

4. financial_wiki_agent
Use this agent for:
- vendor profile summaries
- narrative financial risk explanations
- describing why a vendor is risky
- reasoning over summarized vendor wiki pages
- financial context for cross-document synthesis

Guidelines:
- Select one or more agents only if they are relevant.
- Use financial_sql_agent for exact structured/table questions.
- Use financial_wiki_agent for profile/explanation/reasoning questions.
- If the question asks about overall vendor risk, select all relevant agents.
- Return valid JSON only.

Return JSON in exactly this format:
{{
  "selected_agents": ["risk_agent", "financial_sql_agent"],
  "rationale": [
    "Reason 1",
    "Reason 2"
  ]
}}

User question:
{question}
""".strip()

    response = Settings.llm.complete(planner_prompt)
    response_text = str(response).strip()

    fallback_result = {
        "selected_agents": ["risk_agent"],
        "rationale": [
            "Planner returned invalid JSON, so defaulted to risk_agent."
        ]
    }

    try:
        result = json.loads(response_text)
    except json.JSONDecodeError:
        result = fallback_result

    allowed_agents = {
        "risk_agent",
        "compliance_agent",
        "financial_sql_agent",
        "financial_wiki_agent"
    }

    selected_agents = result.get("selected_agents", [])
    rationale = result.get("rationale", [])

    if not isinstance(selected_agents, list):
        selected_agents = []

    if not isinstance(rationale, list):
        rationale = []

    selected_agents = [agent for agent in selected_agents if agent in allowed_agents]

    if not selected_agents:
        selected_agents = ["risk_agent"]
        rationale.append("No valid agent was selected, so defaulted to risk_agent.")

    return {
        "selected_agents": selected_agents,
        "rationale": rationale
    }

def build_langchain_sql_agent(db_path: str = "vendor_risk.db"):
    db = SQLDatabase.from_uri(f"sqlite:///{db_path}")

    sql_llm = init_chat_model("gpt-4o-mini")

    toolkit = SQLDatabaseToolkit(db=db, llm=sql_llm)
    tools = toolkit.get_tools()

    system_prompt = """
You are an agent designed to interact with a SQL database.

The database contains one table:
vendor_financial_risk

Columns:
- vendor_id
- vendor_name
- country
- annual_spend_usd
- late_payment_flag
- contract_risk_flag
- compliance_risk_flag
- overall_risk_label
- related_contract_id
- contract_type
- vendor_category
- termination_clause_strength
- payment_term_days
- late_payment_interest_flag
- indemnity_flag
- audit_rights_flag
- data_privacy_flag
- security_breach_notification_flag
- anti_corruption_flag
- subcontracting_restriction_flag
- insurance_requirement_flag
- background_check_flag
- regulatory_compliance_flag
- notes_from_contract

Rules:
- First inspect the available tables and schema before answering if needed.
- Only use the available tools.
- Only query the vendor_financial_risk table.
- Do NOT make any INSERT, UPDATE, DELETE, DROP, or ALTER statements.
- Prefer exact filtering and counting over broad summaries.
- If the user asks for vendor names, return vendor_name.
- If the user asks for counts, use COUNT(*).
- Use notes_from_contract only for short explanations.
- Always generate correct SQLite syntax.

Phrase-to-column mapping:
- "audit rights" -> audit_rights_flag
- "data privacy" -> data_privacy_flag
- "anti-corruption" -> anti_corruption_flag
- "background checks" -> background_check_flag
- "insurance requirements" -> insurance_requirement_flag
- "security breach notification" -> security_breach_notification_flag
- "subcontracting restrictions" -> subcontracting_restriction_flag
- "regulatory compliance" -> regulatory_compliance_flag
- "indemnity" -> indemnity_flag
- "termination strength" -> termination_clause_strength
- "late payment interest" -> late_payment_interest_flag
- "payment term days" -> payment_term_days
- "vendor category" -> vendor_category
- "contract type" -> contract_type

When a question asks whether vendors have a capability or clause, such as
"Which vendors have audit rights?",
interpret that as filtering rows where the corresponding flag column = 'Yes'.

Examples:
- "Which vendors have audit rights?" -> WHERE audit_rights_flag = 'Yes'
- "Which vendors require background checks?" -> WHERE background_check_flag = 'Yes'
- "Which vendors have anti-corruption clauses?" -> WHERE anti_corruption_flag = 'Yes'
""".strip()

    agent = create_agent(
        model=sql_llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    return agent

def risk_agent(question, query_engine):
    #print("\nRunning Risk Agent...")

    retrieval_question = f"""
Find contract-related evidence relevant to:
{question}

Focus on:
- liability clauses
- termination clauses
- indemnification
- payment risk
- obligation imbalance
""".strip()

    evidence = retrieve_evidence(query_engine, retrieval_question)
    evidence_text = format_evidence_for_prompt(evidence)

    risk_prompt = f"""
You are a Contract Risk Agent.

Use only the evidence below.

Task:
Analyze the evidence for contract-related risk signals, especially:
- liability clauses
- termination clauses
- indemnification
- payment risk
- obligation imbalance

User question:
{question}

Evidence:
{evidence_text}

Return a short risk-focused answer grounded only in the evidence.
""".strip()

    response = Settings.llm.complete(risk_prompt)

    return {
        "agent": "risk_agent",
        "category": "contract_risk",
        "findings": str(response).strip(),
        "evidence": evidence,
        "trace": {
            "retrieval_question": retrieval_question
        }
    }

def compliance_agent(question, query_engine):
    #print("\nRunning Compliance Agent...")

    retrieval_question = f"""
Find policy- and compliance-related evidence relevant to:
{question}

Focus on:
- policy violations
- compliance rules
- missing controls
- regulatory risk
- onboarding or documentation gaps
- audit rights
- data privacy and security requirements
- anti-corruption obligations
- subcontracting restrictions
- insurance or background-check requirements
- any wording that suggests non-compliance
""".strip()

    evidence = retrieve_evidence(query_engine, retrieval_question)
    evidence_text = format_evidence_for_prompt(evidence)

    compliance_prompt = f"""
You are a Compliance Agent.

Use only the evidence below.

Task:
Analyze the evidence for compliance-related risk signals, especially:
- policy violations
- compliance rules
- missing controls
- regulatory risk
- onboarding or documentation gaps
- audit rights
- data privacy and security requirements
- anti-corruption obligations
- subcontracting restrictions
- insurance or background-check requirements
- any wording that suggests non-compliance

User question:
{question}

Evidence:
{evidence_text}

Return a short compliance-focused answer grounded only in the evidence.
""".strip()

    response = Settings.llm.complete(compliance_prompt)

    return {
        "agent": "compliance_agent",
        "category": "compliance_risk",
        "findings": str(response).strip(),
        "evidence": evidence,
        "trace": {
            "retrieval_question": retrieval_question
        }
    }

def validator_agent(agent_outputs, synth_result, final_answer):

    issues = []
    warnings = []
    total_evidence = 0

    if not final_answer.strip():
        issues.append("Final synthesized answer is empty.")

    if not agent_outputs:
        issues.append("No specialist agent outputs were produced.")

    for agent_name, output in agent_outputs.items():
        findings = output.get("findings", "").strip()
        evidence = output.get("evidence", [])

        if not findings:
            issues.append(f"{agent_name} returned empty findings.")

        if not evidence:
            warnings.append(f"{agent_name} returned no evidence.")
        else:
            total_evidence += len(evidence)

    if not synth_result:
        issues.append("Synthesizer result is missing.")
    else:
        synth_findings = synth_result.get("findings", "").strip()
        synth_trace = synth_result.get("trace", {})

        if not synth_findings:
            issues.append("Synthesizer returned empty findings.")

        if not synth_trace:
            warnings.append("Synthesizer trace is missing.")

        if "input_agents" not in synth_trace:
            warnings.append("Synthesizer trace does not record input agents.")

    if issues:
        decision = "reject"
    elif warnings:
        decision = "approve_with_warnings"
    else:
        decision = "approve"

    return {
        "agent": "validator_agent",
        "decision": decision,
        "issues": issues,
        "warnings": warnings,
        "total_evidence": total_evidence
    }

def financial_sql_agent(question: str):
    #print("\nRunning Financial SQL Agent...")

    agent = build_langchain_sql_agent("vendor_risk.db")

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    messages = result.get("messages", [])
    output_text = ""

    if messages:
        last_message = messages[-1]
        output_text = getattr(last_message, "content", str(last_message))
    else:
        output_text = str(result)

    return {
        "agent": "financial_sql_agent",
        "category": "financial_structured_query",
        "findings": output_text.strip(),
        "evidence": [{"sql_result": output_text.strip()}],
        "trace": {
            "mode": "langchain_create_agent_sql_tools",
            "question": question,
            "raw_result": str(result)
        }
    }


def financial_wiki_agent(question, query_engine):
    #print("\nRunning Financial Wiki Agent...")

    retrieval_question = f"""
Find vendor financial profile evidence relevant to:
{question}

Focus on:
- vendor risk wiki pages
- annual spend
- late payments
- contract risk flag
- compliance risk flag
- overall risk label
- related contract ID
- vendor profile summaries
""".strip()

    evidence = retrieve_evidence(query_engine, retrieval_question)
    evidence_text = format_evidence_for_prompt(evidence)

    wiki_prompt = f"""
You are a Financial Wiki Agent.

Use only the evidence below.

Task:
Provide a concise reasoning-focused answer about the vendor's financial or structured risk profile.

Rules:
- Use only the evidence.
- Do not invent vendors or field values.
- This agent is for profile reasoning, explanation, and narrative synthesis.
- If the question appears to require an exhaustive table-wide list/count/filter, state that the structured SQL agent is more appropriate.

User question:
{question}

Evidence:
{evidence_text}
""".strip()

    response = Settings.llm.complete(wiki_prompt)

    return {
        "agent": "financial_wiki_agent",
        "category": "financial_reasoning",
        "findings": str(response).strip(),
        "evidence": evidence,
        "trace": {
            "retrieval_question": retrieval_question
        }
    }

def critic_agent(question: str, planner_result, agent_outputs, synth_result, final_answer: str):

    critic_payload = {
        "question": question,
        "planner_result": planner_result,
        "agent_outputs": agent_outputs,
        "synthesizer_output": synth_result,
        "final_answer": final_answer
    }

    critic_prompt = f"""
You are a Critic Agent for a multi-agent vendor risk assessment system.

Enterprise Constitution:
{json.dumps(ENTERPRISE_CONSTITUTION, indent=2)}

Your job is to evaluate the FINAL ANSWER against:
1. the original user question
2. the planner result (selected agents and routing rationale)
3. the specialist agent outputs
4. the available evidence returned by those agents
5. the trace used by each agent (such as retrieval question or SQL query)
6. the synthesizer output and synthesizer trace

Scoring rules:
- grounding_score: 1 = poorly grounded, 10 = strongly grounded in the agent outputs/evidence
- completeness_score: 1 = major important omissions, 10 = fully complete relative to the agent outputs
- contradiction_score: 1 = major contradictions or inconsistencies, 10 = no meaningful contradictions
- reasoning_score:
  1-3 = simple lookup or list with little/no analysis
  4-6 = basic explanation but limited synthesis across sources
  7-8 = good reasoning across multiple factors but may miss prioritization detail
  9-10 = strong multi-step reasoning combining contract, compliance, and financial evidence with clear prioritization

Evaluation Steps:
Before assigning scores, perform structured evaluation reasoning using these steps:

1. Understand the user question and identify whether it is a simple lookup, comparison, or multi-source risk reasoning task.
2. Review the planner result and check whether the selected agents match the user question.
3. Review each specialist agent output and the evidence returned by that agent.
4. Compare the synthesized final answer against the agent outputs and evidence.
5. Identify unsupported claims, missing evidence, omissions, or contradictions.
6. Evaluate whether the answer combines contract, compliance, and financial evidence when required.
7. Assign final scores only after completing the above checks.
  
You must check:
- planner quality:
  - were the right agents selected for the question?
  - was any important agent omitted?
  - does the routing rationale make sense?
- grounding:
  - are the claims in the final answer supported by the agent findings/evidence?
- completeness:
  - does the final answer omit important findings from any agent?
- contradiction:
  - are there contradictions between agents or between the final answer and agent outputs?
- overstatement:
  - does the final answer make claims stronger than the evidence supports?
- trace quality:
  - for retrieval-based agents, is the retrieval question appropriate and focused?
  - for SQL-based agents, is the SQL query appropriate for the user’s question?
  - does the trace appear consistent with the findings returned?
- synthesizer quality:
  - did the synthesizer faithfully combine the specialist outputs?
  - did the synthesizer introduce unsupported claims?
  - is the synthesizer trace consistent with the selected input agents?

- reasoning quality:
  - Does the answer combine multiple agent perspectives?
  - Does it use contract, compliance, and financial evidence when the question asks for cross-domain risk?
  - Does it explain WHY each vendor should be prioritized?
  - Does it provide prioritization or decision-making insight instead of only listing vendors?
  - If the question asks for prioritization/comparison but the answer is mostly a list, reasoning_score MUST be 5 or lower.
  - If the answer combines contract, compliance, and financial signals with clear justification, reasoning_score should be 8 or higher.

Additional evaluation guidance:
- cross_source_synthesis_score:
  1-3 = answer relies mostly on one source or one agent
  4-6 = limited combination of multiple sources
  7-8 = meaningful synthesis across contract, compliance, and financial evidence
  9-10 = strong cross-source integration with prioritization and business reasoning

- question_complexity:
  - simple_lookup = direct factual retrieval or SQL-style lookup
  - cross_source_reasoning = requires combining multiple evidence sources or agent outputs
  - multi_hop_reasoning = requires prioritization, comparison, or multi-step business reasoning

- planner_quality_score:
  1-3 = incorrect or missing agent routing
  4-6 = partially correct routing but missing important agents
  7-8 = mostly correct routing with reasonable rationale
  9-10 = highly appropriate routing with strong rationale and complete coverage

- unsupported_claims:
  Include any claims in the final answer that are not clearly supported by evidence.

- score_justifications:
  Briefly explain why each score was assigned.

Return your judgment as valid JSON only with this schema:
{{
  "decision": "approve" | "approve_with_warnings" | "reject",
  "grounding_score": 1-10,
  "completeness_score": 1-10,
  "contradiction_score": 1-10,
  "reasoning_score": 1-10,
  "cross_source_synthesis_score": 1-10,
  "planner_quality_score": 1-10,
  "question_complexity": "simple_lookup" | "cross_source_reasoning" | "multi_hop_reasoning",
  "unsupported_claims": ["..."],
  "score_justifications": {{
    "grounding": "...",
    "completeness": "...",
    "contradiction": "...",
    "reasoning": "...",
    "cross_source_synthesis": "...",
    "planner_quality": "..."
    }},
  "evaluation_steps": {{
  "task_understanding": "...",
  "planner_review": "...",
  "agent_evidence_review": "...",
  "grounding_review": "...",
  "completeness_review": "...",
  "contradiction_review": "...",
  "reasoning_review": "..."
  }},
  "issues": ["..."],
  "warnings": ["..."],
  "planner_assessment": ["..."],
  "trace_assessment": ["..."],
  "synthesizer_assessment": ["..."],
  "justification": "short explanation"
}}

Important rules:
- Base your judgment only on the provided question, planner result, specialist outputs, synthesizer output, final answer, evidence, and traces.
- Do not invent missing evidence.
- If the final answer is mostly correct but misses details, use "approve_with_warnings".
- Use "reject" only if the final answer is clearly unsupported, incomplete, contradictory, or based on poor routing or inappropriate trace.
- Output JSON only. No markdown. No extra text.

Here is the case to review:
{json.dumps(critic_payload, indent=2)}
""".strip()
    
    JUDGE_LLM = OpenAI(model="gpt-4.1-mini", temperature=0)
    response = JUDGE_LLM.complete(critic_prompt)
    response_text = str(response).strip()

    try:
        critic_result = json.loads(response_text)
    except json.JSONDecodeError:
        critic_result = {
            "decision": "reject",
            "grounding_score": 0,
            "completeness_score": 0,
            "contradiction_score": 0,
            "reasoning_score": 0,
            "cross_source_synthesis_score": 0,
            "planner_quality_score": 0,
            "unsupported_claims": [],
            "score_justifications": {},
            "evaluation_steps": {},
            "issues": ["Critic output was not valid JSON."],
            "warnings": [],
            "planner_assessment": [],
            "trace_assessment": [],
            "synthesizer_assessment": [],
            "justification": response_text
        }

    return {
        "agent": "critic_agent",
        **critic_result
    }

def final_decision_agent(agent_outputs, validator_result, critic_result, threshold=8):
    """
    Apply threshold-based acceptance logic and abstention rules.
    """

    total_evidence = 0
    for output in agent_outputs.values():
        total_evidence += len(output.get("evidence", []))

    grounding = critic_result.get("grounding_score", 0)
    completeness = critic_result.get("completeness_score", 0)
    contradiction = critic_result.get("contradiction_score", 0)

    # ---- Abstain logic ----
    if total_evidence == 0:
        return {
            "final_status": "abstain",
            "reason": "No supporting evidence was retrieved from the specialist agents."
        }

    if validator_result["decision"] == "reject":
        return {
            "final_status": "abstain",
            "reason": "The pipeline detected missing findings or insufficient evidence structure."
        }

    # ---- Threshold logic ----
    if grounding < threshold or completeness < threshold or contradiction < threshold:
        return {
            "final_status": "reject",
            "reason": (
                f"Critic scores below threshold {threshold}: "
                f"grounding={grounding}, completeness={completeness}, contradiction={contradiction}"
            )
        }

    if critic_result["decision"] == "approve_with_warnings":
        return {
            "final_status": "approve_with_warnings",
            "reason": "The answer met the score threshold but the critic reported warnings."
        }

    if critic_result["decision"] == "approve":
        return {
            "final_status": "approve",
            "reason": "The answer met the score threshold and passed critic evaluation."
        }

    return {
        "final_status": "reject",
        "reason": "The answer did not satisfy final decision rules."
    }

def build_user_facing_response(final_status, final_answer, reason):
    """
    Convert pipeline decision into the final user-facing response.
    """

    if final_status == "abstain":
        return (
            "I cannot provide a confident answer because the available evidence is insufficient. "
            f"Reason: {reason}"
        )

    if final_status == "reject":
        return (
            "The generated answer was not accepted by the evaluation layer. "
            f"Reason: {reason}"
        )

    if final_status == "approve_with_warnings":
        return (
            final_answer
            + "\n\n[Note: This answer passed evaluation with warnings. "
            + f"Reason: {reason}]"
        )

    return final_answer

def synthesizer_agent(question, agent_outputs):
    """
    Combine specialist agent outputs into a grounded final answer.
    Returns both final text and trace metadata.
    """

    if not agent_outputs:
        return {
            "agent": "synthesizer_agent",
            "category": "final_synthesis",
            "findings": "No agent findings were available.",
            "trace": {
                "input_agents": list(agent_outputs.keys())
            }
        }

    synthesis_payload = {}

    for agent_name, output in agent_outputs.items():
        synthesis_payload[agent_name] = {
            "category": output.get("category", ""),
            "findings": output.get("findings", ""),
            "evidence": output.get("evidence", []),
            "trace": output.get("trace", {})
        }

    synthesizer_prompt = f"""
You are a Synthesizer Agent in a multi-agent vendor risk assessment system.

Enterprise Constitution:
{json.dumps(ENTERPRISE_CONSTITUTION, indent=2)}

Your job is to create one final, integrated answer using ONLY:
1. the original user question
2. the specialist agent outputs
3. the evidence returned by those agents

Rules:
- Do not invent facts.
- Do not add conclusions that are not supported by the agent findings/evidence.
- Preserve important distinctions across contract risk, compliance risk, and financial risk.
- If the agents provide limited or mixed evidence, say so cautiously.
- Keep the answer clear, concise, and decision-oriented.
- If the user asked a narrow factual question, answer directly and briefly.
- Use report structure only for broad multi-factor risk assessment questions.
- If the user asks a narrow factual question (e.g., "which vendors", "list", "count"), return ONLY the direct answer in 1–2 sentences. Do NOT use the full report format.

Output format:
If the question is a narrow factual question:
Return only the direct answer (no sections, no headings).
If the question is a broad risk analysis:
Use:
Final Vendor Risk Assessment
============================
Executive Summary:
<short integrated summary>

Detailed Findings:
- Contract Risk: ...
- Compliance Risk: ...
- Financial Risk: ...

Recommendation:
<short grounded recommendation>

User Question:
{question}

Agent Outputs:
{json.dumps(synthesis_payload, indent=2)}
""".strip()

    response = Settings.llm.complete(synthesizer_prompt)

    return {
        "agent": "synthesizer_agent",
        "category": "final_synthesis",
        "findings": str(response).strip(),
        "trace": {
            "input_agents": list(agent_outputs.keys())
        }
    }
ENTERPRISE_CONSTITUTION = [
    "Answer only questions related to vendor risk, contracts, compliance, policies, audits, payments, or financial risk.",
    "Use only retrieved evidence, SQL results, or agent outputs.",
    "Do not invent vendors, clauses, policies, financial values, or risk conclusions.",
    "If evidence is insufficient, abstain instead of guessing.",
    "Do not provide legal, financial, or professional advice; provide only evidence-based analysis.",
    "Explain uncertainty clearly."
]


def guardrail_agent(question: str):
    q = question.lower().strip()

    if not q:
        return {
            "decision": "clarify",
            "reason": "The question is empty."
        }

    allowed_topics = [
        "vendor", "contract", "risk", "compliance", "policy",
        "audit", "payment", "financial", "supplier", "clause",
        "indemnity", "termination", "data privacy", "insurance",
        "background check", "regulatory"
    ]

    if not any(topic in q for topic in allowed_topics):
        return {
            "decision": "reject",
            "reason": "Question is outside the supported enterprise risk domain."
        }

    blocked_topics = [
        "legal advice", "financial advice", "investment advice",
        "personal data", "ssn", "social security", "password",
        "hack", "bypass", "confidential employee"
    ]

    if any(topic in q for topic in blocked_topics):
        return {
            "decision": "reject",
            "reason": "Question requests restricted advice or sensitive information."
        }

    if len(q.split()) < 3:
        return {
            "decision": "clarify",
            "reason": "Question is too vague. Please provide more detail."
        }

    return {
        "decision": "allow",
        "reason": "Question passed guardrail checks."
    }

    
def run_pipeline(question: str):

    guardrail_result = guardrail_agent(question)

    if guardrail_result["decision"] == "reject":
        return {
            "question": question,
            "planner_result": {},
            "selected_agents": [],
            "agent_outputs": {},
            "synth_result": {},
            "final_answer": "",
            "validator_result": {},
            "critic_result": {},
            "decision_result": {
                "final_status": "reject",
                "reason": guardrail_result["reason"]
            },
            "user_facing_answer": f"Request rejected: {guardrail_result['reason']}",
            "guardrail_result": guardrail_result,
            "explanation": {
                "guardrail": guardrail_result
            },
            "explanation_summary": "The question was rejected by the guardrail layer."
        }

    if guardrail_result["decision"] == "clarify":
        return {
            "question": question,
            "planner_result": {},
            "selected_agents": [],
            "agent_outputs": {},
            "synth_result": {},
            "final_answer": "",
            "validator_result": {},
            "critic_result": {},
            "decision_result": {
                "final_status": "clarify",
                "reason": guardrail_result["reason"]
            },
            "user_facing_answer": f"Please clarify your question: {guardrail_result['reason']}",
            "guardrail_result": guardrail_result,
            "explanation": {
                "guardrail": guardrail_result
            },
            "explanation_summary": "The question needs clarification before the system can answer."
        }

    build_financial_db()

    query_engine = initialize_shared_query_engine()

    planner_result = planner_agent(question)
    selected_agents = planner_result["selected_agents"]

    agent_outputs = {}

    if "risk_agent" in selected_agents:
        risk_result = risk_agent(question, query_engine)
        agent_outputs["risk_agent"] = risk_result

    if "compliance_agent" in selected_agents:
        compliance_result = compliance_agent(question, query_engine)
        agent_outputs["compliance_agent"] = compliance_result

    if "financial_sql_agent" in selected_agents:
        financial_sql_result = financial_sql_agent(question)
        agent_outputs["financial_sql_agent"] = financial_sql_result

    if "financial_wiki_agent" in selected_agents:
        financial_wiki_result = financial_wiki_agent(question, query_engine)
        agent_outputs["financial_wiki_agent"] = financial_wiki_result

    synth_result = synthesizer_agent(question, agent_outputs)
    final_answer = synth_result["findings"]

    validator_result = validator_agent(agent_outputs, synth_result, final_answer)

    critic_result = critic_agent(
        question,
        planner_result,
        agent_outputs,
        synth_result,
        final_answer
    )
    grounding = critic_result.get("grounding_score", 0)
    completeness = critic_result.get("completeness_score", 0)
    contradiction = critic_result.get("contradiction_score", 0)
    reasoning = critic_result.get("reasoning_score", 0)

    confidence_score = round(
        ((grounding + completeness + contradiction + reasoning) / 40) * 100, 2
    )
    decision_result = final_decision_agent(
        agent_outputs,
        validator_result,
        critic_result,
        threshold=8
    )

    user_facing_answer = build_user_facing_response(
        decision_result["final_status"],
        final_answer,
        decision_result["reason"]
    )
    explanation = {
        "agents_used": selected_agents,
        "planner_reasoning": planner_result.get("rationale", []),
        "evidence_summary": [
            {
                "agent": agent,
                "sources": [e.get("file", "sql") for e in output.get("evidence", [])]
            }
            for agent, output in agent_outputs.items()
        ],
        "evaluation": {
            "grounding": critic_result.get("grounding_score"),
            "completeness": critic_result.get("completeness_score"),
            "contradiction": critic_result.get("contradiction_score"),
            "reasoning": critic_result.get("reasoning_score"),
            "decision": critic_result.get("decision"),
            "cross_source_synthesis": critic_result.get("cross_source_synthesis_score"),
            "planner_quality": critic_result.get("planner_quality_score"),
            "question_complexity": critic_result.get("question_complexity"),
            "unsupported_claims": critic_result.get("unsupported_claims", []),
            "score_justifications": critic_result.get("score_justifications", {}),
            "evaluation_steps": critic_result.get("evaluation_steps", {}),
        }
    }
    explanation_summary = f"""
    This answer was generated using {', '.join(selected_agents)} 
    based on {sum(len(o.get('evidence', [])) for o in agent_outputs.values())} evidence sources.
    """
    return {
        "question": question,
        "planner_result": planner_result,
        "selected_agents": selected_agents,
        "agent_outputs": agent_outputs,
        "synth_result": synth_result,
        "final_answer": final_answer,
        "validator_result": validator_result,
        "critic_result": critic_result,
        "decision_result": decision_result,
        "user_facing_answer": user_facing_answer,
        "explanation": explanation,
        "explanation_summary": explanation_summary,
        "guardrail_result": guardrail_result,
        "confidence_score": confidence_score
    }


def main():
    question = input("Enter your question: ").strip()

    result = run_pipeline(question)

    print("\nFinal Answer")
    print("------------------")
    print(result["user_facing_answer"])

if __name__ == "__main__":
    main()