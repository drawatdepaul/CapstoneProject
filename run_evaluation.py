import csv
import json
from multi_agent_basic import run_pipeline
import logging
logging.getLogger().setLevel(logging.ERROR)
import os
os.environ["OPENAI_LOG"] = "error"

def normalize_text(text: str) -> str:
    return str(text).lower().strip()


def get_value(row, *names, default=""):
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return default


def split_items(value: str):
    if not value:
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def expected_agents_to_list(expected_agents: str):
    return split_items(expected_agents)


def score_agent_selection(selected_agents, expected_agents):
    selected_set = set(selected_agents)
    expected_set = set(expected_agents)

    return {
        "agent_exact_match": selected_set == expected_set,
        "agent_overlap_count": len(selected_set.intersection(expected_set)),
        "expected_agent_count": len(expected_set),
        "selected_agent_count": len(selected_set),
    }


def score_answer_contains_expected(final_answer: str, expected_answer: str):
    final_answer_norm = normalize_text(final_answer)
    expected_items = split_items(expected_answer)

    matched_items = []
    missing_items = []

    for item in expected_items:
        if normalize_text(item) in final_answer_norm:
            matched_items.append(item)
        else:
            missing_items.append(item)

    coverage = len(matched_items) / len(expected_items) if expected_items else 0.0

    return {
        "matched_items": matched_items,
        "missing_items": missing_items,
        "answer_coverage": coverage,
    }


def score_precision_recall_f1(final_answer: str, expected_answer: str):
    final_answer_norm = normalize_text(final_answer)
    expected_items = split_items(expected_answer)

    matched = [
        item for item in expected_items
        if normalize_text(item) in final_answer_norm
    ]

    true_positive = len(matched)
    false_negative = len(expected_items) - true_positive
    false_positive = 0  # simple approximation

    precision = true_positive / (true_positive + false_positive) if true_positive else 0
    recall = true_positive / (true_positive + false_negative) if true_positive else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def run_evaluation(
    input_csv="evaluation_test_set.csv",
    output_csv="evaluation_results.csv"
):
    results = []

    with open(input_csv, "r", encoding="utf-8-sig") as infile:
        reader = csv.DictReader(infile)

        for row_num, row in enumerate(reader, start=1):
            question = get_value(row, "question")
            expected_answer = get_value(row, "expected_answer", "expected_keywords")
            expected_agents_raw = get_value(row, "expected_agents", "expected_route")
            query_type = get_value(row, "query_type", "question_type")

            print(f"\nRunning evaluation {row_num}: {question}")

            try:
                pipeline_result = run_pipeline(question)

                selected_agents = pipeline_result.get("selected_agents", [])
                final_answer = pipeline_result.get("final_answer", "")
                validator_result = pipeline_result.get("validator_result", {})
                critic_result = pipeline_result.get("critic_result", {})
                decision_result = pipeline_result.get("decision_result", {})
                user_facing_answer = pipeline_result.get("user_facing_answer", "")

                expected_agents = expected_agents_to_list(expected_agents_raw)

                agent_score = score_agent_selection(selected_agents, expected_agents)
                answer_score = score_answer_contains_expected(final_answer, expected_answer)
                prf_score = score_precision_recall_f1(final_answer, expected_answer)

                result_row = {
                    "question": question,
                    "query_type": query_type,
                    "expected_answer": expected_answer,
                    "expected_agents": expected_agents_raw,
                    "selected_agents": ";".join(selected_agents),

                    "agent_exact_match": agent_score["agent_exact_match"],
                    "agent_overlap_count": agent_score["agent_overlap_count"],
                    "expected_agent_count": agent_score["expected_agent_count"],
                    "selected_agent_count": agent_score["selected_agent_count"],

                    "answer_coverage": round(answer_score["answer_coverage"], 3),
                    "matched_items": "; ".join(answer_score["matched_items"]),
                    "missing_items": "; ".join(answer_score["missing_items"]),

                    "precision": round(prf_score["precision"], 3),
                    "recall": round(prf_score["recall"], 3),
                    "f1": round(prf_score["f1"], 3),

                    "validator_decision": validator_result.get("decision", ""),

                    "critic_decision": critic_result.get("decision", ""),
                    "grounding_score": critic_result.get("grounding_score", ""),
                    "completeness_score": critic_result.get("completeness_score", ""),
                    "contradiction_score": critic_result.get("contradiction_score", ""),
                    "reasoning_score": critic_result.get("reasoning_score", ""),

                    "cross_source_synthesis_score": critic_result.get(
                        "cross_source_synthesis_score", ""
                    ),
                    "planner_quality_score": critic_result.get(
                        "planner_quality_score", ""
                    ),
                    "unsupported_claims": json.dumps(
                        critic_result.get("unsupported_claims", []),
                        ensure_ascii=False
                    ),
                    "score_justifications": json.dumps(
                        critic_result.get("score_justifications", {}),
                        ensure_ascii=False
                    ),

                    "evaluation_steps": json.dumps(
                        critic_result.get("evaluation_steps", {}),
                        ensure_ascii=False
                    ),
                    "critic_justification": critic_result.get("justification", ""),

                    "final_status": decision_result.get("final_status", ""),
                    "final_reason": decision_result.get("reason", ""),

                    "final_answer": final_answer,
                    "user_facing_answer": user_facing_answer,
                    "error": "",
                }

            except Exception as e:
                result_row = {
                    "question": question,
                    "query_type": query_type,
                    "expected_answer": expected_answer,
                    "expected_agents": expected_agents_raw,
                    "selected_agents": "",

                    "agent_exact_match": False,
                    "agent_overlap_count": 0,
                    "expected_agent_count": len(split_items(expected_agents_raw)),
                    "selected_agent_count": 0,

                    "answer_coverage": 0,
                    "matched_items": "",
                    "missing_items": expected_answer,

                    "precision": 0,
                    "recall": 0,
                    "f1": 0,

                    "validator_decision": "",

                    "critic_decision": "",
                    "grounding_score": "",
                    "completeness_score": "",
                    "contradiction_score": "",
                    "reasoning_score": "",

                    "cross_source_synthesis_score": "",
                    "planner_quality_score": "",
                    "unsupported_claims": "",
                    "score_justifications": "",

                    "evaluation_steps": "",
                    "critic_justification": "",

                    "final_status": "error",
                    "final_reason": "",

                    "final_answer": "",
                    "user_facing_answer": "",
                    "error": str(e),
                }

            results.append(result_row)

    fieldnames = [
        "question",
        "query_type",
        "expected_answer",
        "expected_agents",
        "selected_agents",

        "agent_exact_match",
        "agent_overlap_count",
        "expected_agent_count",
        "selected_agent_count",

        "answer_coverage",
        "matched_items",
        "missing_items",

        "precision",
        "recall",
        "f1",

        "validator_decision",

        "critic_decision",
        "grounding_score",
        "completeness_score",
        "contradiction_score",
        "reasoning_score",
        "cross_source_synthesis_score",
        "planner_quality_score",
        "unsupported_claims",
        "score_justifications",
        "evaluation_steps",
        "critic_justification",

        "final_status",
        "final_reason",

        "final_answer",
        "user_facing_answer",
        "error",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nEvaluation complete. Results saved to {output_csv}")


if __name__ == "__main__":
    run_evaluation()