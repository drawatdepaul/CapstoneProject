import csv
from statistics import mean


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_bool(value):
    return str(value).strip().lower() == "true"


def summarize_results(
    input_csv="evaluation_results.csv",
    output_summary_file="final_evaluation_results.txt"
):
    with open(input_csv, "r", encoding="utf-8-sig") as infile:
        reader = csv.DictReader(infile)
        rows = list(reader)

    if not rows:
        print("No evaluation rows found.")
        return

    total = len(rows)

    grounding_scores = [safe_float(r.get("grounding_score")) for r in rows]
    completeness_scores = [safe_float(r.get("completeness_score")) for r in rows]
    contradiction_scores = [safe_float(r.get("contradiction_score")) for r in rows]
    reasoning_scores = [safe_float(r.get("reasoning_score")) for r in rows]
    cross_source_scores = [
        safe_float(r.get("cross_source_synthesis_score"))
        for r in rows
    ]

    planner_scores = [
        safe_float(r.get("planner_quality_score"))
        for r in rows
    ]
    answer_coverages = [safe_float(r.get("answer_coverage")) for r in rows]

    precision_scores = [safe_float(r.get("precision")) for r in rows]
    recall_scores = [safe_float(r.get("recall")) for r in rows]
    f1_scores = [safe_float(r.get("f1")) for r in rows]

    exact_agent_matches = sum(1 for r in rows if safe_bool(r.get("agent_exact_match")))

    validator_approve = sum(1 for r in rows if r.get("validator_decision") == "approve")
    validator_warn = sum(1 for r in rows if r.get("validator_decision") == "approve_with_warnings")
    validator_reject = sum(1 for r in rows if r.get("validator_decision") == "reject")

    critic_approve = sum(1 for r in rows if r.get("critic_decision") == "approve")
    critic_warn = sum(1 for r in rows if r.get("critic_decision") == "approve_with_warnings")
    critic_reject = sum(1 for r in rows if r.get("critic_decision") == "reject")

    final_approve = sum(1 for r in rows if r.get("final_status") == "approve")
    final_warn = sum(1 for r in rows if r.get("final_status") == "approve_with_warnings")
    final_reject = sum(1 for r in rows if r.get("final_status") == "reject")
    final_abstain = sum(1 for r in rows if r.get("final_status") == "abstain")
    final_error = sum(1 for r in rows if r.get("final_status") == "error")

    acceptable_count = sum(
        1 for r in rows
        if safe_float(r.get("grounding_score")) >= 8
        and safe_float(r.get("completeness_score")) >= 8
        and safe_float(r.get("contradiction_score")) >= 8
    )

    avg_grounding = mean(grounding_scores)
    avg_completeness = mean(completeness_scores)
    avg_contradiction = mean(contradiction_scores)
    avg_reasoning = mean(reasoning_scores)
    avg_cross_source = mean(cross_source_scores)
    avg_planner = mean(planner_scores)    
    avg_coverage = mean(answer_coverages)
    avg_precision = mean(precision_scores)
    avg_recall = mean(recall_scores)
    avg_f1 = mean(f1_scores)

    exact_match_pct = (exact_agent_matches / total) * 100
    acceptable_pct = (acceptable_count / total) * 100

    low_coverage_lines = []
    for r in rows:
        if safe_float(r.get("answer_coverage")) < 1.0:
            low_coverage_lines.append(
                f"- {r.get('question', '')} | coverage={r.get('answer_coverage', '')} | missing={r.get('missing_items', '')}"
            )

    summary_text = f"""# Final Multi-Agent Evaluation Results

## Overall Metrics
- Total Questions: {total}
- Average Grounding Score: {avg_grounding:.2f}
- Average Completeness Score: {avg_completeness:.2f}
- Average Contradiction Score: {avg_contradiction:.2f}
- Average Reasoning Score: {avg_reasoning:.2f}
- Average Cross-Source Synthesis Score: {avg_cross_source:.2f}
- Average Planner Quality Score: {avg_planner:.2f}
- Average Answer Coverage: {avg_coverage:.2f}
- Average Precision: {avg_precision:.2f}
- Average Recall: {avg_recall:.2f}
- Average F1 Score: {avg_f1:.2f}

## Planner Performance
- Exact Agent Match Count: {exact_agent_matches}/{total}
- Exact Agent Match Percentage: {exact_match_pct:.1f}%

## Validator Decisions
- Approve: {validator_approve}
- Approve with Warnings: {validator_warn}
- Reject: {validator_reject}

## Critic Decisions
- Approve: {critic_approve}
- Approve with Warnings: {critic_warn}
- Reject: {critic_reject}

## Final Pipeline Decisions
- Approve: {final_approve}
- Approve with Warnings: {final_warn}
- Reject: {final_reject}
- Abstain: {final_abstain}
- Error: {final_error}

## Acceptable Answers
Threshold rule:
- Grounding Score >= 8
- Completeness Score >= 8
- Contradiction Score >= 8

- Acceptable Count: {acceptable_count}/{total}
- Acceptable Percentage: {acceptable_pct:.1f}%
"""

    if low_coverage_lines:
        summary_text += "\n## Low Coverage Questions\n"
        summary_text += "\n".join(low_coverage_lines) + "\n"

    with open(output_summary_file, "w", encoding="utf-8") as outfile:
        outfile.write(summary_text)

    print("\nMULTI-AGENT EVALUATION SUMMARY")
    print("==============================")
    print(summary_text)
    print(f"\nFinal summary saved to: {output_summary_file}")


if __name__ == "__main__":
    summarize_results()