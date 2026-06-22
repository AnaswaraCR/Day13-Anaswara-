import json

def classify_failure(item):
    """
    Classifies the failure type based on scores and reasons
    """

    correctness = item.get("correctness_score", 5)
    faithfulness = item.get("faithfulness_score", 5)

    correctness_reason = item.get("correctness_reason", "").lower()
    faithfulness_reason = item.get("faithfulness_reason", "").lower()

    question = item.get("question", "")
    retrieved_context = item.get("retrieved_context", "")
    model_answer = item.get("model_answer", "")
    expected_answer = item.get("expected_answer", "")

    # ---- Case 1: Faithfulness low → likely retrieval issue ----
    if faithfulness < 4:
        if retrieved_context.strip() == "":
            return "retrieval_failure", "No context retrieved"
        else:
            return "retrieval_failure", "Context not relevant"

    # ---- Case 2: Correctness low but faithfulness high ----
    if correctness < 4 and faithfulness >= 4:
        # Check if answer overlaps with expected answer (loose check)
        if any(word in model_answer.lower() for word in expected_answer.lower().split()):
            return "judge_calibration_issue", "Answer partially correct but phrased differently"
        else:
            return "generation_failure", "Model failed despite correct context"

    # ---- Case 3: Both low ----
    if correctness < 4 and faithfulness < 4:
        return "retrieval_failure", "Bad context → bad answer"

    return "ok", "No issue"


def suggest_fix(failure_type, item):
    """
    Suggests fixes based on failure type
    """

    retrieved_context = item.get("retrieved_context", "")
    expected_answer = item.get("expected_answer", "")

    if failure_type == "retrieval_failure":
        if retrieved_context.strip() == "":
            return "Document likely missing answer OR retrieval failed completely. Try better embeddings or check document coverage."
        else:
            return "Improve chunking (smaller + overlapping chunks) or increase top_k (e.g., 5)."

    elif failure_type == "generation_failure":
        return "Improve system prompt: ask model to include ALL details from context. If persists → model limitation."

    elif failure_type == "judge_calibration_issue":
        return "Relax evaluation criteria or improve judge prompt to allow paraphrased answers."

    return "No fix needed"


def analyze_eval_scores(input_file="eval_scores.json", output_file="analysis.json"):
    with open(input_file, "r") as f:
        data = json.load(f)

    analysis_results = []

    for item in data:
        correctness = item.get("correctness_score", 5)
        faithfulness = item.get("faithfulness_score", 5)

        # Only analyze low scores
        if correctness < 4 or faithfulness < 4:
            failure_type, reason = classify_failure(item)
            fix = suggest_fix(failure_type, item)

            analysis = {
                "question": item.get("question"),
                "correctness_score": correctness,
                "faithfulness_score": faithfulness,
                "failure_type": failure_type,
                "diagnosis": reason,
                "suggested_fix": fix
            }

            analysis_results.append(analysis)

    # Save results
    with open(output_file, "w") as f:
        json.dump(analysis_results, f, indent=4)

    print(f" Analysis saved to {output_file}")


# Run the analysis
if __name__ == "__main__":
    analyze_eval_scores()