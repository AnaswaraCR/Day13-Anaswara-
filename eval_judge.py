import json
import re
import os
from google import genai
from dotenv import load_dotenv

# -----------------------------
# LOAD ENV VARIABLES
# -----------------------------
load_dotenv()

API_KEY = os.getenv("API_KEY")

if not API_KEY:
    raise ValueError("API_KEY not found. Please set it in .env file")

client = genai.Client(api_key=API_KEY)

# -----------------------------
# JUDGE PROMPT (STRICT)
# -----------------------------
JUDGE_PROMPT = """
You are a strict evaluation judge for a Retrieval-Augmented Generation (RAG) system.

Evaluate the answer on two dimensions:

1. Correctness
- 5: Completely correct
- 3: Partially correct
- 1: Incorrect

2. Faithfulness
- 5: Fully grounded in context
- 3: Mostly grounded with minor additions
- 1: Not grounded / hallucinated

Rules:
- Use ONLY the provided Question, Context, Expected Answer, and Actual Answer
- Do NOT use outside knowledge
- Be strict
- Evaluate both independently
- If answer says "I don't have that information" and context lacks answer → score 5 for both

Return ONLY valid JSON (no text before or after):

{
  "correctness_score": 1 or 3 or 5,
  "correctness_reason": "short reason",
  "faithfulness_score": 1 or 3 or 5,
  "faithfulness_reason": "short reason"
}
"""

# -----------------------------
# JSON EXTRACTOR (ROBUST)
# -----------------------------
def extract_json(text):
    try:
        return json.loads(text)
    except:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except:
                return None
        return None

# -----------------------------
# JUDGE FUNCTION
# -----------------------------
def judge_answer(question, context, expected, actual):
    full_prompt = f"""
{JUDGE_PROMPT}

---

Evaluate the following:

Question:
{question}

Context:
{context}

Expected Answer:
{expected}

Actual Answer:
{actual}

Return ONLY JSON.
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=full_prompt
        )

        raw_output = response.text.strip()

        # Debug output
        print("\n RAW MODEL OUTPUT:\n", raw_output)

        parsed = extract_json(raw_output)

        if parsed:
            return parsed
        else:
            return {
                "correctness_score": 0,
                "correctness_reason": "JSON parse failed",
                "faithfulness_score": 0,
                "faithfulness_reason": "JSON parse failed"
            }

    except Exception as e:
        return {
            "correctness_score": 0,
            "correctness_reason": f"Error: {str(e)}",
            "faithfulness_score": 0,
            "faithfulness_reason": f"Error: {str(e)}"
        }

# -----------------------------
# MAIN EVALUATION
# -----------------------------
def run_judge():
    with open("eval_results.json", "r") as f:
        data = json.load(f)

    scored_results = []

    total = len(data)
    sum_correctness = 0
    sum_faithfulness = 0

    print("\n Running Judge Evaluation...\n")

    for i, item in enumerate(data, 1):
        question = item["question"]
        expected = item["expected"]
        actual = item["actual"]
        context = item.get("context", "")

        scores = judge_answer(question, context, expected, actual)

        combined = {**item, **scores}
        scored_results.append(combined)

        # accumulate
        if scores["correctness_score"] in [1, 3, 5]:
            sum_correctness += scores["correctness_score"]
        if scores["faithfulness_score"] in [1, 3, 5]:
            sum_faithfulness += scores["faithfulness_score"]

        print(f"\n[{i}/{total}]")
        print(f"Q: {question}")
        print(f"Correctness: {scores['correctness_score']}")
        print(f"Faithfulness: {scores['faithfulness_score']}")
        print("-" * 50)

    # Save results
    with open("scored_results.json", "w") as f:
        json.dump(scored_results, f, indent=4)

    # Summary
    avg_correctness = sum_correctness / total if total else 0
    avg_faithfulness = sum_faithfulness / total if total else 0

    print("\n===== SUMMARY =====")
    print(f"Total Questions  : {total}")
    print(f"Avg Correctness  : {avg_correctness:.2f}")
    print(f"Avg Faithfulness : {avg_faithfulness:.2f}")
    print("\nResults saved to scored_results.json")

# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    run_judge()