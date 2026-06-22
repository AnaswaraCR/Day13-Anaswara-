import json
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

# Initialize client
client = genai.Client(api_key=API_KEY)

# -----------------------------
# LOAD EVAL DATA
# -----------------------------
with open("eval_results.json", "r", encoding="utf-8") as f:
    eval_data = json.load(f)

results = []
total_correctness = 0
total_faithfulness = 0

print("\nEval complete. Results:\n")

# -----------------------------
# LOOP THROUGH DATA
# -----------------------------
for i, item in enumerate(eval_data, start=1):
    question = item.get("question", "")
    expected = item.get("expected", "")
    actual = item.get("actual", "")   # fixed key name
    context = item.get("context", "")

    # Judge prompt
    judge_prompt = f"""
You are an evaluation judge.

Score based on:

Correctness (1-5):
5 = fully correct
3 = partially correct
1 = incorrect

Faithfulness (1-5):
5 = fully grounded in context
3 = partially grounded
1 = hallucinated

ONLY use the provided context for faithfulness.

Question: {question}
Expected answer: {expected}
Actual answer: {actual}

Context:
{context}

Return ONLY valid JSON. No extra text.
{{
  "correctness_score": <number>,
  "correctness_reason": "<short reason>",
  "faithfulness_score": <number>,
  "faithfulness_reason": "<short reason>"
}}
"""

    try:
        # Call Gemini
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=judge_prompt
        )

        raw_output = response.text.strip()

        # Try parsing JSON
        scores = json.loads(raw_output)

        correctness = scores["correctness_score"]
        faithfulness = scores["faithfulness_score"]

        total_correctness += correctness
        total_faithfulness += faithfulness

        results.append({
            "question": question,
            "expected": expected,
            "actual": actual,
            "context": context,
            "correctness_score": correctness,
            "correctness_reason": scores["correctness_reason"],
            "faithfulness_score": faithfulness,
            "faithfulness_reason": scores["faithfulness_reason"]
        })

        print(f"Q{i}: Correctness {correctness}/5 | Faithfulness {faithfulness}/5")

    except Exception as e:
        print(f"Q{i}:  Error - {str(e)}")

# -----------------------------
# SAVE RESULTS
# -----------------------------
with open("eval_scores.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

# -----------------------------
# AVERAGES
# -----------------------------
n = len(results)
avg_correctness = total_correctness / n if n else 0
avg_faithfulness = total_faithfulness / n if n else 0

print("\nAverage correctness:", round(avg_correctness, 2), "/ 5.0")
print("Average faithfulness:", round(avg_faithfulness, 2), "/ 5.0")