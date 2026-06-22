import json
from google import genai

from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("API_KEY")

# 1. Load eval results
with open("eval_results.json", "r", encoding="utf-8") as f:
    eval_data = json.load(f)

# 2. Take the first result
first_item = eval_data[0]

question = first_item.get("question", "")
answer = first_item.get("answer", "")
context = first_item.get("context", "")

# 3. Judge prompt
judge_prompt = f"""
You are an evaluation judge.

Score the answer based on:

Correctness (1-5):
5 = fully correct
3 = partially correct
1 = incorrect

Faithfulness (1-5):
5 = fully grounded in context
3 = partially grounded
1 = not grounded / hallucinated

Only use the provided context.

Question:
{question}

Answer:
{answer}

Context:
{context}

Return ONLY valid JSON:
{{
  "correctness_score": <number>,
  "correctness_reason": "<short reason>",
  "faithfulness_score": <number>,
  "faithfulness_reason": "<short reason>"
}}
"""

# 4. Call Gemini model
response = client.models.generate_content(
    model="gemini-2.5-flash-lite",  # fast & cheap
    contents=judge_prompt
)

# 5. Get output
raw_output = response.text.strip()

print("Raw Output:\n")
print(raw_output)

# 6. Parse JSON
try:
    scores = json.loads(raw_output)

    print("\nParsed Scores:\n")
    print("Correctness Score:", scores["correctness_score"])
    print("Correctness Reason:", scores["correctness_reason"])
    print("Faithfulness Score:", scores["faithfulness_score"])
    print("Faithfulness Reason:", scores["faithfulness_reason"])

except json.JSONDecodeError:
    print("\nFailed to parse JSON. Model output was not valid JSON.")