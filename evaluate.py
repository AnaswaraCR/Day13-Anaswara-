import json

# Load eval set (THIS must come before the loop)
with open("eval_set.json", "r") as f:
    eval_data = json.load(f)

def get_model_answer(question):
    return "dummy answer"  # replace later

for item in eval_data:
    question = item["question"]
    expected = item["expected"]
    predicted = get_model_answer(question)

    print("Q:", question)
    print("Expected:", expected)
    print("Predicted:", predicted)
    print("-" * 40)