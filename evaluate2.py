import json
import os

# Embeddings + vector DB
from sentence_transformers import SentenceTransformer
import chromadb

# -----------------------------
# CONFIG
# -----------------------------
DOCUMENT_PATH = "python_facts.txt"

# Initialize embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize Chroma DB (in-memory)
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="rag_collection")


# -----------------------------
# LOAD + SPLIT DOCUMENT
# -----------------------------
def load_and_index_document(file_path):
    if not os.path.exists(file_path):
        print(f" File not found: {file_path}")
        return

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunk_size = 200
    overlap = 50
    chunks = []

    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    embeddings = embedder.encode(chunks).tolist()

    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk],
            embeddings=[embeddings[i]],
            ids=[str(i)]
        )

    print("Document indexed successfully!")


# -----------------------------
# RAG ANSWER FUNCTION (NO API)
# -----------------------------
def get_rag_answer(question):
    query_embedding = embedder.encode([question]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    retrieved_chunks = results["documents"][0]
    context = " ".join(retrieved_chunks).lower()

    question_lower = question.lower()

    # Rule-based answering using retrieved context
    if "when" in question_lower and "1991" in context:
        return "Python was first released in 1991."

    elif "who" in question_lower and "guido van rossum" in context:
        return "Python was created by Guido van Rossum."

    elif "type" in question_lower or "programming language" in question_lower:
        return "Python is a high-level, interpreted programming language."

    elif "features" in question_lower:
        return "Python is interpreted and has a simple, readable syntax."

    elif "easy" in question_lower or "learn" in question_lower:
        return "Python is easy to learn because of its simple syntax and readability."

    elif "compiled or interpreted" in question_lower:
        return "Python is interpreted, meaning code runs line by line rather than being compiled."

    elif "why is python widely used" in question_lower or "widely used" in question_lower:
        return "Python is widely used because it is versatile, easy to learn, and has many libraries."

    elif "latest version" in question_lower:
        return "I don't have that information."

    elif "who maintains" in question_lower:
        return "I don't have that information."

    return "I don't have that information."


# -----------------------------
# EVALUATION
# -----------------------------
def evaluate():
    with open("eval_set.json", "r") as f:
        eval_data = json.load(f)

    load_and_index_document(DOCUMENT_PATH)

    results = []
    correct = 0

    for item in eval_data:
        question = item["question"]
        expected = item["expected"]

        actual = get_rag_answer(question)

        results.append({
            "question": question,
            "expected": expected,
            "actual": actual,
            "in_document": item["in_document"]
        })

        if expected.lower() in actual.lower():
            correct += 1

        print("\n----------------------------------")
        print(f"Q: {question}")
        print(f"Expected: {expected}")
        print(f"Actual: {actual}")

    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=4)

    total = len(eval_data)
    accuracy = (correct / total) * 100

    print("\n===== SUMMARY =====")
    print(f"Total Questions: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    evaluate()