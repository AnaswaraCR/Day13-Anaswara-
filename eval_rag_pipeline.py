from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai

#  Replace with your API key
genai.configure(api_key="YOUR_GEMINI_API_KEY")

vector_db = None


def load_and_index_document(file_path):
    global vector_db

    # Load document
    loader = TextLoader(file_path)
    documents = loader.load()

    # Split into chunks
    splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings()

    # Create vector DB
    vector_db = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory="./chroma_db"
    )

    vector_db.persist()
    print("Document indexed successfully!")


def get_rag_answer(question):
    global vector_db

    if vector_db is None:
        return "Error: Document not indexed."

    # Retrieve top chunks
    docs = vector_db.similarity_search(question, k=3)
    context = "\n".join([doc.page_content for doc in docs])

    # Prompt
    prompt = f"""
You are a strict QA system.

Rules:
- Answer ONLY using the context
- If answer is not in context, say: "I don't have that information."

Context:
{context}

Question:
{question}
"""

    try:
        model = genai.GenerativeModel("gemini-2.5-flash-lite")
        response = model.generate_content(prompt)

        if not response.text:
            return "No response generated."

        return response.text.strip()

    except Exception as e:
        return f"Error: {str(e)}"