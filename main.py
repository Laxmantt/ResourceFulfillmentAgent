import os
from fastapi import FastAPI
from pydantic import BaseModel
from supabase.client import create_client, Client
import requests
from sentence_transformers import SentenceTransformer

# -------------------- CONFIG --------------------
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
GITHUB_CHAT_MODEL = os.environ.get("GITHUB_CHAT_MODEL")
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
TOP_K = 5

# -------------------- INIT --------------------
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
app = FastAPI(title="Bank Policy RAG Assistant")

# -------------------- GITHUB LLM --------------------
class GitHubChatLLM:
    def __init__(self, model_name: str, token: str):
        self.model_name = model_name
        self.token = token
        self.endpoint = "https://models.github.ai/inference/chat/completions"

    def __call__(self, prompt: str) -> str:
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "You are a professional bank policy assistant. Answer concisely based ONLY on the provided documents. If the answer is not present, say so clearly. Maintain a neutral and professional tone."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0,
            "top_p": 1.0,
            "max_tokens": 1000
        }
        resp = requests.post(self.endpoint, headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

llm = GitHubChatLLM(GITHUB_CHAT_MODEL, GITHUB_TOKEN)

# -------------------- DATA --------------------
class QueryRequest(BaseModel):
    question: str

# -------------------- RETRIEVAL --------------------
def retrieve(query: str, k: int = TOP_K) -> str:
    """Retrieve top-k relevant policy chunks from Supabase using precomputed embeddings."""
    # Embed the query
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    query_vector = embed_model.encode([query], convert_to_numpy=True).tolist()[0]

    # Call the Supabase RPC function
    response = supabase.rpc("match_documents", {"query_embedding": query_vector, "filter": {}}).execute()

    if response.data is None:
        raise RuntimeError(f"Supabase RPC returned no data. Full response: {response}")

    docs = response.data[:k]  # top-k results
    serialized = "\n\n".join(
        f"Source: {doc.get('metadata', {}).get('source', 'unknown')}\nContent: {doc.get('content', '')}"
        for doc in docs
    )
    return serialized

# -------------------- RAG QUERY --------------------
def rag_query(query: str) -> str:
    context = retrieve(query)
    prompt = (
        f"Answer the following question based only on the policy documents below:\n\n"
        f"{context}\n\nQuestion: {query}"
    )
    return llm(prompt)

# -------------------- API --------------------
@app.post("/query")
def query(request: QueryRequest):
    answer = rag_query(request.question)
    return {"answer": answer}
