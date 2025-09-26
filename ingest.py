import os
from supabase.client import Client, create_client
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import SupabaseVectorStore
from sentence_transformers import SentenceTransformer
from typing import List

# -------------------- CONFIG --------------------
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
CHUNK_SIZE = 500
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # Hugging Face sentence-transformers model

# -------------------- INIT --------------------
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# -------------------- EMBEDDINGS --------------------
class LocalEmbedding:
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

embeddings = LocalEmbedding()

# -------------------- LOAD KNOWLEDGE BASE --------------------
loader = DirectoryLoader("knowledge_base", glob="*.txt", loader_cls=TextLoader)
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=100)
docs = text_splitter.split_documents(documents)

# -------------------- INGEST TO SUPABASE --------------------
vector_store = SupabaseVectorStore.from_documents(
    docs,
    embeddings,
    client=supabase,
    table_name="policy_documents",
    chunk_size=CHUNK_SIZE
)

print("✅ Knowledge base ingestion complete.")
