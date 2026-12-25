from collections import defaultdict
import json

from chromadb import PersistentClient
from langchain_huggingface import HuggingFaceEmbeddings
import os
from openai import OpenAI

# DB_NAME = str(Path(__file__).parent.parent / "preprocessed_db")
DB_NAME = "kora_db"
collection_name = "kb_kora"

# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
embedding_model = "Qwen/Qwen3-Embedding-8B"
# groq_api_key = os.getenv('GROQ_API_KEY')
# groq_url = "https://api.groq.com/openai/v1"
# groq = OpenAI(api_key=groq_api_key, base_url=groq_url)

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_TOKEN"),
)

def create_embeddings(chunks):
    if not chunks:
        return

    texts = [chunk.page_content for chunk in chunks]
    metas = [chunk.metadata for chunk in chunks]
    indices = defaultdict(int)
    ids = []
    for metadata in metas:
        filename = metadata["filename"]
        ids.append(json.dumps([filename, indices[filename]]))
        indices[filename] += 1

    embeddings = client.embeddings.create(model=embedding_model, input=texts).data
    vectors = [e.embedding for e in embeddings]

    chroma = PersistentClient(path=DB_NAME)
    collection = chroma.get_or_create_collection(collection_name)
    existing_ids = set()
    for filename in indices:
        existing_ids.update(collection.get(where={"filename": filename}, include=[])["ids"])

    collection.upsert(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)
    stale_ids = existing_ids.difference(ids)
    if stale_ids:
        collection.delete(ids=list(stale_ids))

    print(f"Vectorstore contains {collection.count()} documents")