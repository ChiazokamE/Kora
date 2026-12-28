import os
from functools import lru_cache

from chromadb import HttpClient
from sentence_transformers import SentenceTransformer

collection_name = "kb_kora"

@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def get_chroma_client():
    return HttpClient(
        host=os.getenv("CHROMA_HOST", "localhost"),
        port=int(os.getenv("CHROMA_PORT", "8001")),
    )


def create_embeddings(chunks):
    chroma = get_chroma_client()
    if collection_name in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(collection_name)

    texts = [chunk.page_content for chunk in chunks]
    embeddings = get_embedding_model().encode(texts)


    collection = chroma.get_or_create_collection(collection_name)

    ids = [str(i) for i in range(len(chunks))]
    metas = [chunk.metadata for chunk in chunks]

    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
    print(f"Vectorstore created with {collection.count()} documents")