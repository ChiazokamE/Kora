from chromadb import PersistentClient
from langchain_huggingface import HuggingFaceEmbeddings
import os
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# DB_NAME = str(Path(__file__).parent.parent / "preprocessed_db")
DB_NAME = "kora_db"
collection_name = "kb_kora"

# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# embedding_model = "Qwen/Qwen3-Embedding-8B"
# groq_api_key = os.getenv('GROQ_API_KEY')
# groq_url = "https://api.groq.com/openai/v1"
# groq = OpenAI(api_key=groq_api_key, base_url=groq_url)

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_TOKEN"),
)

def create_embeddings(chunks):
    chroma = PersistentClient(path=DB_NAME)
    if collection_name in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(collection_name)

    texts = [chunk.page_content for chunk in chunks]
    # embeddings = client.embeddings.create(model=embedding_model, input=texts).data
    embeddings = embedding_model.encode(texts)

    print(embeddings, "<<<<_----->>>>>>")
    # vectors = [e.embedding for e in embeddings]

    collection = chroma.get_or_create_collection(collection_name)

    ids = [str(i) for i in range(len(chunks))]
    metas = [chunk.metadata for chunk in chunks]

    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
    print(f"Vectorstore created with {collection.count()} documents")