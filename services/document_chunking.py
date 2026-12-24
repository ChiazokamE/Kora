from pathlib import Path
# from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from groq import BadRequestError, Groq
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field
# from chromadb import PersistentClient
from tqdm import tqdm
from multiprocessing import Pool
from tenacity import retry, stop_after_attempt, wait_exponential
import logging
import os


load_dotenv(override=True)

MODEL = "openai/gpt-oss-20b"
groq = Groq()


AVERAGE_CHUNK_SIZE = 1000
MAX_GENERATION_ATTEMPTS = 2
MAX_SPLIT_DEPTH = 2
MIN_SPLIT_SIZE = 1000
SPLIT_OVERLAP = 100
WORKERS = 3
wait = wait_exponential(multiplier=1, min=10, max=240)
logger = logging.getLogger(__name__)


class Result(BaseModel):
    page_content: str
    metadata: dict

class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")
    headline: str = Field(
        description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query",
    )
    summary: str = Field(
        description="A few sentences summarizing the content of this chunk to answer common questions"
    )
    original_text: str = Field(
        description="The original text of this chunk from the provided document, exactly as is, not changed in any way"
    )
    def as_result(self, document):
        metadata = {"filename": document["filename"]}
        return Result(
            page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text,
            metadata=metadata,
        )

class Chunks(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunks: list[Chunk]


def create_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
    docs = [
        Document(page_content=doc["text"], metadata={"filename": doc["filename"]})
        for doc in documents
    ]
    return splitter.split_documents(docs)
