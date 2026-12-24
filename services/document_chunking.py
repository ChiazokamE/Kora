from pathlib import Path
# from openai import OpenAI
from groq import Groq
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field
# from chromadb import PersistentClient
from tqdm import tqdm
from multiprocessing import Pool
from tenacity import retry, stop_after_attempt, wait_exponential
import os


load_dotenv(override=True)

# groq_api_key = os.getenv('GROQ_API_KEY')
MODEL = "openai/gpt-oss-20b"
groq = Groq()
# groq_url = "https://api.groq.com/openai/v1"
# groq = OpenAI(api_key=groq_api_key, base_url=groq_url)


AVERAGE_CHUNK_SIZE = 100
WORKERS = 3
wait = wait_exponential(multiplier=1, min=10, max=240)

# openai = OpenAI()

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
    

Chunks_schema = {"type": "json_schema", "json_schema": {"name": "chunks", "strict": True, "schema": Chunks.model_json_schema()}}

def make_prompt(document):
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    return f"""
You take a document and you split the document into overlapping chunks for a KnowledgeBase.

The document is from the shared drive of a company called Kora grid.
The document has been retrieved from: {document["filename"]}

A chatbot will use these chunks to answer questions about the company.
You should divide up the document as you see fit, being sure that the entire document is returned across the chunks - don't leave anything out.
This document should probably be split into at least {how_many} chunks, but you can have more or less as appropriate, ensuring that there are individual chunks to answer specific questions.
There should be overlap between the chunks as appropriate; typically about 25% overlap or about 50 words, so you have the same text in multiple chunks for best retrieval results.

For each chunk, you should provide a headline, a summary, and the original text of the chunk.
Together your chunks should represent the entire document with overlap.

Here is the document:

{document["text"]}

Respond with the chunks.
"""

@retry(wait=wait, stop=stop_after_attempt(3), reraise=True)
def process_document(document):
    messages = [{"role": "user", "content": make_prompt(document)}]
    # response = groq.chat.completions.create(model=MODEL, extra_body={"reasoning_effort": "none"}, messages=messages, response_format=Chunks_schema)
    response = groq.chat.completions.create(
        model=MODEL,
        messages=messages,
        response_format=Chunks_schema,
    )
    print("??????????", response)
    reply = response.choices[0].message.content
    doc_as_chunks = Chunks.model_validate_json(reply).chunks
    return [chunk.as_result(document) for chunk in doc_as_chunks]

# def create_chunks(documents):
#     """
#     Create chunks using a number of workers in parallel.
#     If you get a rate limit error, set the WORKERS to 1.
#     """
#     chunks = []
#     with Pool(processes=WORKERS) as pool:
#         for result in tqdm(pool.imap_unordered(process_document, documents), total=len(documents)):
#             chunks.extend(result)
#     return chunks

def create_chunks(documents):
    return [chunk for document in documents for chunk in process_document(document)]
