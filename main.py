from fastapi import FastAPI

from controllers.answer import router as answer_router
from controllers.chat import router as chat_router
from controllers.ingest import router as ingest_router

app = FastAPI()
app.include_router(answer_router)
app.include_router(chat_router)
app.include_router(ingest_router)


@app.get("/")
def main():
    return {"message": "Hello World"}
