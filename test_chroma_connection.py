import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from services import document_embedding


class ChromaConnectionTests(unittest.TestCase):
    def test_embeddings_are_written_to_configured_http_server(self):
        chunks = [SimpleNamespace(page_content="hello", metadata={"filename": "a.md"})]
        with (
            patch.dict(os.environ, {"CHROMA_HOST": "chroma", "CHROMA_PORT": "9000"}),
            patch.object(document_embedding, "HttpClient") as http_client,
            patch.object(document_embedding, "get_embedding_model") as get_model,
        ):
            http_client.return_value.list_collections.return_value = []
            get_model.return_value.encode.return_value = [[0.1, 0.2]]
            document_embedding.create_embeddings(chunks)

        http_client.assert_called_once_with(host="chroma", port=9000)
        http_client.return_value.get_or_create_collection.return_value.upsert.assert_called_once_with(
            ids=["0"], embeddings=[[0.1, 0.2]], documents=["hello"],
            metadatas=[{"filename": "a.md"}],
        )

    def test_default_http_server_is_accessible_from_host(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(document_embedding, "HttpClient") as http_client,
            patch.object(document_embedding, "get_embedding_model"),
        ):
            http_client.return_value.list_collections.return_value = []
            document_embedding.create_embeddings([SimpleNamespace(page_content="hello", metadata={})])

        http_client.assert_called_once_with(host="localhost", port=8001)


if __name__ == "__main__":
    unittest.main()
