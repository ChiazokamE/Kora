import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from chromadb import PersistentClient
from langchain_core.documents import Document

with patch.dict(os.environ, {"HF_TOKEN": "test-key"}):
    from services import document_embedding


def fake_embeddings(*, model, input):
    return SimpleNamespace(
        data=[SimpleNamespace(embedding=[float(i + 1), 0.0, 0.0]) for i in range(len(input))]
    )


class DocumentEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        path_patch = patch.object(document_embedding, "DB_NAME", self.directory.name)
        path_patch.start()
        self.addCleanup(path_patch.stop)
        self.collection = PersistentClient(path=self.directory.name).get_or_create_collection(
            document_embedding.collection_name
        )

    def test_replaces_only_the_uploaded_file_and_removes_old_chunks(self):
        self.collection.add(
            ids=["0", "1", "2"],
            embeddings=[[1.0, 0.0, 0.0]] * 3,
            documents=["old first", "old second", "keep"],
            metadatas=[{"filename": "a.md"}, {"filename": "a.md"}, {"filename": "b.md"}],
        )
        with patch.object(document_embedding.client.embeddings, "create", side_effect=fake_embeddings):
            document_embedding.create_embeddings([
                Document(page_content="new first", metadata={"filename": "a.md"}),
            ])
            document_embedding.create_embeddings([
                Document(page_content="newer first", metadata={"filename": "a.md"}),
            ])

        updated = self.collection.get(where={"filename": "a.md"})
        other = self.collection.get(where={"filename": "b.md"})
        self.assertEqual(updated["documents"], ["newer first"])
        self.assertEqual(other["ids"], ["2"])
        self.assertEqual(other["documents"], ["keep"])

    def test_new_files_with_multiple_chunks_do_not_overwrite_each_other(self):
        with patch.object(document_embedding.client.embeddings, "create", side_effect=fake_embeddings):
            document_embedding.create_embeddings([
                Document(page_content="a1", metadata={"filename": "a.md"}),
                Document(page_content="a2", metadata={"filename": "a.md"}),
            ])
            document_embedding.create_embeddings([
                Document(page_content="b1", metadata={"filename": "b.md"}),
            ])

        self.assertCountEqual(self.collection.get()["documents"], ["a1", "a2", "b1"])

    def test_embedding_failure_preserves_existing_collection(self):
        self.collection.add(
            ids=["0"], embeddings=[[1.0, 0.0, 0.0]],
            documents=["original"], metadatas=[{"filename": "a.md"}],
        )
        with patch.object(document_embedding.client.embeddings, "create", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                document_embedding.create_embeddings([
                    Document(page_content="replacement", metadata={"filename": "a.md"}),
                ])
        self.assertEqual(self.collection.get()["documents"], ["original"])

    def test_no_chunks_does_not_modify_collection_or_call_provider(self):
        self.collection.add(
            ids=["0"], embeddings=[[1.0, 0.0, 0.0]],
            documents=["original"], metadatas=[{"filename": "a.md"}],
        )
        with patch.object(document_embedding.client.embeddings, "create") as create:
            document_embedding.create_embeddings([])
        create.assert_not_called()
        self.assertEqual(self.collection.get()["documents"], ["original"])


if __name__ == "__main__":
    unittest.main()
