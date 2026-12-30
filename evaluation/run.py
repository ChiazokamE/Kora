"""Evaluate the RAG pipeline: python -m evaluation.run --help"""

import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import math
import os
import webbrowser
from collections import Counter
from datetime import datetime
from pathlib import Path

from chromadb.errors import ChromaError
from dotenv import dotenv_values
from fastapi import HTTPException
from openai import OpenAIError

from controllers.answer import (
    MODEL,
    AnswerRequest,
    answer_with_context,
    groq_url,
    retrieve_context,
)
from evaluation.dashboard import labels, percent, render, summarize
from evaluation.dataset import load_evaluation_data
from evaluation.metrics import document_ids, precision_at_k, recall_at_k
from services.document_embedding import collection_name, get_chroma_client

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_PATH = RESULTS_DIR / "results.json"
DASHBOARD_PATH = RESULTS_DIR / "dashboard.html"
# retrieve_context() returns this many chunks, so larger values of k are meaningless.
MAX_K = 10


def load_chunk_index() -> tuple[dict[str, str], Counter[str], str]:
    """Map each stored chunk to its document ID and count chunks per document."""
    stored = get_chroma_client().get_collection(collection_name).get(
        include=["documents", "metadatas"]
    )
    documents, metadatas = stored["documents"], stored["metadatas"]
    if not documents or metadatas is None:
        raise ValueError(
            "The collection is empty or missing source metadata. Ingest documents first."
        )
    index: dict[str, str] = {}
    counts: Counter[str] = Counter()
    for text, metadata in zip(documents, metadatas, strict=True):
        source_ids = document_ids(str((metadata or {}).get("filename", "")))
        if len(source_ids) != 1:
            raise ValueError(
                "Each ingested filename must contain exactly one KG-xxx document ID."
            )
        document = next(iter(source_ids))
        if text in index and index[text] != document:
            raise ValueError(
                "Identical chunks have different source IDs; source attribution is ambiguous."
            )
        index[text] = document
        counts[document] += 1
    corpus = hashlib.sha256(
        json.dumps(
            sorted(zip(documents, metadatas), key=lambda item: (item[0], str(item[1]))),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return index, counts, corpus


def build_scorers():
    from instructor import Mode
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        Faithfulness,
    )

    model = os.getenv("EVAL_JUDGE_MODEL", "llama3.2")
    client = AsyncOpenAI(
        base_url=os.getenv("EVAL_JUDGE_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("EVAL_JUDGE_API_KEY", "ollama"),
        timeout=180,
        max_retries=1,
    )
    llm = llm_factory(
        model, client=client, mode=Mode.JSON_SCHEMA, temperature=0, max_tokens=4096
    )
    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    scorers = {
        "faithfulness": Faithfulness(llm=llm),
        "correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
        "relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
    }
    return scorers, client


async def evaluate_case(case, previous, k, index, counts, scorers) -> dict:
    expected = document_ids(case["expected_sources"])
    row = {
        "id": case["id"],
        "query": case["query"],
        "ground_truth": case["ground_truth"],
        "category": case["category"],
        "expected_behavior": case["expected_behavior"],
        "expected": sorted(expected),
        "scores": {},
        "errors": [],
    }
    try:
        # The pipeline prints debug output that would bury the progress lines.
        with contextlib.redirect_stdout(io.StringIO()):
            contexts = retrieve_context(case["query"])
        retrieved = [index[text] for text in contexts]
        row["contexts"] = contexts
        row["retrieved"] = retrieved
        row["scores"]["recall"] = recall_at_k(retrieved, expected, k)
        row["scores"]["precision"] = precision_at_k(retrieved, expected, k)
        available = sum(counts[document] for document in expected)
        row["max_precision"] = min(available, k) / k if expected else None

        if not scorers:
            return row

        if previous.get("answer") and previous.get("contexts") == contexts:
            row["answer"] = previous["answer"]
            row["scores"].update(
                {
                    metric: score
                    for metric, score in previous["scores"].items()
                    if metric in scorers
                }
            )
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                response = await answer_with_context(
                    AnswerRequest(question=case["query"]), contexts
                )
            row["answer"] = response.answer
    except (ChromaError, HTTPException, OpenAIError, ValueError, KeyError, RuntimeError) as exc:
        row["errors"].append(f"pipeline: {getattr(exc, 'detail', exc)!s:.300}")
        return row

    from instructor.core.exceptions import InstructorRetryException

    inputs = {
        "faithfulness": {"response": row["answer"], "retrieved_contexts": contexts},
        "correctness": {"response": row["answer"], "reference": case["ground_truth"]},
        "relevancy": {"response": row["answer"]},
    }
    for metric, scorer in scorers.items():
        if row["scores"].get(metric) is not None:
            continue
        try:
            result = await scorer.ascore(user_input=case["query"], **inputs[metric])
            value = float(result.value)
            if not math.isfinite(value):
                raise ValueError("Ragas returned an undefined score")
            row["scores"][metric] = value
        except (InstructorRetryException, OpenAIError, ValueError, RuntimeError, TimeoutError) as exc:
            row["errors"].append(f"{metric}: {exc!s:.300}")
    return row


async def run(args) -> None:
    cases = load_evaluation_data()
    if args.ids:
        cases = [case for case in cases if case["id"] in args.ids]
    if args.ids and set(args.ids) - {case["id"] for case in cases}:
        raise SystemExit("Unknown case ID in --ids")
    cases = cases[: args.limit]
    if not cases:
        raise SystemExit("No matching evaluation cases")

    index, counts, corpus = load_chunk_index()
    config = {
        "version": 1,
        "k": args.k,
        "cases": cases,
        "corpus": corpus,
        "answer_model": MODEL,
        "answer_url": groq_url,
        "judge": os.getenv("EVAL_JUDGE_MODEL", "llama3.2") if not args.retrieval_only else None,
        "judge_url": os.getenv("EVAL_JUDGE_BASE_URL", "http://localhost:11434/v1"),
        "ragas_embeddings": "sentence-transformers/all-MiniLM-L6-v2",
    }
    previous = {}
    if args.resume and RESULTS_PATH.exists():
        saved = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if saved.get("config") != config:
            raise SystemExit(
                "Cannot resume: dataset, selection, corpus, k or model changed. "
                "Run without --resume."
            )
        previous = {row["id"]: row for row in saved["rows"]}

    scorers, client = (None, None) if args.retrieval_only else build_scorers()
    subtitle = f"{datetime.now():%Y-%m-%d %H:%M} | {len(cases)} questions | k={args.k}"
    subtitle += (
        f" | answers: {MODEL} | judge: {config['judge']}"
        if client else " | retrieval only"
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    completed = dict(previous)
    try:
        for number, case in enumerate(cases, 1):
            print(f"[{number}/{len(cases)}] Evaluating {case['id']}...", flush=True)
            row = await evaluate_case(
                case, previous.get(case["id"], {}), args.k, index, counts, scorers
            )
            completed[case["id"]] = row
            rows = [completed[case["id"]] for case in cases if case["id"] in completed]
            scores = "  ".join(
                f"{metric}={percent(score)}" for metric, score in row["scores"].items()
            )
            print(f"    {scores}", flush=True)
            for error in row["errors"]:
                print(f"    ERROR {error}", flush=True)
            RESULTS_PATH.write_text(
                json.dumps(
                    {
                        "config": config,
                        "summary": subtitle,
                        "aggregates": {
                            metric: {"mean": score, "scored": count}
                            for metric, (score, count) in summarize(
                                rows, labels(args.k)
                            ).items()
                        },
                        "rows": rows,
                    },
                    indent=2, ensure_ascii=False, allow_nan=False,
                ),
                encoding="utf-8",
            )
            DASHBOARD_PATH.write_text(render(rows, args.k, subtitle), encoding="utf-8")
    finally:
        if client:
            await client.close()

    print()
    names = labels(args.k)
    for metric, (score, count) in summarize(rows, names).items():
        print(f"{names[metric]:<26}{percent(score):>5}   ({count} scored)")
    print(f"\nDashboard: {DASHBOARD_PATH.as_uri()}")
    if args.open:
        webbrowser.open(DASHBOARD_PATH.as_uri())
    if any(row["errors"] for row in rows):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-k", type=int, default=MAX_K, choices=range(1, MAX_K + 1))
    parser.add_argument("--limit", type=int, help="evaluate only the first N cases")
    parser.add_argument("--ids", nargs="+", help="evaluate only these case IDs")
    parser.add_argument(
        "--retrieval-only", action="store_true", help="recall and precision, no LLM calls"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse answers and scores from the last run, filling in only what is missing",
    )
    parser.add_argument("--open", action="store_true", help="open the dashboard when done")
    # Blank entries such as CHROMA_PORT= must not override the defaults.
    for name, value in dotenv_values().items():
        if value:
            os.environ.setdefault(name, value)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
