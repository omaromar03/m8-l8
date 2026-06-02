"""Module 8 — Applied Lab: Vector Retrieval.

Implement BM25, dense, and hybrid retrievers against a Weaviate index of the
CQADupStack + Stack Exchange technical-Q&A corpus, then evaluate all three on
the bundled 60-pair labeled set.
"""

import json
from collections import defaultdict
from typing import Callable

import weaviate

CLASS_NAME = "Post"


def create_schema(client: weaviate.Client) -> None:
    """Create the Post class in Weaviate."""

    existing_schema = client.schema.get()
    existing_classes = [
        c.get("class")
        for c in existing_schema.get("classes", [])
    ]

    if CLASS_NAME in existing_classes:
        client.schema.delete_class(CLASS_NAME)

    class_def = {
        "class": CLASS_NAME,
        "vectorizer": "none",
        "vectorIndexConfig": {
            "distance": "cosine"
        },
        "properties": [
            {
                "name": "doc_id",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field",
            },
            {
                "name": "subset",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field",
            },
            {
                "name": "title",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "question_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "answer_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "text",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": False,
                "tokenization": "word",
            },
        ],
    }

    client.schema.create_class(class_def)


def _load_jsonl(path: str) -> list[dict]:
    """Load a JSONL file into a list of dicts."""
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                rows.append(json.loads(line))

    return rows


def _extract_doc_ids(response: dict) -> list[str]:
    """Extract ordered doc_id values from Weaviate response."""
    try:
        posts = response["data"]["Get"][CLASS_NAME]
    except KeyError:
        return []

    return [
        post["doc_id"]
        for post in posts
        if "doc_id" in post
    ]


def index_corpus(client: weaviate.Client, corpus_path: str, embedder) -> int:
    """Embed and ingest the corpus into the Post class."""

    rows = _load_jsonl(corpus_path)

    texts = [
        row["text"]
        for row in rows
    ]

    vectors = embedder.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
    )

    client.batch.configure(batch_size=100)

    with client.batch as batch:
        for row, vector in zip(rows, vectors):
            properties = {
                "doc_id": row["id"],
                "subset": row["subset"],
                "title": row["title"],
                "question_text": row["question_text"],
                "answer_text": row["answer_text"],
                "text": row["text"],
            }

            batch.add_data_object(
                data_object=properties,
                class_name=CLASS_NAME,
                vector=vector.tolist(),
            )

    client.batch.flush()

    return len(rows)


def bm25_search(client: weaviate.Client, query: str, k: int) -> list[str]:
    """BM25 retrieval. Return ordered list of doc_id strings, length <= k."""

    response = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_bm25(query=query)
        .with_limit(k)
        .do()
    )

    return _extract_doc_ids(response)


def dense_search(
    client: weaviate.Client,
    query: str,
    k: int,
    embedder,
) -> list[str]:
    """Dense retrieval. Embed the query with the same embedder used at ingest."""

    qv = embedder.encode(query).tolist()

    response = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_near_vector({"vector": qv})
        .with_limit(k)
        .do()
    )

    return _extract_doc_ids(response)


def hybrid_search(
    client: weaviate.Client,
    query: str,
    k: int,
    embedder,
    alpha: float = 0.5,
) -> list[str]:
    """Hybrid retrieval. alpha=0.5 is the canonical mix for the base assignment."""

    qv = embedder.encode(query).tolist()

    response = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_hybrid(
            query=query,
            vector=qv,
            alpha=alpha,
        )
        .with_limit(k)
        .do()
    )

    return _extract_doc_ids(response)


def _compute_metrics(rows: list[dict], retrieved_lists: list[list[str]], k_values) -> dict:
    """Compute recall@k and MRR for a set of rows."""

    if not rows:
        metrics = {
            f"recall@{k}": 0.0
            for k in k_values
        }
        metrics["mrr"] = 0.0
        return metrics

    total = len(rows)
    metrics = {}

    for k in k_values:
        hits = 0

        for row, retrieved_ids in zip(rows, retrieved_lists):
            gold_doc_id = row["gold_doc_id"]

            if gold_doc_id in retrieved_ids[:k]:
                hits += 1

        metrics[f"recall@{k}"] = hits / total

    reciprocal_rank_sum = 0.0

    for row, retrieved_ids in zip(rows, retrieved_lists):
        gold_doc_id = row["gold_doc_id"]

        if gold_doc_id in retrieved_ids:
            rank = retrieved_ids.index(gold_doc_id) + 1
            reciprocal_rank_sum += 1 / rank

    metrics["mrr"] = reciprocal_rank_sum / total

    return metrics


def evaluate_retriever(
    eval_path: str,
    search_fn: Callable,
    k_values=(5, 10),
) -> dict:
    """Evaluate a retriever against the labeled set."""

    rows = _load_jsonl(eval_path)

    max_k = max(k_values)
    retrieved_lists = []

    for row in rows:
        query = row["query"]
        retrieved_ids = search_fn(query, max_k)
        retrieved_lists.append(retrieved_ids)

    results = _compute_metrics(
        rows=rows,
        retrieved_lists=retrieved_lists,
        k_values=k_values,
    )

    rows_by_type = defaultdict(list)
    retrieved_by_type = defaultdict(list)

    for row, retrieved_ids in zip(rows, retrieved_lists):
        query_type = row.get("query_type", "unknown")

        rows_by_type[query_type].append(row)
        retrieved_by_type[query_type].append(retrieved_ids)

    results["by_type"] = {}

    for query_type in rows_by_type:
        results["by_type"][query_type] = _compute_metrics(
            rows=rows_by_type[query_type],
            retrieved_lists=retrieved_by_type[query_type],
            k_values=k_values,
        )

    return results