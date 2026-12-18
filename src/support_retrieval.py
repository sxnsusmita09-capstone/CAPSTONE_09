
import json
import random
import re
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
import torch

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
INDEX = ROOT / "data" / "chroma_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class SupportRetriever:

    def __init__(self):
        self.documents = json.loads(
            (DATA / "help_center.json").read_text(encoding="utf-8")
        )

        self.ids = [d["doc_id"] for d in self.documents]

        self.texts = [
            f"{d['doc_id']}: {d['text']}"
            for d in self.documents
        ]

        self.lookup = dict(zip(self.ids, self.texts))

        assert len(self.ids) == len(set(self.ids))

        print("Loading embedding model...")

        self.encoder = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu"
        )

        self.embeddings = self.encoder.encode(
            self.texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        norms = np.linalg.norm(self.embeddings, axis=1)

        assert np.allclose(norms, 1.0, atol=1e-5)

        print("Embedding shape:", self.embeddings.shape)

        self.client = chromadb.PersistentClient(
            path=str(INDEX)
        )

        self.collection = self.client.get_or_create_collection(
            name="zomato_help_center_cosine",
            metadata={"hnsw:space": "cosine"}
        )

        self.collection.upsert(
            ids=self.ids,
            documents=self.texts,
            embeddings=self.embeddings.tolist()
        )

        assert self.collection.count() == len(self.ids)

        self.bm25 = BM25Okapi(
            [tokenize(t) for t in self.texts]
        )

        print("Loading cross-encoder...")

        self.reranker = CrossEncoder(
            RERANK_MODEL,
            device="cpu"
        )

        print("RETRIEVAL INDEX READY")

    def dense(self, question, top_k=None):

        top_k = min(top_k or len(self.ids), len(self.ids))

        query_vector = self.encoder.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False
        )

        result = self.collection.query(
            query_embeddings=query_vector.tolist(),
            n_results=top_k,
            include=["distances"]
        )

        return [
            {
                "doc_id": doc_id,
                "score": float(1 - distance)
            }
            for doc_id, distance in zip(
                result["ids"][0],
                result["distances"][0]
            )
        ]

    def sparse(self, question, top_k=None):

        top_k = min(top_k or len(self.ids), len(self.ids))

        scores = self.bm25.get_scores(tokenize(question))

        indices = sorted(
            range(len(scores)),
            key=lambda i: (-scores[i], self.ids[i])
        )

        return [
            {
                "doc_id": self.ids[i],
                "score": float(scores[i])
            }
            for i in indices[:top_k]
        ]

    def hybrid(self, question, top_k=None):

        top_k = top_k or len(self.ids)
        scores = {}

        for ranking in [
            self.dense(question),
            self.sparse(question)
        ]:
            for rank, result in enumerate(ranking, start=1):

                doc_id = result["doc_id"]

                scores[doc_id] = (
                    scores.get(doc_id, 0.0)
                    + 1.0 / (RRF_K + rank)
                )

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0])
        )

        return [
            {"doc_id": doc_id, "score": float(score)}
            for doc_id, score in ranked[:top_k]
        ]

    def reranked(self, question, top_k=None):

        top_k = top_k or len(self.ids)

        candidates = self.hybrid(question)

        pairs = [
            (question, self.lookup[r["doc_id"]])
            for r in candidates
        ]

        scores = self.reranker.predict(
            pairs,
            show_progress_bar=False
        )

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: (
                -float(item[1]),
                item[0]["doc_id"]
            )
        )

        return [
            {
                "doc_id": result["doc_id"],
                "score": float(score)
            }
            for result, score in ranked[:top_k]
        ]


def evaluate(retriever):

    golden = json.loads(
        (DATA / "golden_set.json").read_text(encoding="utf-8")
    )

    methods = {
        "Dense": retriever.dense,
        "BM25": retriever.sparse,
        "Hybrid RRF": retriever.hybrid,
        "Cross-encoder reranked": retriever.reranked
    }

    rows = []
    comparison = []

    for method_name, search in methods.items():

        print("Evaluating:", method_name)

        method_rows = []

        for example in golden:

            question = example["question"]
            expected = example["expected_doc_id"]

            assert expected in retriever.ids

            results = search(question)
            ranked_ids = [r["doc_id"] for r in results]

            assert len(ranked_ids) == len(set(ranked_ids))

            rank = (
                ranked_ids.index(expected) + 1
                if expected in ranked_ids else 0
            )

            row = {
                "method": method_name,
                "question": question,
                "expected_doc_id": expected,
                "top1": ranked_ids[0],
                "top3": " | ".join(ranked_ids[:3]),
                "expected_rank": rank,
                "hit_at_1": int(rank == 1),
                "hit_at_3": int(1 <= rank <= 3),
                "reciprocal_rank": 1 / rank if rank else 0.0
            }

            rows.append(row)
            method_rows.append(row)

        df = pd.DataFrame(method_rows)

        comparison.append({
            "method": method_name,
            "questions": len(df),
            "hit_rate_at_1": df["hit_at_1"].mean(),
            "hit_rate_at_3": df["hit_at_3"].mean(),
            "mrr": df["reciprocal_rank"].mean()
        })

    details = pd.DataFrame(rows)
    metrics = pd.DataFrame(comparison)

    assert len(details) == len(golden) * len(methods)

    details.to_csv(
        REPORTS / "retrieval_question_results.csv",
        index=False
    )

    metrics.to_csv(
        REPORTS / "retrieval_model_comparison.csv",
        index=False
    )

    failures = details[details["hit_at_3"] == 0]

    failures.to_csv(
        REPORTS / "retrieval_failures.csv",
        index=False
    )

    best = metrics.sort_values(
        ["hit_rate_at_3", "mrr"],
        ascending=False,
        kind="stable"
    ).iloc[0]

    summary = {
        "documents": len(retriever.ids),
        "golden_questions": len(golden),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": int(
            retriever.embeddings.shape[1]
        ),
        "normalized_embeddings": True,
        "vector_database": "ChromaDB",
        "distance_metric": "cosine",
        "rrf_k": RRF_K,
        "reranker": RERANK_MODEL,
        "retrieval_methods": list(methods),
        "reranking_candidate_count": len(retriever.ids),
        "evaluation_rows": len(details),
        "recommended_candidate": str(best["method"]),
        "best_hit_rate_at_3": float(best["hit_rate_at_3"]),
        "best_mrr": float(best["mrr"]),
        "random_seed": SEED,
        "evaluation_limitation": (
            "Small synthetic golden set; "
            "no independent external validation."
        )
    }

    (REPORTS / "retrieval_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nRETRIEVAL MODEL COMPARISON")
    print(metrics.to_string(index=False))

    print("\nFINAL SUMMARY")
    print(json.dumps(summary, indent=2))


def main():

    REPORTS.mkdir(parents=True, exist_ok=True)

    retriever = SupportRetriever()

    evaluate(retriever)

    print("\nALL RETRIEVAL CHECKS PASSED")
    print("D2 AND D3 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()

