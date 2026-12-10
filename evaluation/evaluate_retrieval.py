import json
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.vector_store import ResearchVectorStore


def build_benchmark_queries(records: Dict) -> List[Dict]:
    """Builds ground-truth retrieval queries from each paper's title and abstract."""
    queries = []
    for paper_id, data in records.items():
        title = data.get("ground_truth_title", data.get("title", "")).strip()
        abstract = str(data.get("ground_truth_abstract", "")).strip()
        first_sentence = abstract.split(".")[0].strip() if abstract else ""

        if title:
            queries.append(
                {
                    "query": f"What problem and approach are proposed in {title}?",
                    "expected_paper_id": paper_id,
                    "expected_section": None,
                }
            )
        if first_sentence and len(first_sentence) > 25:
            queries.append(
                {
                    "query": first_sentence,
                    "expected_paper_id": paper_id,
                    "expected_section": "abstract",
                }
            )
    return queries


def evaluate_retrieval(
    persist_dir: str = "data/processed/chroma_db",
    analysis_json_path: str | Path = "results/sample_outputs/ingested_papers_analysis.json",
    output_report_path: str | Path = "results/sample_outputs/retrieval_evaluation_report.json",
    k: int = 5,
) -> Dict:
    """Evaluates Hit Rate@k, MRR@k, and section-filtering accuracy on ChromaDB."""
    analysis_path = Path(analysis_json_path)
    if not analysis_path.exists():
        raise FileNotFoundError(
            f"Could not find {analysis_path}. Run the ingestion pipeline first."
        )

    with open(analysis_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    vector_store = ResearchVectorStore(persist_dir=persist_dir)
    queries = build_benchmark_queries(records)
    if not queries:
        raise ValueError("No benchmark queries could be constructed from ingested records.")

    hits = []
    reciprocal_ranks = []
    section_filter_hits = []
    detailed_logs = []

    for item in queries:
        retrieved = vector_store.search(query=item["query"], k=k)
        retrieved_ids = [doc.metadata.get("paper_id") for doc in retrieved]

        hit = int(item["expected_paper_id"] in retrieved_ids)
        hits.append(hit)

        rr = 0.0
        for rank_idx, pid in enumerate(retrieved_ids, start=1):
            if pid == item["expected_paper_id"]:
                rr = 1.0 / rank_idx
                break
        reciprocal_ranks.append(rr)

        sec_hit = None
        if item["expected_section"]:
            sec_docs = vector_store.search(
                query=item["query"],
                k=3,
                paper_ids=[item["expected_paper_id"]],
                section=item["expected_section"],
            )
            sec_hit = int(
                all(d.metadata.get("section") == item["expected_section"] for d in sec_docs)
                and len(sec_docs) > 0
            )
            section_filter_hits.append(sec_hit)

        detailed_logs.append(
            {
                "query": item["query"][:120],
                "expected_paper_id": item["expected_paper_id"],
                "top_k_retrieved_ids": retrieved_ids,
                f"hit_at_{k}": hit,
                "reciprocal_rank": round(rr, 4),
                "section_filter_passed": sec_hit,
            }
        )

    metrics = {
        "num_queries": len(queries),
        "k": k,
        f"hit_rate_at_{k}": round(float(np.mean(hits)), 4),
        f"mrr_at_{k}": round(float(np.mean(reciprocal_ranks)), 4),
        "section_filter_accuracy": round(float(np.mean(section_filter_hits)), 4)
        if section_filter_hits
        else None,
    }

    report = {"metrics": metrics, "query_results": detailed_logs}

    out_path = Path(output_report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== RETRIEVAL EVALUATION REPORT ===")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved detailed report to: {out_path}")
    return report


if __name__ == "__main__":
    evaluate_retrieval()
