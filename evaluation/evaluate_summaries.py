import json
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
from rouge_score import rouge_scorer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.embeddings import get_embedding_model


def compute_cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def evaluate_summaries(
    analysis_json_path: str | Path = "results/sample_outputs/ingested_papers_analysis.json",
    output_report_path: str | Path = "results/sample_outputs/summary_evaluation_report.json",
) -> Dict:
    """Evaluates generated summaries against ground-truth abstracts using ROUGE and cosine similarity."""
    analysis_path = Path(analysis_json_path)
    if not analysis_path.exists():
        raise FileNotFoundError(
            f"Could not find {analysis_path}. Run the ingestion pipeline first."
        )

    with open(analysis_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    embed_model = get_embedding_model()

    per_paper_results = []
    for paper_id, data in records.items():
        reference_abstract = str(data.get("ground_truth_abstract", "")).strip()
        summary_obj = data.get("summary", {})
        generated_summary = (
            summary_obj.get("structured_summary", "")
            if isinstance(summary_obj, dict)
            else str(summary_obj)
        ).strip()

        if not reference_abstract or not generated_summary:
            continue

        rouge_scores = scorer.score(reference_abstract, generated_summary)
        ref_vec = embed_model.embed_query(reference_abstract)
        gen_vec = embed_model.embed_query(generated_summary)
        semantic_sim = compute_cosine_similarity(ref_vec, gen_vec)

        per_paper_results.append(
            {
                "paper_id": paper_id,
                "title": data.get("ground_truth_title", data.get("title", paper_id)),
                "rouge1_f1": round(rouge_scores["rouge1"].fmeasure, 4),
                "rouge2_f1": round(rouge_scores["rouge2"].fmeasure, 4),
                "rougeL_f1": round(rouge_scores["rougeL"].fmeasure, 4),
                "semantic_cosine_similarity": round(semantic_sim, 4),
            }
        )

    if not per_paper_results:
        raise ValueError("No valid ground_truth_abstract + summary pairs found for evaluation.")

    aggregate = {
        "num_papers_evaluated": len(per_paper_results),
        "mean_rouge1_f1": round(float(np.mean([r["rouge1_f1"] for r in per_paper_results])), 4),
        "mean_rouge2_f1": round(float(np.mean([r["rouge2_f1"] for r in per_paper_results])), 4),
        "mean_rougeL_f1": round(float(np.mean([r["rougeL_f1"] for r in per_paper_results])), 4),
        "mean_semantic_similarity": round(
            float(np.mean([r["semantic_cosine_similarity"] for r in per_paper_results])), 4
        ),
    }

    report = {"aggregate_metrics": aggregate, "per_paper_breakdown": per_paper_results}

    out_path = Path(output_report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== SUMMARY EVALUATION REPORT ===")
    print(json.dumps(aggregate, indent=2))
    print(f"\nSaved detailed report to: {out_path}")
    return report


if __name__ == "__main__":
    evaluate_summaries()
