import re
from typing import Dict, List, Tuple
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def recommend_related_papers(papers: Dict[str, dict], target_pid: str, top_k: int = 3) -> List[Dict]:
    """Ranks most similar papers using TF-IDF cosine similarity over stored text/summaries."""
    if target_pid not in papers or len(papers) < 2:
        return []

    pids = list(papers.keys())
    corpus = []
    for pid in pids:
        meta = papers[pid]
        summary_obj = meta.get("summary", {})
        summary_str = (
            summary_obj.get("structured_summary", "")
            if isinstance(summary_obj, dict)
            else str(summary_obj)
        )
        blob = f"{meta.get('title', '')} {meta.get('methodology_type', '')} {summary_str} {meta.get('full_text', '')[:4000]}"
        corpus.append(blob)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=300)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    target_idx = pids.index(target_pid)
    sims = cosine_similarity(tfidf_matrix[target_idx : target_idx + 1], tfidf_matrix).ravel()

    ranked = []
    for idx, score in enumerate(sims):
        other_pid = pids[idx]
        if other_pid == target_pid:
            continue
        ranked.append(
            {
                "paper_id": other_pid,
                "title": papers[other_pid].get("title", other_pid),
                "methodology": papers[other_pid].get("methodology_type", "General"),
                "similarity_score": round(float(score), 3),
            }
        )

    ranked.sort(key=lambda x: x["similarity_score"], reverse=True)
    return ranked[:top_k]


def detect_claims_and_contradictions(papers: Dict[str, dict], query_topic: str = "") -> List[Dict]:
    """Extracts key numeric/analytical claims per paper and flags potential numerical/directional conflicts."""
    claims: List[Dict] = []
    num_pattern = re.compile(r"(\$[\d,.]+[MBK]?|\d+(?:\.\d+)?%|\d[\d,.]*x\b|\b\d[\d,.]*\s+(?:million|billion|deaths|DALYs)\b)", re.I)

    for pid, meta in papers.items():
        title = meta.get("title", pid)
        source_text = meta.get("full_text", "") or ""
        if not source_text.strip():
            s_obj = meta.get("summary", {})
            source_text = s_obj.get("structured_summary", "") if isinstance(s_obj, dict) else str(s_obj)

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", source_text) if len(s.strip()) > 30]
        for sent in sentences:
            if query_topic.strip() and query_topic.lower() not in sent.lower():
                continue
            nums = num_pattern.findall(sent)
            if nums:
                claims.append(
                    {
                        "paper": title,
                        "claim": sent[:240],
                        "metrics": nums[:4],
                        "direction": "increase/higher" if re.search(r"\b(increase|higher|gain|save|avert|exceed)\b", sent, re.I)
                        else ("decrease/lower/limit" if re.search(r"\b(decrease|lower|cut|shortfall|uncertain|limit|caveat)\b", sent, re.I) else "neutral"),
                    }
                )
        if len([c for c in claims if c["paper"] == title]) >= 8:
            pass

    # Cap total claims for fast UI rendering
    trimmed: List[Dict] = []
    per_paper_counts: Dict[str, int] = {}
    for c in claims:
        p = c["paper"]
        per_paper_counts[p] = per_paper_counts.get(p, 0) + 1
        if per_paper_counts[p] <= 8:
            trimmed.append(c)

    # Flag pairs across different papers that share metric types or opposite directions
    findings: List[Dict] = []
    for i in range(len(trimmed)):
        for j in range(i + 1, len(trimmed)):
            a, b = trimmed[i], trimmed[j]
            if a["paper"] == b["paper"]:
                continue
            shared_kinds = {m[0] for m in a["metrics"]} & {m[0] for m in b["metrics"]}
            if shared_kinds or (a["direction"] != b["direction"] and "neutral" not in (a["direction"], b["direction"])):
                findings.append(
                    {
                        "Paper A": a["paper"][:35],
                        "Claim A": a["claim"][:140],
                        "Paper B": b["paper"][:35],
                        "Claim B": b["claim"][:140],
                        "Status": "Potential Contrast / Check Values",
                    }
                )
            if len(findings) >= 12:
                return findings
    return findings


def build_knowledge_graph(papers: Dict[str, dict]) -> Tuple[nx.Graph, str]:
    """Builds a lightweight Paper <-> Methodology/Topic <-> Reference graph and DOT string."""
    G = nx.Graph()
    dot_lines = ['digraph G {', '  rankdir="LR";', '  node [shape=box, style=rounded, fontsize=10];']

    for pid, meta in papers.items():
        p_label = meta.get("title", pid)[:32].replace('"', "'")
        method = meta.get("methodology_type", "General")[:28].replace('"', "'")
        G.add_node(f"paper:{pid}", label=p_label, kind="paper")
        G.add_node(f"method:{method}", label=method, kind="method")
        G.add_edge(f"paper:{pid}", f"method:{method}", relation="uses_methodology")

        dot_lines.append(f'  "{p_label}" -> "{method}" [label="method"];')

        for r in meta.get("references", [])[:8]:
            cit = (r.get("citation") or r.get("Citation") or "").strip()[:28].replace('"', "'")
            if not cit or cit.lower() in {"october (2026)", "current (2026)", "august (2026)"}:
                continue
            G.add_node(f"ref:{cit}", label=cit, kind="reference")
            G.add_edge(f"paper:{pid}", f"ref:{cit}", relation="cites")
            dot_lines.append(f'  "{p_label}" -> "{cit}" [label="cites"];')

    dot_lines.append("}")
    return G, "\n".join(dot_lines)
