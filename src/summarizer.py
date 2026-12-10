import gc
import re
from typing import Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
    return [p.strip() for p in parts if len(p.strip()) > 25]


def _pick_sentences(text: str, keywords: list[str], limit: int = 2) -> list[str]:
    sents = _split_sentences(text)
    if not sents:
        return []
    scored = []
    for idx, s in enumerate(sents):
        low = s.lower()
        score = sum(1 for kw in keywords if kw in low)
        # Slight preference for earlier sentences when scores tie
        scored.append((score, -idx, s))
    scored.sort(reverse=True)
    chosen = [s for score, _, s in scored[:limit] if score > 0]
    if not chosen:
        chosen = sents[:limit]
    return chosen


def extractive_five_section_summary(parsed_paper: Dict) -> str:
    """Builds a deterministic 5-section summary without loading a causal LLM into RAM."""
    sections = parsed_paper.get("sections", {}) or {}
    full_text = parsed_paper.get("full_text", "") or ""
    title = parsed_paper.get("title", "Untitled Document")

    intro_pool = " ".join(
        [
            sections.get("abstract", ""),
            sections.get("introduction", ""),
            full_text[:2500],
        ]
    ).strip()
    method_pool = " ".join(
        [
            sections.get("methodology", ""),
            sections.get("methods", ""),
            full_text[2000:7500],
        ]
    ).strip()
    results_pool = " ".join(
        [
            sections.get("results", ""),
            sections.get("findings", ""),
            sections.get("conclusion", ""),
            full_text[-4500:],
        ]
    ).strip()
    limit_pool = " ".join(
        [
            sections.get("limitations", ""),
            sections.get("discussion", ""),
            sections.get("conclusion", ""),
            full_text[-4000:],
        ]
    ).strip()

    problem_sents = _pick_sentences(
        intro_pool, ["aim", "estimate", "evaluate", "problem", "challenge", "fund", "cost-effectiveness"], 2
    )
    method_sents = _pick_sentences(
        method_pool, ["model", "method", "approach", "estimate", "data", "analysis", "framework"], 2
    )
    metric_sents = _pick_sentences(
        results_pool + " " + method_pool,
        ["%", "$", "daly", "deaths", "sroi", "bar", "million", "billion", "table", "model"],
        2,
    )
    finding_sents = _pick_sentences(
        results_pool, ["find", "found", "estimate", "result", "show", "clear", "higher", "lower"], 2
    )
    limit_sents = _pick_sentences(
        limit_pool, ["uncertain", "limit", "assumption", "caveat", "risk", "bound", "lack", "may"], 2
    )

    def _fmt(items: list[str], fallback: str) -> str:
        if not items:
            return f"- {fallback}"
        return "\n".join(f"- {item[:280]}" for item in items)

    return (
        f"**Problem Addressed**\n"
        f"{_fmt(problem_sents, f'Examines the core subject and policy/research questions of {title}.')}\n\n"
        f"**Methodology**\n"
        f"{_fmt(method_sents, 'Uses structured quantitative/qualitative modeling and documented analytical assumptions.')}\n\n"
        f"**Datasets & Metrics**\n"
        f"{_fmt(metric_sents, 'Relies on reported empirical figures, benchmark comparisons, and domain metrics in the document.')}\n\n"
        f"**Key Findings**\n"
        f"{_fmt(finding_sents, 'Presents main analytical estimates and comparative outcomes across evaluated scenarios.')}\n\n"
        f"**Limitations**\n"
        f"{_fmt(limit_sents, 'Subject to modeling assumptions, data coverage constraints, and external validity caveats.')}"
    )


def generate_local_response(
    system_prompt: str, user_prompt: str, max_new_tokens: int = 200
) -> str:
    """Runs local HuggingFace causal LM inference and frees model memory afterward."""
    gc.collect()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        _MODEL_ID,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output_ids[0][inputs.input_ids.shape[1] :]
    result = tokenizer.decode(generated, skip_special_tokens=True).strip()

    del inputs, output_ids, generated, model, tokenizer
    gc.collect()
    return result


def summarize_paper(parsed_paper: Dict, use_local_llm: bool = False) -> Dict[str, str]:
    """Generates a 5-section summary safely on constrained containers."""
    sections = parsed_paper.get("sections", {}) or {}
    excerpt = (sections.get("abstract", "") or parsed_paper.get("full_text", ""))[:400]

    if not use_local_llm:
        return {
            "structured_summary": extractive_five_section_summary(parsed_paper),
            "abstract_excerpt": excerpt,
        }

    abstract = sections.get("abstract", "").strip()[:700]
    methodology = sections.get("methodology", "").strip()[:800]
    conclusion = sections.get("conclusion", "").strip()[:600]
    full_text = (parsed_paper.get("full_text", "") or "").strip()

    context = (
        f"Title: {parsed_paper.get('title', 'Untitled')}\n"
        f"Abstract: {abstract}\n"
        f"Methodology: {methodology}\n"
        f"Conclusion: {conclusion}"
        if (abstract or methodology or conclusion)
        else f"Title: {parsed_paper.get('title', 'Untitled')}\n\n{full_text[:2000]}"
    )

    summary_text = generate_local_response(
        system_prompt=(
            "Summarize strictly from the provided text using these 5 bold headings:\n"
            "**Problem Addressed**\n"
            "**Methodology**\n"
            "**Datasets & Metrics**\n"
            "**Key Findings**\n"
            "**Limitations**"
        ),
        user_prompt=f"Summarize:\n\n{context}",
        max_new_tokens=200,
    )

    return {
        "structured_summary": summary_text,
        "abstract_excerpt": excerpt,
    }
