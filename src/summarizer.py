import gc
from typing import Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_tokenizer = None
_model = None


def generate_local_response(
    system_prompt: str, user_prompt: str, max_new_tokens: int = 350
) -> str:
    """Runs local HuggingFace causal LM inference without external API keys."""
    global _tokenizer, _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        _tokenizer = AutoTokenizer.from_pretrained(_MODEL_ID)
        _model = AutoModelForCausalLM.from_pretrained(
            _MODEL_ID,
            dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tokenizer([text], return_tensors="pt").to(_model.device)

    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            do_sample=True,
            pad_token_id=_tokenizer.eos_token_id,
        )

    generated = output_ids[0][inputs.input_ids.shape[1] :]
    result = _tokenizer.decode(generated, skip_special_tokens=True).strip()

    del inputs, output_ids, generated
    gc.collect()

    return result


def summarize_paper(parsed_paper: Dict) -> Dict[str, str]:
    """Generates a concise, grounded structured summary with fallback for non-standard headings."""
    sections = parsed_paper.get("sections", {})
    abstract = sections.get("abstract", "").strip()[:1000]
    methodology = sections.get("methodology", "").strip()[:1200]
    conclusion = sections.get("conclusion", "").strip()[:800]
    full_text = parsed_paper.get("full_text", "").strip()

    if not (abstract or methodology or conclusion) and full_text:
        context = (
            f"Title: {parsed_paper.get('title', 'Untitled')}\n\n"
            f"Opening Excerpt:\n{full_text[:2500]}\n\n"
            f"Closing Excerpt:\n{full_text[-1000:]}"
        )
        excerpt = full_text[:400]
    else:
        context = (
            f"Title: {parsed_paper.get('title', 'Untitled')}\n"
            f"Abstract: {abstract}\n"
            f"Methodology: {methodology}\n"
            f"Conclusion: {conclusion}"
        )
        excerpt = abstract[:400] or full_text[:400]

    summary_text = generate_local_response(
        system_prompt=(
            "You are a precise academic research assistant. Base your summary strictly on the provided text. "
            "Format the response using these exact 5 bold headings, keeping each section concise (1-2 short bullets or sentences) "
            "so all 5 sections finish completely:\n"
            "**Problem Addressed**\n"
            "**Methodology**\n"
            "**Datasets & Metrics**\n"
            "**Key Findings**\n"
            "**Limitations**"
        ),
        user_prompt=f"Summarize this document using only facts present in the text:\n\n{context}",
        max_new_tokens=350,
    )

    return {
        "structured_summary": summary_text,
        "abstract_excerpt": excerpt,
    }
