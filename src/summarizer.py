from typing import Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_tokenizer = None
_model = None


def generate_local_response(
    system_prompt: str, user_prompt: str, max_new_tokens: int = 512
) -> str:
    """Runs local HuggingFace causal LM inference without external API keys."""
    global _tokenizer, _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        _tokenizer = AutoTokenizer.from_pretrained(_MODEL_ID)
        _model = AutoModelForCausalLM.from_pretrained(
            _MODEL_ID,
            torch_dtype=dtype,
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
    return _tokenizer.decode(generated, skip_special_tokens=True).strip()


def summarize_paper(parsed_paper: Dict) -> Dict[str, str]:
    """Generates a structured summary from the isolated abstract, methodology, and conclusion."""
    abstract = parsed_paper["sections"].get("abstract", "")[:2000]
    methodology = parsed_paper["sections"].get("methodology", "")[:2500]
    conclusion = parsed_paper["sections"].get("conclusion", "")[:1500]

    context = (
        f"Title: {parsed_paper['title']}\n"
        f"Abstract: {abstract}\n"
        f"Methodology: {methodology}\n"
        f"Conclusion: {conclusion}"
    )

    summary_text = generate_local_response(
        system_prompt=(
            "You are an academic research assistant. Summarize the paper clearly with "
            "bullet points for: Problem Addressed, Methodology, Datasets/Metrics, "
            "Key Findings, and Limitations."
        ),
        user_prompt=f"Summarize this research paper:\n\n{context}",
        max_new_tokens=450,
    )

    return {
        "structured_summary": summary_text,
        "abstract_excerpt": abstract[:500],
    }
