import re


def clean_academic_text(text: str) -> str:
    """Normalizes hyphenated line breaks and excess whitespace in extracted PDF text."""
    # Rejoin words hyphenated across line breaks (e.g., "transfor-\nmers" -> "transformers")
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    # Collapse single newlines inside paragraphs into spaces while preserving paragraph breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    # Collapse multiple spaces/tabs and excessive blank lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
