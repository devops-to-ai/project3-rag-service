def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer to cut at a paragraph, line or word break in the second half of the window
            cut = max(
                text.rfind('\n\n', start, end),
                text.rfind('\n', start, end),
                text.rfind(' ', start, end),
            )
            if cut > start + chunk_size // 2:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
