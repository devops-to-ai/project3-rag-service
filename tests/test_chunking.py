from ..rag.chunking import chunk_text


def test_empty_text_gives_no_chunks():
    assert chunk_text('') == []


def test_chunks_respect_the_size_limit():
    text = ('word ' * 500).strip()
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_neighbouring_chunks_overlap():
    text = ' '.join(f'w{i}' for i in range(300))
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert chunks[0].split()[-1] in chunks[1].split()