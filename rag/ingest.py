import logging
from pathlib import Path

from rag.chunking import chunk_text
from rag.config import get_settings
from rag.logging_setup import setup_logging
from rag.ollama_client import embed
from rag.store import get_collection

log = logging.getLogger('rag.ingest')

BATCH = 16
SUFFIXES = {'.md', '.txt'}


def ingest() -> int:
    s = get_settings()
    docs_dir = Path(s.docs_dir)
    files = sorted(p for p in docs_dir.rglob('*') if p.suffix.lower() in SUFFIXES)
    if not files:
        raise SystemExit(f'No .md or .txt files found in {docs_dir}')

    collection = get_collection()
    total = 0
    for path in files:
        source = path.relative_to(docs_dir).as_posix()
        chunks = chunk_text(path.read_text(encoding='utf-8'), s.chunk_size, s.chunk_overlap)

        # Re-ingesting a file replaces its old chunks, so the command can be repeated safely
        collection.delete(where={'source': source})

        for i in range(0, len(chunks), BATCH):
            batch = chunks[i : i + BATCH]
            vectors = embed(batch, s.doc_prefix)
            collection.add(
                ids=[f'{source}:{i + j}' for j in range(len(batch))],
                documents=batch,
                embeddings=vectors,
                metadatas=[{'source': source, 'chunk': i + j} for j in range(len(batch))],
            )
        total += len(chunks)
        log.info('Ingested %s: %d chunks', source, len(chunks))

    log.info('Done: %d chunks from %d files', total, len(files))
    return total


if __name__ == '__main__':
    setup_logging(get_settings().log_level)
    ingest()
