import chromadb
from chromadb.config import Settings as ChromaSettings

from rag.config import get_settings


def get_collection():
    s = get_settings()
    client = chromadb.PersistentClient(
        path=s.chroma_path,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=s.collection,
        metadata={'hnsw:space': 'cosine'},
    )