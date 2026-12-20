from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix='RAG_', env_file='.env', extra='ignore')

    ollama_url: str = 'http://localhost:11434'
    embed_model: str = 'nomic-embed-text'
    chat_model: str = 'llama3.2:3b'
    # nomic-embed-text was trained with task prefixes. Other embedding models may not need them.
    doc_prefix: str = 'search_document: '
    query_prefix: str = 'search_query: '

    chroma_path: str = 'chroma_db'
    collection: str = 'mlops_docs'
    docs_dir: str = 'docs'

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    max_distance: float = 0.6

    temperature: float = 0.1
    num_ctx: int = 4096
    request_timeout: int = 180
    log_level: str = 'INFO'


@lru_cache
def get_settings() -> Settings:
    return Settings()
