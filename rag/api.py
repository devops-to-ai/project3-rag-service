import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.config import get_settings
from rag.logging_setup import setup_logging
from rag.ollama_client import OllamaError, is_up
from rag.query import answer
from rag.store import get_collection
from rag.tracing import flush

log = logging.getLogger('rag.api')


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(get_settings().log_level)
    log.info('Starting with chat model %s and embedding model %s',
             get_settings().chat_model, get_settings().embed_model)
    yield
    flush()


app = FastAPI(title='RAG Service', version='0.1.0', lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


class Source(BaseModel):
    source: str
    chunk: int
    distance: float
    snippet: str


class Answer(BaseModel):
    answer: str
    grounded: bool
    sources: list[Source]
    latency_ms: int


@app.get('/health')
def health():
    s = get_settings()
    return {
        'status': 'ok',
        'chunks': get_collection().count(),
        'chat_model': s.chat_model,
        'embed_model': s.embed_model,
    }


@app.get('/ready')
def ready():
    if not is_up():
        raise HTTPException(status_code=503, detail='Ollama is not reachable')
    return {'status': 'ready'}


@app.post('/ask', response_model=Answer)
def ask(body: Question):
    start = time.perf_counter()
    try:
        result = answer(body.question)
    except OllamaError as exc:
        log.error('Model backend failed: %s', exc)
        raise HTTPException(status_code=503, detail='Model backend unavailable') from exc
    result['latency_ms'] = int((time.perf_counter() - start) * 1000)
    return result
