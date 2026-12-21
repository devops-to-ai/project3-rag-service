import logging

import requests
from rag.tracing import observe, update_generation
from rag.config import get_settings

log = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    pass


def _post(path: str, payload: dict) -> dict:
    url = f'{get_settings().ollama_url}{path}'
    try:
        response = requests.post(url, json=payload, timeout=get_settings().request_timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise OllamaError(f'Ollama request to {url} failed: {exc}') from exc
    return response.json()

@observe(name='embed')
def embed(texts: list[str], prefix: str = '') -> list[list[float]]:
    data = _post(
        '/api/embed',
        {'model': get_settings().embed_model, 'input': [prefix + t for t in texts]},
    )
    return data['embeddings']

@observe(as_type='generation', name='ollama-chat')
def chat(messages: list[dict]) -> str:
    s = get_settings()
    data = _post(
        '/api/chat',
        {
            'model': s.chat_model,
            'messages': messages,
            'stream': False,
            'options': {'temperature': s.temperature, 'num_ctx': s.num_ctx},
        },
    )
    return data['message']['content']


def is_up() -> bool:
    try:
        requests.get(f'{get_settings().ollama_url}/api/tags', timeout=3).raise_for_status()
        return True
    except requests.RequestException:
        return False