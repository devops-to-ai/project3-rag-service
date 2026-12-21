import logging
import time
from dataclasses import asdict, dataclass

from rag.config import get_settings
from rag.ollama_client import chat, embed
from rag.store import get_collection
from rag.tracing import observe

log = logging.getLogger('rag.query')

SYSTEM_PROMPT = (
    'You answer questions using only the context provided. '
    'If the context does not contain the answer, say that you do not know. '
    'Cite the sources you used in square brackets, for example [study-guide.md]. '
    'Be concise.'
)


@dataclass
class Hit:
    source: str
    chunk: int
    distance: float
    text: str

@observe(name='retrieve')
def retrieve(question: str) -> list[Hit]:
    s = get_settings()
    vector = embed([question], s.query_prefix)[0]
    result = get_collection().query(
        query_embeddings=[vector],
        n_results=s.top_k,
        include=['documents', 'metadatas', 'distances'],
    )
    return [
        Hit(source=m['source'], chunk=m['chunk'], distance=d, text=t)
        for t, m, d in zip(
            result['documents'][0], result['metadatas'][0], result['distances'][0]
        )
    ]


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    context = '\n\n'.join(f'[{h.source}] {h.text}' for h in hits)
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': f'Context:\n{context}\n\nQuestion: {question}'},
    ]

@observe(name='rag-answer')
def answer(question: str) -> dict:
    s = get_settings()

    t0 = time.perf_counter()
    hits = retrieve(question)
    t1 = time.perf_counter()
    relevant = [h for h in hits if h.distance <= s.max_distance]

    if not relevant:
        best = hits[0].distance if hits else -1
        log.info('No relevant context (best distance %.3f), skipping the model', best)
        return {
            'answer': 'I could not find this in the documents.',
            'grounded': False,
            'sources': [],
        }

    text = chat(build_messages(question, relevant))
    t2 = time.perf_counter()
    log.info(
        'Answered with %d chunks: retrieval %.0f ms, generation %.0f ms',
        len(relevant),
        (t1 - t0) * 1000,
        (t2 - t1) * 1000,
    )
    return {
        'answer': text,
        'grounded': True,
        'sources': [
            {**asdict(h), 'snippet': h.text[:200]} for h in relevant
        ],
    }


if __name__ == '__main__':
    import sys

    from rag.logging_setup import setup_logging

    setup_logging(get_settings().log_level)
    result = answer(' '.join(sys.argv[1:]))
    print(result['answer'])
    for src in result['sources']:
        print(f"  - {src['source']} (distance {src['distance']:.3f})")
