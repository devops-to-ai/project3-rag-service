import pytest

from rag import query


class FakeCollection:
    def __init__(self, distance: float):
        self.distance = distance

    def query(self, **kwargs):
        return {
            'documents': [['Prometheus scrapes every pod every 15 seconds.']],
            'metadatas': [[{'source': 'guide.md', 'chunk': 0}]],
            'distances': [[self.distance]],
        }


def patch_backends(monkeypatch, distance: float):
    monkeypatch.setattr(query, 'embed', lambda texts, prefix='': [[0.0, 0.1]])
    monkeypatch.setattr(query, 'get_collection', lambda: FakeCollection(distance))
    monkeypatch.setattr(query, 'chat', lambda messages: 'Every 15 seconds [guide.md]')


def test_relevant_context_gives_a_grounded_answer(monkeypatch):
    patch_backends(monkeypatch, distance=0.2)
    result = query.answer('How often does Prometheus scrape?')
    assert result['grounded'] is True
    assert result['sources'][0]['source'] == 'guide.md'


def test_irrelevant_context_is_refused_without_calling_the_model(monkeypatch):
    patch_backends(monkeypatch, distance=0.95)
    monkeypatch.setattr(query, 'chat', lambda messages: pytest.fail('model was called'))
    result = query.answer('What is the capital of Australia?')
    assert result['grounded'] is False
    assert result['sources'] == []


def test_prompt_contains_context_and_question():
    hits = [query.Hit(source='guide.md', chunk=0, distance=0.1, text='Some context')]
    messages = query.build_messages('My question?', hits)
    assert 'Some context' in messages[1]['content']
    assert 'My question?' in messages[1]['content']
    assert messages[0]['role'] == 'system'
