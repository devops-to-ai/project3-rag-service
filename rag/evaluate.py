import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from rag.config import get_settings
from rag.logging_setup import setup_logging
from rag.query import answer, retrieve
from rag.tracing import flush


@dataclass
class Case:
    question: str
    expected_source: str
    keywords: list[str]

    @property
    def answerable(self) -> bool:
        return bool(self.expected_source)


def load_cases(path: Path) -> list[Case]:
    cases = []
    with path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            raw = (row.get('expected_keywords') or '').split('|')
            keywords = [k.strip().lower() for k in raw if k.strip()]
            cases.append(
                Case(
                    question=row['question'].strip(),
                    expected_source=(row.get('expected_source') or '').strip(),
                    keywords=keywords,
                )
            )
    return cases


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def rank_of_source(sources: list[str], expected: str) -> int | None:
    for position, source in enumerate(sources, start=1):
        if source == expected:
            return position
    return None


def keyword_coverage(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    lowered = text.lower()
    return sum(k in lowered for k in keywords) / len(keywords)


def evaluate_retrieval(cases: list[Case]) -> dict:
    max_distance = get_settings().max_distance
    ranks, passes, refusals, details = [], [], [], []
    for case in cases:
        hits = retrieve(case.question)
        relevant = [h for h in hits if h.distance <= max_distance]
        best = hits[0].distance if hits else None
        if case.answerable:
            rank = rank_of_source([h.source for h in hits], case.expected_source)
            ranks.append(rank)
            passes.append(bool(relevant))
            details.append({'question': case.question, 'rank': rank, 'best_distance': best})
        else:
            refusals.append(not relevant)
            details.append(
                {'question': case.question, 'refused': not relevant, 'best_distance': best}
            )
    return {
        'hit_rate': mean([float(r is not None) for r in ranks]),
        'mrr': mean([1 / r if r else 0.0 for r in ranks]),
        'pass_through_rate': mean([float(p) for p in passes]),
        'refusal_rate': mean([float(r) for r in refusals]),
        'cases': details,
    }


def evaluate_answers(cases: list[Case]) -> dict:
    rows = []
    for case in cases:
        start = time.perf_counter()
        result = answer(case.question)
        row = {
            'question': case.question,
            'grounded': result['grounded'],
            'latency_s': round(time.perf_counter() - start, 2),
        }
        if case.answerable:
            row['keyword_coverage'] = keyword_coverage(result['answer'], case.keywords)
            row['cites_expected'] = case.expected_source in result['answer']
        else:
            row['correct_refusal'] = not result['grounded']
        rows.append(row)

    answerable = [r for r in rows if 'keyword_coverage' in r]
    unanswerable = [r for r in rows if 'correct_refusal' in r]
    latencies = [r['latency_s'] for r in rows]
    return {
        'keyword_coverage': mean([r['keyword_coverage'] for r in answerable]),
        'citation_rate': mean([float(r['cites_expected']) for r in answerable]),
        'correct_refusal_rate': mean([float(r['correct_refusal']) for r in unanswerable]),
        'latency_p50_s': percentile(latencies, 0.5),
        'latency_p95_s': percentile(latencies, 0.95),
        'cases': rows,
    }


def check_thresholds(metrics: dict, minimums: dict) -> list[str]:
    failures = []
    for name, minimum in minimums.items():
        value = metrics.get(name)
        if value is not None and value < minimum:
            failures.append(f'{name} {value:.3f} is below the minimum {minimum:.3f}')
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Evaluate the RAG service')
    parser.add_argument('--questions', default='eval/questions.csv')
    parser.add_argument('--with-answers', action='store_true', help='also generate answers')
    parser.add_argument('--min-hit-rate', type=float, default=0.0)
    parser.add_argument('--min-mrr', type=float, default=0.0)
    parser.add_argument('--min-pass-through', type=float, default=0.0)
    parser.add_argument('--min-refusal', type=float, default=0.0)
    parser.add_argument('--output', default='reports/eval.json')
    args = parser.parse_args(argv)

    s = get_settings()
    setup_logging(s.log_level)
    cases = load_cases(Path(args.questions))

    retrieval = evaluate_retrieval(cases)
    report = {
        'settings': {
            'chunk_size': s.chunk_size,
            'chunk_overlap': s.chunk_overlap,
            'top_k': s.top_k,
            'max_distance': s.max_distance,
            'embed_model': s.embed_model,
            'chat_model': s.chat_model,
        },
        'questions': len(cases),
        'retrieval': retrieval,
    }
    if args.with_answers:
        report['answers'] = evaluate_answers(cases)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f'questions: {len(cases)}')
    for name in ['hit_rate', 'mrr', 'pass_through_rate', 'refusal_rate']:
        value = retrieval[name]
        print(f'{name}: {value:.3f}' if value is not None else f'{name}: n/a')
    if args.with_answers:
        for name, value in report['answers'].items():
            if name != 'cases' and value is not None:
                print(f'{name}: {value:.3f}')

    minimums = {
        'hit_rate': args.min_hit_rate,
        'mrr': args.min_mrr,
        'pass_through_rate': args.min_pass_through,
        'refusal_rate': args.min_refusal,
    }
    failures = check_thresholds(retrieval, minimums)
    flush()
    if failures:
        print('QUALITY GATE FAILED')
        for failure in failures:
            print(f'  - {failure}')
        return 1
    print('Quality gate passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
