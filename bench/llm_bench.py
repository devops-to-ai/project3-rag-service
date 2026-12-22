import argparse
import asyncio
import json
import time
import uuid

from openai import AsyncOpenAI

PROMPT = 'Explain in about 120 words why monitoring matters for machine learning models in production.'


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def rounded(value: float | None, digits: int = 3) -> float | None:
    return round(value, digits) if value is not None else None


async def one_request(client: AsyncOpenAI, model: str, max_tokens: int) -> dict:
    # A unique prefix stops prefix caching from making every request look free
    prompt = f'[{uuid.uuid4().hex[:8]}] {PROMPT}'
    start = time.perf_counter()
    first = None
    chunks = 0
    reported = None
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=max_tokens,
            temperature=0,
            stream=True,
            stream_options={'include_usage': True},
        )
        async for event in stream:
            if event.usage is not None:
                reported = event.usage.completion_tokens
            if event.choices and event.choices[0].delta.content:
                if first is None:
                    first = time.perf_counter()
                chunks += 1
    except Exception as exc:
        return {'error': str(exc)[:200]}
    end = time.perf_counter()
    tokens = reported or chunks
    return {
        'ttft': (first - start) if first else None,
        'latency': end - start,
        'tokens': tokens,
        'tpot': ((end - first) / (tokens - 1)) if first and tokens > 1 else None,
    }


async def run_level(client, model: str, concurrency: int, total: int, max_tokens: int) -> dict:
    semaphore = asyncio.Semaphore(concurrency)

    async def guarded() -> dict:
        async with semaphore:
            return await one_request(client, model, max_tokens)

    start = time.perf_counter()
    results = await asyncio.gather(*[guarded() for _ in range(total)])
    wall = time.perf_counter() - start

    ok = [r for r in results if 'error' not in r]
    errors = [r['error'] for r in results if 'error' in r]
    ttfts = [r['ttft'] for r in ok if r['ttft'] is not None]
    tpots = [r['tpot'] for r in ok if r['tpot'] is not None]
    latencies = [r['latency'] for r in ok]
    return {
        'concurrency': concurrency,
        'requests': total,
        'errors': len(errors),
        'first_error': errors[0] if errors else None,
        'wall_s': rounded(wall, 2),
        'requests_per_s': rounded(len(ok) / wall, 2),
        'output_tokens_per_s': rounded(sum(r['tokens'] for r in ok) / wall, 1),
        'ttft_p50_s': rounded(percentile(ttfts, 0.5)),
        'ttft_p95_s': rounded(percentile(ttfts, 0.95)),
        'tpot_p50_s': rounded(percentile(tpots, 0.5), 4),
        'latency_p50_s': rounded(percentile(latencies, 0.5)),
        'latency_p95_s': rounded(percentile(latencies, 0.95)),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description='Load test an OpenAI-compatible endpoint')
    parser.add_argument('--base-url', default='http://localhost:11434/v1')
    parser.add_argument('--model', required=True)
    parser.add_argument('--api-key', default='EMPTY')
    parser.add_argument('--concurrency', default='1,2,4', help='comma separated levels')
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--output', default='bench_result.json')
    args = parser.parse_args()

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600)
    print('warm-up request (loads the model)...')
    await one_request(client, args.model, 16)

    levels = [int(c) for c in args.concurrency.split(',')]
    report = []
    for concurrency in levels:
        total = max(8, 4 * concurrency)
        row = await run_level(client, args.model, concurrency, total, args.max_tokens)
        report.append(row)
        print(json.dumps(row))

    with open(args.output, 'w') as f:
        json.dump({'model': args.model, 'base_url': args.base_url, 'levels': report}, f, indent=2)
    print(f'saved {args.output}')


if __name__ == '__main__':
    asyncio.run(main())
