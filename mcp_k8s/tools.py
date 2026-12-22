import json

from mcp_k8s.runner import run_kubectl, truncate, validate_name, validate_namespace


def summarize_pods(raw_json: str) -> list[dict]:
    pods = []
    for item in json.loads(raw_json).get('items', []):
        status = item.get('status', {})
        containers = status.get('containerStatuses') or []
        ready = sum(1 for c in containers if c.get('ready'))
        waiting = [
            c['state']['waiting'].get('reason')
            for c in containers
            if c.get('state', {}).get('waiting')
        ]
        pods.append(
            {
                'name': item['metadata']['name'],
                'phase': status.get('phase'),
                'ready': f'{ready}/{len(containers)}',
                'restarts': sum(c.get('restartCount', 0) for c in containers),
                'waiting_reason': waiting[0] if waiting else None,
            }
        )
    return pods


def is_unhealthy(pod: dict) -> bool:
    if pod['phase'] == 'Succeeded':
        return False
    ready, total = pod['ready'].split('/')
    return (
        pod['phase'] != 'Running'
        or ready != total
        or pod['waiting_reason'] is not None
        or pod['restarts'] >= 3
    )


def list_pods_impl(namespace: str) -> list[dict]:
    ns = validate_namespace(namespace)
    return summarize_pods(run_kubectl(['get', 'pods', '-n', ns, '-o', 'json']))


def find_unhealthy_impl(namespace: str) -> list[dict]:
    return [p for p in list_pods_impl(namespace) if is_unhealthy(p)]


def pod_logs_impl(pod: str, namespace: str, tail: int) -> str:
    ns = validate_namespace(namespace)
    name = validate_name(pod, 'pod name')
    lines = max(1, min(int(tail), 200))
    return truncate(run_kubectl(['logs', name, '-n', ns, f'--tail={lines}']))


def summarize_events(raw_json: str, limit: int = 15) -> list[dict]:
    items = json.loads(raw_json).get('items', [])
    items.sort(key=lambda e: e.get('lastTimestamp') or e.get('eventTime') or '')
    events = []
    for e in items[-limit:]:
        obj = e.get('involvedObject', {})
        events.append(
            {
                'type': e.get('type'),
                'reason': e.get('reason'),
                'object': str(obj.get('kind', '?')) + '/' + str(obj.get('name', '?')),
                'message': truncate(e.get('message', ''), 200),
            }
        )
    return events


def events_impl(namespace: str) -> list[dict]:
    ns = validate_namespace(namespace)
    return summarize_events(run_kubectl(['get', 'events', '-n', ns, '-o', 'json']))
