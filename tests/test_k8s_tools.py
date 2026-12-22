import asyncio
import json
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_k8s import tools
from mcp_k8s.runner import K8sError, validate_name, validate_namespace

PODS = json.dumps(
    {
        'items': [
            {
                'metadata': {'name': 'api-1'},
                'status': {
                    'phase': 'Running',
                    'containerStatuses': [
                        {'ready': True, 'restartCount': 0, 'state': {'running': {}}}
                    ],
                },
            },
            {
                'metadata': {'name': 'broken-1'},
                'status': {
                    'phase': 'Pending',
                    'containerStatuses': [
                        {
                            'ready': False,
                            'restartCount': 0,
                            'state': {'waiting': {'reason': 'ImagePullBackOff'}},
                        }
                    ],
                },
            },
            {
                'metadata': {'name': 'job-1'},
                'status': {
                    'phase': 'Succeeded',
                    'containerStatuses': [
                        {'ready': False, 'restartCount': 0, 'state': {'terminated': {}}}
                    ],
                },
            },
        ]
    }
)


def test_summarize_pods():
    pods = tools.summarize_pods(PODS)
    assert pods[0] == {
        'name': 'api-1',
        'phase': 'Running',
        'ready': '1/1',
        'restarts': 0,
        'waiting_reason': None,
    }
    assert pods[1]['waiting_reason'] == 'ImagePullBackOff'


def test_only_the_broken_pod_is_unhealthy(monkeypatch):
    monkeypatch.setattr(tools, 'run_kubectl', lambda args, timeout=15: PODS)
    unhealthy = tools.find_unhealthy_impl('default')
    assert [p['name'] for p in unhealthy] == ['broken-1']


@pytest.mark.parametrize('bad', ['--help', 'Pod_1', 'a b', '', 'x;rm -rf /', '$(id)'])
def test_bad_names_are_rejected(bad):
    with pytest.raises(K8sError):
        validate_name(bad, 'pod name')


def test_namespace_allowlist(monkeypatch):
    monkeypatch.setenv('K8S_MCP_NAMESPACES', 'default')
    assert validate_namespace('default') == 'default'
    with pytest.raises(K8sError):
        validate_namespace('kube-system')


def test_log_tail_is_clamped(monkeypatch):
    seen = {}

    def fake(args, timeout=15):
        seen['args'] = args
        return 'line'

    monkeypatch.setattr(tools, 'run_kubectl', fake)
    tools.pod_logs_impl('api-1', 'default', 100000)
    assert '--tail=200' in seen['args']


def test_server_exposes_the_expected_tools():
    async def list_names():
        params = StdioServerParameters(command=sys.executable, args=['-m', 'mcp_k8s.server'])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return {t.name for t in (await session.list_tools()).tools}

    names = asyncio.run(list_names())
    assert {'list_pods', 'find_unhealthy_pods', 'get_pod_logs', 'get_recent_events'} <= names
