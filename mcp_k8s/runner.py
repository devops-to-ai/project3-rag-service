import os
import re
import subprocess

NAME_RE = re.compile(r'^[a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?$')
MAX_CHARS = 6000


class K8sError(RuntimeError):
    pass


def allowed_namespaces() -> set[str]:
    raw = os.getenv('K8S_MCP_NAMESPACES', 'default,monitoring')
    return {n.strip() for n in raw.split(',') if n.strip()}


def validate_name(value: str, what: str) -> str:
    if not isinstance(value, str) or not NAME_RE.match(value):
        raise K8sError(f'Invalid {what}: {value!r}')
    return value


def validate_namespace(namespace: str) -> str:
    validate_name(namespace, 'namespace')
    if namespace not in allowed_namespaces():
        raise K8sError(f'Namespace {namespace!r} is not allowed')
    return namespace


def truncate(text: str, limit: int = MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f'\n...[truncated {len(text) - limit} characters]'


def run_kubectl(args: list[str], timeout: int = 15) -> str:
    try:
        proc = subprocess.run(
            ['kubectl', *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise K8sError('kubectl was not found on PATH') from exc
    except subprocess.TimeoutExpired as exc:
        raise K8sError(f'kubectl timed out after {timeout} seconds') from exc
    if proc.returncode != 0:
        raise K8sError(truncate(proc.stderr.strip() or 'kubectl failed', 500))
    return proc.stdout
