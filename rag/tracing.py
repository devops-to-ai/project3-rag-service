import os

from dotenv import load_dotenv

load_dotenv()  # lets the Langfuse keys live in .env


def tracing_enabled() -> bool:
    return (
        os.getenv('RAG_TRACING', 'on').lower() != 'off'
        and bool(os.getenv('LANGFUSE_PUBLIC_KEY'))
        and bool(os.getenv('LANGFUSE_SECRET_KEY'))
    )


if tracing_enabled():
    from langfuse import get_client, observe

    def update_generation(**kwargs) -> None:
        get_client().update_current_generation(**kwargs)

    def flush() -> None:
        get_client().flush()

else:

    def observe(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]  # used as @observe
        return lambda func: func  # used as @observe(...)

    def update_generation(**kwargs) -> None:
        pass

    def flush() -> None:
        pass