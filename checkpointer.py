import os
from collections.abc import Iterator
from contextlib import contextmanager

from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver

load_dotenv()


@contextmanager
def open_checkpointer() -> Iterator[PostgresSaver]:
    with PostgresSaver.from_conn_string(os.environ["DATABASE_URL"]) as checkpointer:
        checkpointer.setup()
        yield checkpointer
