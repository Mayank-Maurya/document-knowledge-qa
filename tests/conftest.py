"""Tests that need Postgres take the store fixture: an empty docqa_test database on the server DATABASE_URL names.
Without DATABASE_URL in .env, or without that database, they skip."""
import os

import numpy as np
import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from store.db import connect, setup         # importing it reads DATABASE_URL from .env

TEST_DATABASE = "docqa_test"
URL = os.environ.get("DATABASE_URL")
if URL:         # for every test, so no test can reach the database you use
    os.environ["DATABASE_URL"] = make_conninfo(URL, dbname=TEST_DATABASE)
TOPICS = ["tax", "rent", "leave"]


@pytest.fixture
def store():
    """The test database, with its tables new and empty."""
    if not URL:
        pytest.skip(f"needs DATABASE_URL in .env, a Postgres server with pgvector, and a database named {TEST_DATABASE}")
    try:
        with connect() as connection:        # made again each time, so they always follow store/schema.sql
            connection.execute("DROP TABLE IF EXISTS chunks, documents")
    except psycopg.OperationalError as error:
        pytest.skip(f"no {TEST_DATABASE} database to test with: {error}")
    setup()


class TopicEmbedder:
    """Counts the words 'tax', 'rent' and 'leave' into the first 3 of 384 numbers, then gives the vector length 1, so
    vectors fit the store with no model. Counts its calls."""

    def __init__(self):
        self.calls = 0

    def embed_query(self, text: str) -> np.ndarray:
        counts = np.zeros(384)
        counts[:3] = [text.lower().count(word) + 0.01 for word in TOPICS]
        return counts / np.linalg.norm(counts)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.stack([self.embed_query(text) for text in texts])      # like the real one, it fails on no texts


@pytest.fixture
def topics() -> TopicEmbedder:
    return TopicEmbedder()
