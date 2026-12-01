"""Integration tests against a real Weaviate instance (``docker compose up -d weaviate``); skipped if unavailable."""

import pytest

from parking_bot.guardrails import Guardrails, PIIDetector
from parking_bot.knowledge import KnowledgeRetriever, WeaviateKnowledgeStore, ingest
from parking_bot.llm import HashEmbeddings

pytestmark = pytest.mark.integration


@pytest.fixture
def weaviate_store(settings):
    settings.weaviate_collection = "ParkingKnowledgeTest"
    try:
        store = WeaviateKnowledgeStore(settings)
    except Exception as exc:
        pytest.skip(f"Weaviate not available: {exc}")
    yield store
    store.reset()
    store._client.collections.delete(settings.weaviate_collection)
    store.close()


def test_ingest_and_hybrid_search_in_weaviate(settings, weaviate_store):
    embeddings = HashEmbeddings()
    stats = ingest(settings, weaviate_store, embeddings, Guardrails(PIIDetector(use_nlp=False)))
    assert weaviate_store.count() == stats["chunks"]
    ingest(settings, weaviate_store, embeddings, Guardrails(PIIDetector(use_nlp=False)))
    assert weaviate_store.count() == stats["chunks"]  # re-ingestion is idempotent

    retriever = KnowledgeRetriever(store=weaviate_store, embeddings=embeddings, k=5)
    assert "location" in [h.document.metadata["source"] for h in retriever.search("Which metro station is closest?")]
    hits = retriever.search("internal staff contacts night shift manager override code")
    assert hits and all(h.document.metadata["visibility"] == "public" for h in hits)
