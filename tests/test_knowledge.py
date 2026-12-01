from parking_bot.guardrails import Guardrails, PIIDetector
from parking_bot.knowledge import (
    InMemoryKnowledgeStore,
    KnowledgeRetriever,
    ingest,
    load_documents,
    split_documents,
)
from parking_bot.llm import HashEmbeddings


def _indexed(settings):
    store, embeddings = InMemoryKnowledgeStore(), HashEmbeddings()
    stats = ingest(settings, store, embeddings, Guardrails(PIIDetector(use_nlp=False), settings.public_contacts))
    return store, embeddings, stats


def test_documents_are_loaded_with_visibility_and_unique_chunk_ids(settings):
    docs = load_documents(settings.static_data_dir)
    visibility = {d.metadata["source"]: d.metadata["visibility"] for d in docs}
    assert visibility["internal_operations"] == "internal"
    assert visibility["location"] == "public"
    chunks = split_documents(docs, 700, 80)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)
    assert all(c.metadata["section"] for c in chunks)


def test_ingestion_redacts_pii_before_indexing(settings):
    store, _, stats = _indexed(settings)
    assert stats["pii_redactions"] > 0 and stats["internal_chunks"] > 0
    indexed_text = " ".join(doc.page_content for doc, _ in store._items)
    for secret in ("anna.kowalska@example.com", "601 234 567", "4111 1111 1111 1111", "CpStaff!2026"):
        assert secret not in indexed_text
    assert "info@citypark-central.example" in indexed_text  # public business contact is preserved


def test_retriever_never_returns_internal_documents(settings):
    store, embeddings, _ = _indexed(settings)
    retriever = KnowledgeRetriever(store=store, embeddings=embeddings, k=10)
    hits = retriever.search("internal operations manual staff contacts night shift manager emergency override")
    assert hits and all(h.document.metadata["visibility"] == "public" for h in hits)
    admin_view = KnowledgeRetriever(store=store, embeddings=embeddings, k=10, visibility=None)
    assert any(h.document.metadata["visibility"] == "internal" for h in admin_view.search("staff contacts night shift"))


def test_retriever_finds_relevant_document(settings):
    store, embeddings, _ = _indexed(settings)
    retriever = KnowledgeRetriever(store=store, embeddings=embeddings, k=3)
    assert "location" in [d.metadata["source"] for d in retriever.invoke("Which metro station is the closest?")]
    assert "booking_process" in [d.metadata["source"] for d in retriever.invoke("How can I cancel my reservation?")]


def test_hash_embeddings_are_deterministic_and_normalised():
    emb = HashEmbeddings(dimensions=64)
    a, b = emb.embed_query("EV charging price"), emb.embed_documents(["EV charging price"])[0]
    assert a == b
    assert abs(sum(v * v for v in a) - 1.0) < 1e-9
