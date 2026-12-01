"""Static knowledge base: ingestion, vector stores (Weaviate / in-memory) and a LangChain retriever."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pydantic import ConfigDict

from parking_bot.config import Settings
from parking_bot.guardrails import Guardrails

logger = logging.getLogger(__name__)

_VISIBILITY_RE = re.compile(r"<!--\s*visibility:\s*(\w+)\s*-->", re.IGNORECASE)


@dataclass(frozen=True)
class ScoredChunk:
    document: Document
    score: float


class KnowledgeStore(Protocol):
    def upsert(self, chunks: list[Document], vectors: list[list[float]]) -> None: ...
    def search(self, query: str, vector: list[float], k: int, visibility: str | None) -> list[ScoredChunk]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


# --- ingestion ------------------------------------------------------------------------------
def load_documents(directory: Path) -> list[Document]:
    docs = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        match = _VISIBILITY_RE.search(text)
        visibility = match.group(1).lower() if match else "public"
        text = _VISIBILITY_RE.sub("", text).strip()
        title = next((line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#")), path.stem)
        docs.append(
            Document(page_content=text, metadata={"source": path.stem, "title": title, "visibility": visibility})
        )
    return docs


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    header_splitter = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2")], strip_headers=False)
    char_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Document] = []
    for doc in docs:
        for section in header_splitter.split_text(doc.page_content):
            for i, piece in enumerate(char_splitter.split_text(section.page_content)):
                section_name = section.metadata.get("h2") or section.metadata.get("h1") or doc.metadata["title"]
                key = f"{doc.metadata['source']}|{section_name}|{i}|{piece}"
                chunks.append(
                    Document(
                        page_content=piece,
                        metadata={
                            **doc.metadata,
                            "section": section_name,
                            "chunk_id": hashlib.sha1(key.encode()).hexdigest()[:16],
                        },
                    )
                )
    return chunks


def ingest(settings: Settings, store: KnowledgeStore, embeddings: Embeddings, guardrails: Guardrails) -> dict:
    """Load, redact, chunk, embed and index the static documents. Idempotent (deterministic ids)."""
    docs = load_documents(settings.static_data_dir)
    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    redactions = 0
    for chunk in chunks:
        result = guardrails.sanitize_document(chunk.page_content)
        redactions += len(result.findings)
        chunk.page_content = result.text
    vectors = embeddings.embed_documents([_embedding_text(c) for c in chunks])
    store.reset()
    store.upsert(chunks, vectors)
    stats = {
        "documents": len(docs),
        "chunks": len(chunks),
        "internal_chunks": sum(c.metadata["visibility"] != "public" for c in chunks),
        "pii_redactions": redactions,
    }
    logger.info("Ingestion finished: %s", stats)
    return stats


def _embedding_text(chunk: Document) -> str:
    return f"{chunk.metadata.get('title', '')} - {chunk.metadata.get('section', '')}\n{chunk.page_content}"


# --- stores ---------------------------------------------------------------------------------
class InMemoryKnowledgeStore:
    """Cosine-similarity store used for tests and when Weaviate is not available."""

    def __init__(self) -> None:
        self._items: list[tuple[Document, list[float]]] = []
        self._lock = threading.Lock()

    def upsert(self, chunks: list[Document], vectors: list[list[float]]) -> None:
        with self._lock:
            ids = {c.metadata["chunk_id"] for c in chunks}
            self._items = [item for item in self._items if item[0].metadata["chunk_id"] not in ids]
            self._items.extend(zip(chunks, vectors, strict=True))

    def search(self, query: str, vector: list[float], k: int, visibility: str | None) -> list[ScoredChunk]:
        qn = math.sqrt(sum(v * v for v in vector)) or 1.0
        scored = []
        for doc, vec in self._items:
            if visibility and doc.metadata.get("visibility") != visibility:
                continue
            dn = math.sqrt(sum(v * v for v in vec)) or 1.0
            scored.append(ScoredChunk(doc, sum(a * b for a, b in zip(vector, vec, strict=True)) / (qn * dn)))
        return sorted(scored, key=lambda s: s.score, reverse=True)[:k]

    def count(self) -> int:
        return len(self._items)

    def reset(self) -> None:
        with self._lock:
            self._items = []

    def close(self) -> None:
        pass


class WeaviateKnowledgeStore:
    """Weaviate collection with self-provided vectors; queries use hybrid (BM25 + vector) search."""

    def __init__(self, settings: Settings, alpha: float = 0.6) -> None:
        import weaviate
        from weaviate.classes.init import Auth

        auth = Auth.api_key(settings.weaviate_api_key) if settings.weaviate_api_key else None
        self._client = weaviate.connect_to_local(
            host=settings.weaviate_host,
            port=settings.weaviate_http_port,
            grpc_port=settings.weaviate_grpc_port,
            auth_credentials=auth,
        )
        self._name = settings.weaviate_collection
        self._alpha = alpha
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from weaviate.classes.config import Configure, DataType, Property, Tokenization

        if self._client.collections.exists(self._name):
            return
        self._client.collections.create(
            self._name,
            vector_config=Configure.Vectors.self_provided(),
            properties=[
                Property(name="text", data_type=DataType.TEXT),
                Property(name="source", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
                Property(name="title", data_type=DataType.TEXT),
                Property(name="section", data_type=DataType.TEXT),
                Property(name="visibility", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
                Property(name="chunk_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            ],
        )

    @property
    def _collection(self):
        return self._client.collections.get(self._name)

    def upsert(self, chunks: list[Document], vectors: list[list[float]]) -> None:
        from weaviate.util import generate_uuid5

        with self._collection.batch.fixed_size(batch_size=100) as batch:
            for chunk, vector in zip(chunks, vectors, strict=True):
                batch.add_object(
                    properties={"text": chunk.page_content, **{k: str(v) for k, v in chunk.metadata.items()}},
                    vector=vector,
                    uuid=generate_uuid5(chunk.metadata["chunk_id"]),
                )
        failed = self._collection.batch.failed_objects
        if failed:
            raise RuntimeError(f"Weaviate rejected {len(failed)} objects: {failed[0].message}")

    def search(self, query: str, vector: list[float], k: int, visibility: str | None) -> list[ScoredChunk]:
        from weaviate.classes.query import Filter, MetadataQuery

        filters = Filter.by_property("visibility").equal(visibility) if visibility else None
        response = self._collection.query.hybrid(
            query=query,
            vector=vector,
            alpha=self._alpha,
            limit=k,
            filters=filters,
            return_metadata=MetadataQuery(score=True),
        )
        results = []
        for obj in response.objects:
            props = dict(obj.properties)
            text = props.pop("text", "")
            results.append(ScoredChunk(Document(page_content=text, metadata=props), float(obj.metadata.score or 0.0)))
        return results

    def count(self) -> int:
        return self._collection.aggregate.over_all(total_count=True).total_count or 0

    def reset(self) -> None:
        if self._client.collections.exists(self._name):
            self._client.collections.delete(self._name)
        self._ensure_collection()

    def close(self) -> None:
        self._client.close()


def build_store(settings: Settings) -> KnowledgeStore:
    if settings.vector_store == "memory":
        return InMemoryKnowledgeStore()
    try:
        return WeaviateKnowledgeStore(settings)
    except Exception as exc:
        if settings.vector_store == "weaviate":
            raise
        logger.warning("Weaviate unavailable (%s) - falling back to the in-memory vector store.", exc)
        return InMemoryKnowledgeStore()


# --- retrieval ------------------------------------------------------------------------------
class KnowledgeRetriever(BaseRetriever):
    """LangChain retriever over the public part of the knowledge base."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: object
    embeddings: Embeddings
    k: int = 4
    visibility: str | None = "public"

    def search(self, query: str, k: int | None = None) -> list[ScoredChunk]:
        return self.store.search(query, self.embeddings.embed_query(query), k or self.k, self.visibility)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [hit.document for hit in self.search(query)]
