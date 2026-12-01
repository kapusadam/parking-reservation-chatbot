"""Factories for chat models and embedding models.

Every component works without an LLM: when no provider is configured `build_chat_model` returns
``None`` and callers use deterministic rule-based fallbacks. This keeps the project runnable offline
and makes the automated tests reproducible.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from parking_bot.config import Settings

logger = logging.getLogger(__name__)


def build_chat_model(settings: Settings) -> BaseChatModel | None:
    provider = settings.resolved_llm_provider()
    extra = {} if settings.llm_temperature is None else {"temperature": settings.llm_temperature}
    if provider == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_deployment=settings.azure_openai_chat_deployment,
            timeout=settings.llm_timeout_seconds,
            max_retries=2,
            **extra,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=2,
            **extra,
        )
    logger.info("No LLM provider configured - using rule-based fallbacks.")
    return None


def structured_output(llm: BaseChatModel | None, schema: type):
    """``llm.with_structured_output(schema)`` or ``None`` if the model does not support tool calling."""
    if llm is None:
        return None
    try:
        return llm.with_structured_output(schema, method="function_calling")
    except NotImplementedError:
        logger.info("%s does not support structured output - using rule-based fallback.", type(llm).__name__)
        return None


def build_embeddings(settings: Settings) -> Embeddings:
    provider = settings.resolved_embeddings_provider()
    if provider == "azure":
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_deployment=settings.azure_openai_embedding_deployment,
        )
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.openai_embedding_model, api_key=settings.openai_api_key, base_url=settings.openai_base_url
        )
    if provider == "fastembed":
        return FastEmbedEmbeddings(settings.fastembed_model)
    return HashEmbeddings()


class FastEmbedEmbeddings(Embeddings):
    """Local ONNX sentence embeddings (no API key, no torch)."""

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an the is are was were be to of and or in on at for with by from do does did can could i you we my "
    "your our it this that what which how when where who there here have has will would should me us".split()
)


_SUFFIXES = ("ations", "ation", "ated", "ing", "ies", "es", "ed", "ly", "s")
_SYNONYMS = {"max": "maximum", "cost": "price", "fee": "price", "rate": "price", "car": "vehicle", "spot": "space"}


def _stem(token: str) -> str:
    token = _SYNONYMS.get(token, token)
    for suffix in _SUFFIXES:
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


class HashEmbeddings(Embeddings):
    """Deterministic lexical embeddings (hashed unigrams + bigrams, L2-normalised).

    Offline fallback used for tests/CI. Semantic quality is lower than neural embeddings, but it is
    fast, dependency-free and reproducible.
    """

    def __init__(self, dimensions: int = 768) -> None:
        self.dimensions = dimensions

    def _features(self, text: str) -> list[str]:
        tokens = [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
        return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign * (0.5 if "_" in feature else 1.0)
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
