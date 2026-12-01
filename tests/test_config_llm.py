from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_openai import AzureChatOpenAI

from parking_bot.config import Settings
from parking_bot.llm import HashEmbeddings, build_chat_model, build_embeddings, structured_output


def test_provider_auto_detection():
    offline = Settings(_env_file=None, embeddings_provider="hash")
    assert offline.resolved_llm_provider() == "none"
    azure = Settings(
        _env_file=None,
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_api_key="key",
        azure_openai_chat_deployment="gpt-4o-mini",
    )
    assert azure.resolved_llm_provider() == "azure"
    assert Settings(_env_file=None, openai_api_key="sk-test").resolved_llm_provider() == "openai"
    assert Settings(_env_file=None, llm_provider="none", openai_api_key="sk-test").resolved_llm_provider() == "none"


def test_paths_default_to_var_dir_and_empty_env_values_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_TEMPERATURE", "")
    monkeypatch.setenv("MCP_PORT", "9999")
    settings = Settings(_env_file=None, var_dir=tmp_path / "state")
    assert settings.llm_temperature is None and settings.mcp_port == 9999
    assert settings.path("reservations_file") == tmp_path / "state" / "confirmed_reservations.txt"
    assert (tmp_path / "state").is_dir()


def test_build_chat_model_for_each_provider():
    assert build_chat_model(Settings(_env_file=None, llm_provider="none")) is None
    model = build_chat_model(
        Settings(
            _env_file=None,
            llm_provider="azure",
            azure_openai_endpoint="https://example.openai.azure.com/",
            azure_openai_api_key="key",
            azure_openai_chat_deployment="gpt-4o-mini",
        )
    )
    assert isinstance(model, AzureChatOpenAI) and model.deployment_name == "gpt-4o-mini"


def test_build_embeddings_falls_back_to_hash():
    assert isinstance(build_embeddings(Settings(_env_file=None, embeddings_provider="hash")), HashEmbeddings)


def test_structured_output_returns_none_for_models_without_tool_calling():
    assert structured_output(None, Settings) is None
    assert structured_output(FakeListChatModel(responses=["x"]), Settings) is None


def test_hash_embeddings_rank_related_text_higher():
    emb = HashEmbeddings()
    query = emb.embed_query("What is the maximum vehicle height?")
    related, unrelated = emb.embed_documents(["Maximum vehicle height is 2.10 m.", "We accept Apple Pay."])

    def dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert dot(query, related) > dot(query, unrelated)
