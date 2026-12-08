from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from agenteval.config import Settings, get_settings

def get_chat_model(model: str | None = None, settings: Settings | None = None) -> ChatOpenAI:
    s = settings or get_settings()
    return ChatOpenAI(
        model=model or s.chat_model,
        temperature=0,
        api_key=s.openai_api_key or None,
        stream_usage=True,
    )


def get_judge_model(settings: Settings | None = None) -> ChatOpenAI:
    s = settings or get_settings()
    return get_chat_model(model=s.judge_model, settings=s)

def get_embedding_model(settings: Settings | None = None) -> OpenAIEmbeddings:
    s = settings or get_settings()
    return OpenAIEmbeddings(
        model = s.embedding_model, api_key=s.openai_api_key or None,
    )