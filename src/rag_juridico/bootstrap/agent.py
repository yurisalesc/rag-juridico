from langchain.agents import create_agent

from rag_juridico.bootstrap.container import build_search
from rag_juridico.bootstrap.models import build_chat_model
from rag_juridico.bootstrap.settings import Settings
from rag_juridico.infrastructure.tools import build_search_tool


def main() -> None:
    settings = Settings()
    agent = create_agent(
        model=build_chat_model(settings),
        tools=[build_search_tool(build_search(settings))],
        system_prompt="Consulte documentos antes de responder e cite as fontes. Não invente.",
    )
    result = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": "Quais são as regras de confidencialidade?"}
            ]
        },
        config={"recursion_limit": 12},
    )
    print(result["messages"][-1].content)
    import ipdb; ipdb.set_trace()


if __name__ == "__main__":
    main()
