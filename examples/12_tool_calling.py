from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_juridico.bootstrap.container import build_search
from rag_juridico.bootstrap.models import build_chat_model
from rag_juridico.bootstrap.settings import Settings
from rag_juridico.infrastructure.tools import build_search_tool


def main() -> None:
    settings = Settings()
    search = build_search_tool(build_search(settings))
    model = build_chat_model(settings)
    model_with_tools = model.bind_tools([search])
    
    question = HumanMessage(content="Use a pesquisa para descobrir o prazo de recisão.")
    response = model_with_tools.invoke([question])
    print(f"Response type: {type(response)}")
    print(f"Tool calls: {response.tool_calls if isinstance(response, AIMessage) else 'N/A'}")
    if not isinstance(response, AIMessage) or not response.tool_calls:
        print("Nenhuma ferramenta solicitada")
        return

    results: list[ToolMessage] = []
    for call in response.tool_calls:
        print(call["name"], call["args"])
        if call["name"] != search.name:
            raise ValueError(f"Unexpected tool call: {call['name']}")
        
        result = search.invoke(call)
        if not isinstance(result, ToolMessage):
            raise ValueError(f"Unexpected result type: {type(result)}")
        results.append(result)

    final = model.invoke([question, response, *results])
    print(final.text)


if __name__ == "__main__":
    main()