from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    question: str
    normalized_question: str


def normalize(state: State) -> dict[str, str]:
    return {"normalized_question": state["question"].strip().lower()}


def main() -> None:
    builder = StateGraph(State)
    builder.add_node("normalize", normalize)
    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", END)
    graph = builder.compile()
    print(graph.invoke({"question": "O QUE É MORA?   ", "normalized_question": ""}))


if __name__ == "__main__":
    main()
