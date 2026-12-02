from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from rag_juridico.application.answering import AnswerQuestion
from rag_juridico.application.dto.answer import Answer
from rag_juridico.application.ports import QueryRewriter
from rag_juridico.application.search import SearchDocuments
from rag_juridico.domain.evidence import Evidence


class RagState(TypedDict):
    question: str
    query: str
    evidence: list[Evidence]
    attempts: int
    answer: Answer | None


class AdaptiveRagWorkflow:
    def __init__(
        self,
        search: SearchDocuments,
        answer_question: AnswerQuestion,
        rewriter: QueryRewriter,
        max_attempts: int = 3,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._search = search
        self._answer_question = answer_question
        self._rewriter = rewriter
        self._max_attempts = max_attempts

        builder = StateGraph(RagState)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("answer", self._answer)
        builder.add_node("rewrite", self._rewrite)
        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "answer")
        builder.add_conditional_edges(
            "answer",
            self._route,
            {"retry": "rewrite", "finish": END},
        )
        builder.add_edge("rewrite", "retrieve")
        self._graph = builder.compile()

    def _retrieve(self, state: RagState) -> dict[str, object]:
        return {
            "evidence": self._search.execute(state["query"]),
            "attempts": state["attempts"] + 1,
        }

    def _answer(self, state: RagState) -> dict[str, Answer]:
        return {
            "answer": self._answer_question.answer_from_evidence(
                state["question"],
                state["evidence"],
            )
        }

    def _rewrite(self, state: RagState) -> dict[str, str]:
        return {"query": self._rewriter.rewrite(state["question"], state["query"])}

    def _route(self, state: RagState) -> Literal["retry", "finish"]:
        answer = state["answer"]
        if answer is not None and not answer.insufficient_evidence:
            return "finish"
        if state["attempts"] >= self._max_attempts:
            return "finish"
        return "retry"

    def execute(self, question: str) -> Answer:
        result = self._graph.invoke(
            {
                "question": question,
                "query": question,
                "evidence": [],
                "attempts": 0,
                "answer": None,
            },
            config={"recursion_limit": 3 * self._max_attempts + 2},
        )
        answer = result["answer"]
        if not isinstance(answer, Answer):
            raise RuntimeError("Failed to obtain a valid answer")
        return answer
