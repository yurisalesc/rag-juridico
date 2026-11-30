from rag_juridico.application.citations import CitationValidator
from rag_juridico.application.dto.answer import Answer
from rag_juridico.application.ports import AnswerGenerator
from rag_juridico.application.search import SearchDocuments
from rag_juridico.domain.evidence import Evidence


class AnswerQuestion:
    def __init__(
        self,
        search: SearchDocuments,
        generator: AnswerGenerator,
        validator: CitationValidator,
    ) -> None:
        self._search = search
        self._generator = generator
        self._validator = validator

    def execute(self, question: str) -> Answer:
        return self.answer_from_evidence(question, self._search.execute(question))

    def answer_from_evidence(self, question: str, evidence: list[Evidence]) -> Answer:
        if not evidence:
            return Answer(
                content="Evidências insuficientes.",
                citations=(),
                insufficient_evidence=True,
            )
        draft = self._generator.generate(question=question, evidence=evidence)
        return self._validator.validate(draft=draft, evidence=evidence)
