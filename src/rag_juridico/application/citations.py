from rag_juridico.application.dto.answer import Answer
from rag_juridico.application.dto.draft_answer import DraftAnswer
from rag_juridico.domain.evidence import Evidence


class CitationValidator:
    def validate(self, draft: DraftAnswer, evidence: list[Evidence]) -> Answer:
        available = {item.id: item for item in evidence}
        ids = tuple(dict.fromkeys(draft.citations_ids))
        if not (
            draft.sufficient_evidence
            and draft.content.strip()
            and ids
            and all(identifier in available for identifier in ids)
        ):
            return Answer(
                content="Evidências insuficientes para fundamentar a resposta.",
                citations=(),
                insufficient_evidence=True,
            )

        citations = tuple(available[identifier] for identifier in ids)
        return Answer(
            content=draft.content,
            citations=citations,
        )
