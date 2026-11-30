from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DraftAnswer:
    content: str
    citations_ids: tuple[str, ...]
    sufficient_evidence: bool
