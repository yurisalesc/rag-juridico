from dataclasses import asdict
from typing import Any

from langchain_core.tools import BaseTool, tool

from rag_juridico.application.search import SearchDocuments


def build_search_tool(search: SearchDocuments) -> BaseTool:
    @tool
    def search_legal_documents(query: str) -> list[dict[str, Any]]:
        """Pesquisa evidências em documentos jurídicos da base interna."""
        return [asdict(item) for item in search.execute(query)]

    return search_legal_documents
