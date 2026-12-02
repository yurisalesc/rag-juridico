import argparse
from pathlib import Path

from rag_juridico.bootstrap.container import (
    build_answer_question,
    build_ingestion,
    build_search,
    build_workflow,
)
from rag_juridico.bootstrap.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Jurídico CLI")
    parser.add_argument("command", choices=["adaptive", "ask", "ingest", "search"])
    parser.add_argument("value")
    args = parser.parse_args()
    settings = Settings()

    if args.command == "ingest":
        print("Indexed chunks:", build_ingestion(settings).execute(Path(args.value)))
    elif args.command == "search":
        for item in build_search(settings).execute(args.value):
            print(f"\n{item.source} / page {item.page} / {item.id}\n{item.content}")
    elif args.command == "ask":
        answer = build_answer_question(settings).execute(args.value)
        print(answer.content)
        for citation in answer.citations:
            print(f"Source: {citation.source} / page {citation.page} / {citation.id}")
    elif args.command == "adaptive":
        answer = build_workflow(settings).execute(args.value)
        print(answer.content)
        for citation in answer.citations:
            print(f"Source: {citation.source} / page {citation.page} / {citation.id}")


if __name__ == "__main__":
    main()
