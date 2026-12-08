from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from core.langchain_rag import LangChainRAGStore


def print_results(rag: LangChainRAGStore, query: str) -> None:
    print("")
    print("=" * 80)
    print(f"[QUERY] {query}")
    print("=" * 80)

    results = rag.search(
        query=query,
        top_k=3,
        min_score=0.1,
    )

    if not results:
        print("No results found.")
        return

    for i, result in enumerate(results, start=1):
        print("")
        print("-" * 80)
        print(f"[RESULT {i}] (Similarity Score: {result.score:.4f})")
        print(f"Source: {result.source_path} (Chunk: {result.chunk_index})")
        print("-" * 80)
        print(result.text[:600])

    print("")
    print("=" * 80)
    print("[RAG CONTEXT (Formatted for LLM Prompt)]")
    print("=" * 80)
    print(rag.retrieve_context(query=query, top_k=3, max_chars=1200))


def main() -> int:
    rag = LangChainRAGStore(root_dir=ROOT_DIR)

    test_queries = [
        "What is the LocalAI project architecture?",
        "What models does the project use?",
        "What is the current version of the project?",
        "What are the main engineering bottlenecks?",
    ]

    for query in test_queries:
        print_results(rag, query)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
