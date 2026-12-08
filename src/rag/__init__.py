"""CLI entry point for the basic RAG application."""

import argparse
import sys

from rag.pipeline import (
    DEFAULT_DATA_PATH,
    DEFAULT_INDEX_DIR,
    ask_question,
    build_and_save_index,
    load_api_key,
    load_index,
)


def main() -> None:
    """Build or load the FAISS index and answer user questions."""
    parser = argparse.ArgumentParser(description="Ask questions about sample.txt via RAG.")
    parser.add_argument("question", nargs="?", help="Optional single question to ask.")
    parser.add_argument(
        "--rebuild", 
        action="store_true",
        help="Re-embed the text file and overwrite the saved FAISS index.",
    )
    args = parser.parse_args()

    # Load OPENROUTER_API_KEY from .env before calling OpenRouter
    try:
        load_api_key()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Build the FAISS index on first run (or when --rebuild is passed), otherwise load it
    if args.rebuild or not DEFAULT_INDEX_DIR.exists():
        print(f"Building FAISS index from {DEFAULT_DATA_PATH.name}...")
        vector_store = build_and_save_index()
        print(f"Saved FAISS index to {DEFAULT_INDEX_DIR}")
    else:
        print(f"Loading existing FAISS index from {DEFAULT_INDEX_DIR}...")
        vector_store = load_index()

    # Answer a single CLI question if provided
    if args.question:
        answer = ask_question(args.question, vector_store)
        print(f"\nAnswer:\n{answer}")
        return

    # Otherwise start a simple interactive Q&A loop
    print("\nRAG ready! Type a question (or 'exit' to quit).")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        answer = ask_question(question, vector_store)
        print(f"Answer: {answer}")
