"""
Part A: compare retrieval before and after the improvement

    before: one ChromaDB item per file (the starter code)
    after:  one item per section, with file name and section as metadata

    uv run python steps/05_retrieval_compare.py           # all questions
    uv run python steps/05_retrieval_compare.py --text    # also print the text

Both collections are in memory and use the same embedding model, the same
questions and the same top_k, so chunking is the only difference.
"""

import os
import sys

os.environ["TQDM_DISABLE"] = "1"

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from server.config import CONFIG
from server.indexer import load_text_files, split_into_sections

TOP_K = 3

# Each question comes with a phrase from the documents that answers it. The
# "answer at rank" line reports the first result that contains the phrase.
QUESTIONS = [
    ("What time do you close on Friday?", "Friday: 8:00 to 22:00"),
    ("Can I bring my dog?", "Dogs are welcome"),
    ("Do you have oat milk?", "Oat milk and soy milk"),
    ("How much is an almond croissant?", "Almond croissant - $3.20"),
    ("Is there somewhere to charge my laptop?", "six sockets"),
    ("I want something warm to drink because it is freezing outside",
     "once the temperature drops"),
]


def build_items(files: list[dict], chunked: bool) -> tuple[list, list, list]:
    """Return ids, documents and metadata for one of the two methods."""
    ids, documents, metadatas = [], [], []
    for f in files:
        if chunked:
            chunks = split_into_sections(f["content"])
        else:
            chunks = [{"section": "", "text": f["content"]}]
        for number, chunk in enumerate(chunks):
            ids.append(f'{f["filename"]}::{number}')
            documents.append("passage: " + chunk["text"])
            metadatas.append({"source": f["filename"], "section": chunk["section"]})
    return ids, documents, metadatas


def main() -> None:
    show_text = "--text" in sys.argv
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=CONFIG["embedding_model"]
    )
    client = chromadb.Client()

    print("Loading documents")
    files = sorted(load_text_files(CONFIG["documents_path"]), key=lambda f: f["filename"])

    collections = {}
    for label, chunked in (("before (whole file)", False), ("after (sections)", True)):
        collection = client.create_collection(
            name="chunked" if chunked else "whole",
            embedding_function=embedding_function,
        )
        ids, documents, metadatas = build_items(files, chunked)
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        collections[label] = collection
        print(f"{label}: {collection.count()} items stored")

    for number, (question, answer_phrase) in enumerate(QUESTIONS, start=1):
        print("\n" + "=" * 72)
        print(f"Q{number}: {question}")
        for label, collection in collections.items():
            results = collection.query(query_texts=["query: " + question], n_results=TOP_K)
            documents = results["documents"][0]
            print(f"\n  {label}")
            for rank, (doc, meta, distance) in enumerate(
                zip(documents, results["metadatas"][0], results["distances"][0]), start=1
            ):
                where = meta["source"]
                if meta["section"]:
                    where += f" / {meta['section']}"
                print(f"    {rank}. {distance:.3f}  {where}")
                if show_text and rank == 1:
                    for line in doc.removeprefix("passage: ").strip().splitlines()[:8]:
                        print(f"         | {line}")
            hit = next(
                (r for r, d in enumerate(documents, start=1) if answer_phrase in d), None
            )
            characters = sum(len(d.removeprefix("passage: ")) for d in documents)
            print(f'    answer "{answer_phrase}" at rank: {hit or "not in top " + str(TOP_K)}')
            print(f"    characters that would go to the LLM: {characters}")


if __name__ == "__main__":
    main()
