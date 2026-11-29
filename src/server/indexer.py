"""
The indexer

Reads the text files, splits each one into its sections, and stores one
ChromaDB item per section with the file name and section heading as metadata.
Uses the multilingual embedding model intfloat/multilingual-e5-small.
"""

import os

# Silence the sentence-transformers progress bars.
os.environ["TQDM_DISABLE"] = "1"

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pathlib import Path
from server.config import CONFIG

# E5 expects a marker on stored documents.
EMBEDDING_FUNCTION = SentenceTransformerEmbeddingFunction(
    model_name=CONFIG["embedding_model"]
)
E5_DOCUMENT_PREFIX = "passage: "


def load_text_files(documents_path: Path) -> list[dict]:
    """
    Read every .txt file in the given folder.

    Returns:
        [{"filename": "xxx.txt", "content": "..."}, ...]
    """
    files = []

    for txt_file in documents_path.glob("*.txt"):
        content = txt_file.read_text(encoding="utf-8")
        files.append({
            "filename": txt_file.name,
            "content": content,
        })
        print(f"  read: {txt_file.name} ({len(content)} chars)")

    return files


def is_heading(line: str) -> bool:
    """A heading in these documents is a short line in capitals, e.g. "ANIMALS"."""
    text = line.strip()
    return 0 < len(text) < 40 and text == text.upper() and any(c.isalpha() for c in text)


def split_into_sections(content: str) -> list[dict]:
    """
    Split one document at its headings.

    Each chunk keeps the document title and the section heading in its text, so
    a short section still says what it is about when it is embedded alone.

    Returns:
        [{"section": "ANIMALS", "text": "title\nANIMALS\n\nbody"}, ...]
        A file with no headings comes back as a single chunk.
    """
    lines = content.strip().splitlines()
    if not any(is_heading(line) for line in lines):
        return [{"section": "", "text": content.strip()}]

    title = "" if is_heading(lines[0]) else lines[0].strip()
    sections: list[tuple[str, list[str]]] = []
    for line in lines[1:] if title else lines:
        if is_heading(line):
            sections.append((line.strip(), []))
        elif sections:
            sections[-1][1].append(line)
        elif line.strip():
            sections.append(("INTRODUCTION", [line]))

    chunks = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if body:
            header = "\n".join(part for part in (title, heading) if part)
            chunks.append({"section": heading, "text": f"{header}\n\n{body}"})
    return chunks


def index_documents(
    documents_path: Path,
    chroma_path: Path,
    collection_name: str = "documents",
) -> int:
    """
    Index the text files into ChromaDB, one item per section.

    Args:
        documents_path: folder holding the .txt files
        chroma_path: where ChromaDB stores its data
        collection_name: name of the collection

    Returns:
        How many chunks were indexed.
    """
    print("=== Indexing ===")
    print(f"Documents: {documents_path}")
    print(f"ChromaDB:  {chroma_path}")

    # 1. Read the files
    print("\n[1] Reading the text files")
    files = load_text_files(documents_path)
    print(f"  -> {len(files)} files read")

    if not files:
        print("Warning: no text files found")
        return 0

    # 2. Open ChromaDB in persistent mode
    print("\n[2] Opening ChromaDB")
    client = chromadb.PersistentClient(path=str(chroma_path))

    # Drop any existing collection and start over. Adding an id that already
    # exists does not overwrite it, so rebuilding in place would not work.
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)
        print(f"  dropped the existing collection '{collection_name}'")

    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION
    )
    print(f"  created collection '{collection_name}'")
    print(f"  embedding model: {CONFIG['embedding_model']}")

    # 3. Store one item per section. The id is "file name::number".
    print("\n[3] Indexing")

    ids, documents, metadatas = [], [], []
    for f in sorted(files, key=lambda item: item["filename"]):
        chunks = split_into_sections(f["content"])
        for number, chunk in enumerate(chunks):
            ids.append(f'{f["filename"]}::{number}')
            documents.append(f'{E5_DOCUMENT_PREFIX}{chunk["text"]}')
            metadatas.append({"source": f["filename"], "section": chunk["section"]})
        print(f"  {f['filename']}: {len(chunks)} chunks")

    collection.add(ids=ids, documents=documents, metadatas=metadatas)

    print(f"\n=== Done: {len(ids)} chunks from {len(files)} files indexed ===")
    return len(ids)


def main() -> None:
    """Entry point for the rag-index command."""
    index_documents(
        documents_path=CONFIG["documents_path"],
        chroma_path=CONFIG["chroma_path"],
    )


# When run directly
if __name__ == "__main__":
    main()
