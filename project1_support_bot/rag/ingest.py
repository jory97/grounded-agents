"""
Run once to build the ChromaDB vector store from the data/ documents.
Usage:  python -m project1_support_bot.rag.ingest
        (from the repo root)
"""

from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

DATA_DIR = Path(__file__).parent.parent / "data"
CHROMA_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "support_docs"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def load_documents() -> list[dict]:
    docs = []
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.name, "content": text})
        print(f"  Loaded: {path.name} ({len(text)} chars)")
    return docs


_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def chunk_markdown(text: str, max_chars: int = 512) -> list[str]:
    """Split by markdown headings; prefix each chunk with its heading path (e.g. "退換貨政策 > 退換貨流程").

    The breadcrumb gives every chunk its topic, which helps both BM25 and embeddings
    (a chunk cut from the middle of a section otherwise loses what it is about).
    Over-long sections are sub-split by size, keeping the same breadcrumb.
    """
    sections = MarkdownHeaderTextSplitter(_HEADERS, strip_headers=True).split_text(text)
    sub = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=64)
    chunks: list[str] = []
    for sec in sections:
        crumb = " > ".join(sec.metadata[k] for _, k in _HEADERS if k in sec.metadata)
        for piece in sub.split_text(sec.page_content):
            chunks.append(f"{crumb}\n{piece}" if crumb else piece)
    return chunks


def ingest() -> None:
    print("Loading documents...")
    docs = load_documents()

    print("Chunking...")
    all_chunks, all_metadatas, all_ids = [], [], []
    for doc in docs:
        chunks = chunk_markdown(doc["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({"source": doc["source"]})
            all_ids.append(f"{doc['source']}_{i}")
    print(f"  {len(all_chunks)} chunks from {len(docs)} documents")

    print("Embedding (first run downloads ~90MB model)...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(all_chunks, show_progress_bar=True).tolist()

    print("Storing in ChromaDB...")
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)
    collection.add(
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas,
        ids=all_ids,
    )
    print(f"Done. {len(all_chunks)} chunks stored at: {CHROMA_PATH}")


if __name__ == "__main__":
    ingest()
