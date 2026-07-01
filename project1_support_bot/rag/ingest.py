"""
Run once to build the ChromaDB vector store from the data/ documents.
Usage:  python -m project1_support_bot.rag.ingest
        (from the repo root)
"""

from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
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


def ingest() -> None:
    print("Loading documents...")
    docs = load_documents()

    print("Chunking...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
    all_chunks, all_metadatas, all_ids = [], [], []
    for doc in docs:
        chunks = splitter.split_text(doc["content"])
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
