from functools import lru_cache
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import chromadb

CHROMA_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "support_docs"
# Multilingual model: supports Traditional Chinese, English, and 50+ other languages
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

try:
    import jieba
    def _tokenize(text: str) -> list[str]:
        return list(jieba.cut(text.lower()))
except ImportError:
    # Fallback: whitespace tokenization (still works for English-only docs)
    def _tokenize(text: str) -> list[str]:  # type: ignore[misc]
        return text.lower().split()


def _rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda x: scores[x], reverse=True)


class HybridRetriever:
    """Combines BM25 keyword search and semantic vector search via RRF fusion.

    - Embedding model: paraphrase-multilingual-MiniLM-L12-v2 (Traditional Chinese + English)
    - BM25 tokenizer: jieba (Chinese word segmentation) with English whitespace fallback
    - Results cached by (query, top_k) to avoid redundant embeddings within a session
    """

    def __init__(self) -> None:
        if not CHROMA_PATH.exists():
            raise RuntimeError(
                "ChromaDB not found. Run first:\n"
                "  python -m project1_support_bot.rag.ingest"
            )
        self._model = SentenceTransformer(EMBED_MODEL)
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        self._collection = client.get_collection(COLLECTION_NAME)

        result = self._collection.get(include=["documents", "metadatas"])
        self._all_ids: list[str] = result["ids"]
        self._all_docs: list[str] = result["documents"]
        self._all_meta: list[dict] = result["metadatas"]

        tokenized = [_tokenize(doc) for doc in self._all_docs]
        self._bm25 = BM25Okapi(tokenized)

    @lru_cache(maxsize=256)
    def retrieve(self, query: str, top_k: int = 5) -> tuple[dict, ...]:
        """Cached retrieval — repeated identical queries within a session are free."""
        n = min(10, len(self._all_ids))

        # Semantic search
        q_emb = self._model.encode([query]).tolist()
        sem = self._collection.query(
            query_embeddings=q_emb,
            n_results=n,
            include=["documents", "metadatas"],
        )
        sem_ids: list[str] = sem["ids"][0]

        # BM25 search with jieba tokenization
        scores = self._bm25.get_scores(_tokenize(query))
        bm25_ids = [
            self._all_ids[i]
            for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        ]

        # RRF fusion → top_k
        fused = _rrf([sem_ids, bm25_ids])[:top_k]

        id_to_item = {
            self._all_ids[i]: {"text": self._all_docs[i], "source": self._all_meta[i]["source"]}
            for i in range(len(self._all_ids))
        }
        # Return as tuple of dicts so it's hashable for lru_cache
        return tuple(id_to_item[id_] for id_ in fused if id_ in id_to_item)

    def retrieve_list(self, query: str, top_k: int = 5) -> list[dict]:
        """Convenience wrapper returning a plain list."""
        return list(self.retrieve(query, top_k))
