"""Build a FAISS index from the reviewed, source-linked JSON knowledge base."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw_rumors.json"
STORE_PATH = ROOT / "data" / "vector_store"
INDEX_PATH = STORE_PATH / "index.faiss"
DOCS_PATH = STORE_PATH / "documents.json"
MODEL_NAME = "intfloat/multilingual-e5-small"


def load_documents() -> list[dict]:
    with DATA_PATH.open("r", encoding="utf-8") as file:
        documents = json.load(file)
    required = {"id", "title", "rumor_claim", "official_fact", "source_url", "publish_date"}
    for position, document in enumerate(documents):
        missing = required - document.keys()
        if missing:
            raise ValueError(f"資料第 {position + 1} 筆缺少欄位：{', '.join(sorted(missing))}")
    return documents


def build_index(model: SentenceTransformer | None = None) -> tuple[faiss.Index, list[dict]]:
    documents = load_documents()
    STORE_PATH.mkdir(parents=True, exist_ok=True)
    model = model or SentenceTransformer(MODEL_NAME)
    passages = [
        f"passage: 傳言：{doc['rumor_claim']} 官方說明：{doc['official_fact']}"
        for doc in documents
    ]
    vectors = model.encode(
        passages,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(INDEX_PATH))
    DOCS_PATH.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    return index, documents


if __name__ == "__main__":
    index, documents = build_index()
    print(f"已建立 FAISS 索引：{len(documents)} 筆資料，維度 {index.d}")
