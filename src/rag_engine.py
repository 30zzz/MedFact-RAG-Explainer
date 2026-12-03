"""Source-grounded retrieval, refusal, and optional OpenAI response generation."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from .ingest import DOCS_PATH, INDEX_PATH, MODEL_NAME, build_index
from .prompts import SYSTEM_PROMPT, make_user_prompt

REFUSAL = "目前官方資料庫無足夠相符的資料，建議諮詢醫療專業人員；如有緊急或嚴重症狀，請儘速就醫。"


class RAGEngine:
    def __init__(self, threshold: float | None = None, top_k: int = 3):
        self.threshold = threshold if threshold is not None else float(
            os.getenv("RAG_MIN_SIMILARITY", "0.45")
        )
        self.top_k = top_k
        self.model = SentenceTransformer(MODEL_NAME)
        if INDEX_PATH.exists() and DOCS_PATH.exists():
            self.index = faiss.read_index(str(INDEX_PATH))
            self.documents = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
            if self.index.ntotal != len(self.documents):
                self.index, self.documents = build_index(self.model)
        else:
            self.index, self.documents = build_index(self.model)

    def retrieve(self, question: str) -> list[dict]:
        query_vector = self.model.encode(
            [f"query: {question}"],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores, positions = self.index.search(query_vector, min(self.top_k, len(self.documents)))
        matches = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            match = dict(self.documents[int(position)])
            match["similarity"] = float(score)
            matches.append(match)
        return matches

    def answer(self, question: str) -> dict:
        matches = self.retrieve(question)
        if not matches or matches[0]["similarity"] < self.threshold:
            return {"answer": REFUSAL, "matches": matches, "refused": True, "mode": "refusal"}

        supporting_sources = [item for item in matches if item["similarity"] >= self.threshold]
        generated = self._openai_answer(question, supporting_sources)
        if generated:
            answer, mode = generated, "openai"
        else:
            answer = f"依國民健康署〈{matches[0]['title']}〉資料：{matches[0]['official_fact']}"
            mode = "official-extract"
        return {"answer": answer, "matches": matches, "refused": False, "mode": mode}

    @staticmethod
    def _openai_answer(question: str, evidence: list[dict]) -> str | None:
        api_key = os.getenv("OPENAI_API_KEY")
        model = os.getenv("OPENAI_MODEL")
        try:
            import streamlit as st

            api_key = api_key or st.secrets.get("OPENAI_API_KEY")
            model = model or st.secrets.get("OPENAI_MODEL")
        except (ImportError, FileNotFoundError, KeyError):
            pass
        model = model or "gpt-4o-mini"
        if not api_key:
            return None
        payload = {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_prompt(question, evidence)},
            ],
        }
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError):
            return None
