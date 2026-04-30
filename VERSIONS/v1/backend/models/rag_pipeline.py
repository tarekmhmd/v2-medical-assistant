"""
RAG Pipeline - Pure Retrieval Module
======================================
FAISS-based document retrieval only.
No LLM components. No tokenizer. No generation.

This module ONLY handles:
- Loading FAISS index
- Loading text chunks
- Retrieving relevant documents for queries

LLM generation is handled by chatbot.py independently.
"""

import os
import json
import pickle
import logging
from typing import List, Dict
from dataclasses import dataclass

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VECTOR_DB_DIR = os.path.join(PROJECT_ROOT, 'data', 'vector_db')
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RETRIEVAL_TOP_K = 3
DEVICE = "cuda" if __import__('torch').cuda.is_available() else "cpu"


@dataclass
class RetrievalResult:
    text: str
    score: float
    source: str = "vector_db"
    is_relevant: bool = True


class RagRetriever:
    """Pure retrieval module. No LLM. No tokenizer."""

    def __init__(self, vector_db_path: str = VECTOR_DB_DIR):
        self.vector_db_path = vector_db_path
        self.embedding_model = None
        self.faiss_index = None
        self.texts = []
        self.rag_available = False
        self._load()

    def _load(self):
        faiss_path = os.path.join(self.vector_db_path, 'vectors.faiss')
        texts_path = os.path.join(self.vector_db_path, 'texts.pkl')

        logger.info("[VECTOR DB] Loading embedding model...")
        try:
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
        except Exception as e:
            logger.error(f"[VECTOR DB] Embedding model failed: {e}")
            return

        if not os.path.exists(faiss_path):
            logger.warning(f"[VECTOR DB] FAISS index not found: {faiss_path}")
            return
        try:
            self.faiss_index = faiss.read_index(faiss_path)
            logger.info(f"[VECTOR DB] FAISS index loaded: {self.faiss_index.ntotal} vectors")
        except Exception as e:
            logger.error(f"[VECTOR DB] FAISS load failed: {e}")
            return

        if not os.path.exists(texts_path):
            logger.warning(f"[VECTOR DB] texts.pkl not found: {texts_path}")
            return
        try:
            with open(texts_path, 'rb') as f:
                self.texts = pickle.load(f)
            logger.info(f"[VECTOR DB] texts loaded: {len(self.texts)} chunks")
            self.rag_available = True
        except Exception as e:
            logger.error(f"[VECTOR DB] texts load failed: {e}")

    def retrieve(self, query: str, top_k: int = RETRIEVAL_TOP_K) -> List[Dict]:
        if not self.rag_available:
            logger.debug("[VECTOR DB] RAG not available")
            return []
        try:
            emb = self.embedding_model.encode([query], show_progress_bar=False).astype('float32')
            dist, idx = self.faiss_index.search(emb, top_k)
            results = []
            positions = {}
            for pos, i in enumerate(idx[0]):
                positions[int(i)] = pos
            for i in idx[0]:
                idx_int = int(i)
                if 0 <= idx_int < len(self.texts):
                    entry = self.texts[idx_int]
                    text = entry.get('text', str(entry))
                    source = entry.get('source', entry.get('metadata', {}).get('source', ''))
                    results.append({'text': text, 'source': source, 'score': float(dist[0][positions[idx_int]])})
            return results
        except Exception as e:
            logger.error(f"[VECTOR DB] retrieve failed: {e}")
            return []

    def get_status(self) -> Dict:
        return {"available": self.rag_available, "vectors": self.faiss_index.ntotal if self.faiss_index else 0, "texts": len(self.texts)}