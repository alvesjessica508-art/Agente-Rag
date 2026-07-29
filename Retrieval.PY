"""
retrieval.py
============
Implementa os componentes centrais de recuperação estudados na trilha
"Building and Evaluating Advanced RAG":

  - BM25Retriever    -> busca lexical (palavras-chave), ótima para
                         termos exatos (nomes de API, códigos, siglas).
  - DenseRetriever   -> busca semântica via embeddings, boa para
                         parafraseamento e sinônimos.
  - HybridRetriever  -> combina os dois rankings via Reciprocal Rank
                         Fusion (RRF), técnica robusta que não exige
                         normalizar as escalas de score diferentes.
  - Reranker         -> segundo estágio, mais caro e mais preciso, que
                         reordena o top-k candidato usando um sinal de
                         relevância mais refinado (aqui: overlap lexical
                         ponderado + similaridade densa combinados).
                         Em produção seria um cross-encoder (ex. Cohere
                         Rerank, bge-reranker).
"""

from dataclasses import dataclass
import numpy as np
from rank_bm25 import BM25Okapi

from chunking import Chunk
from embeddings import LocalDenseEncoder


def _tokenize(text: str) -> list[str]:
    return text.lower().replace(",", " ").replace(".", " ").split()


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    source: str  # "bm25" | "dense" | "hybrid" | "reranked"


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.tokenized = [_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        scores = self.bm25.get_scores(_tokenize(query))
        order = np.argsort(scores)[::-1][:top_k]
        return [ScoredChunk(self.chunks[i], float(scores[i]), "bm25") for i in order if scores[i] > 0]


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], encoder: LocalDenseEncoder):
        self.chunks = chunks
        self.encoder = encoder
        self.matrix = encoder.encode([c.text for c in chunks])

    def search(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        q_vec = self.encoder.encode([query])[0]
        sims = self.matrix @ q_vec
        order = np.argsort(sims)[::-1][:top_k]
        return [ScoredChunk(self.chunks[i], float(sims[i]), "dense") for i in order]


class HybridRetriever:
    """Combina BM25 + dense via Reciprocal Rank Fusion (RRF).
    RRF: score(d) = soma( 1 / (k_rrf + rank_i(d)) ) em cada lista de ranking.
    Vantagem: robusto mesmo quando as escalas de score de BM25 e cosseno
    são muito diferentes (não precisa normalizar)."""

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, k_rrf: int = 60):
        self.bm25 = bm25
        self.dense = dense
        self.k_rrf = k_rrf

    def search(self, query: str, top_k: int = 10, candidate_k: int = 20) -> list[ScoredChunk]:
        bm25_results = self.bm25.search(query, candidate_k)
        dense_results = self.dense.search(query, candidate_k)

        rrf_scores: dict[str, float] = {}
        chunk_map = {}
        for rank, sc in enumerate(bm25_results):
            rrf_scores[sc.chunk.id] = rrf_scores.get(sc.chunk.id, 0) + 1.0 / (self.k_rrf + rank + 1)
            chunk_map[sc.chunk.id] = sc.chunk
        for rank, sc in enumerate(dense_results):
            rrf_scores[sc.chunk.id] = rrf_scores.get(sc.chunk.id, 0) + 1.0 / (self.k_rrf + rank + 1)
            chunk_map[sc.chunk.id] = sc.chunk

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [ScoredChunk(chunk_map[cid], score, "hybrid") for cid, score in ranked]


class Reranker:
    """Segundo estágio de reranking. Em produção usaria um cross-encoder
    (o modelo lê query+documento juntos, muito mais preciso porém mais
    caro/lento — por isso só roda sobre um conjunto pequeno de candidatos
    já pré-filtrado pelo retriever, nunca sobre a base inteira)."""

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int = 5) -> list[ScoredChunk]:
        q_tokens = set(_tokenize(query))
        rescored = []
        for sc in candidates:
            c_tokens = set(_tokenize(sc.chunk.text))
            overlap = len(q_tokens & c_tokens) / (len(q_tokens) + 1e-6)
            # combina overlap lexical direto (sinal de precisão) com o score original do retriever
            final_score = 0.6 * overlap + 0.4 * sc.score
            rescored.append(ScoredChunk(sc.chunk, final_score, "reranked"))
        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored[:top_k]