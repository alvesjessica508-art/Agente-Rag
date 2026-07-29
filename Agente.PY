"""
agent.py
========
Agente RAG avançado que orquestra todo o pipeline estudado na Semana 3:

    ingest -> chunking (fixed / sentence-window / auto-merging)
           -> indexação (BM25 + embeddings densos)
    query  -> hybrid search (RRF)
           -> reranking
           -> expansão de contexto (sentence-window ou auto-merging)
           -> geração da resposta (grounded na fonte recuperada)
           -> avaliação (RAG Triad: context relevance, groundedness, answer relevance)

Nota sobre a geração: este protótipo roda 100% offline/local (sem chamadas
a APIs de LLM), então a etapa de "generate_answer" usa síntese extrativa
(monta a resposta a partir dos trechos mais relevantes, com um pequeno
template). Em produção, essa função chamaria um LLM (ex.: API da
Anthropic) passando o contexto recuperado como grounding — a arquitetura
de retrieval/reranking/avaliação permanece exatamente a mesma.
"""

import os
import glob

from chunking import (
    fixed_size_chunks, sentence_window_chunks,
    build_hierarchy, leaf_chunks_from_hierarchy, auto_merge, HierNode
)
from embeddings import LocalDenseEncoder
from retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Reranker, ScoredChunk
from evaluation import evaluate_rag_triad, TriadScore


class RAGAgent:
    def __init__(self, strategy: str = "sentence_window"):
        """
        strategy: "fixed" | "sentence_window" | "auto_merging"
        Define qual técnica de chunking/recuperação avançada será usada.
        """
        assert strategy in ("fixed", "sentence_window", "auto_merging")
        self.strategy = strategy

        self.chunks = []
        self.hier_nodes: dict[str, HierNode] = {}
        self.encoder = LocalDenseEncoder(n_components=64)
        self.bm25 = None
        self.dense = None
        self.hybrid = None
        self.reranker = Reranker()
        self._indexed = False

    # ------------------------------------------------------------------
    # INGESTÃO
    # ------------------------------------------------------------------
    def ingest_folder(self, folder: str):
        paths = sorted(glob.glob(os.path.join(folder, "*.txt")))
        for path in paths:
            doc_id = os.path.splitext(os.path.basename(path))[0]
            with open(path, encoding="utf-8") as f:
                text = f.read()
            self._ingest_document(text, doc_id)
        self._build_index()

    def _ingest_document(self, text: str, doc_id: str):
        if self.strategy == "fixed":
            self.chunks.extend(fixed_size_chunks(text, doc_id))
        elif self.strategy == "sentence_window":
            self.chunks.extend(sentence_window_chunks(text, doc_id, window=2))
        elif self.strategy == "auto_merging":
            nodes = build_hierarchy(text, doc_id)
            self.hier_nodes.update(nodes)
            self.chunks.extend(leaf_chunks_from_hierarchy(nodes))

    def _build_index(self):
        texts = [c.text for c in self.chunks]
        self.encoder.fit(texts)
        self.bm25 = BM25Retriever(self.chunks)
        self.dense = DenseRetriever(self.chunks, self.encoder)
        self.hybrid = HybridRetriever(self.bm25, self.dense)
        self._indexed = True

    # ------------------------------------------------------------------
    # RECUPERAÇÃO + EXPANSÃO DE CONTEXTO
    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 5, candidate_k: int = 15) -> list[ScoredChunk]:
        if not self._indexed:
            raise RuntimeError("Chame ingest_folder() antes de consultar o agente.")

        candidates = self.hybrid.search(query, top_k=candidate_k, candidate_k=candidate_k)
        reranked = self.reranker.rerank(query, candidates, top_k=top_k)
        return reranked

    def _expand_context(self, scored_chunks: list[ScoredChunk]) -> list[str]:
        """Aplica a técnica avançada escolhida para dar mais contexto ao LLM
        na hora de gerar a resposta, sem perder a precisão da recuperação."""
        if self.strategy == "sentence_window":
            texts = []
            for sc in scored_chunks:
                texts.append(sc.chunk.metadata.get("window_text", sc.chunk.text))
            return texts

        if self.strategy == "auto_merging":
            ids = [sc.chunk.id for sc in scored_chunks]
            # guarda o rank original (posição no ranking, já ordenado por relevância)
            original_rank = {cid: rank for rank, cid in enumerate(ids)}
            merged_ids = auto_merge(ids, self.hier_nodes, merge_threshold=0.5)

            def best_rank(node_id: str) -> int:
                # se o nó é um pai que substituiu filhos, usa o melhor (menor) rank
                # entre os filhos originais recuperados; se é um nó original, usa o próprio rank
                if node_id in original_rank:
                    return original_rank[node_id]
                node = self.hier_nodes.get(node_id)
                child_ranks = [original_rank[c] for c in getattr(node, "children_ids", []) if c in original_rank]
                return min(child_ranks) if child_ranks else len(ids)

            merged_ids.sort(key=best_rank)
            return [self.hier_nodes[i].text for i in merged_ids if i in self.hier_nodes]

        # fixed-size: usa o próprio texto do chunk
        return [sc.chunk.text for sc in scored_chunks]

    # ------------------------------------------------------------------
    # GERAÇÃO (extrativa, offline) + AVALIAÇÃO
    # ------------------------------------------------------------------
    def generate_answer(self, query: str, context_texts: list[str]) -> str:
        if not context_texts:
            return "Não encontrei informação suficiente na base de conhecimento para responder a essa pergunta."
        top_context = context_texts[0]
        extra = " ".join(context_texts[1:3])
        answer = f"Com base na documentação interna: {top_context}"
        if extra.strip():
            answer += f" Contexto adicional relevante: {extra}"
        return answer

    def ask(self, query: str, top_k: int = 5, verbose: bool = False) -> dict:
        scored = self.retrieve(query, top_k=top_k)
        context_texts = self._expand_context(scored)
        answer = self.generate_answer(query, context_texts)
        triad = evaluate_rag_triad(query, context_texts, answer, self.encoder)

        result = {
            "query": query,
            "strategy": self.strategy,
            "retrieved_chunks": [(sc.chunk.doc_id, round(sc.score, 3), sc.chunk.text[:120]) for sc in scored],
            "context_used": context_texts,
            "answer": answer,
            "triad": triad,
        }
        if verbose:
            self._print_result(result)
        return result

    @staticmethod
    def _print_result(result: dict):
        print(f"\n{'='*80}\nPERGUNTA: {result['query']}   [estratégia: {result['strategy']}]\n{'='*80}")
        print("\n-- Chunks recuperados (pós hybrid search + rerank) --")
        for doc_id, score, snippet in result["retrieved_chunks"]:
            print(f"  [{doc_id}] score={score:.3f} :: {snippet}...")
        print(f"\n-- Resposta gerada --\n{result['answer']}")
        print(f"\n-- RAG Triad --\n{result['triad']}")