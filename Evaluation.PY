"""
evaluation.py
=============
Implementa a "RAG Triad" (conceito central do curso Building & Evaluating
Advanced RAG, popularizado pela TruLens):

  1. Context Relevance  -> os trechos recuperados são relevantes para a pergunta?
  2. Groundedness        -> a resposta gerada está de fato apoiada nos trechos
                            recuperados (não é alucinação)?
  3. Answer Relevance    -> a resposta gerada realmente responde à pergunta feita?

Em produção, essas três métricas normalmente são calculadas por um LLM-juiz
(ex.: pedindo pra um modelo dar nota 0-1 para cada dimensão). Aqui, para manter
o protótipo 100% local e sem dependência de API externa, usamos uma
aproximação heurística baseada em similaridade lexical/semântica — o que já
é suficiente para ilustrar o conceito e o tipo de sinal que cada métrica captura.
"""

from dataclasses import dataclass
import numpy as np

from embeddings import LocalDenseEncoder


def _tokenize(text: str) -> set:
    return set(text.lower().replace(",", " ").replace(".", " ").split())


@dataclass
class TriadScore:
    context_relevance: float
    groundedness: float
    answer_relevance: float

    @property
    def average(self) -> float:
        return round((self.context_relevance + self.groundedness + self.answer_relevance) / 3, 3)

    def __str__(self):
        return (f"Context Relevance: {self.context_relevance:.2f} | "
                f"Groundedness: {self.groundedness:.2f} | "
                f"Answer Relevance: {self.answer_relevance:.2f} | "
                f"Média: {self.average:.2f}")


def _lexical_overlap(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def evaluate_rag_triad(query: str, retrieved_texts: list[str], answer: str,
                        encoder: LocalDenseEncoder) -> TriadScore:
    combined_context = " ".join(retrieved_texts) if retrieved_texts else ""

    # 1. Context relevance: quão relevante é, em média, cada chunk recuperado para a query
    if retrieved_texts:
        vecs = encoder.encode([query] + retrieved_texts)
        q_vec, ctx_vecs = vecs[0], vecs[1:]
        sims = ctx_vecs @ q_vec
        context_relevance = float(np.clip(np.mean(sims), 0, 1))
    else:
        context_relevance = 0.0

    # 2. Groundedness: a resposta é apoiada pelo contexto recuperado? (overlap lexical + semântico)
    if combined_context and answer:
        lex = _lexical_overlap(answer, combined_context)
        vecs2 = encoder.encode([answer, combined_context])
        sem = float(np.clip(vecs2[0] @ vecs2[1], 0, 1))
        groundedness = float(np.clip(0.5 * lex * 3 + 0.5 * sem, 0, 1))  # lex*3: overlap costuma ser baixo em termos absolutos
    else:
        groundedness = 0.0

    # 3. Answer relevance: a resposta responde à pergunta original?
    if answer:
        vecs3 = encoder.encode([query, answer])
        answer_relevance = float(np.clip(vecs3[0] @ vecs3[1], 0, 1))
    else:
        answer_relevance = 0.0

    return TriadScore(
        context_relevance=round(context_relevance, 3),
        groundedness=round(groundedness, 3),
        answer_relevance=round(answer_relevance, 3),
    )