"""
chunking.py
============
Estratégias de chunking usadas em pipelines RAG.

Conceitos implementados (Semana 3 - Building & Evaluating Advanced RAG):
  1. Fixed-size chunking      -> baseline simples, rápido e barato.
  2. Sentence-window chunking -> indexa frases individuais, mas recupera
                                  uma janela de contexto ao redor delas.
                                  Melhora precisão de recuperação sem
                                  perder contexto na geração da resposta.
  3. Auto-merging (hierárquico) -> organiza o texto em uma árvore
                                  (documento -> parágrafo -> frase).
                                  Se muitos "filhos" de um mesmo "pai"
                                  forem recuperados, o pai (chunk maior)
                                  substitui os filhos, dando mais
                                  contexto de uma vez só.
"""

import re
import uuid
from dataclasses import dataclass, field


@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str
    metadata: dict = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    """Split simples de sentenças em português (heurística, sem libs externas)."""
    text = re.sub(r"\s+", " ", text).strip()
    # separa em pontuação final seguida de espaço + maiúscula/número, preservando abreviações comuns
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9])", text)
    return [p.strip() for p in parts if p.strip()]


def split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    return paras


# ---------------------------------------------------------------------------
# 1. Fixed-size chunking
# ---------------------------------------------------------------------------
def fixed_size_chunks(text: str, doc_id: str, chunk_size: int = 400, overlap: int = 60) -> list[Chunk]:
    """Chunking por número de caracteres, com sobreposição (overlap) para
    reduzir a chance de cortar uma ideia ao meio."""
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(id=str(uuid.uuid4())[:8], text=piece, doc_id=doc_id,
                                 metadata={"strategy": "fixed_size", "start": start, "end": end}))
        start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# 2. Sentence-window chunking
# ---------------------------------------------------------------------------
def sentence_window_chunks(text: str, doc_id: str, window: int = 2) -> list[Chunk]:
    """
    Cada chunk indexado é UMA frase (melhor granularidade para embeddings/BM25),
    mas guardamos nos metadados a "janela" de frases vizinhas (window antes e
    depois). Na hora de gerar a resposta, expandimos a frase encontrada pela
    janela, dando mais contexto ao LLM sem perder a precisão da recuperação.
    """
    sentences = split_sentences(text)
    chunks = []
    for i, sent in enumerate(sentences):
        lo = max(0, i - window)
        hi = min(len(sentences), i + window + 1)
        window_text = " ".join(sentences[lo:hi])
        chunks.append(Chunk(
            id=str(uuid.uuid4())[:8],
            text=sent,
            doc_id=doc_id,
            metadata={"strategy": "sentence_window", "window_text": window_text, "sentence_idx": i}
        ))
    return chunks


# ---------------------------------------------------------------------------
# 3. Auto-merging (hierarchical) chunking
# ---------------------------------------------------------------------------
@dataclass
class HierNode:
    id: str
    text: str
    level: str          # "doc" | "paragraph" | "sentence"
    doc_id: str
    parent_id: str | None
    children_ids: list = field(default_factory=list)


def build_hierarchy(text: str, doc_id: str) -> dict[str, HierNode]:
    """Constrói uma árvore documento -> parágrafos -> frases.
    Retorna um dicionário {node_id: HierNode} representando toda a árvore."""
    nodes: dict[str, HierNode] = {}

    doc_node_id = f"{doc_id}::doc"
    nodes[doc_node_id] = HierNode(id=doc_node_id, text=text, level="doc",
                                   doc_id=doc_id, parent_id=None)

    for p_idx, para in enumerate(split_paragraphs(text)):
        para_id = f"{doc_id}::p{p_idx}"
        nodes[para_id] = HierNode(id=para_id, text=para, level="paragraph",
                                   doc_id=doc_id, parent_id=doc_node_id)
        nodes[doc_node_id].children_ids.append(para_id)

        for s_idx, sent in enumerate(split_sentences(para)):
            sent_id = f"{doc_id}::p{p_idx}::s{s_idx}"
            nodes[sent_id] = HierNode(id=sent_id, text=sent, level="sentence",
                                       doc_id=doc_id, parent_id=para_id)
            nodes[para_id].children_ids.append(sent_id)

    return nodes


def leaf_chunks_from_hierarchy(nodes: dict[str, HierNode]) -> list[Chunk]:
    """As folhas (frases) são o que vai para o índice de recuperação."""
    return [
        Chunk(id=n.id, text=n.text, doc_id=n.doc_id, metadata={"strategy": "auto_merging", "level": n.level})
        for n in nodes.values() if n.level == "sentence"
    ]


def auto_merge(retrieved_ids: list[str], nodes: dict[str, HierNode], merge_threshold: float = 0.5) -> list[str]:
    """
    Estratégia de auto-merging: se uma fração >= merge_threshold das frases-filhas
    de um mesmo parágrafo (pai) foram recuperadas, substitui todas elas pelo
    texto do parágrafo inteiro. Isso reduz fragmentação e dá mais contexto
    coeso ao LLM, evitando enviar 4 frases soltas quando o parágrafo todo
    seria mais útil e mais barato (menos chunks redundantes).
    """
    retrieved = set(retrieved_ids)
    result = set(retrieved_ids)
    parents_seen = set()

    for rid in retrieved_ids:
        node = nodes.get(rid)
        if not node or not node.parent_id:
            continue
        parent_id = node.parent_id
        if parent_id in parents_seen:
            continue
        parents_seen.add(parent_id)

        parent = nodes[parent_id]
        children = parent.children_ids
        if not children:
            continue
        retrieved_children = [c for c in children if c in retrieved]
        ratio = len(retrieved_children) / len(children)

        if ratio >= merge_threshold:
            # substitui os filhos recuperados pelo pai
            for c in retrieved_children:
                result.discard(c)
            result.add(parent_id)

    return list(result)