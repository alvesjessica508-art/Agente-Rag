# Agente RAG Avançado — Semana 3 (Bootcamp Triggo AI)

Protótipo funcional de um agente RAG (Retrieval-Augmented Generation) que
implementa os conceitos das trilhas **Building and Evaluating Advanced RAG**
e (parcialmente, na seção de próximos passos) **Knowledge Graphs for RAG**.

Objetivo da semana coberto por este código: projetar uma arquitetura RAG
mais robusta, implementar estratégias avançadas de recuperação de contexto,
melhorar a qualidade das respostas e avaliar tudo isso de forma sistemática.

## Como rodar

```bash
pip install -r requirements.txt
python3 demo.py
```

O script `demo.py` roda 3 perguntas contra 3 arquiteturas diferentes
(fixed-size, sentence-window, auto-merging), imprime os chunks recuperados,
a resposta gerada, as métricas da RAG Triad e uma tabela comparativa final
de custo x qualidade x performance.

## Estrutura do projeto

```
rag_agent/
├── corpus/                  # base de conhecimento de exemplo (docs corporativos fictícios)
├── chunking.py               # fixed-size, sentence-window e auto-merging (hierárquico)
├── embeddings.py              # encoder denso local (TF-IDF + SVD), simula um modelo de embeddings
├── retrieval.py                # BM25, dense retrieval, hybrid search (RRF) e reranking
├── evaluation.py                # RAG Triad: context relevance, groundedness, answer relevance
├── agent.py                      # RAGAgent — orquestra ingest -> retrieve -> generate -> evaluate
├── demo.py                        # script de demonstração comparativa
└── requirements.txt
```

## Mapeamento com o conteúdo da trilha

| Conceito do curso              | Onde está implementado                                   |
|---------------------------------|------------------------------------------------------------|
| Chunking                        | `chunking.py` — 3 estratégias                              |
| Embeddings                      | `embeddings.py`                                             |
| Hybrid Search                   | `retrieval.py :: HybridRetriever` (fusão BM25 + dense via RRF) |
| Reranking                       | `retrieval.py :: Reranker`                                  |
| Grounding                       | `agent.py :: generate_answer` (resposta construída a partir do contexto recuperado) |
| Sentence-Window Retrieval       | `chunking.py :: sentence_window_chunks` + `agent.py :: _expand_context` |
| Auto-Merging Retrieval          | `chunking.py :: build_hierarchy / auto_merge`               |
| RAG Triad (avaliação)           | `evaluation.py :: evaluate_rag_triad`                        |

## Decisões de design (e por quê)

- **Sem dependência de API externa de embeddings/LLM**: o ambiente de
  execução deste protótipo não tem acesso a `huggingface.co` nem a APIs de
  LLM de terceiros. Por isso o "modelo de embeddings" é um encoder local
  (TF-IDF + SVD/LSA) e a "geração" é extrativa (monta a resposta a partir
  do contexto recuperado). **A arquitetura de retrieval, reranking e
  avaliação é idêntica à que seria usada em produção** — só a etapa final
  de geração trocaria uma função local por uma chamada a um LLM real (ex.:
  API da Anthropic), passando o mesmo `context_texts` como grounding.
- **RAG Triad heurística**: em produção, essas 3 métricas normalmente usam
  um LLM como juiz. Aqui usamos similaridade lexical/semântica como proxy,
  suficiente para demonstrar o que cada métrica captura e como ela reage a
  diferentes arquiteturas de chunking.
- **RRF (Reciprocal Rank Fusion)** foi escolhido para combinar BM25 +
  busca densa por ser robusto a escalas de score muito diferentes entre os
  dois métodos, sem precisar normalizar manualmente.

## Trade-offs (qualidade x custo x performance)

Rodando `demo.py`, a tabela final mostra que:

- **fixed-size** é o mais barato para indexar (menos chunks), mas tende a
  fragmentar ideias no meio da frase, prejudicando context relevance.
- **sentence-window** aumenta o número de chunks indexados (mais custo de
  armazenamento/indexação), mas melhora a precisão da recuperação por
  operar em granularidade de frase, expandindo o contexto só na hora de
  gerar a resposta.
- **auto-merging** equilibra bem quando a pergunta exige o parágrafo
  inteiro (processos, passo-a-passo), ao custo de manter uma árvore
  hierárquica em memória/índice.

Não há vencedor universal: a escolha depende do tipo de pergunta do
usuário, do orçamento de latência/custo por consulta, e de quanto contexto
o LLM final precisa para responder com segurança — exatamente o trade-off
apontado na "dica importante" do conteúdo da semana.

## Próximos passos (trilha Knowledge Graphs for RAG)

Para evoluir este agente com a segunda trilha da semana, o próximo passo
natural seria adicionar um `graph_retrieval.py` que:
1. Extrai entidades e relações dos documentos (ex.: `Fornecedor -> assina -> DPA`,
   `Squad -> responsável_por -> Serviço`) e as carrega em um grafo
   (Neo4j + Cypher).
2. Para perguntas multi-hop (ex.: "quais serviços críticos exigem
   aprovação de Tech Lead e quem é o Tech Lead do squad de Pagamentos?"),
   complementa a busca vetorial com uma travessia de grafo (GraphRAG),
   já que esse tipo de pergunta é difícil de responder só com similaridade
   de embeddings.
