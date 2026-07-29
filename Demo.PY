"""
demo.py
=======
Demonstração end-to-end do agente RAG avançado.

Roda as mesmas perguntas contra três configurações de arquitetura
(fixed-size, sentence-window, auto-merging) e imprime, para cada uma:
  - os chunks recuperados pela busca híbrida (BM25 + dense) + reranking
  - a resposta gerada
  - as métricas da RAG Triad (context relevance, groundedness, answer relevance)
  - latência de indexação e de consulta

No final, imprime uma tabela-resumo comparando qualidade x custo x
performance entre as estratégias — o trade-off discutido no material
da semana.
"""

import time
import os
from agent import RAGAgent

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "corpus")

QUERIES = [
    "Qual o limite máximo de transferência PIX para pessoa jurídica?",
    "Quanto tempo o time de segurança tem para conter um incidente de vazamento de dados?",
    "Quantas aprovações de code review um PR precisa antes do merge?",
]

STRATEGIES = ["fixed", "sentence_window", "auto_merging"]


def run_strategy(strategy: str) -> dict:
    print(f"\n\n{'#'*80}\n# ESTRATÉGIA: {strategy.upper()}\n{'#'*80}")

    agent = RAGAgent(strategy=strategy)

    t0 = time.time()
    agent.ingest_folder(CORPUS_DIR)
    index_time = time.time() - t0

    triad_avgs = []
    query_times = []

    for q in QUERIES:
        t1 = time.time()
        result = agent.ask(q, top_k=4, verbose=True)
        query_times.append(time.time() - t1)
        triad_avgs.append(result["triad"].average)

    return {
        "strategy": strategy,
        "n_chunks": len(agent.chunks),
        "index_time_s": round(index_time, 4),
        "avg_query_time_s": round(sum(query_times) / len(query_times), 4),
        "avg_triad_score": round(sum(triad_avgs) / len(triad_avgs), 3),
    }


def main():
    summary = [run_strategy(s) for s in STRATEGIES]

    print(f"\n\n{'='*80}\nRESUMO COMPARATIVO — trade-offs entre qualidade, custo e performance\n{'='*80}")
    header = f"{'Estratégia':<18}{'#Chunks':<10}{'Idx(s)':<10}{'Query(s)':<12}{'Triad médio':<12}"
    print(header)
    print("-" * len(header))
    for row in summary:
        print(f"{row['strategy']:<18}{row['n_chunks']:<10}{row['index_time_s']:<10}"
              f"{row['avg_query_time_s']:<12}{row['avg_triad_score']:<12}")

    print("""
Leitura dos resultados:
  - fixed_size:       mais barato/simples de indexar, mas corta contexto
                       "no meio da frase", tende a ter groundedness/context
                       relevance menores.
  - sentence_window:  granularidade fina na recuperação (melhor precisão),
                       expande a janela só na hora de gerar a resposta.
                       Mais chunks => índice um pouco maior, mas ganho de
                       qualidade costuma compensar em bases de FAQ/manuais.
  - auto_merging:      melhor equilíbrio quando as perguntas exigem
                       contexto de parágrafo inteiro (ex.: passos de um
                       processo). Custo extra: manter a árvore hierárquica
                       em memória/índice.

Não existe estratégia vencedora universal — a escolha depende do tipo de
pergunta do usuário, do orçamento de latência/custo por consulta e de
quanto contexto o LLM final precisa para responder com segurança.
""")


if __name__ == "__main__":
    main()