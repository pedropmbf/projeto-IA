"""Demonstracao AO VIVO para a apresentacao -- mostra o pipeline acontecendo.

Roda, em sequencia e com saida passo a passo no terminal:
  1. carregamento dos dados (treino/teste);
  2. avaliacao do sistema fuzzy EXPERT (sem otimizacao);
  3. uma execucao do AG, imprimindo a AUC subir GERACAO A GERACAO;
  4. uma execucao do PSO, imprimindo a AUC subir ITERACAO A ITERACAO;
  5. comparacao final (ganho do otimizado sobre o expert).

Usa 1 semente e parametros enxutos (pop=20, ger=20) para ser rapido e visual na
apresentacao. Para o experimento COMPLETO (5 sementes + graficos + CSVs), rode:
    python -m experimentos.exp_parte2_otimizacao

Execucao:  python -m experimentos.demo_ao_vivo
"""
import time

from data.gerar_dados import carregar_dados
from src.evolutivo.aptidao import FuncaoAptidao
from src.evolutivo.ag import algoritmo_genetico
from src.evolutivo.pso import pso
from src.evolutivo.codificacao import construir_sistema, vetor_expert
from src.metricas import auc

SEED = 1
POP = 20
GER = 20


def _linha():
    print("-" * 70)


def main():
    print("=" * 70)
    print("DEMONSTRACAO AO VIVO - Otimizacao Fuzzy-Evolutiva de risco de credito")
    print("=" * 70)

    print("\n[1] Carregando dados rotulados (reprodutiveis por seed)...")
    X_tr, y_tr, X_te, y_te = carregar_dados()
    print(f"    treino = {len(y_tr)} amostras | teste = {len(y_te)} amostras")
    print(f"    inadimplencia: treino = {y_tr.mean():.1%} | teste = {y_te.mean():.1%}")

    apt = FuncaoAptidao(X_tr, y_tr)

    print("\n[2] Sistema fuzzy EXPERT (sem otimizacao) -- ponto de partida:")
    g_exp = vetor_expert()
    auc_exp_tr = auc(y_tr, construir_sistema(g_exp).inferir_lote(X_tr))
    auc_exp_te = auc(y_te, construir_sistema(g_exp).inferir_lote(X_te))
    print(f"    AUC treino = {auc_exp_tr:.4f} | AUC teste = {auc_exp_te:.4f}")

    _linha()
    print(f"[3] ALGORITMO GENETICO  (seed={SEED}, pop={POP}, geracoes={GER})")
    print("    Acompanhe a AUC do melhor individuo subir a cada geracao:")
    apt.reset_contador()
    t0 = time.time()
    rag = algoritmo_genetico(apt, tamanho_pop=POP, n_geracoes=GER, seed=SEED, verbose=True)
    auc_ag_te = auc(y_te, construir_sistema(rag["melhor_genoma"]).inferir_lote(X_te))
    print(f"    => AG: AUC treino={rag['melhor_aptidao']:.4f} | teste={auc_ag_te:.4f} "
          f"| {apt.n_avaliacoes} avaliacoes | {time.time() - t0:.1f}s")

    _linha()
    print(f"[4] PSO  (seed={SEED}, particulas={POP}, iteracoes={GER})")
    print("    Acompanhe a AUC do melhor global (gbest) subir a cada iteracao:")
    apt.reset_contador()
    t0 = time.time()
    rpso = pso(apt, n_particulas=POP, n_iteracoes=GER, seed=SEED, verbose=True)
    auc_pso_te = auc(y_te, construir_sistema(rpso["melhor_genoma"]).inferir_lote(X_te))
    print(f"    => PSO: AUC treino={rpso['melhor_aptidao']:.4f} | teste={auc_pso_te:.4f} "
          f"| {apt.n_avaliacoes} avaliacoes | {time.time() - t0:.1f}s")

    _linha()
    print("[5] RESUMO -- AUC no conjunto de TESTE:")
    print(f"    Fuzzy Expert (sem otim.) : {auc_exp_te:.4f}")
    print(f"    AG  (otimizado)          : {auc_ag_te:.4f}  "
          f"({(auc_ag_te - auc_exp_te) / auc_exp_te * 100:+.1f}% vs expert)")
    print(f"    PSO (otimizado)          : {auc_pso_te:.4f}  "
          f"({(auc_pso_te - auc_exp_te) / auc_exp_te * 100:+.1f}% vs expert)")
    print("=" * 70)
    print("Observacao: demo rapida (1 semente). Resultados oficiais (media de 5 "
          "sementes) em exp_parte2_otimizacao.")


if __name__ == "__main__":
    main()
