"""PARTE 2 -- Otimizacao evolutiva dos parametros do sistema fuzzy.

Compara AG x PSO x Busca Aleatoria x Fuzzy Expert (sem otimizacao) x Regressao
Logistica, com 5 execucoes independentes (sementes distintas) -- exigencia da lauda
para metodos estocasticos.

Evidencias geradas:
  - parte2_execucoes.csv      : resultado de cada execucao (seed) por algoritmo.
  - parte2_resumo.csv         : melhor/media/desvio da AUC por algoritmo.
  - parte2_convergencia.png   : curva de convergencia (AUC treino x geracao).
  - parte2_boxplot_teste.png  : distribuicao da AUC de teste entre sementes.
  - parte2_barras.png         : comparacao da AUC de teste media (com baselines).
  - parte2_roc.png            : curva ROC (expert x melhor otimizado) no teste.
  - melhor_genoma.csv         : melhor cromossomo encontrado (usado pelo dashboard).

Execucao:  python -m experimentos.exp_parte2_otimizacao
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.gerar_dados import carregar_dados
from src.evolutivo.aptidao import FuncaoAptidao
from src.evolutivo.ag import algoritmo_genetico
from src.evolutivo.pso import pso
from src.evolutivo.baselines import (baseline_expert, baseline_regressao_logistica,
                                     busca_aleatoria)
from src.evolutivo.codificacao import DIM, construir_sistema, vetor_expert
from src.metricas import auc

DIR_SAIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
os.makedirs(DIR_SAIDA, exist_ok=True)

SEMENTES = [1, 2, 3, 4, 5]
TAM_POP = 30
N_GER = 30


def auc_teste(genoma, X_te, y_te):
    sis = construir_sistema(genoma)
    return auc(y_te, sis.inferir_lote(X_te))


def curva_roc(y, scores):
    y = np.asarray(y).astype(int)
    order = np.argsort(-np.asarray(scores, dtype=float))
    y_s = y[order]
    P, Ntot = int(y.sum()), len(y)
    N = Ntot - P
    tpr = np.concatenate([[0.0], np.cumsum(y_s) / max(P, 1)])
    fpr = np.concatenate([[0.0], np.cumsum(1 - y_s) / max(N, 1)])
    return fpr, tpr


def executar():
    X_tr, y_tr, X_te, y_te = carregar_dados()
    apt = FuncaoAptidao(X_tr, y_tr)

    # ---- baselines (nao estocasticos / referencia) ----
    exp = baseline_expert(apt)
    auc_exp_tr = exp["melhor_aptidao"]
    auc_exp_te = auc_teste(vetor_expert(), X_te, y_te)
    scores_rl = baseline_regressao_logistica(X_tr, y_tr, X_te)
    auc_rl_te = auc(y_te, scores_rl)
    print(f"Fuzzy Expert (sem otimizacao): treino={auc_exp_tr:.3f} teste={auc_exp_te:.3f}")
    print(f"Regressao Logistica (alternativa simples): teste={auc_rl_te:.3f}")

    resultados = {"AG": [], "PSO": [], "BuscaAleatoria": []}
    historicos = {"AG": [], "PSO": [], "BuscaAleatoria": []}
    linhas = []

    for seed in SEMENTES:
        # ----- AG -----
        apt.reset_contador()
        t0 = time.time()
        rag = algoritmo_genetico(apt, tamanho_pop=TAM_POP, n_geracoes=N_GER, seed=seed)
        evals_ag = apt.n_avaliacoes
        rag["tempo"] = time.time() - t0
        rag["evals"] = evals_ag
        rag["auc_teste"] = auc_teste(rag["melhor_genoma"], X_te, y_te)

        # ----- PSO -----
        apt.reset_contador()
        t0 = time.time()
        rpso = pso(apt, n_particulas=TAM_POP, n_iteracoes=N_GER, seed=seed)
        rpso["tempo"] = time.time() - t0
        rpso["evals"] = apt.n_avaliacoes
        rpso["auc_teste"] = auc_teste(rpso["melhor_genoma"], X_te, y_te)

        # ----- Busca aleatoria (mesmo orcamento do AG) -----
        apt.reset_contador()
        t0 = time.time()
        rba = busca_aleatoria(apt, n_avaliacoes=evals_ag, seed=seed)
        rba["tempo"] = time.time() - t0
        rba["evals"] = apt.n_avaliacoes
        rba["auc_teste"] = auc_teste(rba["melhor_genoma"], X_te, y_te)

        for r in (rag, rpso, rba):
            resultados[r["algoritmo"]].append(r)
            linhas.append({
                "algoritmo": r["algoritmo"], "seed": seed,
                "auc_treino": round(r["melhor_aptidao"], 4),
                "auc_teste": round(r["auc_teste"], 4),
                "avaliacoes": r["evals"], "tempo_s": round(r["tempo"], 2),
            })
        # historico de convergencia (AUC treino x geracao)
        historicos["AG"].append(rag["historico_melhor"])
        historicos["PSO"].append(rpso["historico_melhor"])
        # busca aleatoria: reamostra o best-so-far a cada 'geracao equivalente'
        h = rba["historico_melhor"]
        amostrado = [h[min((g + 1) * TAM_POP - 1, len(h) - 1)] for g in range(N_GER + 1)]
        historicos["BuscaAleatoria"].append(amostrado)
        print(f"seed {seed}: AG teste={rag['auc_teste']:.3f} | "
              f"PSO teste={rpso['auc_teste']:.3f} | BA teste={rba['auc_teste']:.3f}")

    return (X_tr, y_tr, X_te, y_te, apt, resultados, historicos, linhas,
            auc_exp_tr, auc_exp_te, auc_rl_te, scores_rl)


def salvar_tabelas(linhas, resultados, auc_exp_tr, auc_exp_te, auc_rl_te):
    df_exec = pd.DataFrame(linhas)
    df_exec.to_csv(os.path.join(DIR_SAIDA, "parte2_execucoes.csv"), index=False)

    resumo = []
    for alg, runs in resultados.items():
        tr = np.array([r["melhor_aptidao"] for r in runs])
        te = np.array([r["auc_teste"] for r in runs])
        resumo.append({
            "algoritmo": alg,
            "auc_treino_media": round(tr.mean(), 4),
            "auc_treino_desvio": round(tr.std(), 4),
            "auc_teste_media": round(te.mean(), 4),
            "auc_teste_desvio": round(te.std(), 4),
            "auc_teste_melhor": round(te.max(), 4),
            "avaliacoes": runs[0]["evals"],
            "tempo_medio_s": round(np.mean([r["tempo"] for r in runs]), 2),
        })
    # baselines como linhas de referencia
    resumo.append({"algoritmo": "FuzzyExpert (sem otim.)",
                   "auc_treino_media": round(auc_exp_tr, 4), "auc_treino_desvio": 0.0,
                   "auc_teste_media": round(auc_exp_te, 4), "auc_teste_desvio": 0.0,
                   "auc_teste_melhor": round(auc_exp_te, 4), "avaliacoes": 1, "tempo_medio_s": 0.0})
    resumo.append({"algoritmo": "RegressaoLogistica", "auc_treino_media": np.nan,
                   "auc_treino_desvio": np.nan, "auc_teste_media": round(auc_rl_te, 4),
                   "auc_teste_desvio": 0.0, "auc_teste_melhor": round(auc_rl_te, 4),
                   "avaliacoes": np.nan, "tempo_medio_s": np.nan})
    df_res = pd.DataFrame(resumo)
    df_res.to_csv(os.path.join(DIR_SAIDA, "parte2_resumo.csv"), index=False)
    print("\n=== RESUMO (AUC) ===")
    print(df_res.to_string(index=False))

    # melhoria percentual da melhor solucao otimizada sobre o expert (teste)
    melhor_te = max(max(r["auc_teste"] for r in resultados["AG"]),
                    max(r["auc_teste"] for r in resultados["PSO"]))
    melhoria = (melhor_te - auc_exp_te) / auc_exp_te * 100
    print(f"\nMelhoria da melhor solucao otimizada sobre o expert (teste): {melhoria:+.1f}%")
    return df_res


def plotar_convergencia(historicos, auc_exp_tr):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    cores = {"AG": "tab:blue", "PSO": "tab:green", "BuscaAleatoria": "tab:orange"}
    rotulos = {"AG": "AG", "PSO": "PSO", "BuscaAleatoria": "Busca Aleatoria"}
    geracoes = np.arange(N_GER + 1)
    for alg, hist in historicos.items():
        H = np.array(hist)
        media, desvio = H.mean(axis=0), H.std(axis=0)
        ax.plot(geracoes, media, label=rotulos[alg], color=cores[alg], linewidth=2)
        ax.fill_between(geracoes, media - desvio, media + desvio, color=cores[alg], alpha=0.15)
    ax.axhline(auc_exp_tr, color="red", linestyle="--", linewidth=1.5,
               label=f"Fuzzy Expert ({auc_exp_tr:.3f})")
    ax.set_xlabel("geracao / iteracao")
    ax.set_ylabel("melhor AUC (treino)")
    ax.set_title("Convergencia (media +/- desvio em 5 sementes)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_SAIDA, "parte2_convergencia.png"), dpi=120)
    plt.close(fig)


def plotar_boxplot(resultados, auc_exp_te, auc_rl_te):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    dados = [[r["auc_teste"] for r in resultados[a]] for a in ("AG", "PSO", "BuscaAleatoria")]
    ax.boxplot(dados, tick_labels=["AG", "PSO", "Busca\nAleatoria"])
    ax.axhline(auc_exp_te, color="red", linestyle="--", label=f"Fuzzy Expert ({auc_exp_te:.3f})")
    ax.axhline(auc_rl_te, color="purple", linestyle=":", label=f"Reg. Logistica ({auc_rl_te:.3f})")
    ax.set_ylabel("AUC (teste)")
    ax.set_title("Distribuicao da AUC de teste (5 sementes)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_SAIDA, "parte2_boxplot_teste.png"), dpi=120)
    plt.close(fig)


def plotar_barras(resultados, auc_exp_te, auc_rl_te):
    nomes, medias, erros = [], [], []
    for a in ("AG", "PSO", "BuscaAleatoria"):
        te = np.array([r["auc_teste"] for r in resultados[a]])
        nomes.append(a if a != "BuscaAleatoria" else "Busca Aleat.")
        medias.append(te.mean())
        erros.append(te.std())
    nomes += ["Fuzzy Expert", "Reg. Logistica"]
    medias += [auc_exp_te, auc_rl_te]
    erros += [0.0, 0.0]
    cores = ["tab:blue", "tab:green", "tab:orange", "red", "purple"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(nomes, medias, yerr=erros, capsize=5, color=cores, alpha=0.85)
    for i, v in enumerate(medias):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("AUC (teste)")
    ax.set_ylim(0.5, max(medias) + 0.05)
    ax.set_title("Comparacao da AUC de teste (media de 5 sementes)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_SAIDA, "parte2_barras.png"), dpi=120)
    plt.close(fig)


def plotar_roc(resultados, X_te, y_te):
    # melhor genoma global (criterio: AUC de treino, objetivo do otimizador)
    todos = resultados["AG"] + resultados["PSO"]
    melhor = max(todos, key=lambda r: r["melhor_aptidao"])
    scores_otim = construir_sistema(melhor["melhor_genoma"]).inferir_lote(X_te)
    scores_exp = construir_sistema(vetor_expert()).inferir_lote(X_te)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    for nome, scores, cor in [("Fuzzy Expert", scores_exp, "red"),
                              (f"Otimizado ({melhor['algoritmo']})", scores_otim, "tab:green")]:
        fpr, tpr = curva_roc(y_te, scores)
        ax.plot(fpr, tpr, label=f"{nome} (AUC={auc(y_te, scores):.3f})", linewidth=2, color=cor)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="aleatorio (0.5)")
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title("Curva ROC no conjunto de teste")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_SAIDA, "parte2_roc.png"), dpi=120)
    plt.close(fig)
    return melhor


def salvar_melhor_genoma(melhor):
    df = pd.DataFrame({"gene": np.arange(DIM), "valor": melhor["melhor_genoma"]})
    df.attrs["algoritmo"] = melhor["algoritmo"]
    caminho = os.path.join(DIR_SAIDA, "melhor_genoma.csv")
    df.to_csv(caminho, index=False)
    # metadados em arquivo separado
    with open(os.path.join(DIR_SAIDA, "melhor_genoma_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"algoritmo={melhor['algoritmo']}\nseed={melhor['seed']}\n"
                f"auc_treino={melhor['melhor_aptidao']:.4f}\nauc_teste={melhor['auc_teste']:.4f}\n")
    print(f"\nMelhor genoma ({melhor['algoritmo']}, seed {melhor['seed']}) -> {caminho}")


def main():
    print("=" * 70)
    print("PARTE 2 - Otimizacao Evolutiva (AG x PSO) do sistema fuzzy")
    print("=" * 70)
    (X_tr, y_tr, X_te, y_te, apt, resultados, historicos, linhas,
     auc_exp_tr, auc_exp_te, auc_rl_te, scores_rl) = executar()

    salvar_tabelas(linhas, resultados, auc_exp_tr, auc_exp_te, auc_rl_te)
    plotar_convergencia(historicos, auc_exp_tr)
    plotar_boxplot(resultados, auc_exp_te, auc_rl_te)
    plotar_barras(resultados, auc_exp_te, auc_rl_te)
    melhor = plotar_roc(resultados, X_te, y_te)
    salvar_melhor_genoma(melhor)
    print("\nConcluido. Veja os arquivos em:", DIR_SAIDA)


if __name__ == "__main__":
    main()
