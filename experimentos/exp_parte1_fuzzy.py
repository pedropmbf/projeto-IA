"""PARTE 1 -- Validacao do sistema fuzzy de risco de credito.

Gera as evidencias da Parte 1:
  1. Tabela da base de regras (CSV).
  2. Graficos das funcoes de pertinencia de cada variavel (PNG).
  3. Tabela de cenarios de teste (baixo/medio/alto/fronteirico/conflitante/critico).
  4. Superficies de controle (PNG).
  5. Comparacao com um metodo simples (score manual linear, "sem fuzzy").

Execucao:  python -m experimentos.exp_parte1_fuzzy
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.gerar_dados import carregar_dados
from src.fuzzy.regras import tabela_regras
from src.metricas import auc, metricas_classificacao, resumo_texto
from src.sistema_credito import (COLUNAS_ENTRADA, ESPEC_ENTRADAS, ESPEC_SAIDA,
                                 LIMIAR_INADIMPLENCIA, criar_sistema_credito, decidir)

DIR_SAIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
os.makedirs(DIR_SAIDA, exist_ok=True)


def salvar_tabela_regras(sistema):
    df = pd.DataFrame(tabela_regras(sistema.regras))
    caminho = os.path.join(DIR_SAIDA, "parte1_base_regras.csv")
    df.to_csv(caminho, index=False)
    print(f"[1] Base de regras ({len(sistema.regras)} regras) -> {caminho}")


def plotar_pertinencias(sistema):
    variaveis = list(sistema.entradas.values()) + [sistema.saida]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    for ax, var in zip(axes, variaveis):
        x = np.linspace(var.lo, var.hi, 400)
        for termo, fp in var.termos.items():
            ax.plot(x, fp.grau(x), label=termo, linewidth=2)
        ax.set_title(f"{var.nome}  ({var.unidade})")
        ax.set_xlabel(var.nome)
        ax.set_ylabel("pertinencia")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    for ax in axes[len(variaveis):]:
        ax.axis("off")
    fig.suptitle("Funcoes de pertinencia (sistema expert)", fontsize=13)
    fig.tight_layout()
    caminho = os.path.join(DIR_SAIDA, "parte1_pertinencias.png")
    fig.savefig(caminho, dpi=120)
    plt.close(fig)
    print(f"[2] Funcoes de pertinencia -> {caminho}")


def cenarios_de_teste(sistema):
    cenarios = [
        ("Excelente pagador (baixo)",
         {"comprometimento": 10, "score": 92, "estabilidade": 16, "valor_garantia": 25}),
        ("Pessimo perfil (alto)",
         {"comprometimento": 88, "score": 12, "estabilidade": 1, "valor_garantia": 135}),
        ("Cliente medio",
         {"comprometimento": 48, "score": 55, "estabilidade": 7, "valor_garantia": 78}),
        ("Fronteirico (limiar de decisao)",
         {"comprometimento": 60, "score": 50, "estabilidade": 5, "valor_garantia": 90}),
        ("Conflitante (score otimo, renda comprometida)",
         {"comprometimento": 90, "score": 90, "estabilidade": 2, "valor_garantia": 120}),
        ("Critico (instavel + exposto + score ruim)",
         {"comprometimento": 70, "score": 25, "estabilidade": 0.5, "valor_garantia": 140}),
        ("Bom score, alta exposicao",
         {"comprometimento": 35, "score": 80, "estabilidade": 10, "valor_garantia": 130}),
    ]
    linhas = []
    for nome, entradas in cenarios:
        risco = sistema.inferir(entradas)
        linha = {"cenario": nome}
        linha.update(entradas)
        linha["risco"] = round(risco, 1)
        linha["decisao"] = decidir(risco)
        linhas.append(linha)
    df = pd.DataFrame(linhas)
    caminho = os.path.join(DIR_SAIDA, "parte1_cenarios_teste.csv")
    df.to_csv(caminho, index=False)
    print(f"[3] {len(cenarios)} cenarios de teste -> {caminho}")
    print(df[["cenario", "risco", "decisao"]].to_string(index=False))
    return df


def _grade_entradas(eixo_x, eixo_y, fixos, nx=60, ny=60):
    """Monta a matriz (nx*ny, 4) variando duas entradas e fixando as outras."""
    nome_x, lo_x, hi_x = eixo_x
    nome_y, lo_y, hi_y = eixo_y
    gx = np.linspace(lo_x, hi_x, nx)
    gy = np.linspace(lo_y, hi_y, ny)
    GX, GY = np.meshgrid(gx, gy)
    n = GX.size
    X = np.zeros((n, len(COLUNAS_ENTRADA)))
    for j, col in enumerate(COLUNAS_ENTRADA):
        if col == nome_x:
            X[:, j] = GX.ravel()
        elif col == nome_y:
            X[:, j] = GY.ravel()
        else:
            X[:, j] = fixos[col]
    return gx, gy, GX, GY, X


def plotar_superficies(sistema):
    fixos = {"comprometimento": 40, "score": 60, "estabilidade": 6, "valor_garantia": 70}
    pares = [
        (("comprometimento", 0, 100), ("score", 0, 100)),
        (("estabilidade", 0, 20), ("valor_garantia", 0, 150)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (ex, ey) in zip(axes, pares):
        gx, gy, GX, GY, X = _grade_entradas(ex, ey, fixos)
        Z = sistema.inferir_lote(X).reshape(GX.shape)
        c = ax.contourf(GX, GY, Z, levels=20, cmap="RdYlGn_r")
        ax.set_xlabel(f"{ex[0]} ({sistema.entradas[ex[0]].unidade})")
        ax.set_ylabel(f"{ey[0]} ({sistema.entradas[ey[0]].unidade})")
        outros = {k: v for k, v in fixos.items() if k not in (ex[0], ey[0])}
        ax.set_title("Risco vs " + ex[0] + " x " + ey[0] +
                     "\n(fixos: " + ", ".join(f"{k}={v}" for k, v in outros.items()) + ")",
                     fontsize=9)
        fig.colorbar(c, ax=ax, label="risco (0-100)")
    fig.suptitle("Superficies de controle do sistema fuzzy", fontsize=13)
    fig.tight_layout()
    caminho = os.path.join(DIR_SAIDA, "parte1_superficies_controle.png")
    fig.savefig(caminho, dpi=120)
    plt.close(fig)
    print(f"[4] Superficies de controle -> {caminho}")


def score_manual(X):
    """Metodo simples (sem fuzzy): combinacao linear ponderada -> risco 0-100.

    Usa o conhecimento de dominio diretamente, sem inferencia fuzzy. Serve de
    'solucao manual' para comparacao (exigida pela lauda)."""
    comp, score, est, vg = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    risco = (0.40 * comp
             + 0.30 * (100 - score)
             + 0.15 * np.clip(vg / 150 * 100, 0, 100)
             + 0.15 * ((20 - np.clip(est, 0, 20)) / 20 * 100))
    return np.clip(risco, 0, 100)


def comparar_com_manual(sistema, X_te, y_te):
    scores_fuzzy = sistema.inferir_lote(X_te)
    scores_manual = score_manual(X_te)
    print("\n[5] Comparacao no conjunto de TESTE (limiar={:.0f}):".format(LIMIAR_INADIMPLENCIA))
    print("   " + resumo_texto("Fuzzy Mamdani (expert)", y_te, scores_fuzzy, LIMIAR_INADIMPLENCIA))
    print("   " + resumo_texto("Score manual (linear)", y_te, scores_manual, LIMIAR_INADIMPLENCIA))
    m_fuzzy = metricas_classificacao(y_te, scores_fuzzy, LIMIAR_INADIMPLENCIA)
    m_man = metricas_classificacao(y_te, scores_manual, LIMIAR_INADIMPLENCIA)
    df = pd.DataFrame([
        {"metodo": "Fuzzy Mamdani (expert)", **{k: round(v, 3) for k, v in m_fuzzy.items() if k != "matriz"}},
        {"metodo": "Score manual (linear)", **{k: round(v, 3) for k, v in m_man.items() if k != "matriz"}},
    ])
    caminho = os.path.join(DIR_SAIDA, "parte1_comparacao_metodo_simples.csv")
    df.to_csv(caminho, index=False)
    print(f"   -> {caminho}")


def main():
    print("=" * 70)
    print("PARTE 1 - Sistema Fuzzy de Risco de Credito (modelo expert)")
    print("=" * 70)
    sistema = criar_sistema_credito(n_pontos=201)  # grade fina para a Parte 1
    X_tr, y_tr, X_te, y_te = carregar_dados()

    salvar_tabela_regras(sistema)
    plotar_pertinencias(sistema)
    cenarios_de_teste(sistema)
    plotar_superficies(sistema)
    comparar_com_manual(sistema, X_te, y_te)
    print("\nConcluido. Veja os arquivos em:", DIR_SAIDA)


if __name__ == "__main__":
    main()
