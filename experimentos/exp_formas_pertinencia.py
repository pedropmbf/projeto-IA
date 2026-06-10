"""Demonstracao das tres formas de funcao de pertinencia (tri / trap / gauss).

Mostra que o motor fuzzy suporta as TRES formas implementadas em
`src/fuzzy/pertinencia.py` (todas validadas em `tests/test_pertinencia.py`).

O sistema de credito usa a TRIANGULAR -- por interpretabilidade e porque da ao
otimizador (Parte 2) um espaco de busca enxuto e sempre valido (3 picos/variavel).
A trapezoidal e a gaussiana ficam disponiveis no motor para uso/experimentacao.

Gera:
  - experimentos/resultados/formas_pertinencia.png  (comparacao visual)
  - imprime no terminal o grau de pertinencia em pontos de exemplo

Execucao:  python -m experimentos.exp_formas_pertinencia
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.fuzzy.variaveis import FuncaoPertinencia

DIR_SAIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
os.makedirs(DIR_SAIDA, exist_ok=True)

# Variavel exemplo: score de credito (0-100), termos Ruim / Regular / Bom.
# Cada forma define os 3 termos com centros comparaveis (~baixo / meio / alto).
LO, HI = 0.0, 100.0
FORMAS = {
    "Triangular": {
        "Ruim":    FuncaoPertinencia("tri",  [0, 0, 50]),
        "Regular": FuncaoPertinencia("tri",  [25, 50, 75]),
        "Bom":     FuncaoPertinencia("tri",  [50, 100, 100]),
    },
    "Trapezoidal": {
        "Ruim":    FuncaoPertinencia("trap", [0, 0, 20, 50]),
        "Regular": FuncaoPertinencia("trap", [25, 40, 60, 75]),
        "Bom":     FuncaoPertinencia("trap", [50, 80, 100, 100]),
    },
    "Gaussiana": {
        "Ruim":    FuncaoPertinencia("gauss", [10, 18]),
        "Regular": FuncaoPertinencia("gauss", [50, 15]),
        "Bom":     FuncaoPertinencia("gauss", [90, 18]),
    },
}


def imprimir_valores():
    """Mostra o grau de pertinencia de cada termo em 3 pontos de exemplo."""
    pontos = [20, 50, 80]
    print("Grau de pertinencia em pontos de exemplo (variavel: score):\n")
    for forma, termos in FORMAS.items():
        print(f"  {forma}")
        for p in pontos:
            graus = {nome: round(float(fp.grau(p)), 3) for nome, fp in termos.items()}
            print(f"    score = {p:>3}  ->  {graus}")
        print()


def plotar():
    x = np.linspace(LO, HI, 400)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (forma, termos) in zip(axes, FORMAS.items()):
        for nome, fp in termos.items():
            ax.plot(x, fp.grau(x), linewidth=2, label=nome)
        ax.set_title(forma, fontsize=12)
        ax.set_xlabel("score (0-100)")
        ax.set_ylabel("pertinencia")
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("Formas de funcao de pertinencia suportadas pelo motor fuzzy "
                 "(exemplo: variavel score)", fontsize=13)
    fig.tight_layout()
    caminho = os.path.join(DIR_SAIDA, "formas_pertinencia.png")
    fig.savefig(caminho, dpi=120)
    plt.close(fig)
    return caminho


def main():
    print("=" * 70)
    print("DEMO - Formas de funcao de pertinencia (triangular / trapezoidal / gaussiana)")
    print("=" * 70)
    imprimir_valores()
    caminho = plotar()
    print(f"Figura comparativa salva em: {caminho}")
    print("\nObs.: o sistema de credito usa a TRIANGULAR; trap/gauss ficam disponiveis")
    print("no motor (src/fuzzy/pertinencia.py) e validadas em tests/test_pertinencia.py.")


if __name__ == "__main__":
    main()
