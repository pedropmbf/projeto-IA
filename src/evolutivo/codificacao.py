"""Codificacao: traducao entre cromossomo (vetor real) e parametros do fuzzy.

REPRESENTACAO DA SOLUCAO (cromossomo)
-------------------------------------
Vetor real de dimensao DIM = 33, com TODOS os genes em [0, 1]:

  [ 3 picos x 5 variaveis = 15 genes ] + [ 18 pesos das regras = 18 genes ]

  - Genes de picos: posicao normalizada do pico no universo da variavel. Na
    decodificacao sao reordenados (sort) e separados por uma folga minima, o que
    garante p0 < p1 < p2 dentro do universo -> particao fuzzy SEMPRE valida.
  - Genes de peso: peso de cada regra (forca de ativacao), ja em [0, 1].

Trabalhar em [0,1]^DIM mantem os operadores do AG/PSO simples e uniformes; a
decodificacao cuida das restricoes do problema (funcoes factiveis).
"""
import numpy as np

from src.sistema_credito import (ESPEC_ENTRADAS, ESPEC_SAIDA, ORDEM_VARIAVEIS,
                                  N_REGRAS, criar_sistema_credito)


def _universos_e_picos():
    universos, picos = {}, {}
    for nome, espec in ESPEC_ENTRADAS.items():
        universos[nome] = espec["universo"]
        picos[nome] = espec["picos"]
    universos[ESPEC_SAIDA["nome"]] = ESPEC_SAIDA["universo"]
    picos[ESPEC_SAIDA["nome"]] = ESPEC_SAIDA["picos"]
    return universos, picos


UNIVERSOS, PICOS_DEFAULT = _universos_e_picos()
N_VARS = len(ORDEM_VARIAVEIS)        # 5
N_GENES_PICOS = 3 * N_VARS           # 15
DIM = N_GENES_PICOS + N_REGRAS       # 33


def vetor_expert():
    """Cromossomo que reproduz o sistema fuzzy 'expert' (sementeira do otimizador)."""
    g = np.zeros(DIM)
    for k, nome in enumerate(ORDEM_VARIAVEIS):
        lo, hi = UNIVERSOS[nome]
        for j, pico in enumerate(PICOS_DEFAULT[nome]):
            g[k * 3 + j] = (pico - lo) / (hi - lo)
    g[N_GENES_PICOS:] = 1.0  # todos os pesos = 1.0
    return g


def decodificar(genoma):
    """Cromossomo -> (picos_por_variavel, pesos), aplicando o reparo das restricoes."""
    genoma = np.clip(np.asarray(genoma, dtype=float), 0.0, 1.0)
    picos_por_variavel = {}
    for k, nome in enumerate(ORDEM_VARIAVEIS):
        lo, hi = UNIVERSOS[nome]
        genes = genoma[k * 3:(k + 1) * 3]
        vals = np.sort(lo + genes * (hi - lo))
        folga = max(1e-3, 0.02 * (hi - lo))
        p1 = float(np.clip(vals[1], lo + folga, hi - folga))
        p0 = float(np.clip(vals[0], lo, p1 - folga))
        p2 = float(np.clip(vals[2], p1 + folga, hi))
        picos_por_variavel[nome] = [p0, p1, p2]
    pesos = genoma[N_GENES_PICOS:].tolist()
    return picos_por_variavel, pesos


def construir_sistema(genoma, n_pontos=51, t_norma="min"):
    """Constroi o SistemaFuzzyMamdani correspondente a um cromossomo."""
    picos, pesos = decodificar(genoma)
    return criar_sistema_credito(picos_por_variavel=picos, pesos=pesos,
                                 t_norma=t_norma, n_pontos=n_pontos)


def limites():
    """Limites do espaco de busca (todos os genes em [0,1])."""
    return np.zeros(DIM), np.ones(DIM)
