"""Funcoes de pertinencia (fuzzificacao).

Todas as funcoes sao vetorizadas com numpy: aceitam um escalar ou um array de
valores `x` e devolvem o(s) grau(s) de pertinencia em [0, 1]. Essa vetorizacao e
o que permite ao motor avaliar a base inteira de dados de uma vez (necessario
para a Parte 2, onde o sistema fuzzy e chamado milhares de vezes pelo otimizador).
"""
import numpy as np

_EPS = 1e-12


def triangular(x, a, b, c):
    """Funcao triangular definida pelos pontos a <= b <= c.

    - a: inicio (grau 0)
    - b: pico   (grau 1)
    - c: fim    (grau 0)

    Quando a == b obtem-se um ombro a esquerda; quando b == c, um ombro a direita.
    """
    x = np.asarray(x, dtype=float)
    if b - a > _EPS:
        lado_esq = (x - a) / (b - a)
    else:  # ombro a esquerda: grau 1 a partir de b
        lado_esq = np.where(x >= b, 1.0, 0.0)
    if c - b > _EPS:
        lado_dir = (c - x) / (c - b)
    else:  # ombro a direita: grau 1 ate b
        lado_dir = np.where(x <= b, 1.0, 0.0)
    mu = np.minimum(lado_esq, lado_dir)
    return np.clip(mu, 0.0, 1.0)


def trapezoidal(x, a, b, c, d):
    """Funcao trapezoidal: sobe de a a b, plato 1 entre b e c, desce de c a d."""
    x = np.asarray(x, dtype=float)
    if b - a > _EPS:
        lado_esq = (x - a) / (b - a)
    else:
        lado_esq = np.where(x >= b, 1.0, 0.0)
    if d - c > _EPS:
        lado_dir = (d - x) / (d - c)
    else:
        lado_dir = np.where(x <= c, 1.0, 0.0)
    mu = np.minimum(np.minimum(lado_esq, 1.0), lado_dir)
    return np.clip(mu, 0.0, 1.0)


def gaussiana(x, media, sigma):
    """Funcao gaussiana centrada em `media` com desvio `sigma`."""
    x = np.asarray(x, dtype=float)
    sigma = max(float(sigma), 1e-9)
    return np.exp(-0.5 * ((x - media) / sigma) ** 2)
